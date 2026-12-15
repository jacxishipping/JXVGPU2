use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand_core::OsRng;
use rcgen::{
    BasicConstraints, Certificate, CertificateParams, DistinguishedName, DnType,
    ExtendedKeyUsagePurpose, IsCa, KeyPair, KeyUsagePurpose, SanType,
};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
use rustls::server::WebPkiClientVerifier;
use rustls::{
    ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection, StreamOwned,
};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_dist_protocol::{
    decode_payload, encode_frame, SignedWorkerIdentity, WireMessage, MAX_FRAME_BYTES,
};

#[allow(deprecated)]
fn crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Self-contained cluster PKI bundle generating a Cluster CA, a Coordinator server certificate,
/// and signed Worker client certificates for genuine mutual TLS (mTLS) authentication.
pub struct ClusterPki {
    pub ca_cert_der: CertificateDer<'static>,
    ca_cert: Certificate,
    ca_key: KeyPair,
}

#[derive(Clone)]
pub struct NodeTlsCredentials {
    pub cert_der: CertificateDer<'static>,
    pub key_der: Vec<u8>,
    pub ca_cert_der: CertificateDer<'static>,
}

impl NodeTlsCredentials {
    /// Persists the CA cert, node cert, and PKCS#8 private key as PEM files for multi-host deployment.
    pub fn save_pem_files(
        &self,
        ca_path: &Path,
        cert_path: &Path,
        key_path: &Path,
    ) -> JxResult<()> {
        for p in [ca_path, cert_path, key_path] {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let ca_pem = pem::encode(&pem::Pem::new(
            "CERTIFICATE",
            self.ca_cert_der.as_ref().to_vec(),
        ));
        let cert_pem = pem::encode(&pem::Pem::new(
            "CERTIFICATE",
            self.cert_der.as_ref().to_vec(),
        ));
        let key_pem = pem::encode(&pem::Pem::new("PRIVATE KEY", self.key_der.clone()));
        std::fs::write(ca_path, ca_pem)?;
        std::fs::write(cert_path, cert_pem)?;
        std::fs::write(key_path, key_pem)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Private keys must not be world-readable; the PKI directory is owner-only.
            if let Some(parent) = key_path.parent() {
                std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
            }
            std::fs::set_permissions(key_path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    }

    /// Loads CA cert, node cert, and PKCS#8 private key from PEM files on disk.
    pub fn load_pem_files(ca_path: &Path, cert_path: &Path, key_path: &Path) -> JxResult<Self> {
        let parse_der = |path: &Path| -> JxResult<Vec<u8>> {
            let text = std::fs::read_to_string(path)?;
            let parsed = pem::parse(text).map_err(|e| {
                JxError::Config(format!("failed to parse PEM {}: {e}", path.display()))
            })?;
            Ok(parsed.into_contents())
        };
        Ok(Self {
            ca_cert_der: CertificateDer::from(parse_der(ca_path)?),
            cert_der: CertificateDer::from(parse_der(cert_path)?),
            key_der: parse_der(key_path)?,
        })
    }
}

impl ClusterPki {
    /// Generates an ephemeral or persisted Cluster Root CA.
    pub fn generate_cluster_ca(cluster_name: &str) -> JxResult<Self> {
        let mut params = CertificateParams::default();
        let mut dn = DistinguishedName::new();
        dn.push(DnType::CommonName, format!("JX-VGPU-CA-{cluster_name}"));
        params.distinguished_name = dn;
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];

        let ca_key = KeyPair::generate()
            .map_err(|e| JxError::Device(format!("failed to generate CA keypair: {e}")))?;
        let ca_cert = params
            .self_signed(&ca_key)
            .map_err(|e| JxError::Device(format!("failed to self-sign CA cert: {e}")))?;
        let ca_cert_der = ca_cert.der().clone();

        Ok(Self {
            ca_cert_der,
            ca_cert,
            ca_key,
        })
    }

    /// Issues a CA-signed mTLS certificate for the Coordinator or a Worker node.
    pub fn issue_node_cert(
        &self,
        common_name: &str,
        dns_sans: &[&str],
        is_server: bool,
    ) -> JxResult<NodeTlsCredentials> {
        let mut params = CertificateParams::default();
        let mut dn = DistinguishedName::new();
        dn.push(DnType::CommonName, common_name);
        params.distinguished_name = dn;
        params.is_ca = IsCa::NoCa;
        params.key_usages = vec![
            KeyUsagePurpose::DigitalSignature,
            KeyUsagePurpose::KeyEncipherment,
        ];
        params.extended_key_usages = if is_server {
            vec![
                ExtendedKeyUsagePurpose::ServerAuth,
                ExtendedKeyUsagePurpose::ClientAuth,
            ]
        } else {
            vec![ExtendedKeyUsagePurpose::ClientAuth]
        };

        for san in dns_sans {
            if let Ok(ip) = san.parse::<std::net::IpAddr>() {
                params.subject_alt_names.push(SanType::IpAddress(ip));
            } else if let Ok(ia5) = (*san).try_into() {
                params.subject_alt_names.push(SanType::DnsName(ia5));
            }
        }

        let node_key = KeyPair::generate()
            .map_err(|e| JxError::Device(format!("failed to generate node key: {e}")))?;
        let node_cert = params
            .signed_by(&node_key, &self.ca_cert, &self.ca_key)
            .map_err(|e| JxError::Device(format!("failed to sign node cert: {e}")))?;

        Ok(NodeTlsCredentials {
            cert_der: node_cert.der().clone(),
            key_der: node_key.serialize_der(),
            ca_cert_der: self.ca_cert_der.clone(),
        })
    }
}

/// Builds a `rustls::ServerConfig` enforcing **mutual TLS (mTLS)** — clients without a CA-signed
/// certificate are rejected at the TLS handshake before any protocol bytes are processed.
pub fn build_mtls_server_config(creds: &NodeTlsCredentials) -> JxResult<Arc<ServerConfig>> {
    let provider = crypto_provider();
    let mut roots = RootCertStore::empty();
    roots
        .add(creds.ca_cert_der.clone())
        .map_err(|e| JxError::Device(format!("failed to add CA to server root store: {e}")))?;

    let client_verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), Arc::clone(&provider))
            .build()
            .map_err(|e| JxError::Device(format!("failed to build mTLS client verifier: {e}")))?;

    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(creds.key_der.clone()));
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| JxError::Device(format!("TLS protocol version config failed: {e}")))?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(vec![creds.cert_der.clone()], key)
        .map_err(|e| JxError::Device(format!("failed to build mTLS ServerConfig: {e}")))?;
    Ok(Arc::new(config))
}

/// Builds a `rustls::ClientConfig` verifying the Coordinator's CA-signed certificate and presenting
/// the Worker's CA-signed client certificate.
pub fn build_mtls_client_config(creds: &NodeTlsCredentials) -> JxResult<Arc<ClientConfig>> {
    let provider = crypto_provider();
    let mut roots = RootCertStore::empty();
    roots
        .add(creds.ca_cert_der.clone())
        .map_err(|e| JxError::Device(format!("failed to add CA to client root store: {e}")))?;

    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(creds.key_der.clone()));
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| JxError::Device(format!("TLS protocol version config failed: {e}")))?
        .with_root_certificates(roots)
        .with_client_auth_cert(vec![creds.cert_der.clone()], key)
        .map_err(|e| JxError::Device(format!("failed to build mTLS ClientConfig: {e}")))?;
    Ok(Arc::new(config))
}

/// Ed25519 cryptographic identity keypair for signing worker registration claims.
#[derive(Clone)]
pub struct WorkerIdentityKey {
    worker_id: String,
    signing_key: SigningKey,
}

impl WorkerIdentityKey {
    pub fn generate(worker_id: impl Into<String>) -> Self {
        let mut csprng = OsRng;
        let signing_key = SigningKey::generate(&mut csprng);
        Self {
            worker_id: worker_id.into(),
            signing_key,
        }
    }

    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    /// Exposes the Ed25519 secret seed as hex for owner-only (0600) on-disk persistence.
    pub fn secret_key_hex(&self) -> String {
        to_hex(&self.signing_key.to_bytes())
    }

    /// Reconstructs a persisted identity from its 32-byte hex-encoded Ed25519 secret seed.
    pub fn from_secret_hex(worker_id: impl Into<String>, secret_hex: &str) -> JxResult<Self> {
        let bytes = from_hex(secret_hex.trim())?;
        let seed: [u8; 32] = bytes.try_into().map_err(|_| {
            JxError::InvalidArgument("worker identity secret must be 32 bytes".into())
        })?;
        Ok(Self {
            worker_id: worker_id.into(),
            signing_key: SigningKey::from_bytes(&seed),
        })
    }

    pub fn public_key_hex(&self) -> String {
        to_hex(self.signing_key.verifying_key().as_bytes())
    }

    /// Produces a fresh timestamped Ed25519 signature proving ownership of `worker_id`.
    pub fn sign_registration(&self) -> SignedWorkerIdentity {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let msg = format!("jxvgpu-register:{}:{ts}", self.worker_id);
        let sig = self.signing_key.sign(msg.as_bytes());
        SignedWorkerIdentity {
            worker_id: self.worker_id.clone(),
            public_key_hex: self.public_key_hex(),
            timestamp_unix_secs: ts,
            signature_hex: to_hex(&sig.to_bytes()),
        }
    }
}

/// Verifies a `SignedWorkerIdentity` Ed25519 signature and timestamp freshness (within 300s).
pub fn verify_worker_identity(
    identity: &SignedWorkerIdentity,
    allowed_pubkeys_hex: Option<&[String]>,
) -> JxResult<()> {
    if let Some(allowlist) = allowed_pubkeys_hex {
        if !allowlist.iter().any(|k| k == &identity.public_key_hex) {
            return Err(JxError::Device(format!(
                "worker '{}' public key is not in coordinator allowlist",
                identity.worker_id
            )));
        }
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if now.abs_diff(identity.timestamp_unix_secs) > 300 {
        return Err(JxError::Device(format!(
            "worker '{}' identity signature timestamp expired",
            identity.worker_id
        )));
    }

    let pk_bytes = from_hex(&identity.public_key_hex)?;
    let pk_arr: [u8; 32] = pk_bytes
        .try_into()
        .map_err(|_| JxError::InvalidArgument("invalid Ed25519 public key length".into()))?;
    let verifying_key = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|e| JxError::InvalidArgument(format!("invalid Ed25519 public key: {e}")))?;

    let sig_bytes = from_hex(&identity.signature_hex)?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| JxError::InvalidArgument("invalid Ed25519 signature length".into()))?;
    let signature = Signature::from_bytes(&sig_arr);

    let msg = format!(
        "jxvgpu-register:{}:{}",
        identity.worker_id, identity.timestamp_unix_secs
    );
    verifying_key
        .verify(msg.as_bytes(), &signature)
        .map_err(|e| {
            JxError::Device(format!(
                "Ed25519 signature verification failed for worker '{}': {e}",
                identity.worker_id
            ))
        })
}

/// Opens a mutual-TLS client stream to `addr` (verifying `server_dns_name`).
pub fn connect_mtls(
    addr: &str,
    server_dns_name: &str,
    client_cfg: Arc<ClientConfig>,
) -> JxResult<StreamOwned<ClientConnection, TcpStream>> {
    let tcp = TcpStream::connect(addr)?;
    let _ = tcp.set_nodelay(true);
    let server_name = ServerName::try_from(server_dns_name.to_string())
        .map_err(|e| JxError::InvalidArgument(format!("invalid TLS server name: {e}")))?;
    let conn = ClientConnection::new(client_cfg, server_name)
        .map_err(|e| JxError::Device(format!("failed to create TLS client connection: {e}")))?;
    Ok(StreamOwned::new(conn, tcp))
}

/// Wraps an accepted `TcpStream` in a mutual-TLS server stream.
pub fn accept_mtls(
    tcp: TcpStream,
    server_cfg: Arc<ServerConfig>,
) -> JxResult<StreamOwned<ServerConnection, TcpStream>> {
    let _ = tcp.set_nodelay(true);
    let conn = ServerConnection::new(server_cfg)
        .map_err(|e| JxError::Device(format!("failed to create TLS server connection: {e}")))?;
    Ok(StreamOwned::new(conn, tcp))
}

/// Writes a length-prefixed `WireMessage` frame to any `Write` stream (including mTLS streams).
pub fn write_message<W: Write>(stream: &mut W, msg: &WireMessage) -> JxResult<()> {
    let frame = encode_frame(msg)?;
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

/// Reads a length-prefixed `WireMessage` frame from any `Read` stream.
pub fn read_message<R: Read>(stream: &mut R) -> JxResult<WireMessage> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(JxError::ResourceLimitExceeded(format!(
            "invalid incoming frame length {len} (max {MAX_FRAME_BYTES})"
        )));
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    decode_payload(&payload)
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn from_hex(hex: &str) -> JxResult<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return Err(JxError::InvalidArgument("odd hex string length".into()));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().chunks_exact(2) {
        let pair = std::str::from_utf8(chunk)
            .map_err(|_| JxError::InvalidArgument("non-UTF8 hex".into()))?;
        let byte = u8::from_str_radix(pair, 16)
            .map_err(|_| JxError::InvalidArgument("invalid hex digit".into()))?;
        out.push(byte);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn ed25519_signed_identity_verifies_and_rejects_tampering() {
        let key = WorkerIdentityKey::generate("worker-alpha");
        let signed = key.sign_registration();
        verify_worker_identity(&signed, Some(&[key.public_key_hex()])).expect("valid signature");

        let mut tampered = signed.clone();
        tampered.worker_id = "worker-imposter".to_string();
        assert!(verify_worker_identity(&tampered, None).is_err());

        // Reject unlisted public key
        assert!(verify_worker_identity(&signed, Some(&["00".repeat(32)])).is_err());
    }

    #[test]
    fn worker_identity_persists_and_reloads_from_secret_hex() {
        let key = WorkerIdentityKey::generate("worker-persist");
        let restored = WorkerIdentityKey::from_secret_hex("worker-persist", &key.secret_key_hex())
            .expect("reload identity");
        assert_eq!(key.public_key_hex(), restored.public_key_hex());
        assert!(WorkerIdentityKey::from_secret_hex("worker-persist", "00").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn pki_private_key_and_directory_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let pki = ClusterPki::generate_cluster_ca("perm-test").expect("CA");
        let creds = pki
            .issue_node_cert("worker-perm", &["localhost"], false)
            .expect("cert");
        let dir = std::env::temp_dir().join(format!("jxvgpu_pki_perm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ca = dir.join("ca.pem");
        let cert = dir.join("worker.pem");
        let key = dir.join("worker.key");
        creds.save_pem_files(&ca, &cert, &key).expect("save");
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&key), 0o600, "private key must be owner-only");
        assert_eq!(mode(&dir), 0o700, "PKI directory must be owner-only");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtls_handshake_accepts_signed_worker_and_rejects_untrusted_ca() {
        let pki = ClusterPki::generate_cluster_ca("test-cluster").expect("CA");
        let server_creds = pki
            .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
            .expect("server cert");
        let client_creds = pki
            .issue_node_cert("worker-1", &["localhost"], false)
            .expect("client cert");

        let server_cfg = build_mtls_server_config(&server_creds).expect("server cfg");
        let client_cfg = build_mtls_client_config(&client_creds).expect("client cfg");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap().to_string();

        let srv_cfg_clone = Arc::clone(&server_cfg);
        let server_thread = std::thread::spawn(move || {
            let (tcp, _) = listener.accept().expect("accept");
            let mut tls = accept_mtls(tcp, srv_cfg_clone).expect("accept_mtls");
            let req = read_message(&mut tls).expect("read req");
            assert!(matches!(req, WireMessage::ClusterStatusRequest));
            write_message(
                &mut tls,
                &WireMessage::RegisterAck {
                    accepted: true,
                    reason: "ok".into(),
                    heartbeat_interval_ms: 500,
                },
            )
            .expect("write ack");
        });

        let mut client = connect_mtls(&addr, "localhost", client_cfg).expect("connect_mtls");
        write_message(&mut client, &WireMessage::ClusterStatusRequest).expect("send");
        let resp = read_message(&mut client).expect("recv");
        assert!(matches!(
            resp,
            WireMessage::RegisterAck { accepted: true, .. }
        ));
        server_thread.join().expect("server thread");

        // Now verify a rogue CA client certificate is REJECTED by mTLS!
        let rogue_pki = ClusterPki::generate_cluster_ca("rogue").expect("rogue CA");
        let rogue_client = rogue_pki
            .issue_node_cert("rogue-worker", &["localhost"], false)
            .expect("rogue cert");
        let rogue_cfg = build_mtls_client_config(&rogue_client).expect("rogue cfg");

        let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind2");
        let addr2 = listener2.local_addr().unwrap().to_string();
        let srv_thread2 = std::thread::spawn(move || {
            let (tcp, _) = listener2.accept().expect("accept2");
            let mut tls = accept_mtls(tcp, server_cfg).expect("accept_mtls2");
            read_message(&mut tls).is_err()
        });
        let mut rogue_stream = connect_mtls(&addr2, "localhost", rogue_cfg).expect("tcp connect");
        let _ = write_message(&mut rogue_stream, &WireMessage::ClusterStatusRequest);
        let _ = read_message(&mut rogue_stream);
        assert!(
            srv_thread2.join().expect("srv2"),
            "mTLS server must reject untrusted client certificate"
        );
    }
}
