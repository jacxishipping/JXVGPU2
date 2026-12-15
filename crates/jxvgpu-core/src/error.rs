use thiserror::Error;

pub type JxResult<T> = Result<T, JxError>;

#[derive(Debug, Error)]
pub enum JxError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("hardware detection failed: {0}")]
    HardwareDetection(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("device error: {0}")]
    Device(String),

    #[error("device not found: {0}")]
    DeviceNotFound(String),

    #[error("resource limit exceeded: {0}")]
    ResourceLimitExceeded(String),

    #[error("out of virtual device memory (host RAM budget): requested {requested_bytes} bytes, available budget {available_bytes} bytes")]
    OutOfMemory {
        requested_bytes: u64,
        available_bytes: u64,
    },

    #[error("C++ kernel ABI error (code {code}): {message}")]
    Abi { code: i32, message: String },

    #[error("ABI version mismatch: runtime expects {expected_major}.{expected_minor}.x, got {actual_major}.{actual_minor}.{actual_patch}")]
    AbiVersionMismatch {
        expected_major: u32,
        expected_minor: u32,
        actual_major: u32,
        actual_minor: u32,
        actual_patch: u32,
    },

    #[error("unsupported operation or feature: {0}")]
    Unsupported(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
