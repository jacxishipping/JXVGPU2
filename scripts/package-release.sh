#!/usr/bin/env bash
set -euo pipefail

VERSION="$(grep -m1 '^version = ' Cargo.toml | cut -d'"' -f2)"
if [ -z "${VERSION}" ]; then
    echo "error: could not read version from Cargo.toml" >&2
    exit 1
fi
ARCH="$(uname -m)"
OUT_ROOT="$(pwd)/build-release"
BUNDLE_DIR="${OUT_ROOT}/jxvgpu-${VERSION}-linux-${ARCH}"

echo "Building release CLI and C ABI shared library..."
cargo build --release -p jxvgpu-cli -p jxvgpu-api

rm -rf "${BUNDLE_DIR}"
mkdir -p "${BUNDLE_DIR}/bin" "${BUNDLE_DIR}/lib" "${BUNDLE_DIR}/include/c" "${BUNDLE_DIR}/include/cpp" "${BUNDLE_DIR}/python" "${BUNDLE_DIR}/docs"

cp target/release/jxvgpu "${BUNDLE_DIR}/bin/"
cp target/release/libjxvgpu_api.so "${BUNDLE_DIR}/lib/"
cp bindings/c/jxvgpu.h "${BUNDLE_DIR}/include/c/"
cp bindings/cpp/jxvgpu.hpp "${BUNDLE_DIR}/include/cpp/"
cp bindings/python/jxvgpu.py "${BUNDLE_DIR}/python/"
cp README.md LICENSE SECURITY.md API_REFERENCE.md INSTALLATION.md COMPATIBILITY.md CHANGELOG.md "${BUNDLE_DIR}/docs/"
cp Cargo.lock "${BUNDLE_DIR}/SBOM-Cargo.lock"

TAR_PATH="${OUT_ROOT}/jxvgpu-${VERSION}-linux-${ARCH}.tar.gz"
tar -czf "${TAR_PATH}" -C "${OUT_ROOT}" "jxvgpu-${VERSION}-linux-${ARCH}"
(cd "${OUT_ROOT}" && sha256sum "$(basename "${TAR_PATH}")" > SHA256SUMS.txt)

echo "Created portable release archive: ${TAR_PATH}"
cat "${OUT_ROOT}/SHA256SUMS.txt"
