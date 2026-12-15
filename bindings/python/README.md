# JX-VGPU Python SDK

Python bindings for the JX-VGPU native C ABI, implemented with `ctypes`.

## Requirements

- Python 3.9+
- The native `jxvgpu_api` shared library (`jxvgpu_api.dll` on Windows,
  `libjxvgpu_api.so` on Linux, `libjxvgpu_api.dylib` on macOS). Build it with
  `cargo build --release -p jxvgpu-api`, or point `JXVGPU_LIB_PATH` at an
  existing library.

## Install

```bash
python -m pip install .
# Optional NumPy zero-copy support:
python -m pip install ".[numpy]"
```

## Usage

```python
import jxvgpu

print(jxvgpu.Device.api_version())

with jxvgpu.Device() as device:
    buffer = device.allocate(4 * 8)
    buffer.write_f32([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    print(buffer.read_f32(8))
```

Set `JXVGPU_LIB_PATH` when the native library is not in the default loader
search path. See `bindings/c/jxvgpu.h` for the underlying C ABI.