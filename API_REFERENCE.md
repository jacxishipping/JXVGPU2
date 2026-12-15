# JX-VGPU Public API Reference (v0.1.0)

**Stability Policy:** JX-VGPU follows Semantic Versioning (`MAJOR.MINOR.PATCH`). Internal runtime crates (`jxvgpu-runtime`, `jxvgpu-scheduler`, etc.) are implementation details; external applications should target **`jxvgpu-api`** (Rust SDK), **`bindings/c/jxvgpu.h`** (C11 ABI), **`bindings/cpp/jxvgpu.hpp`** (C++20 RAII SDK), or **`bindings/python/jxvgpu.py`** (Python SDK).

---

## 1. Rust SDK (`jxvgpu-api`)

```rust
use jxvgpu_api::{ComputeKernel, JxVgpu};
use jxvgpu_device::DeviceConfig;

fn main() -> jxvgpu_core::JxResult<()> {
    let device = JxVgpu::create_device(DeviceConfig::cpu())?;
    let a = device.allocate(1024 * 4)?;
    let b = device.allocate(1024 * 4)?;
    let out = device.allocate(1024 * 4)?;

    a.write_f32(&vec![1.5; 1024])?;
    b.write_f32(&vec![2.5; 1024])?;

    let queue = device.create_command_queue()?;
    queue.execute(ComputeKernel::VectorAddF32 {
        a,
        b,
        out: out.clone(),
        elements: 1024,
    })?;
    queue.synchronize()?;

    let result = out.read_f32(1024)?;
    assert_eq!(result[0], 4.0);
    Ok(())
}
```

### Core Rust SDK Entrypoints
- `JxVgpu::api_version() -> (u32, u32, u32)`
- `JxVgpu::discover_host() -> JxResult<CpuCapabilities>`
- `JxVgpu::create_device(config: DeviceConfig) -> JxResult<VirtualDeviceHandle>`
- `VirtualDeviceHandle::{id, capabilities, active_simd_tier, allocate, free, copy, fill, memory_status, tensor_backend, create_command_queue}`
- `VirtualCommandQueue::{execute, synchronize, last_dispatch_receipt}`

Queued kernels are hazard-tracked per buffer: a command that reads a buffer written by an in-flight command (or writes a buffer another command reads or writes) is ordered after it automatically, while commands on disjoint buffers still run concurrently. `synchronize` remains the way to join everything before reading results back.

Under the hood this is `jxvgpu_scheduler::CommandQueue::enqueue_with_dependencies(name, reads, writes, job)`, which SDK users can also call directly with their own buffer ids.

### Memory Placement (`jxvgpu-memory`)
- `MemoryPolicy::with_numa_node(node) -> MemoryPolicy`: opt-in NUMA placement for new allocations. On Linux the fresh pages are bound with `mbind(MPOL_BIND)` (page-aligned/large buffers only); when the kernel or sandbox does not implement `mbind`, and on non-Linux platforms, allocation falls back to the OS default placement. Nodes outside the supported mask or non page-aligned requests return an explicit error.

---

## 2. C11 ABI (`bindings/c/jxvgpu.h` + `jxvgpu_api.{dll,so,dylib}`)

Build the shared library with `cargo build --release -p jxvgpu-api`.

| Function | Description |
| --- | --- |
| `jxvgpu_sdk_version()` | Returns `JxVgpuVersionC { major, minor, patch }` |
| `jxvgpu_discover_host_json()` | Returns newly allocated JSON string of live host capabilities (free with `jxvgpu_string_free`) |
| `jxvgpu_device_create_cpu(threads, mem_bytes, &dev)` | Creates native CPU virtual device (`0` = default host quota) |
| `jxvgpu_device_get_info(dev, &info)` | Populates `is_physical_gpu` (`0`), `cuda_compatible` (`0`), thread/RAM quotas |
| `jxvgpu_device_destroy(dev)` | Destroys device and reclaims worker threads and RAM quota |
| `jxvgpu_buffer_allocate(dev, bytes, &buf)` | Allocates 64B/4096B-aligned host System RAM virtual buffer |
| `jxvgpu_buffer_write_f32(buf, src, count)` / `read_f32` | Bounds-checked host <-> buffer `float` transfers |
| `jxvgpu_buffer_free(buf)` | Releases virtual buffer back to slab pool/OS |
| `jxvgpu_queue_create(dev, &q)` / `destroy(q)` | Creates/destroys a work-stealing command queue |
| `jxvgpu_queue_vec_add_f32` / `matmul_f32` | Enqueues SIMD + parallel compute kernels |
| `jxvgpu_queue_synchronize(q)` | Blocks until all enqueued work completes |
| `jxvgpu_tensor_create_f32(dev, dims, ndims, data, &t)` | Creates an opaque F32 tensor handle of the given shape |
| `jxvgpu_tensor_{numel, ndims, dim, read_f32, sum_all}` | Inspects a tensor / reads it back as F32 |
| `jxvgpu_tensor_matmul(a, b, &c)` | Tensor matrix multiplication |
| `jxvgpu_tensor_softmax_last_dim(t, &out)` / `jxvgpu_tensor_gelu(t, &out)` | Tensor activation operations |
| `jxvgpu_tensor_destroy(t)` | Releases a tensor handle |
| `jxvgpu_infer_gguf(model_path, prompt, max_new_tokens, temperature, &json)` | Runs end-to-end GGUF inference and returns a JSON report (free with `jxvgpu_string_free`); `max_new_tokens == 0` uses the default, `temperature <= 0` is greedy |

---

## 3. C++20 RAII SDK (`bindings/cpp/jxvgpu.hpp`)

Header-only RAII wrapper over `bindings/c/jxvgpu.h` with move semantics and automatic deterministic cleanup (`jxvgpu::Device`, `jxvgpu::Buffer`, `jxvgpu::CommandQueue`, `jxvgpu::Tensor`).

```cpp
#include "jxvgpu.hpp"

auto device = jxvgpu::Device::create_cpu(4, 64ULL * 1024 * 1024);
auto a = device.allocate(1024 * sizeof(float));
auto b = device.allocate(1024 * sizeof(float));
auto out = device.allocate(1024 * sizeof(float));
auto queue = device.create_command_queue();
queue.vec_add_f32(a, b, out, 1024);
queue.synchronize();

// Tensor objects and end-to-end inference
auto t = device.create_tensor_f32({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
auto prod = t.matmul(t);
float sum = prod.sum_all();
std::string report_json = jxvgpu::infer_gguf("model.gguf", "Hello", 32);
```

---

## 4. Python SDK (`bindings/python/jxvgpu.py`)

Zero-dependency Python 3 bindings loading `jxvgpu_api.{dll,so,dylib}` automatically (or via `JXVGPU_LIB_PATH`).

```python
import jxvgpu

with jxvgpu.Device(max_threads=4) as dev:
    a = dev.allocate(256 * 4)
    b = dev.allocate(256 * 4)
    out = dev.allocate(256 * 4)
    a.write_f32([1.0] * 256)
    b.write_f32([2.0] * 256)
    q = dev.create_command_queue()
    q.vec_add_f32(a, b, out, 256)
    q.synchronize()
    assert out.read_f32(256)[0] == 3.0

    # Tensor objects and end-to-end inference
    t = dev.create_tensor([2, 2], [1.0, 2.0, 3.0, 4.0])
    prod = t.matmul(t)
    assert prod.numel() == 4 and prod.shape() == [2, 2]
    assert prod.sum_all() == 54.0
    t.close(); prod.close()

report = jxvgpu.infer_gguf("model.gguf", "Hello", max_new_tokens=32)
```

---

## 5. Command-Line Interface (`jxvgpu`)

| Command | Description |
| --- | --- |
| `jxvgpu --version` | Show CLI & runtime semantic version |
| `jxvgpu doctor [--json]` | Run all 10 live hardware, ABI, memory, SIMD, tensor, AI, and benchmark checks |
| `jxvgpu device list [--json]` | List active virtual compute devices |
| `jxvgpu device info [ID] [--json]` | Detailed device capabilities, SIMD ceiling, and health |
| `jxvgpu memory status [--json]` | Virtual host RAM budgets, active bytes, slab pool cache, fragmentation, pressure |
| `jxvgpu kernel list [--json]` | List all 14 registered compute kernels and active SIMD tier |
| `jxvgpu benchmark [vector\|matmul\|tensor\|ai] [--json]` | Run live reproducible comparative benchmarks |
| `jxvgpu monitor [--samples N] [--interval-ms MS] [--json]` | Real-time OS CPU utilization, RAM, worker pool, and device monitor |
| `jxvgpu config show` | Show active configuration and derived resource budgets |
| `jxvgpu config set <KEY> <VALUE>` | Validate and persist configuration to `~/.jxvgpu/config.json` |
| `jxvgpu server init-pki [--out-dir DIR] [--coordinator-sans SANS]` | Generate persisted Cluster CA + coordinator + worker PEM mTLS certificates |
| `jxvgpu server start [--bind ADDR] [--pki-dir DIR] [--local-workers N]` | Start the mTLS Master Coordinator server |
| `jxvgpu server status` | Display distributed coordinator protocol & security status |
| `jxvgpu worker status` | Display local worker node hardware readiness & quotas |
| `jxvgpu worker join --coordinator ADDR --worker-id ID --pki-dir DIR` | Connect a remote CPU machine to a Coordinator over mTLS |
