pub mod c_abi;

use std::sync::{Arc, Mutex, OnceLock};

use jxvgpu_core::{CpuCapabilities, JxError, JxResult, RuntimeConfig, SimdTier};
use jxvgpu_device::{DeviceCapabilities, DeviceConfig};
use jxvgpu_kernels::{DispatchReceipt, KernelEngine};
use jxvgpu_memory::{DeviceBuffer, MemorySnapshot, VirtualMemoryEngine};
use jxvgpu_runtime::JxVgpuRuntime;
use jxvgpu_scheduler::{CommandQueue, ParallelExecutor, TaskReceipt};
use jxvgpu_tensor::TensorBackend;

pub const SDK_API_VERSION_MAJOR: u32 = 0;
pub const SDK_API_VERSION_MINOR: u32 = 1;
pub const SDK_API_VERSION_PATCH: u32 = 0;

/// Process-wide runtime shared by every SDK device handle, so all handles draw from
/// one host-wide thread/RAM quota pool instead of each enforcing its own budget.
static GLOBAL_RUNTIME: OnceLock<Mutex<JxVgpuRuntime>> = OnceLock::new();

fn shared_runtime() -> JxResult<&'static Mutex<JxVgpuRuntime>> {
    if GLOBAL_RUNTIME.get().is_none() {
        let runtime = JxVgpuRuntime::initialize(RuntimeConfig {
            auto_create_default_device: false,
            ..RuntimeConfig::default()
        })?;
        let _ = GLOBAL_RUNTIME.set(Mutex::new(runtime));
    }
    GLOBAL_RUNTIME
        .get()
        .ok_or_else(|| JxError::Device("failed to initialize the shared JX-VGPU runtime".into()))
}

/// Destroys the device in the shared runtime when the last handle clone is dropped,
/// returning its thread and RAM quota to the host-wide pool.
struct DeviceRegistration {
    device_id: String,
}

impl Drop for DeviceRegistration {
    fn drop(&mut self) {
        if let Some(runtime) = GLOBAL_RUNTIME.get() {
            if let Ok(mut runtime) = runtime.lock() {
                let _ = runtime.destroy_device(&self.device_id);
            }
        }
    }
}

/// Public versioned compute kernel operations executable via a `VirtualCommandQueue`.
#[derive(Debug, Clone)]
pub enum ComputeKernel {
    VectorAddF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    VectorMulF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    MatMulF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        c: DeviceBuffer,
        m: usize,
        k: usize,
        n: usize,
    },
    ReluF32 {
        input: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    DotF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    SoftmaxF32 {
        input: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    GeluF32 {
        input: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    LayerNormF32 {
        input: DeviceBuffer,
        weight: DeviceBuffer,
        bias: Option<DeviceBuffer>,
        out: DeviceBuffer,
        elements: usize,
        eps: f32,
    },
    RmsNormF32 {
        input: DeviceBuffer,
        weight: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
        eps: f32,
    },
}

/// Top-level public SDK facade matching the documented JX-VGPU developer API:
///
/// ```no_run
/// use jxvgpu_api::{ComputeKernel, JxVgpu};
/// use jxvgpu_device::DeviceConfig;
///
/// let device = JxVgpu::create_device(DeviceConfig::cpu())?;
/// let a = device.allocate(1024 * 4)?;
/// let b = device.allocate(1024 * 4)?;
/// let out = device.allocate(1024 * 4)?;
/// let queue = device.create_command_queue()?;
/// queue.execute(ComputeKernel::VectorAddF32 { a, b, out, elements: 1024 })?;
/// queue.synchronize()?;
/// # Ok::<(), jxvgpu_core::JxError>(())
/// ```
pub struct JxVgpu;

impl JxVgpu {
    /// Returns the semantic version `(major, minor, patch)` of the public JX-VGPU SDK API.
    pub fn api_version() -> (u32, u32, u32) {
        (
            SDK_API_VERSION_MAJOR,
            SDK_API_VERSION_MINOR,
            SDK_API_VERSION_PATCH,
        )
    }

    /// Discovers live host CPU and System RAM capabilities without allocating virtual devices.
    pub fn discover_host() -> JxResult<CpuCapabilities> {
        jxvgpu_core::detect_cpu_capabilities()
    }

    /// Creates an isolated native CPU virtual compute device handle ready for memory allocation
    /// and command queue kernel execution.
    ///
    /// All handles share one process-wide runtime, so the host thread and RAM quotas are
    /// enforced across every device created through this API (and the C ABI built on it).
    pub fn create_device(config: DeviceConfig) -> JxResult<VirtualDeviceHandle> {
        let runtime = shared_runtime()?;
        let mut runtime_guard = runtime
            .lock()
            .map_err(|_| JxError::Device("shared JX-VGPU runtime lock poisoned".into()))?;
        let device_id = runtime_guard.create_device(config)?;
        let capabilities = runtime_guard
            .device_manager()
            .get_device(&device_id)?
            .capabilities()
            .clone();
        let ctx = runtime_guard.device_runtime(&device_id)?.clone();
        drop(runtime_guard);

        Ok(VirtualDeviceHandle {
            device_id: device_id.clone(),
            capabilities,
            memory: ctx.memory,
            executor: ctx.executor,
            kernels: ctx.kernels,
            tensor_backend: ctx.tensor_backend,
            _registration: Arc::new(DeviceRegistration { device_id }),
        })
    }
}

/// Safe public handle to an active virtual compute device.
/// Dropping the last handle shuts down the device's worker pool and reclaims host RAM quotas.
#[derive(Clone)]
pub struct VirtualDeviceHandle {
    device_id: String,
    capabilities: DeviceCapabilities,
    memory: VirtualMemoryEngine,
    executor: Arc<ParallelExecutor>,
    kernels: KernelEngine,
    tensor_backend: TensorBackend,
    /// Declared last so it drops after the executor/memory clones above.
    _registration: Arc<DeviceRegistration>,
}

impl VirtualDeviceHandle {
    pub fn id(&self) -> &str {
        &self.device_id
    }

    pub fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    pub fn active_simd_tier(&self) -> SimdTier {
        self.kernels.dispatcher().selected_isa()
    }

    pub fn allocate(&self, size_bytes: usize) -> JxResult<DeviceBuffer> {
        self.memory.allocate(size_bytes)
    }

    pub fn free(&self, buffer: &DeviceBuffer) -> JxResult<()> {
        self.memory.free(buffer)
    }

    pub fn copy(&self, src: &DeviceBuffer, dst: &DeviceBuffer) -> JxResult<()> {
        self.memory.copy(src, dst)
    }

    pub fn fill(&self, buffer: &DeviceBuffer, value: u8) -> JxResult<()> {
        self.memory.fill(buffer, value)
    }

    pub fn memory_status(&self) -> MemorySnapshot {
        self.memory.snapshot()
    }

    pub fn tensor_backend(&self) -> &TensorBackend {
        &self.tensor_backend
    }

    pub fn create_command_queue(&self) -> JxResult<VirtualCommandQueue> {
        let queue = self.executor.create_command_queue(&self.executor);
        Ok(VirtualCommandQueue {
            queue,
            kernels: self.kernels.clone(),
            last_dispatch: Arc::new(Mutex::new(None)),
        })
    }
}

/// Command queue bound to a `VirtualDeviceHandle` for dispatching compute kernels and synchronizing.
pub struct VirtualCommandQueue {
    queue: CommandQueue,
    kernels: KernelEngine,
    last_dispatch: Arc<Mutex<Option<DispatchReceipt>>>,
}

impl VirtualCommandQueue {
    /// Enqueues a compute kernel onto the device's work-stealing command queue.
    ///
    /// Kernels execute zero-copy on the mapped `DeviceBuffer` storage: no intermediate
    /// `Vec<f32>` copies are made. An output buffer that aliases one of the inputs is
    /// rejected with `JxError::InvalidArgument`, because a read mapping and a write
    /// mapping of the same buffer cannot be held at once (and would deadlock).
    pub fn execute(&self, kernel: ComputeKernel) -> JxResult<()> {
        let kernels = self.kernels.clone();
        let last_dispatch = Arc::clone(&self.last_dispatch);

        match kernel {
            ComputeKernel::VectorAddF32 {
                a,
                b,
                out,
                elements,
            } => {
                ensure_distinct(&out, &[&a, &b])?;
                let reads = [a.id(), b.id()];
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_vec_add_f32",
                    &reads,
                    &writes,
                    move |_| {
                        let receipt = with_f32_io(
                            &[(&a, elements), (&b, elements)],
                            (&out, elements),
                            |ins, out_s| kernels.vec_add_f32(ins[0], ins[1], out_s),
                        )?;
                        record_dispatch(&last_dispatch, receipt);
                        Ok(())
                    },
                )?;
            }
            ComputeKernel::VectorMulF32 {
                a,
                b,
                out,
                elements,
            } => {
                ensure_distinct(&out, &[&a, &b])?;
                let reads = [a.id(), b.id()];
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_vec_mul_f32",
                    &reads,
                    &writes,
                    move |_| {
                        let receipt = with_f32_io(
                            &[(&a, elements), (&b, elements)],
                            (&out, elements),
                            |ins, out_s| kernels.vec_mul_f32(ins[0], ins[1], out_s),
                        )?;
                        record_dispatch(&last_dispatch, receipt);
                        Ok(())
                    },
                )?;
            }
            ComputeKernel::MatMulF32 { a, b, c, m, k, n } => {
                ensure_distinct(&c, &[&a, &b])?;
                let a_elems = checked_elems(m, k)?;
                let b_elems = checked_elems(k, n)?;
                let c_elems = checked_elems(m, n)?;
                let reads = [a.id(), b.id()];
                let writes = [c.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_matmul_f32",
                    &reads,
                    &writes,
                    move |_| {
                        let receipt = with_f32_io(
                            &[(&a, a_elems), (&b, b_elems)],
                            (&c, c_elems),
                            |ins, out_s| kernels.matmul_f32(ins[0], ins[1], out_s, m, k, n),
                        )?;
                        record_dispatch(&last_dispatch, receipt);
                        Ok(())
                    },
                )?;
            }
            ComputeKernel::ReluF32 {
                input,
                out,
                elements,
            } => {
                ensure_distinct(&out, &[&input])?;
                let reads = [input.id()];
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_relu_f32",
                    &reads,
                    &writes,
                    move |_| {
                        let receipt =
                            with_f32_io(&[(&input, elements)], (&out, elements), |ins, out_s| {
                                jxvgpu_kernels::relu_f32(kernels.dispatcher(), ins[0], out_s)
                            })?;
                        record_dispatch(&last_dispatch, receipt);
                        Ok(())
                    },
                )?;
            }
            ComputeKernel::DotF32 {
                a,
                b,
                out,
                elements,
            } => {
                ensure_distinct(&out, &[&a, &b])?;
                let reads = [a.id(), b.id()];
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_dot_f32",
                    &reads,
                    &writes,
                    move |_| {
                        let receipt = with_f32_io(
                            &[(&a, elements), (&b, elements)],
                            (&out, 1),
                            |ins, out_s| {
                                let (value, receipt) = kernels.dot_f32(ins[0], ins[1])?;
                                out_s[0] = value;
                                Ok(receipt)
                            },
                        )?;
                        record_dispatch(&last_dispatch, receipt);
                        Ok(())
                    },
                )?;
            }
            ComputeKernel::SoftmaxF32 {
                input,
                out,
                elements,
            } => {
                ensure_distinct(&out, &[&input])?;
                let reads = [input.id()];
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_softmax_f32",
                    &reads,
                    &writes,
                    move |_| {
                        with_f32_io(&[(&input, elements)], (&out, elements), |ins, out_s| {
                            kernels.softmax_f32(ins[0], out_s)
                        })
                    },
                )?;
            }
            ComputeKernel::GeluF32 {
                input,
                out,
                elements,
            } => {
                ensure_distinct(&out, &[&input])?;
                let reads = [input.id()];
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_gelu_f32",
                    &reads,
                    &writes,
                    move |_| {
                        with_f32_io(&[(&input, elements)], (&out, elements), |ins, out_s| {
                            kernels.gelu_f32(ins[0], out_s)
                        })
                    },
                )?;
            }
            ComputeKernel::LayerNormF32 {
                input,
                weight,
                bias,
                out,
                elements,
                eps,
            } => {
                ensure_distinct(&out, &[&input, &weight])?;
                if let Some(bias) = bias.as_ref() {
                    ensure_distinct(&out, &[bias])?;
                }
                let mut reads = vec![input.id(), weight.id()];
                if let Some(bias) = bias.as_ref() {
                    reads.push(bias.id());
                }
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_layer_norm_f32",
                    &reads,
                    &writes,
                    move |_| {
                        let mut inputs = vec![(&input, elements), (&weight, elements)];
                        if let Some(bias) = bias.as_ref() {
                            inputs.push((bias, elements));
                        }
                        with_f32_io(&inputs, (&out, elements), |ins, out_s| {
                            let bias = ins.get(2).copied();
                            kernels.layer_norm_f32(ins[0], ins[1], bias, out_s, eps)
                        })
                    },
                )?;
            }
            ComputeKernel::RmsNormF32 {
                input,
                weight,
                out,
                elements,
                eps,
            } => {
                ensure_distinct(&out, &[&input, &weight])?;
                let reads = [input.id(), weight.id()];
                let writes = [out.id()];
                self.queue.enqueue_with_dependencies(
                    "sdk_rms_norm_f32",
                    &reads,
                    &writes,
                    move |_| {
                        with_f32_io(
                            &[(&input, elements), (&weight, elements)],
                            (&out, elements),
                            |ins, out_s| kernels.rms_norm_f32(ins[0], ins[1], out_s, eps),
                        )
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Blocks until all enqueued kernels complete and returns their execution receipts.
    pub fn synchronize(&self) -> JxResult<Vec<TaskReceipt>> {
        self.queue.synchronize()
    }

    pub fn last_dispatch_receipt(&self) -> JxResult<Option<DispatchReceipt>> {
        self.last_dispatch
            .lock()
            .map(|g| g.clone())
            .map_err(|_| JxError::Device("dispatch receipt lock poisoned".into()))
    }
}

/// Rejects in-place execution: mapping the same buffer for reading and writing at once
/// would deadlock on its `RwLock` and is not part of the SDK contract.
fn ensure_distinct(out: &DeviceBuffer, inputs: &[&DeviceBuffer]) -> JxResult<()> {
    if inputs.iter().any(|input| input.id() == out.id()) {
        return Err(JxError::InvalidArgument(
            "in-place execution is not supported: the output buffer aliases an input buffer".into(),
        ));
    }
    Ok(())
}

fn checked_elems(rows: usize, cols: usize) -> JxResult<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| JxError::InvalidArgument("matrix dimensions overflow element count".into()))
}

fn f32_byte_len(elements: usize) -> JxResult<usize> {
    elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| JxError::InvalidArgument("f32 element count overflows byte length".into()))
}

/// Maps the input buffers read-only and the output buffer read-write, then hands
/// zero-copy `f32` views of their storage to `f`.
///
/// Buffers must be distinct (`ensure_distinct`); `DeviceBuffer` guarantees 64-byte
/// alignment, which satisfies `f32` alignment.
fn with_f32_io<R, F>(
    inputs: &[(&DeviceBuffer, usize)],
    out: (&DeviceBuffer, usize),
    f: F,
) -> JxResult<R>
where
    F: FnOnce(&[&[f32]], &mut [f32]) -> JxResult<R>,
{
    let mut guards = Vec::with_capacity(inputs.len());
    for (buf, elements) in inputs {
        let need = f32_byte_len(*elements)?;
        let guard = buf.map()?;
        if guard.len() < need {
            return Err(JxError::InvalidArgument(format!(
                "input buffer {} holds {} B but {} B are required for {elements} f32 elements",
                buf.id(),
                guard.len(),
                need
            )));
        }
        guards.push(guard);
    }

    let out_need = f32_byte_len(out.1)?;
    let mut out_guard = out.0.map_mut()?;
    if out_guard.len() < out_need {
        return Err(JxError::InvalidArgument(format!(
            "output buffer {} holds {} B but {} B are required for {} f32 elements",
            out.0.id(),
            out_guard.len(),
            out_need,
            out.1
        )));
    }

    let mut slices: Vec<&[f32]> = Vec::with_capacity(guards.len());
    for (guard, (_, elements)) in guards.iter().zip(inputs.iter()) {
        // SAFETY: the buffer is 64-byte aligned, the guard covers at least
        // `elements * 4` bytes (checked above), and it stays alive for the call.
        slices.push(unsafe { std::slice::from_raw_parts(guard.as_ptr().cast::<f32>(), *elements) });
    }
    // SAFETY: exclusive mapping covering at least `out.1 * 4` bytes; no other guard
    // aliases this buffer (`ensure_distinct`) and `out_guard` is borrowed uniquely here.
    let out_slice =
        unsafe { std::slice::from_raw_parts_mut(out_guard.as_mut_ptr().cast::<f32>(), out.1) };

    f(&slices, out_slice)
}

fn record_dispatch(slot: &Mutex<Option<DispatchReceipt>>, receipt: DispatchReceipt) {
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(receipt);
    }
}

/// Serializes unit tests that create devices. Every handle draws from one process-wide
/// thread and RAM quota sized to the host's logical cores, so on small CI runners
/// (2 cores) tests running in parallel exhaust it and `create_device` fails.
#[cfg(test)]
pub(crate) fn test_device_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_rust_sdk_device_buffer_and_command_queue_workflow() {
        let _quota = crate::test_device_lock();
        // Small explicit quota: all SDK handles share one process-wide device manager,
        // so tests running in parallel must not each request the whole host budget.
        let device = JxVgpu::create_device(
            DeviceConfig::cpu()
                .with_max_threads(1)
                .with_memory_budget_bytes(32 * 1024 * 1024),
        )
        .expect("create_device");
        assert!(!device.capabilities().is_physical_gpu);
        assert_eq!(JxVgpu::api_version(), (0, 1, 0));

        let n = 1024usize;
        let a = device.allocate(n * 4).expect("alloc a");
        let b = device.allocate(n * 4).expect("alloc b");
        let out = device.allocate(n * 4).expect("alloc out");

        let va: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let vb: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
        a.write_f32(&va).expect("write a");
        b.write_f32(&vb).expect("write b");

        let queue = device.create_command_queue().expect("create_command_queue");
        queue
            .execute(ComputeKernel::VectorAddF32 {
                a: a.clone(),
                b: b.clone(),
                out: out.clone(),
                elements: n,
            })
            .expect("execute");
        let receipts = queue.synchronize().expect("synchronize");
        assert_eq!(receipts.len(), 1);

        let result = out.read_f32(n).expect("read out");
        for (i, &val) in result.iter().enumerate() {
            assert!((val - (3 * i) as f32).abs() < 1e-5);
        }

        // Verify explicit MatMul via SDK
        let ma = device.allocate(4 * 4 * 4).unwrap();
        let mb = device.allocate(4 * 4 * 4).unwrap();
        let mc = device.allocate(4 * 4 * 4).unwrap();
        ma.write_f32(&[2.0f32; 16]).unwrap();
        mb.write_f32(&[3.0f32; 16]).unwrap();
        queue
            .execute(ComputeKernel::MatMulF32 {
                a: ma,
                b: mb,
                c: mc.clone(),
                m: 4,
                k: 4,
                n: 4,
            })
            .unwrap();
        queue.synchronize().unwrap();
        let mat_out = mc.read_f32(16).unwrap();
        assert!(mat_out.iter().all(|&v| (v - 24.0).abs() < 1e-4));
    }

    #[test]
    fn aliased_output_buffer_is_rejected_without_deadlock() {
        let _quota = crate::test_device_lock();
        // Small explicit quota: all SDK handles share one process-wide device manager,
        // so tests running in parallel must not each request the whole host budget.
        let device = JxVgpu::create_device(
            DeviceConfig::cpu()
                .with_max_threads(1)
                .with_memory_budget_bytes(32 * 1024 * 1024),
        )
        .expect("create_device");
        let n = 64usize;
        let buf = device.allocate(n * 4).expect("alloc");
        buf.write_f32(&vec![1.0f32; n]).expect("write");
        let queue = device.create_command_queue().expect("queue");

        let err = queue
            .execute(ComputeKernel::ReluF32 {
                input: buf.clone(),
                out: buf,
                elements: n,
            })
            .expect_err("aliased output must be rejected");
        assert!(matches!(err, JxError::InvalidArgument(_)));
    }
}
