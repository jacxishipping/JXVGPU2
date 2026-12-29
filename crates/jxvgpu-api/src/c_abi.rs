use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_device::DeviceConfig;
use jxvgpu_memory::DeviceBuffer;
use jxvgpu_runtime::GenerationConfig;
use jxvgpu_tensor::{Shape, Tensor};

use crate::{
    ComputeKernel, JxVgpu, VirtualCommandQueue, VirtualDeviceHandle, SDK_API_VERSION_MAJOR,
    SDK_API_VERSION_MINOR, SDK_API_VERSION_PATCH,
};

pub const JXVGPU_OK: i32 = 0;
pub const JXVGPU_ERR_INVALID_ARG: i32 = 1;
pub const JXVGPU_ERR_RUNTIME: i32 = 2;
pub const JXVGPU_ERR_PANIC: i32 = 3;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn set_last_error(msg: impl Into<String>) {
    let sanitized = msg.into().replace('\0', " ");
    let cstr = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("jxvgpu internal error").expect("static CString"));
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

fn ffi_guard<F>(f: F) -> i32
where
    F: FnOnce() -> JxResult<()>,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => JXVGPU_OK,
        Ok(Err(err)) => {
            let code = match err {
                JxError::InvalidArgument(_) => JXVGPU_ERR_INVALID_ARG,
                _ => JXVGPU_ERR_RUNTIME,
            };
            set_last_error(err.to_string());
            code
        }
        Err(_) => {
            set_last_error("unexpected Rust panic across JX-VGPU C ABI boundary");
            JXVGPU_ERR_PANIC
        }
    }
}

/// Opaque C handle to a JX-VGPU virtual compute device.
pub struct JxVgpuDeviceHandle(VirtualDeviceHandle);

/// Opaque C handle to a JX-VGPU virtual device buffer backed by aligned host RAM.
pub struct JxVgpuBufferHandle(DeviceBuffer);

/// Opaque C handle to a JX-VGPU command queue.
pub struct JxVgpuQueueHandle(VirtualCommandQueue);

#[repr(C)]
pub struct JxVgpuVersionC {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

#[repr(C)]
pub struct JxVgpuDeviceInfoC {
    pub is_physical_gpu: u8,
    pub cuda_compatible: u8,
    pub max_threads: u32,
    pub memory_budget_bytes: u64,
    pub active_memory_bytes: u64,
}

#[no_mangle]
pub extern "C" fn jxvgpu_sdk_version() -> JxVgpuVersionC {
    JxVgpuVersionC {
        major: SDK_API_VERSION_MAJOR,
        minor: SDK_API_VERSION_MINOR,
        patch: SDK_API_VERSION_PATCH,
    }
}

/// Returns a thread-local NUL-terminated error message from the last failed C ABI call
/// on the calling thread, or NULL if the last call succeeded.
/// The returned pointer remains valid until the next JX-VGPU C ABI call on the same thread.
#[no_mangle]
pub extern "C" fn jxvgpu_last_error() -> *const c_char {
    catch_unwind(|| {
        LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
            Some(cstr) => cstr.as_ptr(),
            None => std::ptr::null(),
        })
    })
    .unwrap_or(std::ptr::null())
}

/// Returns a newly allocated JSON string with live host CPU capabilities.
/// Caller must free it via `jxvgpu_string_free`.
#[no_mangle]
pub extern "C" fn jxvgpu_discover_host_json() -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(|| {
        let caps = JxVgpu::discover_host()?;
        let json = serde_json::to_string(&caps)
            .map_err(|e| JxError::Config(format!("failed to serialize host capabilities: {e}")))?;
        CString::new(json)
            .map(CString::into_raw)
            .map_err(|e| JxError::Config(format!("invalid CString in host JSON: {e}")))
    });
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            set_last_error(err.to_string());
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("unexpected Rust panic in jxvgpu_discover_host_json");
            std::ptr::null_mut()
        }
    }
}

/// Frees a string returned by `jxvgpu_*_json()` functions.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by `jxvgpu_*_json()`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_string_free(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            let _ = CString::from_raw(ptr);
        }
    }));
}

/// Creates a native CPU virtual device. `max_threads == 0` uses all available host threads;
/// `memory_budget_bytes == 0` uses the default safe host RAM budget cap.
///
/// # Safety
/// `out_device` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_device_create_cpu(
    max_threads: u32,
    memory_budget_bytes: u64,
    out_device: *mut *mut JxVgpuDeviceHandle,
) -> i32 {
    ffi_guard(|| {
        if out_device.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_device_create_cpu: out_device pointer is null".into(),
            ));
        }
        let mut cfg = DeviceConfig::cpu();
        if max_threads > 0 {
            cfg = cfg.with_max_threads(max_threads as usize);
        }
        if memory_budget_bytes > 0 {
            cfg = cfg.with_memory_budget_bytes(memory_budget_bytes);
        }
        let dev = JxVgpu::create_device(cfg)?;
        *out_device = Box::into_raw(Box::new(JxVgpuDeviceHandle(dev)));
        Ok(())
    })
}

/// Destroys a virtual device handle and reclaims its worker threads and host RAM quota.
///
/// # Safety
/// `device` must be null or a pointer created by `jxvgpu_device_create_cpu`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_device_destroy(device: *mut JxVgpuDeviceHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !device.is_null() {
            let _ = Box::from_raw(device);
        }
    }));
}

/// Queries device capabilities and current memory usage.
///
/// # Safety
/// `device` and `out_info` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_device_get_info(
    device: *const JxVgpuDeviceHandle,
    out_info: *mut JxVgpuDeviceInfoC,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_info.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_device_get_info: device or out_info pointer is null".into(),
            ));
        }
        let dev = &(*device).0;
        let caps = dev.capabilities();
        let mem = dev.memory_status();
        *out_info = JxVgpuDeviceInfoC {
            is_physical_gpu: u8::from(caps.is_physical_gpu),
            cuda_compatible: u8::from(caps.cuda_compatible),
            max_threads: caps.max_threads as u32,
            memory_budget_bytes: caps.memory_budget_bytes,
            active_memory_bytes: mem.active_capacity_bytes,
        };
        Ok(())
    })
}

/// Allocates a virtual device buffer backed by aligned host System RAM.
///
/// # Safety
/// `device` and `out_buffer` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_allocate(
    device: *const JxVgpuDeviceHandle,
    size_bytes: usize,
    out_buffer: *mut *mut JxVgpuBufferHandle,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_buffer.is_null() || size_bytes == 0 {
            return Err(JxError::InvalidArgument(
                "jxvgpu_buffer_allocate: null pointer or zero size_bytes".into(),
            ));
        }
        let buf = (*device).0.allocate(size_bytes)?;
        *out_buffer = Box::into_raw(Box::new(JxVgpuBufferHandle(buf)));
        Ok(())
    })
}

/// Destroys a virtual device buffer handle and returns its memory block to the slab pool/OS.
///
/// # Safety
/// `buffer` must be null or created by `jxvgpu_buffer_allocate`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_free(buffer: *mut JxVgpuBufferHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buffer.is_null() {
            let _ = Box::from_raw(buffer);
        }
    }));
}

/// Copies `count` `float` elements from host memory into `buffer`.
///
/// # Safety
/// `buffer` and `src` (valid for `count` floats) must be non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_write_f32(
    buffer: *const JxVgpuBufferHandle,
    src: *const f32,
    count: usize,
) -> i32 {
    ffi_guard(|| {
        if buffer.is_null() || (count > 0 && src.is_null()) {
            return Err(JxError::InvalidArgument(
                "jxvgpu_buffer_write_f32: null buffer or source pointer".into(),
            ));
        }
        let slice = if count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(src, count)
        };
        (*buffer).0.write_f32(slice)
    })
}

/// Copies `count` `float` elements from `buffer` into host memory `dst`.
///
/// # Safety
/// `buffer` and `dst` (valid for `count` mutable floats) must be non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_read_f32(
    buffer: *const JxVgpuBufferHandle,
    dst: *mut f32,
    count: usize,
) -> i32 {
    ffi_guard(|| {
        if buffer.is_null() || (count > 0 && dst.is_null()) {
            return Err(JxError::InvalidArgument(
                "jxvgpu_buffer_read_f32: null buffer or destination pointer".into(),
            ));
        }
        let vals = (*buffer).0.read_f32(count)?;
        if count > 0 {
            std::ptr::copy_nonoverlapping(vals.as_ptr(), dst, count);
        }
        Ok(())
    })
}

/// Creates a command queue bound to `device`.
///
/// # Safety
/// `device` and `out_queue` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_create(
    device: *const JxVgpuDeviceHandle,
    out_queue: *mut *mut JxVgpuQueueHandle,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_queue.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_create: null device or out_queue pointer".into(),
            ));
        }
        let q = (*device).0.create_command_queue()?;
        *out_queue = Box::into_raw(Box::new(JxVgpuQueueHandle(q)));
        Ok(())
    })
}

/// Destroys a command queue handle.
///
/// # Safety
/// `queue` must be null or created by `jxvgpu_queue_create`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_destroy(queue: *mut JxVgpuQueueHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !queue.is_null() {
            let _ = Box::from_raw(queue);
        }
    }));
}

/// Enqueues FP32 vector addition `out = a + b` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_vec_add_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_vec_add_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::VectorAddF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}
/// Enqueues FP32 element-wise multiplication `out = a * b` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_vec_mul_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_vec_mul_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::VectorMulF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues dense FP32 matrix multiplication `c[m, n] = a[m, k] * b[k, n]` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_matmul_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    c: *const JxVgpuBufferHandle,
    m: usize,
    k: usize,
    n: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || c.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_matmul_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::MatMulF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            c: (*c).0.clone(),
            m,
            k,
            n,
        })
    })
}

/// Enqueues FP32 ReLU `out = max(input, 0)` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_relu_f32(
    queue: *const JxVgpuQueueHandle,
    input: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || input.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_relu_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::ReluF32 {
            input: (*input).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues FP32 dot product `out[0] = sum(a[i] * b[i])` on `queue`.
/// `out` must reference a buffer of at least one `f32`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_dot_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_dot_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::DotF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues FP32 row-wise Softmax over a flat `elements`-length vector on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_softmax_f32(
    queue: *const JxVgpuQueueHandle,
    input: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || input.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_softmax_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::SoftmaxF32 {
            input: (*input).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues elementwise FP32 GELU on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_gelu_f32(
    queue: *const JxVgpuQueueHandle,
    input: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || input.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_gelu_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::GeluF32 {
            input: (*input).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues FP32 LayerNorm over `elements` values. `bias` may be NULL.
///
/// # Safety
/// `queue`, `input`, `weight` and `out` must be valid non-null pointers; `bias` must be
/// NULL or a valid buffer handle.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_layer_norm_f32(
    queue: *const JxVgpuQueueHandle,
    input: *const JxVgpuBufferHandle,
    weight: *const JxVgpuBufferHandle,
    bias: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
    eps: f32,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || input.is_null() || weight.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_layer_norm_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::LayerNormF32 {
            input: (*input).0.clone(),
            weight: (*weight).0.clone(),
            bias: if bias.is_null() {
                None
            } else {
                Some((*bias).0.clone())
            },
            out: (*out).0.clone(),
            elements,
            eps,
        })
    })
}

/// Enqueues FP32 RMSNorm over `elements` values on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_rms_norm_f32(
    queue: *const JxVgpuQueueHandle,
    input: *const JxVgpuBufferHandle,
    weight: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
    eps: f32,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || input.is_null() || weight.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_rms_norm_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::RmsNormF32 {
            input: (*input).0.clone(),
            weight: (*weight).0.clone(),
            out: (*out).0.clone(),
            elements,
            eps,
        })
    })
}

/// Synchronizes all enqueued work on `queue`.
///
/// # Safety
/// `queue` must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_synchronize(queue: *const JxVgpuQueueHandle) -> i32 {
    ffi_guard(|| {
        if queue.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_synchronize: null queue pointer".into(),
            ));
        }
        let _ = (*queue).0.synchronize()?;
        Ok(())
    })
}

// ===== Tensor object handles (opaque, versioned SDK surface) =====

/// Opaque C handle to a JX-VGPU tensor.
pub struct JxVgpuTensorHandle(Tensor);

/// # Safety
/// `tensor` must be null or a live handle created by this ABI.
unsafe fn tensor_ref<'a>(tensor: *const JxVgpuTensorHandle) -> JxResult<&'a JxVgpuTensorHandle> {
    if tensor.is_null() {
        return Err(JxError::InvalidArgument(
            "tensor handle must not be null".into(),
        ));
    }
    Ok(&*tensor)
}

fn store_tensor(out: *mut *mut JxVgpuTensorHandle, tensor: Tensor) -> JxResult<()> {
    if out.is_null() {
        return Err(JxError::InvalidArgument(
            "out_tensor must not be null".into(),
        ));
    }
    // SAFETY: non-null out pointer owned by the caller; the handle is freed with
    // `jxvgpu_tensor_destroy`.
    unsafe { *out = Box::into_raw(Box::new(JxVgpuTensorHandle(tensor))) };
    Ok(())
}

/// Creates a dense F32 tensor of shape `dims[0..ndims]` from `numel` host floats.
///
/// # Safety
/// `dims` must point to `ndims` readable `usize` values (when `ndims > 0`) and `data`
/// to `numel` readable `f32` values (when the tensor is non-empty).
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_create_f32(
    device: *const JxVgpuDeviceHandle,
    dims: *const usize,
    ndims: usize,
    data: *const f32,
    out_tensor: *mut *mut JxVgpuTensorHandle,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_tensor.is_null() || (ndims > 0 && dims.is_null()) {
            return Err(JxError::InvalidArgument(
                "null pointer passed to jxvgpu_tensor_create_f32".into(),
            ));
        }
        // SAFETY: dims is non-null when ndims > 0 (checked above) and holds ndims values.
        let dims_slice = if ndims == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(dims, ndims) }
        };
        let shape = Shape::new(dims_slice.to_vec())?;
        let numel = shape.numel();
        let data_slice = if numel == 0 {
            &[][..]
        } else {
            if data.is_null() {
                return Err(JxError::InvalidArgument(
                    "data must not be null for a non-empty tensor".into(),
                ));
            }
            // SAFETY: caller contract: data points to numel f32 values.
            unsafe { std::slice::from_raw_parts(data, numel) }
        };
        // SAFETY: device is non-null (checked) and a live handle.
        let backend = unsafe { &*device }.0.tensor_backend();
        let tensor = Tensor::from_f32(backend, shape, data_slice)?;
        store_tensor(out_tensor, tensor)
    })
}

/// Destroys a tensor handle. Passing NULL is a no-op.
///
/// # Safety
/// `tensor` must be null or a handle created by this ABI that is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_destroy(tensor: *mut JxVgpuTensorHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !tensor.is_null() {
            // SAFETY: handle was created by this ABI and is freed exactly once.
            drop(unsafe { Box::from_raw(tensor) });
        }
    }));
}

/// Writes the tensor element count to `out_numel`.
///
/// # Safety
/// `tensor` must be a live handle and `out_numel` a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_numel(
    tensor: *const JxVgpuTensorHandle,
    out_numel: *mut usize,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: null-checked by `tensor_ref`; out_numel checked below.
        let tensor = unsafe { tensor_ref(tensor)? };
        if out_numel.is_null() {
            return Err(JxError::InvalidArgument(
                "out_numel must not be null".into(),
            ));
        }
        // SAFETY: non-null out pointer.
        unsafe { *out_numel = tensor.0.numel() };
        Ok(())
    })
}

/// Writes the tensor rank to `out_ndims`.
///
/// # Safety
/// `tensor` must be a live handle and `out_ndims` a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_ndims(
    tensor: *const JxVgpuTensorHandle,
    out_ndims: *mut usize,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: null-checked by `tensor_ref`.
        let tensor = unsafe { tensor_ref(tensor)? };
        if out_ndims.is_null() {
            return Err(JxError::InvalidArgument(
                "out_ndims must not be null".into(),
            ));
        }
        // SAFETY: non-null out pointer.
        unsafe { *out_ndims = tensor.0.rank() };
        Ok(())
    })
}

/// Writes dimension `axis` to `out_dim`.
///
/// # Safety
/// `tensor` must be a live handle and `out_dim` a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_dim(
    tensor: *const JxVgpuTensorHandle,
    axis: usize,
    out_dim: *mut usize,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: null-checked by `tensor_ref`.
        let tensor = unsafe { tensor_ref(tensor)? };
        if out_dim.is_null() {
            return Err(JxError::InvalidArgument("out_dim must not be null".into()));
        }
        let dim = tensor.0.shape().dim(axis)?;
        // SAFETY: non-null out pointer.
        unsafe { *out_dim = dim };
        Ok(())
    })
}

/// Copies all tensor elements out as F32 into `dst` (`count` must equal the element count).
///
/// # Safety
/// `tensor` must be a live handle and `dst` writable for `count` floats.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_read_f32(
    tensor: *const JxVgpuTensorHandle,
    dst: *mut f32,
    count: usize,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: null-checked by `tensor_ref`.
        let tensor = unsafe { tensor_ref(tensor)? };
        if dst.is_null() && count > 0 {
            return Err(JxError::InvalidArgument("dst must not be null".into()));
        }
        if count != tensor.0.numel() {
            return Err(JxError::InvalidArgument(format!(
                "dst count ({count}) must equal tensor element count ({})",
                tensor.0.numel()
            )));
        }
        let data = tensor.0.to_f32_vec()?;
        // SAFETY: dst is non-null for count > 0 and holds count f32 values.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, count) };
        Ok(())
    })
}

/// Matrix-multiplies two tensors and stores the result in `out_tensor`.
///
/// # Safety
/// `a` and `b` must be live tensor handles and `out_tensor` a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_matmul(
    a: *const JxVgpuTensorHandle,
    b: *const JxVgpuTensorHandle,
    out_tensor: *mut *mut JxVgpuTensorHandle,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: both handles are null-checked by `tensor_ref`.
        let (a, b) = unsafe { (tensor_ref(a)?, tensor_ref(b)?) };
        let c = a.0.matmul(&b.0)?;
        store_tensor(out_tensor, c)
    })
}

/// Applies softmax over the last dimension, storing the result in `out_tensor`.
///
/// # Safety
/// `input` must be a live tensor handle and `out_tensor` a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_softmax_last_dim(
    input: *const JxVgpuTensorHandle,
    out_tensor: *mut *mut JxVgpuTensorHandle,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: null-checked by `tensor_ref`.
        let input = unsafe { tensor_ref(input)? };
        let out = input.0.softmax_last_dim()?;
        store_tensor(out_tensor, out)
    })
}

/// Elementwise GELU, storing the result in `out_tensor`.
///
/// # Safety
/// `input` must be a live tensor handle and `out_tensor` a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_gelu(
    input: *const JxVgpuTensorHandle,
    out_tensor: *mut *mut JxVgpuTensorHandle,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: null-checked by `tensor_ref`.
        let input = unsafe { tensor_ref(input)? };
        let out = input.0.gelu()?;
        store_tensor(out_tensor, out)
    })
}

/// Sums all tensor elements into `out_sum`.
///
/// # Safety
/// `tensor` must be a live handle and `out_sum` a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_tensor_sum_all(
    tensor: *const JxVgpuTensorHandle,
    out_sum: *mut f32,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: null-checked by `tensor_ref`.
        let tensor = unsafe { tensor_ref(tensor)? };
        if out_sum.is_null() {
            return Err(JxError::InvalidArgument("out_sum must not be null".into()));
        }
        let sum = tensor.0.sum_all()?;
        // SAFETY: non-null out pointer.
        unsafe { *out_sum = sum };
        Ok(())
    })
}

// ===== AI inference =====

/// Runs end-to-end GGUF inference and returns a newly allocated JSON report.
///
/// # Safety
/// `model_path` and `prompt` must be valid NUL-terminated C strings and `out_json`
/// a valid out pointer.
/// Caller must free the string with `jxvgpu_string_free`.
///
/// `max_new_tokens == 0` uses the default (32); `temperature <= 0` selects greedy decoding.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_infer_gguf(
    model_path: *const c_char,
    prompt: *const c_char,
    max_new_tokens: usize,
    temperature: f32,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_guard(|| {
        if model_path.is_null() || prompt.is_null() || out_json.is_null() {
            return Err(JxError::InvalidArgument(
                "null pointer passed to jxvgpu_infer_gguf".into(),
            ));
        }
        // SAFETY: NUL-terminated C strings per the C ABI contract.
        let path = unsafe { CStr::from_ptr(model_path) }
            .to_str()
            .map_err(|e| JxError::InvalidArgument(format!("model_path is not UTF-8: {e}")))?;
        // SAFETY: as above.
        let prompt = unsafe { CStr::from_ptr(prompt) }
            .to_str()
            .map_err(|e| JxError::InvalidArgument(format!("prompt is not UTF-8: {e}")))?;

        let runtime = crate::shared_runtime()?;
        let guard = runtime
            .lock()
            .map_err(|_| JxError::Device("shared JX-VGPU runtime lock poisoned".into()))?;
        let cfg = GenerationConfig {
            max_new_tokens: if max_new_tokens == 0 {
                32
            } else {
                max_new_tokens
            },
            temperature,
            ..GenerationConfig::default()
        };
        let report = guard.infer_gguf(std::path::Path::new(path), prompt, &cfg, None, None)?;
        let json = serde_json::to_string(&report)
            .map_err(|e| JxError::Config(format!("failed to serialize inference report: {e}")))?;
        let cstr = CString::new(json)
            .map_err(|e| JxError::Config(format!("invalid CString in inference JSON: {e}")))?;
        // SAFETY: out_json is non-null (checked); caller frees with jxvgpu_string_free.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn c_abi_tensor_handles_and_inference_error_path() {
        let _quota = crate::test_device_lock();
        let mut dev: *mut JxVgpuDeviceHandle = std::ptr::null_mut();
        // SAFETY: `&mut dev` is a valid out pointer.
        assert_eq!(
            unsafe { jxvgpu_device_create_cpu(1, 32 * 1024 * 1024, &mut dev) },
            JXVGPU_OK
        );

        let a_data = [1.0f32, 2.0, 3.0, 4.0];
        let b_data = [5.0f32, 6.0, 7.0, 8.0];
        let dims = [2usize, 2];
        let mut a: *mut JxVgpuTensorHandle = std::ptr::null_mut();
        let mut b: *mut JxVgpuTensorHandle = std::ptr::null_mut();
        let mut c: *mut JxVgpuTensorHandle = std::ptr::null_mut();
        let mut sm: *mut JxVgpuTensorHandle = std::ptr::null_mut();

        // SAFETY: every handle is written by the matching call and freed below.
        unsafe {
            assert_eq!(
                jxvgpu_tensor_create_f32(dev, dims.as_ptr(), 2, a_data.as_ptr(), &mut a),
                JXVGPU_OK
            );
            assert_eq!(
                jxvgpu_tensor_create_f32(dev, dims.as_ptr(), 2, b_data.as_ptr(), &mut b),
                JXVGPU_OK
            );

            let mut numel = 0usize;
            assert_eq!(jxvgpu_tensor_numel(a, &mut numel), JXVGPU_OK);
            assert_eq!(numel, 4);
            let mut rank = 0usize;
            assert_eq!(jxvgpu_tensor_ndims(a, &mut rank), JXVGPU_OK);
            assert_eq!(rank, 2);
            let mut second = 0usize;
            assert_eq!(jxvgpu_tensor_dim(a, 1, &mut second), JXVGPU_OK);
            assert_eq!(second, 2);

            let mut sum = 0.0f32;
            assert_eq!(jxvgpu_tensor_sum_all(a, &mut sum), JXVGPU_OK);
            assert!((sum - 10.0).abs() < 1e-6);

            assert_eq!(jxvgpu_tensor_matmul(a, b, &mut c), JXVGPU_OK);
            let mut prod = [0.0f32; 4];
            assert_eq!(jxvgpu_tensor_read_f32(c, prod.as_mut_ptr(), 4), JXVGPU_OK);
            assert_eq!(prod, [19.0, 22.0, 43.0, 50.0]);

            assert_eq!(jxvgpu_tensor_softmax_last_dim(a, &mut sm), JXVGPU_OK);
            let mut soft = [0.0f32; 4];
            assert_eq!(jxvgpu_tensor_read_f32(sm, soft.as_mut_ptr(), 4), JXVGPU_OK);
            assert!((soft[0] + soft[1] - 1.0).abs() < 1e-5);
            assert!((soft[2] + soft[3] - 1.0).abs() < 1e-5);

            jxvgpu_tensor_destroy(sm);
            jxvgpu_tensor_destroy(c);
            jxvgpu_tensor_destroy(a);
            jxvgpu_tensor_destroy(b);
            jxvgpu_device_destroy(dev);
        }

        // Inference through the C ABI: a missing model fails cleanly with a message.
        let mut json: *mut c_char = std::ptr::null_mut();
        let path = CString::new("/nonexistent/model.gguf").expect("path");
        let prompt = CString::new("hello").expect("prompt");
        // SAFETY: both C strings are NUL-terminated and `json` is a valid out pointer.
        let rc = unsafe { jxvgpu_infer_gguf(path.as_ptr(), prompt.as_ptr(), 1, 0.0, &mut json) };
        assert_ne!(rc, JXVGPU_OK);
        assert!(json.is_null());
        assert!(!jxvgpu_last_error().is_null());
    }

    #[test]
    fn c_abi_reports_last_error_and_clears_on_success() {
        let _quota = crate::test_device_lock();
        // SAFETY: Passing null triggers INVALID_ARG without dereferencing.
        let rc = unsafe { jxvgpu_device_create_cpu(0, 0, std::ptr::null_mut()) };
        assert_eq!(rc, JXVGPU_ERR_INVALID_ARG);

        let err_ptr = jxvgpu_last_error();
        assert!(!err_ptr.is_null());
        // SAFETY: `jxvgpu_last_error` returns a valid NUL-terminated thread-local string.
        let err_str = unsafe { CStr::from_ptr(err_ptr) }
            .to_str()
            .expect("utf8 error");
        assert!(err_str.contains("out_device"));

        // Subsequent valid call clears thread-local last error.
        let mut dev: *mut JxVgpuDeviceHandle = std::ptr::null_mut();
        // SAFETY: `&mut dev` is a valid pointer.
        let ok = unsafe { jxvgpu_device_create_cpu(1, 32 * 1024 * 1024, &mut dev) };
        assert_eq!(ok, JXVGPU_OK);
        assert!(jxvgpu_last_error().is_null());
        // SAFETY: `dev` was created by `jxvgpu_device_create_cpu`.
        unsafe { jxvgpu_device_destroy(dev) };
    }

    #[test]
    fn c_abi_vec_mul_and_relu_round_trip() {
        let _quota = crate::test_device_lock();
        let mut dev: *mut JxVgpuDeviceHandle = std::ptr::null_mut();
        // SAFETY: `&mut dev` is a valid out pointer.
        assert_eq!(
            unsafe { jxvgpu_device_create_cpu(2, 32 * 1024 * 1024, &mut dev) },
            JXVGPU_OK
        );

        let mut a: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut b: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut prod: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut act: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut queue: *mut JxVgpuQueueHandle = std::ptr::null_mut();
        let values = [-2.0f32, -0.5, 0.0, 0.5, 1.5, 2.0, -3.0, 4.0];
        let scale = [2.0f32; 8];
        let bytes = values.len() * std::mem::size_of::<f32>();

        // SAFETY: every handle is written by the matching create/allocate call and freed below.
        unsafe {
            for slot in [&mut a, &mut b, &mut prod, &mut act] {
                assert_eq!(jxvgpu_buffer_allocate(dev, bytes, slot), JXVGPU_OK);
            }
            assert_eq!(jxvgpu_queue_create(dev, &mut queue), JXVGPU_OK);
            assert_eq!(
                jxvgpu_buffer_write_f32(a, values.as_ptr(), values.len()),
                JXVGPU_OK
            );
            assert_eq!(
                jxvgpu_buffer_write_f32(b, scale.as_ptr(), scale.len()),
                JXVGPU_OK
            );
            assert_eq!(
                jxvgpu_queue_vec_mul_f32(queue, a, b, prod, values.len()),
                JXVGPU_OK
            );
            // Queued commands may execute concurrently; the ReLU depends on vec_mul output.
            assert_eq!(jxvgpu_queue_synchronize(queue), JXVGPU_OK);
            assert_eq!(
                jxvgpu_queue_relu_f32(queue, prod, act, values.len()),
                JXVGPU_OK
            );
            assert_eq!(jxvgpu_queue_synchronize(queue), JXVGPU_OK);

            let mut out = [0.0f32; 8];
            assert_eq!(
                jxvgpu_buffer_read_f32(act, out.as_mut_ptr(), out.len()),
                JXVGPU_OK
            );
            for (got, value) in out.iter().zip(values.iter()) {
                assert_eq!(*got, (value * 2.0).max(0.0));
            }

            jxvgpu_queue_destroy(queue);
            jxvgpu_buffer_free(a);
            jxvgpu_buffer_free(b);
            jxvgpu_buffer_free(prod);
            jxvgpu_buffer_free(act);
            jxvgpu_device_destroy(dev);
        }
    }

    #[test]
    fn c_abi_dot_and_tensor_ops_round_trip() {
        let _quota = crate::test_device_lock();
        let mut dev: *mut JxVgpuDeviceHandle = std::ptr::null_mut();
        // SAFETY: `&mut dev` is a valid out pointer.
        assert_eq!(
            unsafe { jxvgpu_device_create_cpu(2, 64 * 1024 * 1024, &mut dev) },
            JXVGPU_OK
        );

        let values = [1.0f32, 2.0, 3.0, 4.0];
        let scale = [5.0f32, 6.0, 7.0, 8.0];
        let n = values.len();
        let bytes = n * std::mem::size_of::<f32>();
        let one = [1.0f32; 4];
        let zero = [0.0f32; 4];
        let eps = 1e-5f32;

        let mut a: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut b: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut out: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut scalar: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut weight: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut bias: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut norm_out: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut rms_out: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        let mut queue: *mut JxVgpuQueueHandle = std::ptr::null_mut();

        // SAFETY: every handle is written by the matching create/allocate call and freed below.
        unsafe {
            for slot in [
                &mut a,
                &mut b,
                &mut out,
                &mut weight,
                &mut bias,
                &mut norm_out,
                &mut rms_out,
            ] {
                assert_eq!(jxvgpu_buffer_allocate(dev, bytes, slot), JXVGPU_OK);
            }
            assert_eq!(
                jxvgpu_buffer_allocate(dev, std::mem::size_of::<f32>(), &mut scalar),
                JXVGPU_OK
            );
            assert_eq!(jxvgpu_queue_create(dev, &mut queue), JXVGPU_OK);
            assert_eq!(jxvgpu_buffer_write_f32(a, values.as_ptr(), n), JXVGPU_OK);
            assert_eq!(jxvgpu_buffer_write_f32(b, scale.as_ptr(), n), JXVGPU_OK);
            assert_eq!(jxvgpu_buffer_write_f32(weight, one.as_ptr(), n), JXVGPU_OK);
            assert_eq!(jxvgpu_buffer_write_f32(bias, zero.as_ptr(), n), JXVGPU_OK);

            assert_eq!(jxvgpu_queue_dot_f32(queue, a, b, scalar, n), JXVGPU_OK);
            assert_eq!(jxvgpu_queue_softmax_f32(queue, a, out, n), JXVGPU_OK);
            // Softmax and GELU both write `out`: queued commands execute concurrently, so
            // dependent kernels must be separated by a synchronize.
            assert_eq!(jxvgpu_queue_synchronize(queue), JXVGPU_OK);
            assert_eq!(jxvgpu_queue_gelu_f32(queue, a, out, n), JXVGPU_OK);
            assert_eq!(jxvgpu_queue_synchronize(queue), JXVGPU_OK);
            assert_eq!(
                jxvgpu_queue_layer_norm_f32(queue, a, weight, bias, norm_out, n, eps),
                JXVGPU_OK
            );
            assert_eq!(
                jxvgpu_queue_rms_norm_f32(queue, a, weight, rms_out, n, eps),
                JXVGPU_OK
            );
            assert_eq!(jxvgpu_queue_synchronize(queue), JXVGPU_OK);

            let mut dot = [0.0f32; 1];
            assert_eq!(
                jxvgpu_buffer_read_f32(scalar, dot.as_mut_ptr(), 1),
                JXVGPU_OK
            );
            let expected_dot: f32 = values.iter().zip(scale.iter()).map(|(x, y)| x * y).sum();
            assert!((dot[0] - expected_dot).abs() < 1e-5);

            let mut gelu = [0.0f32; 4];
            assert_eq!(jxvgpu_buffer_read_f32(out, gelu.as_mut_ptr(), n), JXVGPU_OK);
            const SQRT_2_OVER_PI: f32 = 0.797_884_6;
            for (x, got) in values.iter().zip(gelu.iter()) {
                let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
                let expected = 0.5 * x * (1.0 + inner.tanh());
                assert!(
                    (got - expected).abs() < 1e-5,
                    "gelu({x}) = {got}, want {expected}"
                );
            }

            let mut norm = [0.0f32; 4];
            assert_eq!(
                jxvgpu_buffer_read_f32(norm_out, norm.as_mut_ptr(), n),
                JXVGPU_OK
            );
            let mean = values.iter().sum::<f32>() / n as f32;
            let var = values.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            for (x, got) in values.iter().zip(norm.iter()) {
                let expected = (x - mean) * inv_std;
                assert!(
                    (got - expected).abs() < 1e-5,
                    "layer_norm({x}) = {got}, want {expected}"
                );
            }

            let mut rms = [0.0f32; 4];
            assert_eq!(
                jxvgpu_buffer_read_f32(rms_out, rms.as_mut_ptr(), n),
                JXVGPU_OK
            );
            let mean_sq = values.iter().map(|x| x * x).sum::<f32>() / n as f32;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for (x, got) in values.iter().zip(rms.iter()) {
                let expected = x * inv_rms;
                assert!(
                    (got - expected).abs() < 1e-5,
                    "rms_norm({x}) = {got}, want {expected}"
                );
            }

            jxvgpu_queue_destroy(queue);
            for ptr in [a, b, out, scalar, weight, bias, norm_out, rms_out] {
                jxvgpu_buffer_free(ptr);
            }
            jxvgpu_device_destroy(dev);
        }
    }
}
