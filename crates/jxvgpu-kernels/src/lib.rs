pub mod kernels;
pub mod simd;

pub use kernels::{
    activation::{gelu_f32, gelu_f32_dispatch, relu_f32},
    list_registered_kernels,
    matrix::{matmul_f32, transpose_f32},
    normalization::{layer_norm_f32, layer_norm_rows_f32, rms_norm_f32, rms_norm_rows_f32},
    quantization::{dequantize_symmetric_i8, quantize_symmetric_i8, QuantizedTensorI8},
    reduction::{reduce_max_f32, reduce_mean_f32, reduce_min_f32, reduce_sum_f32},
    softmax::{softmax_f32, softmax_rows_f32},
    vector::{dot_product_f32, tensor_copy_f32, vector_add_f32, vector_mul_f32},
    KernelDescriptor, KernelEngine,
};
pub use simd::dispatcher::{
    DispatchMode, DispatchReceipt, SimdDispatcher, ROW_MT_THRESHOLD_ELEMENTS,
};
