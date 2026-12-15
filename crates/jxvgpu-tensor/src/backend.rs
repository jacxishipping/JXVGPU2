use serde::{Deserialize, Serialize};

use jxvgpu_core::CpuCapabilities;
use jxvgpu_kernels::KernelEngine;
use jxvgpu_memory::VirtualMemoryEngine;

use crate::dtype::DType;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DTypeSupport {
    pub dtype: DType,
    pub storage_supported: bool,
    pub hardware_accelerated: bool,
    pub execution_mode: String,
}

/// Execution backend binding a virtual device's `VirtualMemoryEngine` and `KernelEngine`.
#[derive(Debug, Clone)]
pub struct TensorBackend {
    host: CpuCapabilities,
    memory: VirtualMemoryEngine,
    kernels: KernelEngine,
}

impl TensorBackend {
    pub fn new(host: CpuCapabilities, memory: VirtualMemoryEngine, kernels: KernelEngine) -> Self {
        Self {
            host,
            memory,
            kernels,
        }
    }

    pub fn host(&self) -> &CpuCapabilities {
        &self.host
    }

    pub fn memory(&self) -> &VirtualMemoryEngine {
        &self.memory
    }

    pub fn kernels(&self) -> &KernelEngine {
        &self.kernels
    }

    /// Explicitly reports hardware vs software-converted support for every tensor data type.
    /// Never advertises hardware-native FP16 or BF16 acceleration when unsupported by the CPU.
    pub fn dtype_support_matrix(&self) -> Vec<DTypeSupport> {
        vec![
            DTypeSupport {
                dtype: DType::F32,
                storage_supported: true,
                hardware_accelerated: true,
                execution_mode: format!(
                    "Hardware-native SIMD ({})",
                    self.kernels.dispatcher().selected_isa()
                ),
            },
            DTypeSupport {
                dtype: DType::F16,
                storage_supported: true,
                hardware_accelerated: self.host.simd.f16c,
                execution_mode: if self.host.simd.f16c {
                    "IEEE-754 binary16 storage (F16C hardware conversion + FP32 SIMD compute)"
                        .to_string()
                } else {
                    "IEEE-754 binary16 storage (software conversion + FP32 SIMD compute)"
                        .to_string()
                },
            },
            DTypeSupport {
                dtype: DType::BF16,
                storage_supported: true,
                hardware_accelerated: self.host.simd.avx512_bf16,
                execution_mode: if self.host.simd.avx512_bf16 {
                    "Hardware-native AVX-512 BF16 dot-product + FP32 accumulation".to_string()
                } else {
                    "Software-converted BF16 storage (promoted to FP32 SIMD compute)".to_string()
                },
            },
            DTypeSupport {
                dtype: DType::I8,
                storage_supported: true,
                hardware_accelerated: DType::I8.is_hardware_accelerated(&self.host),
                execution_mode: "Symmetric INT8 quantized storage + dequantized/SIMD compute"
                    .to_string(),
            },
            DTypeSupport {
                dtype: DType::I4,
                storage_supported: true,
                hardware_accelerated: false,
                execution_mode:
                    "Packed 2x4-bit signed nibble storage + software unpack to FP32 SIMD"
                        .to_string(),
            },
        ]
    }
}
