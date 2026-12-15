#ifndef JXVGPU_SDK_C_H
#define JXVGPU_SDK_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JXVGPU_OK 0
#define JXVGPU_ERR_INVALID_ARG 1
#define JXVGPU_ERR_RUNTIME 2
#define JXVGPU_ERR_PANIC 3

typedef struct JxVgpuDeviceHandle JxVgpuDeviceHandle;
typedef struct JxVgpuBufferHandle JxVgpuBufferHandle;
typedef struct JxVgpuQueueHandle JxVgpuQueueHandle;

typedef struct JxVgpuVersionC {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} JxVgpuVersionC;

typedef struct JxVgpuDeviceInfoC {
    uint8_t is_physical_gpu;
    uint8_t cuda_compatible;
    uint32_t max_threads;
    uint64_t memory_budget_bytes;
    uint64_t active_memory_bytes;
} JxVgpuDeviceInfoC;

JxVgpuVersionC jxvgpu_sdk_version(void);
const char* jxvgpu_last_error(void);
char* jxvgpu_discover_host_json(void);
void jxvgpu_string_free(char* ptr);

int32_t jxvgpu_device_create_cpu(
    uint32_t max_threads,
    uint64_t memory_budget_bytes,
    JxVgpuDeviceHandle** out_device
);
void jxvgpu_device_destroy(JxVgpuDeviceHandle* device);
int32_t jxvgpu_device_get_info(
    const JxVgpuDeviceHandle* device,
    JxVgpuDeviceInfoC* out_info
);

int32_t jxvgpu_buffer_allocate(
    const JxVgpuDeviceHandle* device,
    size_t size_bytes,
    JxVgpuBufferHandle** out_buffer
);
void jxvgpu_buffer_free(JxVgpuBufferHandle* buffer);
int32_t jxvgpu_buffer_write_f32(
    const JxVgpuBufferHandle* buffer,
    const float* src,
    size_t count
);
int32_t jxvgpu_buffer_read_f32(
    const JxVgpuBufferHandle* buffer,
    float* dst,
    size_t count
);

int32_t jxvgpu_queue_create(
    const JxVgpuDeviceHandle* device,
    JxVgpuQueueHandle** out_queue
);
void jxvgpu_queue_destroy(JxVgpuQueueHandle* queue);
int32_t jxvgpu_queue_vec_add_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_vec_mul_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_matmul_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* c,
    size_t m,
    size_t k,
    size_t n
);
int32_t jxvgpu_queue_relu_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* input,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_dot_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_softmax_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* input,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_gelu_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* input,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_layer_norm_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* input,
    const JxVgpuBufferHandle* weight,
    const JxVgpuBufferHandle* bias,
    const JxVgpuBufferHandle* out,
    size_t elements,
    float eps
);
int32_t jxvgpu_queue_rms_norm_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* input,
    const JxVgpuBufferHandle* weight,
    const JxVgpuBufferHandle* out,
    size_t elements,
    float eps
);
int32_t jxvgpu_queue_synchronize(const JxVgpuQueueHandle* queue);

/* --- Tensor object handles --- */
typedef struct JxVgpuTensorHandle JxVgpuTensorHandle;

/* Creates a dense F32 tensor of shape dims[0..ndims] from numel host floats. */
int32_t jxvgpu_tensor_create_f32(
    const JxVgpuDeviceHandle* device,
    const size_t* dims,
    size_t ndims,
    const float* data,
    JxVgpuTensorHandle** out_tensor
);
void jxvgpu_tensor_destroy(JxVgpuTensorHandle* tensor);
int32_t jxvgpu_tensor_numel(const JxVgpuTensorHandle* tensor, size_t* out_numel);
int32_t jxvgpu_tensor_ndims(const JxVgpuTensorHandle* tensor, size_t* out_ndims);
int32_t jxvgpu_tensor_dim(const JxVgpuTensorHandle* tensor, size_t axis, size_t* out_dim);
int32_t jxvgpu_tensor_read_f32(const JxVgpuTensorHandle* tensor, float* dst, size_t count);
int32_t jxvgpu_tensor_matmul(
    const JxVgpuTensorHandle* a,
    const JxVgpuTensorHandle* b,
    JxVgpuTensorHandle** out_tensor
);
int32_t jxvgpu_tensor_softmax_last_dim(
    const JxVgpuTensorHandle* input,
    JxVgpuTensorHandle** out_tensor
);
int32_t jxvgpu_tensor_gelu(
    const JxVgpuTensorHandle* input,
    JxVgpuTensorHandle** out_tensor
);
int32_t jxvgpu_tensor_sum_all(const JxVgpuTensorHandle* tensor, float* out_sum);

/* --- AI inference ---
 * Runs end-to-end GGUF inference; out_json receives a newly allocated JSON
 * report (free with jxvgpu_string_free). max_new_tokens == 0 uses the default.
 * temperature <= 0 selects greedy decoding. */
int32_t jxvgpu_infer_gguf(
    const char* model_path,
    const char* prompt,
    size_t max_new_tokens,
    float temperature,
    char** out_json
);

#ifdef __cplusplus
}
#endif

#endif /* JXVGPU_SDK_C_H */
