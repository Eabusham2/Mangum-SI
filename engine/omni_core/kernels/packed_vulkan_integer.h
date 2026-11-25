#ifndef OMNI_PACKED_VULKAN_INTEGER_H
#define OMNI_PACKED_VULKAN_INTEGER_H

// Shared C++/GLSL byte layout. Original learned bytes are uploaded unchanged;
// uint words are only their transport, not a new quantization/weight format.
#define OMNI_VK_COLUMNS 4096
#define OMNI_VK_ROWS 256
#define OMNI_VK_SAMPLES 8
#define OMNI_VK_THREADS 128
#define OMNI_VK_INPUT_WORD 0
#define OMNI_VK_SIGNS_WORD 8192
#define OMNI_VK_STATES_WORD 73728
#define OMNI_VK_OUTPUT_WORD 335872
#define OMNI_VK_ERROR_WORD 339968
#define OMNI_VK_BUFFER_BYTES 2097152

#ifdef __cplusplus
#include <cstdint>
extern "C" {
int omni_vulkan_integer_abi();
int omni_vulkan_integer_metal_registry_id(uint64_t* registry);
// Status:0 success,1 unsupported/invalid,2 Vulkan failure,3 reserved learned
// code,4 cancelled after proven completion,5 completion remains unknown.
int omni_vulkan_integer_create(const char* runtime, const uint32_t* spirv,
    uint64_t spirv_bytes, uint64_t expected_metal_registry, void** context);
#if defined(__linux__)
// An explicit selected physical device UUID is required, never an ordinal.
int omni_vulkan_integer_create_linux_uuid(const char* runtime, const uint32_t* spirv,
    uint64_t spirv_bytes, const uint8_t* expected_uuid, uint64_t uuid_bytes, void** context);
int omni_vulkan_integer_linux_uuid(void* context, uint8_t* uuid, uint64_t uuid_bytes);
#endif
int omni_vulkan_integer_project(void* context, const int8_t* input,
    const uint8_t* signs, const uint8_t* states, int64_t samples,
    int64_t width, int64_t rows, int64_t* output,
    int (*cancelled)(void*), void* cancellation_context);
int omni_vulkan_integer_poll(void* context);
int omni_vulkan_integer_destroy(void* context);
int omni_vulkan_integer_allocated_bytes(void* context, uint64_t* bytes);
int omni_vulkan_integer_registry_id(void* context, uint64_t* registry);
}
#endif
#endif
