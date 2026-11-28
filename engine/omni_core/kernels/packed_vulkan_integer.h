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
#define OMNI_VK_MINI_COLUMNS 512
#define OMNI_VK_MINI_FLAG 4

#ifdef __cplusplus
#include <cstdint>
#if defined(_WIN32) && defined(OMNI_VK_IMPLEMENTATION)
#define OMNI_VK_PUBLIC __declspec(dllexport)
#else
#define OMNI_VK_PUBLIC
#endif
extern "C" {
OMNI_VK_PUBLIC int omni_vulkan_integer_abi();
OMNI_VK_PUBLIC int omni_vulkan_integer_metal_registry_id(uint64_t* registry);
// Status:0 success,1 unsupported/invalid,2 Vulkan failure,3 reserved learned
// code,4 cancelled after proven completion,5 completion remains unknown.
OMNI_VK_PUBLIC int omni_vulkan_integer_create(const char* runtime, const uint32_t* spirv,
    uint64_t spirv_bytes, uint64_t expected_metal_registry, void** context);
#if defined(__linux__)
// An explicit selected physical device UUID is required, never an ordinal.
OMNI_VK_PUBLIC int omni_vulkan_integer_create_linux_uuid(const char* runtime, const uint32_t* spirv,
    uint64_t spirv_bytes, const uint8_t* expected_uuid, uint64_t uuid_bytes, void** context);
OMNI_VK_PUBLIC int omni_vulkan_integer_linux_uuid(void* context, uint8_t* uuid, uint64_t uuid_bytes);
#endif
// Direct Mini observations describe one measured, CPU-visible device-local
// heap, never a sum of overlapping heaps or a registry ordinal.
struct OmniMiniVulkanDevice {
    uint8_t uuid[16], driver[16];
    uint32_t vendor, kind, heap, reserved;
    uint64_t capacity, budget, used, process_used;
    char name[256];
};
#if defined(__linux__) || defined(_WIN32)
OMNI_VK_PUBLIC int omni_mini_vulkan_query(const char* runtime, const uint8_t* uuid,
    OmniMiniVulkanDevice* devices, uint32_t capacity, uint32_t* count);
OMNI_VK_PUBLIC int omni_mini_vulkan_create(const char* runtime, const uint32_t* spirv, uint64_t spirv_bytes,
    const OmniMiniVulkanDevice* admitted, uint64_t allocation_limit, void** context);
OMNI_VK_PUBLIC int omni_mini_vulkan_inspect(void* context, OmniMiniVulkanDevice* device);
OMNI_VK_PUBLIC int omni_mini_vulkan_project_i64(void* context, const int64_t* input, const uint8_t* signs,
    uint64_t sign_bytes, int64_t samples, int64_t width, int64_t rows, int64_t* output,
    int (*cancelled)(void*), void* cancellation_context);
#endif
OMNI_VK_PUBLIC int omni_vulkan_integer_project(void* context, const int8_t* input,
    const uint8_t* signs, const uint8_t* states, int64_t samples,
    int64_t width, int64_t rows, int64_t* output,
    int (*cancelled)(void*), void* cancellation_context);
OMNI_VK_PUBLIC int omni_vulkan_integer_poll(void* context);
OMNI_VK_PUBLIC int omni_vulkan_integer_destroy(void* context);
OMNI_VK_PUBLIC int omni_vulkan_integer_allocated_bytes(void* context, uint64_t* bytes);
OMNI_VK_PUBLIC int omni_vulkan_integer_registry_id(void* context, uint64_t* registry);
}
#undef OMNI_VK_PUBLIC
#endif
#endif
