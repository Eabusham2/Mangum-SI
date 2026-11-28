// Original fixed-scratch Vulkan Standard16 integer projection. No upstream
// implementation is copied. Owned buffers and finite fenced submissions were
// informed by TensorFold's Vulkan runtime (Apache-2.0):
// https://github.com/ashhart/TensorFold/tree/e7e24243d63e232b05d4892df4fa01c9a2d6c70b/zig/src/vulkan
#define VK_NO_PROTOTYPES
#if defined(__APPLE__)
#define VK_USE_PLATFORM_METAL_EXT
#include <objc/message.h>
#include <objc/runtime.h>
extern "C" void* MTLCopyAllDevices();
#endif
#include <vulkan/vulkan.h>
#define OMNI_VK_IMPLEMENTATION
#include "packed_vulkan_integer.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <cwchar>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define OMNI_VK_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_VK_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr uint64_t magic = 0x4f4d4e49564b4931ull;
constexpr uint64_t wait_ns = 100000000;  // bounded100ms; unknown work stays owned
constexpr uint64_t maximum_allocation = OMNI_VK_BUFFER_BYTES + 65536;
static_assert(OMNI_VK_SAMPLES * OMNI_VK_MINI_COLUMNS * 8 <= OMNI_VK_SIGNS_WORD * 4);
static_assert(sizeof(OmniMiniVulkanDevice) == 336 && offsetof(OmniMiniVulkanDevice, capacity) == 48);

#define OMNI_INSTANCE_API(F) \
    F(vkDestroyInstance) F(vkEnumeratePhysicalDevices) F(vkGetPhysicalDeviceProperties) \
    F(vkGetPhysicalDeviceQueueFamilyProperties) F(vkGetPhysicalDeviceMemoryProperties) \
    F(vkEnumerateDeviceExtensionProperties) F(vkCreateDevice) F(vkGetDeviceProcAddr)
#define OMNI_DEVICE_API(F) \
    F(vkDestroyDevice) F(vkGetDeviceQueue) F(vkCreateBuffer) F(vkDestroyBuffer) \
    F(vkGetBufferMemoryRequirements) F(vkAllocateMemory) F(vkFreeMemory) F(vkBindBufferMemory) \
    F(vkMapMemory) F(vkUnmapMemory) F(vkCreateShaderModule) F(vkDestroyShaderModule) \
    F(vkCreateDescriptorSetLayout) F(vkDestroyDescriptorSetLayout) F(vkCreatePipelineLayout) \
    F(vkDestroyPipelineLayout) F(vkCreateComputePipelines) F(vkDestroyPipeline) \
    F(vkCreateDescriptorPool) F(vkDestroyDescriptorPool) F(vkAllocateDescriptorSets) \
    F(vkUpdateDescriptorSets) F(vkCreateCommandPool) F(vkDestroyCommandPool) \
    F(vkAllocateCommandBuffers) F(vkResetCommandBuffer) F(vkBeginCommandBuffer) \
    F(vkEndCommandBuffer) F(vkCreateFence) F(vkDestroyFence) F(vkWaitForFences) \
    F(vkResetFences) F(vkQueueSubmit) F(vkCmdPipelineBarrier) F(vkCmdBindPipeline) \
    F(vkCmdBindDescriptorSets) F(vkCmdPushConstants) F(vkCmdDispatch)

struct Api {
#define FIELD(name) PFN_##name name{};
    OMNI_INSTANCE_API(FIELD)
    OMNI_DEVICE_API(FIELD)
#undef FIELD
};

struct Context {
    uint64_t tag{magic}, registry{}, allocated{};
#if defined(__linux__) || defined(_WIN32)
    std::array<uint8_t, VK_UUID_SIZE> uuid{};
    VkPhysicalDevice physical{};
    PFN_vkGetPhysicalDeviceMemoryProperties2 memory2{};
    OmniMiniVulkanDevice mini{};
#endif
    int64_t pid{};
    std::mutex mutex;
    void* driver{};
    PFN_vkGetInstanceProcAddr address{};
    Api api;
    VkInstance instance{};
    VkDevice device{};
    VkQueue queue{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped{};
    VkShaderModule shader{};
    VkDescriptorSetLayout descriptor_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDescriptorPool descriptor_pool{};
    VkDescriptorSet descriptor{};
    VkCommandPool command_pool{};
    VkCommandBuffer command{};
    VkFence fence{};
    bool pending{};

    ~Context() {
        // Never invoke this destructor while a submitted command can own any
        // of these objects. poll/destroy retain the context on unknown work.
        if (pending) std::terminate();
        if (device) {
            if (mapped) api.vkUnmapMemory(device, memory);
            if (fence) api.vkDestroyFence(device, fence, nullptr);
            if (command_pool) api.vkDestroyCommandPool(device, command_pool, nullptr);
            if (descriptor_pool) api.vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (pipeline) api.vkDestroyPipeline(device, pipeline, nullptr);
            if (layout) api.vkDestroyPipelineLayout(device, layout, nullptr);
            if (descriptor_layout) api.vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
            if (shader) api.vkDestroyShaderModule(device, shader, nullptr);
            if (buffer) api.vkDestroyBuffer(device, buffer, nullptr);
            if (memory) api.vkFreeMemory(device, memory, nullptr);
            if (api.vkDestroyDevice) api.vkDestroyDevice(device, nullptr);
        }
        if (instance && api.vkDestroyInstance) api.vkDestroyInstance(instance, nullptr);
#if defined(_WIN32)
        if (driver) FreeLibrary(static_cast<HMODULE>(driver));
#else
        if (driver) dlclose(driver);
#endif
        tag = 0;
    }
};

int64_t current_pid() {
#if !defined(_WIN32)
    return getpid();
#else
    return GetCurrentProcessId();
#endif
}

Context* checked(void* pointer) {
    auto* context = static_cast<Context*>(pointer);
    return context && context->tag == magic && context->pid == current_pid() ? context : nullptr;
}

uint64_t metal_registry(void* device) {
#if defined(__APPLE__)
    return device ? reinterpret_cast<uint64_t(*)(void*, SEL)>(objc_msgSend)(device, sel_registerName("registryID")) : 0;
#else
    (void)device; return 0;
#endif
}

uint64_t only_metal_registry() {
#if defined(__APPLE__)
    void* devices = MTLCopyAllDevices();
    if (!devices) return 0;
    const auto count = reinterpret_cast<uint64_t(*)(void*, SEL)>(objc_msgSend)(devices, sel_registerName("count"));
    void* device = count == 1 ? reinterpret_cast<void*(*)(void*, SEL, uint64_t)>(objc_msgSend)
        (devices, sel_registerName("objectAtIndex:"), 0) : nullptr;
    const uint64_t registry = metal_registry(device);
    reinterpret_cast<void(*)(void*, SEL)>(objc_msgSend)(devices, sel_registerName("release"));
    return registry;
#else
    return 0;
#endif
}

bool product_fits(int64_t a, int64_t b) {
    return a >= 0 && b >= 0 && (!a || b <= std::numeric_limits<int64_t>::max() / a);
}

bool geometry(int64_t samples, int64_t width, int64_t rows) {
    return samples > 0 && width > 0 && rows > 0
        && width <= std::numeric_limits<int64_t>::max() / (128 * 16)
        && product_fits(samples, width) && product_fits(rows, width)
        && product_fits(samples, rows)
        && rows <= (std::numeric_limits<int64_t>::max() / 8) / samples;
}

int poll(Context& c, uint64_t timeout) {
    if (!c.pending) return 0;
    // A failed/timeout wait is not proof that driver storage can be freed.
    if (c.api.vkWaitForFences(c.device, 1, &c.fence, VK_TRUE, timeout) != VK_SUCCESS) return 5;
    if (c.api.vkResetFences(c.device, 1, &c.fence) != VK_SUCCESS) return 5;
    c.pending = false;
    return 0;
}

void barrier(Context& c, VkPipelineStageFlags source_stage, VkAccessFlags source,
             VkPipelineStageFlags target_stage, VkAccessFlags target) {
    VkMemoryBarrier dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    dependency.srcAccessMask = source;
    dependency.dstAccessMask = target;
    c.api.vkCmdPipelineBarrier(c.command, source_stage, target_stage, 0, 1, &dependency, 0, nullptr, 0, nullptr);
}

#if defined(__linux__) || defined(_WIN32)
bool physical_device_by_uuid(Context& c, const uint8_t* uuid,
        VkPhysicalDevice& physical) {
    // TensorFold's bounded Vulkan enumeration, bound to the granted hardware
    // UUID instead of ranking by device type/name or using an ordinal.
    auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>
        (c.address(c.instance, "vkGetPhysicalDeviceProperties2"));
    if (!properties2) return false;
    uint32_t count = 0;
    std::array<VkPhysicalDevice, 32> devices{};
    if (c.api.vkEnumeratePhysicalDevices(c.instance, &count, nullptr) != VK_SUCCESS
        || !count || count > devices.size()) return false;
    const auto expected = count;
    if (c.api.vkEnumeratePhysicalDevices(c.instance, &count, devices.data()) != VK_SUCCESS
        || count != expected) return false;
    for (uint32_t i = 0; i < count; ++i) {
        if (!devices[i]) return false;
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext = &id;
        properties2(devices[i], &props);
        if (std::memcmp(uuid, id.deviceUUID, VK_UUID_SIZE)) continue;
        if (physical || props.properties.apiVersion < VK_API_VERSION_1_1
            || (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                && props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)) return false;
        physical = devices[i];
        std::memcpy(c.uuid.data(), id.deviceUUID, VK_UUID_SIZE);
    }
    return physical != VK_NULL_HANDLE;
}
#endif

bool initialize_instance(Context& c, const char* path) {
    if (!path || std::strlen(path) > 4096) return false;
#if defined(_WIN32)
    // Never load Electron's adjacent Vulkan DLL or any search-path override.
    if (*path) return false;
    std::array<wchar_t, 32768> system{};
    const auto length = GetSystemDirectoryW(system.data(), static_cast<UINT>(system.size()));
    constexpr wchar_t loader[] = L"\\vulkan-1.dll";
    if (!length || length + std::size(loader) > system.size()) return false;
    std::wmemcpy(system.data() + length, loader, std::size(loader));
    c.driver = LoadLibraryExW(system.data(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!c.driver) return false;
    c.address = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(static_cast<HMODULE>(c.driver), "vkGetInstanceProcAddr"));
#else
    if (path[0] != '/') return false;
    c.driver = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!c.driver) return false;
    c.address = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(c.driver, "vkGetInstanceProcAddr"));
#endif
    auto address = c.address;
    if (!address) return false;
    auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(address(nullptr, "vkCreateInstance"));
    auto instance_extensions_query = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>
        (address(nullptr, "vkEnumerateInstanceExtensionProperties"));
    if (!create_instance || !instance_extensions_query) return false;
    uint32_t instance_extension_count = 0;
    if (instance_extensions_query(nullptr, &instance_extension_count, nullptr) != VK_SUCCESS
        || instance_extension_count > 512) return false;
    std::array<VkExtensionProperties, 512> available_instance_extensions{};
    if (instance_extensions_query(nullptr, &instance_extension_count, available_instance_extensions.data()) != VK_SUCCESS) return false;
    bool portability_enumeration = false;
    for (uint32_t i = 0; i < instance_extension_count; ++i)
        portability_enumeration |= std::strcmp(available_instance_extensions[i].extensionName,
            VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0;
    const char* instance_extensions[] = {VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME};
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.pApplicationName = "Omni exact packed projection";
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &application;
    // A system Vulkan loader advertises this loader extension; a directly
    // linked MoltenVK ICD need not. Never request an unadvertised extension.
    instance_info.flags = portability_enumeration ? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : 0;
    instance_info.enabledExtensionCount = portability_enumeration ? 1 : 0;
    instance_info.ppEnabledExtensionNames = portability_enumeration ? instance_extensions : nullptr;
    if (create_instance(&instance_info, nullptr, &c.instance) != VK_SUCCESS) return false;
#define INSTANCE(name) c.api.name = reinterpret_cast<PFN_##name>(address(c.instance, #name)); if (!c.api.name) return false;
    OMNI_INSTANCE_API(INSTANCE)
#undef INSTANCE
    return true;
}

bool compute_limits(const VkPhysicalDeviceProperties& properties) {
    return properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU
        && properties.limits.maxComputeWorkGroupInvocations >= OMNI_VK_THREADS
        && properties.limits.maxComputeWorkGroupSize[0] >= OMNI_VK_THREADS
        && properties.limits.maxComputeWorkGroupCount[0] >= OMNI_VK_ROWS * OMNI_VK_SAMPLES
        && properties.limits.maxComputeSharedMemorySize >= OMNI_VK_THREADS * 12
        && properties.limits.maxStorageBufferRange >= OMNI_VK_BUFFER_BYTES
        && properties.limits.maxPushConstantsSize >= 12;
}

uint32_t compute_queue(Context& c, VkPhysicalDevice physical) {
    uint32_t count = 0;
    c.api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::array<VkQueueFamilyProperties, 64> queues{};
    if (!count || count > queues.size()) return UINT32_MAX;
    c.api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues.data());
    for (uint32_t i = 0; i < count; ++i)
        if (queues[i].queueCount && (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) return i;
    return UINT32_MAX;
}

#if defined(__linux__) || defined(_WIN32)
constexpr auto mini_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

bool budget_heap(Context& c, VkPhysicalDevice physical, uint32_t requested_heap, OmniMiniVulkanDevice& output) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    properties.pNext = &budget;
    c.memory2(physical, &properties);
    const auto& memory = properties.memoryProperties;
    if (memory.memoryHeapCount > VK_MAX_MEMORY_HEAPS || memory.memoryTypeCount > VK_MAX_MEMORY_TYPES) return false;
    for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
        if (budget.heapUsage[i] > std::numeric_limits<uint64_t>::max() - output.process_used) return false;
        output.process_used += budget.heapUsage[i];  // Count opaque growth beyond the selected buffer heap too.
    }
    uint64_t room = 0;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        const auto& type = memory.memoryTypes[i];
        const auto index = type.heapIndex;
        if ((type.propertyFlags & mini_flags) != mini_flags || index >= memory.memoryHeapCount
                || (requested_heap != UINT32_MAX && index != requested_heap))
            continue;
        const auto& heap = memory.memoryHeaps[index];
        if (!(heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) || (heap.flags & VK_MEMORY_HEAP_MULTI_INSTANCE_BIT)
                || !budget.heapBudget[index] || budget.heapBudget[index] > heap.size) continue;
        auto available = budget.heapBudget[index] - std::min(budget.heapBudget[index], budget.heapUsage[index]);
        if (!output.capacity || available > room) {
            output.heap = index;
            output.capacity = heap.size;
            output.budget = budget.heapBudget[index];
            output.used = budget.heapUsage[index];
            room = available;
        }
    }
    return output.capacity != 0;
}

bool mini_device(Context& c, VkPhysicalDevice physical, uint32_t requested_heap, OmniMiniVulkanDevice& output) {
    auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>
        (c.address(c.instance, "vkGetPhysicalDeviceProperties2"));
    c.memory2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>
        (c.address(c.instance, "vkGetPhysicalDeviceMemoryProperties2"));
    if (!properties2 || !c.memory2) return false;
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 assembled{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    assembled.pNext = &id;
    properties2(physical, &assembled);
    const auto& p = assembled.properties;
    // Software/virtual ICDs are not a GPU path. Main's topology separately
    // suppresses aliases of its already-observed CUDA/HIP/XPU transports.
    if (!p.vendorID
            || (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && p.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
            || p.apiVersion < VK_API_VERSION_1_1 || !compute_limits(p) || compute_queue(c, physical) == UINT32_MAX
            || std::none_of(id.deviceUUID, id.deviceUUID + VK_UUID_SIZE, [](uint8_t b) { return b != 0; })
            || std::none_of(id.driverUUID, id.driverUUID + VK_UUID_SIZE, [](uint8_t b) { return b != 0; })) return false;
    uint32_t extension_count = 0;
    std::array<VkExtensionProperties, 512> extensions{};
    if (c.api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, nullptr) != VK_SUCCESS
        || !extension_count || extension_count > extensions.size()
        || c.api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, extensions.data()) != VK_SUCCESS
        || std::none_of(extensions.begin(), extensions.begin() + extension_count, [](const auto& extension) {
            return std::strcmp(extension.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
        })) return false;
    if (!budget_heap(c, physical, requested_heap, output)) return false;
    std::memcpy(output.uuid, id.deviceUUID, sizeof(output.uuid));
    std::memcpy(output.driver, id.driverUUID, sizeof(output.driver));
    output.vendor = p.vendorID;
    output.kind = p.deviceType;
    std::memcpy(output.name, p.deviceName, sizeof(output.name));
    output.name[sizeof(output.name) - 1] = '\0';
    return true;
}

bool same_device_heap(const OmniMiniVulkanDevice& a, const OmniMiniVulkanDevice& b) {
    return !std::memcmp(a.uuid, b.uuid, sizeof(a.uuid)) && !std::memcmp(a.driver, b.driver, sizeof(a.driver))
        && a.vendor == b.vendor && a.kind == b.kind && a.heap == b.heap && a.capacity == b.capacity;
}
#endif

bool initialize(Context& c, const char* path, const uint32_t* spirv, uint64_t bytes, uint64_t registry,
        const uint8_t* expected_uuid, const OmniMiniVulkanDevice* admitted = nullptr, uint64_t allocation_limit = 0) {
#if defined(__APPLE__)
    if (expected_uuid || admitted || !registry || only_metal_registry() != registry) return false;
#elif defined(__linux__) || defined(_WIN32)
    if (registry || !expected_uuid
        || std::none_of(expected_uuid, expected_uuid + VK_UUID_SIZE, [](uint8_t value) { return value != 0; }))
        return false;
#else
    return false;
#endif
    if (!initialize_instance(c, path)) return false;
    VkPhysicalDevice physical{};
#if defined(__APPLE__)
    // The existing mps interface represents one GPU. Refuse ambiguity rather
    // than pick a similarly named, default, software, or separately counted GPU.
    uint32_t count = 0;
    if (c.api.vkEnumeratePhysicalDevices(c.instance, &count, nullptr) != VK_SUCCESS || count != 1) return false;
    if (c.api.vkEnumeratePhysicalDevices(c.instance, &count, &physical) != VK_SUCCESS || count != 1) return false;
#elif defined(__linux__) || defined(_WIN32)
    if (!physical_device_by_uuid(c, expected_uuid, physical)) return false;
    if (admitted && (!mini_device(c, physical, admitted->heap, c.mini) || !same_device_heap(c.mini, *admitted)
            || c.mini.used >= c.mini.budget || c.mini.budget - c.mini.used < allocation_limit)) return false;
    c.physical = physical;
#endif
    VkPhysicalDeviceProperties properties{};
    c.api.vkGetPhysicalDeviceProperties(physical, &properties);
    const auto family = compute_queue(c, physical);
    if (!compute_limits(properties) || family == UINT32_MAX) return false;
    const float priority = 1;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = family; queue_info.queueCount = 1; queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1; device_info.pQueueCreateInfos = &queue_info;
#if defined(__APPLE__)
    uint32_t extension_count = 0;
    if (c.api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, nullptr) != VK_SUCCESS
        || !extension_count || extension_count > 512) return false;
    std::array<VkExtensionProperties, 512> extensions{};
    if (c.api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, extensions.data()) != VK_SUCCESS) return false;
    bool metal = false, portability = false;
    for (uint32_t i = 0; i < extension_count; ++i) {
        metal |= std::strcmp(extensions[i].extensionName, VK_EXT_METAL_OBJECTS_EXTENSION_NAME) == 0;
        portability |= std::strcmp(extensions[i].extensionName, "VK_KHR_portability_subset") == 0;
    }
    if (!metal) return false;
    const char* device_extensions[] = {VK_EXT_METAL_OBJECTS_EXTENSION_NAME, "VK_KHR_portability_subset"};
    VkExportMetalObjectCreateInfoEXT export_info{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
    export_info.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_DEVICE_BIT_EXT;
    device_info.pNext = &export_info;
    device_info.enabledExtensionCount = portability ? 2 : 1; device_info.ppEnabledExtensionNames = device_extensions;
#endif
    // No shaderInt64/float/8-bit arithmetic features are requested or assumed.
    if (c.api.vkCreateDevice(physical, &device_info, nullptr, &c.device) != VK_SUCCESS) return false;
#define DEVICE(name) c.api.name = reinterpret_cast<PFN_##name>(c.api.vkGetDeviceProcAddr(c.device, #name)); if (!c.api.name) return false;
    OMNI_DEVICE_API(DEVICE)
#undef DEVICE
#if defined(__APPLE__)
    auto export_metal = reinterpret_cast<PFN_vkExportMetalObjectsEXT>(c.api.vkGetDeviceProcAddr(c.device, "vkExportMetalObjectsEXT"));
    if (!export_metal) return false;
    VkExportMetalDeviceInfoEXT exported{VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT};
    VkExportMetalObjectsInfoEXT exported_info{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT};
    exported_info.pNext = &exported;
    export_metal(c.device, &exported_info);
    c.registry = metal_registry(exported.mtlDevice);
    if (c.registry != registry) return false;
#endif
    c.api.vkGetDeviceQueue(c.device, family, 0, &c.queue);
    if (!c.queue) return false;
    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer_info.size = OMNI_VK_BUFFER_BYTES; buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (c.api.vkCreateBuffer(c.device, &buffer_info, nullptr, &c.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements{};
    c.api.vkGetBufferMemoryRequirements(c.device, c.buffer, &requirements);
    if (!requirements.size || requirements.size > maximum_allocation) return false;
    VkPhysicalDeviceMemoryProperties memory_properties{};
    c.api.vkGetPhysicalDeviceMemoryProperties(physical, &memory_properties);
    uint32_t memory_type = memory_properties.memoryTypeCount;
    const auto required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < memory_properties.memoryTypeCount && i < 32; ++i) {
        if (admitted && (memory_properties.memoryTypes[i].heapIndex != admitted->heap
                || !(memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) continue;
        if ((requirements.memoryTypeBits & (1u << i)) && (memory_properties.memoryTypes[i].propertyFlags & required) == required) {
            memory_type = i; break;
        }
    }
    if (memory_type == memory_properties.memoryTypeCount) return false;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size; allocate.memoryTypeIndex = memory_type;
    if (c.api.vkAllocateMemory(c.device, &allocate, nullptr, &c.memory) != VK_SUCCESS) return false;
    c.allocated = requirements.size;
    if (c.api.vkBindBufferMemory(c.device, c.buffer, c.memory, 0) != VK_SUCCESS
        || c.api.vkMapMemory(c.device, c.memory, 0, VK_WHOLE_SIZE, 0, &c.mapped) != VK_SUCCESS || !c.mapped) return false;
    VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_info.codeSize = bytes; shader_info.pCode = spirv;
    if (c.api.vkCreateShaderModule(c.device, &shader_info, nullptr, &c.shader) != VK_SUCCESS) return false;
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0; binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount = 1; binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo descriptor_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptor_info.bindingCount = 1; descriptor_info.pBindings = &binding;
    if (c.api.vkCreateDescriptorSetLayout(c.device, &descriptor_info, nullptr, &c.descriptor_layout) != VK_SUCCESS) return false;
    VkPushConstantRange push{}; push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; push.size = 12;
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1; layout_info.pSetLayouts = &c.descriptor_layout;
    layout_info.pushConstantRangeCount = 1; layout_info.pPushConstantRanges = &push;
    if (c.api.vkCreatePipelineLayout(c.device, &layout_info, nullptr, &c.layout) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = c.shader; pipeline_info.stage.pName = "main"; pipeline_info.layout = c.layout;
    if (c.api.vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &c.pipeline) != VK_SUCCESS) return false;
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1; pool_info.poolSizeCount = 1; pool_info.pPoolSizes = &pool_size;
    if (c.api.vkCreateDescriptorPool(c.device, &pool_info, nullptr, &c.descriptor_pool) != VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo descriptor_allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    descriptor_allocate.descriptorPool = c.descriptor_pool; descriptor_allocate.descriptorSetCount = 1;
    descriptor_allocate.pSetLayouts = &c.descriptor_layout;
    if (c.api.vkAllocateDescriptorSets(c.device, &descriptor_allocate, &c.descriptor) != VK_SUCCESS) return false;
    VkDescriptorBufferInfo buffer_binding{c.buffer, 0, OMNI_VK_BUFFER_BYTES};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = c.descriptor; write.dstBinding = 0; write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo = &buffer_binding;
    c.api.vkUpdateDescriptorSets(c.device, 1, &write, 0, nullptr);
    VkCommandPoolCreateInfo command_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    command_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; command_info.queueFamilyIndex = family;
    if (c.api.vkCreateCommandPool(c.device, &command_info, nullptr, &c.command_pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo command_allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    command_allocate.commandPool = c.command_pool; command_allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate.commandBufferCount = 1;
    if (c.api.vkAllocateCommandBuffers(c.device, &command_allocate, &c.command) != VK_SUCCESS) return false;
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    return c.api.vkCreateFence(c.device, &fence_info, nullptr, &c.fence) == VK_SUCCESS;
}
int create_context(const char* runtime, const uint32_t* spirv, uint64_t spirv_bytes,
        uint64_t expected_registry, const uint8_t* expected_uuid, void** pointer,
        const OmniMiniVulkanDevice* admitted = nullptr, uint64_t allocation_limit = 0) {
    if (!pointer) return 1;
    *pointer = nullptr;
    if (!spirv || spirv_bytes < 20 || spirv_bytes > 65536 || spirv_bytes % 4 || spirv[0] != 0x07230203) return 1;
    auto* c = new (std::nothrow) Context;
    if (!c) return 2;
    c->pid = current_pid();
    try {
        if (!initialize(*c, runtime, spirv, spirv_bytes, expected_registry, expected_uuid, admitted, allocation_limit)) { delete c; return 1; }
    } catch (...) { delete c; return 2; }
    *pointer = c;
    return 0;
}
}  // namespace

OMNI_VK_EXPORT int omni_vulkan_integer_abi() { return 1; }
OMNI_VK_EXPORT int omni_vulkan_integer_metal_registry_id(uint64_t* registry) {
    if (!registry) return 1;
    *registry = only_metal_registry();
    return *registry ? 0 : 1;
}

OMNI_VK_EXPORT int omni_vulkan_integer_create(const char* runtime, const uint32_t* spirv,
        uint64_t spirv_bytes, uint64_t expected_registry, void** pointer) {
    return create_context(runtime, spirv, spirv_bytes, expected_registry, nullptr, pointer);
}

#if defined(__linux__)
OMNI_VK_EXPORT int omni_vulkan_integer_create_linux_uuid(const char* runtime, const uint32_t* spirv,
        uint64_t spirv_bytes, const uint8_t* expected_uuid, uint64_t uuid_bytes, void** pointer) {
    if (!pointer) return 1;
    *pointer = nullptr;
    if (!expected_uuid || uuid_bytes != VK_UUID_SIZE) return 1;
    std::array<uint8_t, VK_UUID_SIZE> requested{};
    std::memcpy(requested.data(), expected_uuid, requested.size());
    return create_context(runtime, spirv, spirv_bytes, 0, requested.data(), pointer);
}

OMNI_VK_EXPORT int omni_vulkan_integer_linux_uuid(void* pointer, uint8_t* uuid, uint64_t uuid_bytes) {
    auto* c = checked(pointer);
    if (!c || !uuid || uuid_bytes != VK_UUID_SIZE) return 1;
    std::memcpy(uuid, c->uuid.data(), c->uuid.size());
    return 0;
}
#endif

namespace {
int project(void* pointer, const void* input,
        const uint8_t* signs, const uint8_t* states, int64_t samples, int64_t width,
        int64_t rows, int64_t* output, int (*cancelled)(void*), void* cancellation,
        bool mini = false) {
    auto* c = checked(pointer);
    if (!c || !input || !signs || !output || !geometry(samples, width, rows)) return 1;
    std::lock_guard<std::mutex> guard(c->mutex);
    if (c->pending) return 5;
    auto* bytes = static_cast<uint8_t*>(c->mapped);
    auto* words = static_cast<uint32_t*>(c->mapped);
    const auto* activity = static_cast<const uint8_t*>(input);
    const int64_t sign_stride = (width + 3) / 4;
    const int64_t tile_columns = mini ? OMNI_VK_MINI_COLUMNS : OMNI_VK_COLUMNS, entry_bytes = mini ? 8 : 1;
    for (int64_t sample = 0; sample < samples; sample += OMNI_VK_SAMPLES) {
        const auto count = std::min<int64_t>(OMNI_VK_SAMPLES, samples - sample);
        for (int64_t row = 0; row < rows; row += OMNI_VK_ROWS) {
            const auto row_count = std::min<int64_t>(OMNI_VK_ROWS, rows - row);
            for (int64_t column = 0; column < width; column += tile_columns) {
                if (cancelled && cancelled(cancellation)) return 4;
                const auto columns = std::min(tile_columns, width - column);
                for (int64_t b = 0; b < count; ++b)
                    std::memcpy(bytes + OMNI_VK_INPUT_WORD * 4 + b * tile_columns * entry_bytes,
                        activity + ((sample + b) * width + column) * entry_bytes, static_cast<size_t>(columns * entry_bytes));
                for (int64_t r = 0; r < row_count; ++r) {
                    auto* sign_output = bytes + OMNI_VK_SIGNS_WORD * 4 + r * (OMNI_VK_COLUMNS / 4);
                    if (mini) {
                        const auto bit_at = (row + r) * width + column;
                        const auto shift = static_cast<uint32_t>(bit_at % 8);
                        words[OMNI_VK_STATES_WORD + r] = shift;
                        std::memcpy(sign_output, signs + bit_at / 8, static_cast<size_t>((columns + shift + 7) / 8));
                    } else {
                        std::memcpy(sign_output, signs + (row + r) * sign_stride + column / 4, static_cast<size_t>((columns + 3) / 4));
                    }
                    if (states) std::memcpy(bytes + OMNI_VK_STATES_WORD * 4 + r * OMNI_VK_COLUMNS,
                        states + (row + r) * width + column, static_cast<size_t>(columns));
                }
                words[OMNI_VK_ERROR_WORD] = 0;
                if (c->api.vkResetCommandBuffer(c->command, 0) != VK_SUCCESS) return 2;
                VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                if (c->api.vkBeginCommandBuffer(c->command, &begin) != VK_SUCCESS) return 2;
                barrier(*c, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                c->api.vkCmdBindPipeline(c->command, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeline);
                c->api.vkCmdBindDescriptorSets(c->command, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->descriptor, 0, nullptr);
                const uint32_t push[] = {static_cast<uint32_t>(row_count), static_cast<uint32_t>(columns),
                    uint32_t(states ? 1 : 0) | uint32_t(column == 0 ? 2 : 0) | uint32_t(mini ? OMNI_VK_MINI_FLAG : 0)};
                c->api.vkCmdPushConstants(c->command, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
                c->api.vkCmdDispatch(c->command, static_cast<uint32_t>(count * row_count), 1, 1);
                barrier(*c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
                if (c->api.vkEndCommandBuffer(c->command) != VK_SUCCESS) return 2;
                VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                submit.commandBufferCount = 1; submit.pCommandBuffers = &c->command;
                // Publish unknown ownership BEFORE submitting; failed submit
                // is not silently upgraded to a no-work/free acknowledgement.
                c->pending = true;
                if (c->api.vkQueueSubmit(c->queue, 1, &submit, c->fence) != VK_SUCCESS) return 5;
                if (poll(*c, wait_ns)) return 5;
                if (words[OMNI_VK_ERROR_WORD]) return 3;
                if (cancelled && cancelled(cancellation)) return 4;
            }
            for (int64_t b = 0; b < count; ++b) for (int64_t r = 0; r < row_count; ++r) {
                const auto at = OMNI_VK_OUTPUT_WORD + (b * row_count + r) * 2;
                const uint64_t bits = uint64_t(words[at]) | (uint64_t(words[at + 1]) << 32);
                // Bit-preserving signed64, not implementation-defined cast.
                std::memcpy(output + (sample + b) * rows + row + r, &bits, sizeof(bits));
            }
        }
    }
    return 0;
}
}  // namespace

OMNI_VK_EXPORT int omni_vulkan_integer_project(void* pointer, const int8_t* input,
        const uint8_t* signs, const uint8_t* states, int64_t samples, int64_t width,
        int64_t rows, int64_t* output, int (*cancelled)(void*), void* cancellation) {
    return project(pointer, input, signs, states, samples, width, rows, output, cancelled, cancellation);
}

#if defined(__linux__) || defined(_WIN32)
OMNI_VK_EXPORT int omni_mini_vulkan_query(const char* runtime, const uint8_t* uuid,
        OmniMiniVulkanDevice* devices, uint32_t capacity, uint32_t* count) {
    if (!count || !devices || !capacity || capacity > 32) return 1;
    *count = 0;
    try {
        Context c;
        if (!initialize_instance(c, runtime)) return 1;
        std::array<VkPhysicalDevice, 32> physicals{};
        uint32_t n = 0;
        if (c.api.vkEnumeratePhysicalDevices(c.instance, &n, nullptr) != VK_SUCCESS || n > physicals.size()) return 1;
        if (!n) return 0;
        const auto initial = n;
        if (c.api.vkEnumeratePhysicalDevices(c.instance, &n, physicals.data()) != VK_SUCCESS || n != initial) return 1;
        for (uint32_t i = 0; i < n; ++i) {
            if (!physicals[i]) return 1;
            OmniMiniVulkanDevice record{};
            VkPhysicalDevice bound{};
            if (!mini_device(c, physicals[i], UINT32_MAX, record) || (uuid && std::memcmp(uuid, record.uuid, VK_UUID_SIZE))
                    || !physical_device_by_uuid(c, record.uuid, bound) || bound != physicals[i]) continue;
            if (*count == capacity) return 1;
            devices[(*count)++] = record;
        }
        return 0;
    } catch (...) { return 2; }
}

OMNI_VK_EXPORT int omni_mini_vulkan_create(const char* runtime, const uint32_t* spirv, uint64_t size,
        const OmniMiniVulkanDevice* admitted, uint64_t allocation_limit, void** pointer) {
    if (!pointer) return 1;
    *pointer = nullptr;
    if (!admitted || allocation_limit < maximum_allocation) return 1;
    return create_context(runtime, spirv, size, 0, admitted->uuid, pointer, admitted, allocation_limit);
}

OMNI_VK_EXPORT int omni_mini_vulkan_inspect(void* pointer, OmniMiniVulkanDevice* device) {
    auto* c = checked(pointer);
    if (!c || !device || !c->mini.capacity) return 1;
    OmniMiniVulkanDevice reading{};
    if (!mini_device(*c, c->physical, c->mini.heap, reading) || !same_device_heap(c->mini, reading)) return 1;
    *device = reading;
    return 0;
}

OMNI_VK_EXPORT int omni_mini_vulkan_project_i64(void* pointer, const int64_t* input, const uint8_t* signs,
        uint64_t sign_bytes, int64_t samples, int64_t width, int64_t rows, int64_t* output,
        int (*cancelled)(void*), void* cancellation) {
    auto* c = checked(pointer);
    if (!c || !c->mini.capacity || !input || samples > 32 || !geometry(samples, width, rows)
            || !product_fits(samples * width, 8) || !product_fits(samples * width, rows)) return 1;
    const auto bits = width * rows;
    if (uint64_t(bits / 8 + (bits % 8 != 0)) != sign_bytes || samples * width * rows > 2000000) return 1;
    constexpr uint64_t limit = uint64_t(1) << 53;
    for (int64_t sample = 0; sample < samples; ++sample) {
        if (cancelled && cancelled(cancellation)) return 4;
        uint64_t bound = 0;
        for (int64_t column = 0; column < width; ++column) {
            const uint64_t raw = static_cast<uint64_t>(input[sample * width + column]);
            const auto magnitude = (raw >> 63) ? uint64_t(0) - raw : raw;
            if (magnitude >= limit - bound) return 1;
            bound += magnitude;
        }
    }
    return project(pointer, input, signs, nullptr, samples, width, rows, output, cancelled, cancellation, true);
}
#endif

OMNI_VK_EXPORT int omni_vulkan_integer_poll(void* pointer) {
    auto* c = checked(pointer); if (!c) return 1;
    std::lock_guard<std::mutex> guard(c->mutex);
    return poll(*c, 0);
}

OMNI_VK_EXPORT int omni_vulkan_integer_destroy(void* pointer) {
    auto* c = checked(pointer); if (!c) return 1;
    { std::lock_guard<std::mutex> guard(c->mutex); if (poll(*c, 0)) return 5; }
    delete c; return 0;
}

OMNI_VK_EXPORT int omni_vulkan_integer_allocated_bytes(void* pointer, uint64_t* bytes) {
    auto* c = checked(pointer); if (!c || !bytes) return 1;
    *bytes = c->allocated; return 0;
}
OMNI_VK_EXPORT int omni_vulkan_integer_registry_id(void* pointer, uint64_t* registry) {
    auto* c = checked(pointer); if (!c || !registry) return 1;
    *registry = c->registry; return 0;
}
