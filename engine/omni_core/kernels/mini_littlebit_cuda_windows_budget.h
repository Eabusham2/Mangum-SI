#pragma once

#include <cstdint>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <cstring>
#include <cwchar>
#include <memory>
#endif

namespace omni_mini_cuda::windows_budget {

struct Reading {
    uint64_t budget{}, used{};
};

constexpr int cuda_node_index(uint32_t mask) {
    if (!mask || (mask & (mask - 1))) return -1;
    int node = 0;
    while (mask > 1) {
        mask >>= 1;
        ++node;
    }
    return node;
}

constexpr bool has_room(Reading view, uint64_t bytes) {
    return view.budget && view.budget < (uint64_t(1) << 53) && view.used <= view.budget
        && bytes <= view.budget - view.used;
}

constexpr bool within_growth(Reading before, Reading after, uint64_t allowance) {
    return has_room(before, 0) && has_room(after, 0)
        && (after.used <= before.used || after.used - before.used <= allowance);
}

#if defined(_WIN32)
inline bool native_arm64_host() {
    using IsWow64Process2Fn = BOOL (WINAPI*)(HANDLE, USHORT*, USHORT*);
    const HMODULE kernel = GetModuleHandleW(L"kernel32.dll");
    const auto native_machine = kernel ? reinterpret_cast<IsWow64Process2Fn>(GetProcAddress(kernel, "IsWow64Process2")) : nullptr;
    USHORT guest = 0, host = 0;
    // ARM64X/AMD64 emulation can report a zero guest. The actual host
    // architecture from Windows (not our executable's machine) is decisive.
    return sizeof(void*) == 8 && native_machine
        && native_machine(GetCurrentProcess(), &guest, &host) && host == IMAGE_FILE_MACHINE_ARM64;
}

namespace detail {
struct DxgiModule {
    HMODULE value;
    ~DxgiModule() { if (value) FreeLibrary(value); }
};

struct ReleaseCom {
    template <class T>
    void operator()(T* object) const noexcept { object->Release(); }
};
}  // namespace detail

inline bool read_local_budget(const char* cuda_luid, uint32_t cuda_node_mask, Reading& reading) {
    reading = {};
    LUID luid{};
    static_assert(sizeof(luid) == 8);
    if (!cuda_luid) return false;
    std::memcpy(&luid, cuda_luid, sizeof(luid));
    const int node = cuda_node_index(cuda_node_mask);
    if ((!luid.LowPart && !luid.HighPart) || node < 0) return false;

    // Bind the official System32 DLL, not an application copy, PATH entry
    // or an optional SDK runtime. The factory/adapter retire before its DLL.
    constexpr UINT capacity = 512;
    constexpr wchar_t suffix[] = L"\\dxgi.dll";
    wchar_t system_path[capacity]{};
    const auto count = GetSystemDirectoryW(system_path, capacity);
    if (!count || count > capacity - (sizeof(suffix) / sizeof(wchar_t))) return false;
    std::wmemcpy(system_path + count, suffix, sizeof(suffix) / sizeof(wchar_t));
    const detail::DxgiModule system{LoadLibraryExW(system_path, nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)};
    if (!system.value) return false;
    wchar_t loaded_path[capacity]{};
    const auto actual = GetModuleFileNameW(system.value, loaded_path, capacity);
    if (!actual || actual >= capacity || CompareStringOrdinal(system_path, -1, loaded_path, -1, TRUE) != CSTR_EQUAL) return false;

    using CreateDxgiFactory2Fn = HRESULT (WINAPI*)(UINT, REFIID, void**);
    const auto create = reinterpret_cast<CreateDxgiFactory2Fn>(GetProcAddress(system.value, "CreateDXGIFactory2"));
    if (!create) return false;
    void* pointer = nullptr;
    HRESULT status = create(0, __uuidof(IDXGIFactory4), &pointer);
    std::unique_ptr<IDXGIFactory4, detail::ReleaseCom> factory(static_cast<IDXGIFactory4*>(pointer));
    if (status != S_OK || !factory) return false;
    pointer = nullptr;
    status = factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), &pointer);
    std::unique_ptr<IDXGIAdapter3, detail::ReleaseCom> adapter(static_cast<IDXGIAdapter3*>(pointer));
    if (status != S_OK || !adapter) return false;

    DXGI_ADAPTER_DESC2 physical{};
    if (adapter->GetDesc2(&physical) != S_OK || physical.AdapterLuid.LowPart != luid.LowPart
            || physical.AdapterLuid.HighPart != luid.HighPart || physical.VendorId != 0x10de
            || physical.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE | DXGI_ADAPTER_FLAG_REMOTE) || !physical.SharedSystemMemory) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
    if (adapter->QueryVideoMemoryInfo(static_cast<UINT>(node), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory) != S_OK) return false;
    const Reading result{memory.Budget, memory.CurrentUsage};
    if (!has_room(result, 0)) return false;
    reading = result;
    return true;
}
#endif

}  // namespace omni_mini_cuda::windows_budget
