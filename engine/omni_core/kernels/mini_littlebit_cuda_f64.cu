#include <cuda_runtime.h>
#include <cstring>
#include <new>
#include "mini_littlebit_cuda_arithmetic.h"

#if defined(_WIN32) && defined(OMNI_MINI_DIRECT_CUDA) && CUDART_VERSION >= 13040
#define OMNI_MINI_WINDOWS_UNIFIED_CUDA
#include "mini_littlebit_cuda_windows_budget.h"
namespace windows_budget = omni_mini_cuda::windows_budget;
#endif

#if defined(_WIN32)
#define MINI_CUDA_EXPORT extern "C" __declspec(dllexport)
#else
#define MINI_CUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using namespace omni_mini_cuda;
constexpr unsigned threads = 128;
unsigned blocks(uint64_t n) { return unsigned((n + threads - 1) / threads); }

__global__ void scale_inputs(Geometry g, const uint8_t* packed, const double* input, double* scaled, uint32_t* status) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.scaled_count) return;
    uint32_t errors = 0;
    scaled[i] = scale_one(g, packed, input, i, errors);
    if (errors) atomicOr(status, errors);
}

__global__ void factor_latents(Geometry g, const uint8_t* packed, const double* scaled, double* latent, uint32_t* status) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.latent_count) return;
    uint32_t errors = 0;
    latent[i] = latent_one(g, packed, scaled, i, errors);
    if (errors) atomicOr(status, errors);
}

__global__ void factor_outputs(Geometry g, const uint8_t* packed, const double* latent, double* out, uint32_t* status) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.output_count) return;
    uint32_t errors = 0;
    out[i] = output_one(g, packed, latent, i, errors);
    if (errors) atomicOr(status, errors);
}
}  // namespace

MINI_CUDA_EXPORT int omni_mini_cuda_f64_abi() { return 1; }

// Only accepts caller-owned device buffers. The caller must fence the exact
// stream after any dispatch attempt, then inspect both the CUDA error and the
// status word; output is private until both checks pass. No automatic
// allocation, model load, CPU publication, or device selection occurs here.
MINI_CUDA_EXPORT int omni_mini_cuda_packed_f64_v1(
    const uint8_t* packed, uint64_t packed_bytes, uint32_t m, uint32_t n, uint32_t rank, uint32_t residual, uint32_t batch,
    const double* input, uint64_t input_count, double* output, uint64_t output_count, double* work, uint64_t work_count,
    uint32_t* status, void* stream_handle) {
    omni_mini_cuda::Geometry g{};
    if (!omni_mini_cuda::layout(g, packed_bytes, m, n, rank, residual, batch, input_count, output_count, work_count)) return 1;
    if (!omni_mini_cuda::disjoint_buffers(g, packed, input, output, work, status)) return 2;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_handle);
    if (cudaMemsetAsync(status, 0, sizeof(*status), stream) != cudaSuccess) return 3;
    double* latent = work + g.scaled_count;
    scale_inputs<<<blocks(g.scaled_count), threads, 0, stream>>>(g, packed, input, work, status);
    if (cudaPeekAtLastError() != cudaSuccess) return 3;
    factor_latents<<<blocks(g.latent_count), threads, 0, stream>>>(g, packed, work, latent, status);
    if (cudaPeekAtLastError() != cudaSuccess) return 3;
    factor_outputs<<<blocks(g.output_count), threads, 0, stream>>>(g, packed, latent, output, status);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 3;
}

#ifdef OMNI_MINI_DIRECT_CUDA
// Distinct ABI for the CPU-Torch package. It never accepts a foreign device
// pointer/stream. One device context is scoped to the original CPU worker's
// admitted Chat turn, and all launches are fenced before returning host data.
namespace {
struct MiniDirect {
    int index;
    uint8_t* arena{};
    size_t bytes{};
};
constexpr size_t direct_max = 8u * 1024u * 1024u;
size_t aligned8(size_t n) { return (n + 7) & ~size_t(7); }

bool device_compute_allowed(int index) {
    // CUDA 13 removed cudaDeviceProp::computeMode; the attribute API is
    // shared with CUDA 12. Refuse an unavailable or prohibited reading.
    int mode = cudaComputeModeProhibited;
    return cudaDeviceGetAttribute(&mode, cudaDevAttrComputeMode, index) == cudaSuccess
        && mode != cudaComputeModeProhibited;
}

#if defined(OMNI_MINI_WINDOWS_UNIFIED_CUDA)
constexpr int windows_arm_cuda_min = 13040;
constexpr uint64_t windows_arm_cold = uint64_t(384) * 1024 * 1024;

bool read_windows_unified(int index, const char* expected, char* uuid, windows_budget::Reading& reading) {
    if (index < 0 || !windows_budget::native_arm64_host()) return false;
    int runtime = 0, driver = 0;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess || runtime < windows_arm_cuda_min
            || cudaDriverGetVersion(&driver) != cudaSuccess || driver < windows_arm_cuda_min) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, index) != cudaSuccess || !device_compute_allowed(index)
            || prop.integrated != 1 || prop.tccDriver != 0 || prop.major < 6) return false;
    static_assert(sizeof(prop.uuid.bytes) == 16 && sizeof(prop.luid) == 8);
    const char zero[16]{};
    if (!std::memcmp(prop.uuid.bytes, zero, sizeof(zero))
            || (expected && std::memcmp(prop.uuid.bytes, expected, sizeof(zero)))
            || !windows_budget::read_local_budget(prop.luid, prop.luidDeviceNodeMask, reading)) return false;
    if (uuid) std::memcpy(uuid, prop.uuid.bytes, sizeof(zero));
    return true;
}
#endif
}

MINI_CUDA_EXPORT int omni_mini_cuda_direct_abi() { return 1; }

MINI_CUDA_EXPORT int omni_mini_cuda_direct_devices() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count >= 0 && count <= 64 ? count : -1;
}

MINI_CUDA_EXPORT int omni_mini_cuda_direct_uuid(int index, char* output) {
    cudaDeviceProp prop{};
    if (!output || index < 0 || cudaGetDeviceProperties(&prop, index) != cudaSuccess ||
            !device_compute_allowed(index) || prop.integrated || prop.major < 6) return 1;
    std::memcpy(output, prop.uuid.bytes, 16);
    return 0;
}

MINI_CUDA_EXPORT int omni_mini_cuda_direct_open(int index, size_t bytes, MiniDirect** output) {
    if (!output || *output || index < 0 || !bytes || bytes > direct_max) return 1;
    MiniDirect* session = new (std::nothrow) MiniDirect{index};
    if (!session) return 1;
    if (cudaSetDevice(index) != cudaSuccess) {
        delete session;
        return 1;
    }
    // Publish cleanup ownership before the first potential device allocation.
    *output = session;
    session->bytes = bytes;
    return cudaMalloc(reinterpret_cast<void**>(&session->arena), bytes) == cudaSuccess ? 0 : 1;
}

#if defined(_WIN32)
MINI_CUDA_EXPORT int omni_mini_cuda_direct_windows_budget(int index, const char* expected_uuid, uint64_t* budget, uint64_t* used) {
    if (budget) *budget = 0;
    if (used) *used = 0;
#if defined(OMNI_MINI_WINDOWS_UNIFIED_CUDA)
    if (!expected_uuid || !budget || !used || budget == used) return 1;
    windows_budget::Reading reading{};
    if (!read_windows_unified(index, expected_uuid, nullptr, reading)) return 1;
    *budget = reading.budget;
    *used = reading.used;
    return 0;
#else
    // CUDA 12.8 sidecars retain the identical export but cannot attest this path.
    (void)index; (void)expected_uuid;
    return 1;
#endif
}
#endif

#if defined(__linux__) || defined(_WIN32)
// A separate ABI keeps the discrete UUID and attach paths unchanged. Never
// infer a shared pool from CUDA unified addressing, NVML, or the host's ISA.
MINI_CUDA_EXPORT int omni_mini_cuda_direct_unified_uuid(int index, char* output) {
#if defined(__linux__)
    cudaDeviceProp prop{};
    if (!output || index < 0 || cudaGetDeviceProperties(&prop, index) != cudaSuccess ||
            !device_compute_allowed(index) || prop.integrated != 1 || prop.major < 6) return 1;
    std::memcpy(output, prop.uuid.bytes, 16);
    return 0;
#elif defined(OMNI_MINI_WINDOWS_UNIFIED_CUDA)
    windows_budget::Reading reading{};
    return output && read_windows_unified(index, nullptr, output, reading) ? 0 : 1;
#else
    (void)index; (void)output;
    return 1;
#endif
}

MINI_CUDA_EXPORT int omni_mini_cuda_direct_open_unified(int index, const char* expected, size_t bytes, MiniDirect** output) {
#if defined(_WIN32) && !defined(OMNI_MINI_WINDOWS_UNIFIED_CUDA)
    (void)index; (void)expected; (void)bytes; (void)output;
    return 1;
#else
    if (!expected || !output || *output || !bytes || bytes > direct_max) return 1;
#if defined(OMNI_MINI_WINDOWS_UNIFIED_CUDA)
    const uint64_t allowance = windows_arm_cold + bytes;
    windows_budget::Reading before{}, current{};
    if (!read_windows_unified(index, expected, nullptr, before) || !windows_budget::has_room(before, allowance)) return 1;
#else
    char actual[16]{};
    if (omni_mini_cuda_direct_unified_uuid(index, actual) || std::memcmp(actual, expected, sizeof(actual))) return 1;
#endif
    auto* session = new (std::nothrow) MiniDirect{index};
    if (!session) return 1;
    // cudaSetDevice can initialize CUDA before cudaMalloc. An unsuccessful
    // call still has its original cleanup owner and both RCC promises.
    *output = session;
    session->bytes = bytes;
    if (cudaSetDevice(index) != cudaSuccess) return 1;
    // Include lazy kernel loading in the measured cold window without a
    // projection launch that could outlive the original admission.
    cudaFuncAttributes loaded{};
    if (cudaFuncGetAttributes(&loaded, scale_inputs) != cudaSuccess ||
            cudaFuncGetAttributes(&loaded, factor_latents) != cudaSuccess ||
            cudaFuncGetAttributes(&loaded, factor_outputs) != cudaSuccess) return 1;
#if defined(OMNI_MINI_WINDOWS_UNIFIED_CUDA)
    if (!read_windows_unified(index, expected, nullptr, current) || !windows_budget::within_growth(before, current, allowance)
            || !windows_budget::has_room(current, bytes)) return 1;
    if (cudaMalloc(reinterpret_cast<void**>(&session->arena), bytes) != cudaSuccess) return 1;
    if (!read_windows_unified(index, expected, nullptr, current)
            || !windows_budget::within_growth(before, current, allowance)) return 1;
    return 0;
#else
    return cudaMalloc(reinterpret_cast<void**>(&session->arena), bytes) == cudaSuccess ? 0 : 1;
#endif
#endif
}
#endif

MINI_CUDA_EXPORT int omni_mini_cuda_direct_project(MiniDirect* session, const uint8_t* host_packed,
    uint64_t packed_bytes, uint32_t m, uint32_t n, uint32_t rank, uint32_t residual, uint32_t batch,
    const double* host_input, uint64_t input_count, double* host_output, uint64_t output_count, uint64_t work_count) {
    omni_mini_cuda::Geometry g{};
    int current = -1;
    if (!session || !session->arena || !host_packed || !host_input || !host_output ||
            cudaGetDevice(&current) != cudaSuccess || current != session->index ||
            !omni_mini_cuda::layout(g, packed_bytes, m, n, rank, residual, batch, input_count, output_count, work_count)) return 1;
    const size_t first = aligned8(packed_bytes), second = first + input_count * sizeof(double),
        third = second + output_count * sizeof(double), end = third + work_count * sizeof(double);
    if (end + sizeof(uint32_t) > session->bytes) return 1;
    const auto raw = session->arena;
    auto incoming = reinterpret_cast<double*>(raw + first), out = reinterpret_cast<double*>(raw + second);
    auto work = reinterpret_cast<double*>(raw + third);
    auto status = reinterpret_cast<uint32_t*>(raw + end);
    const bool uploaded = cudaMemcpy(raw, host_packed, packed_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(incoming, host_input, input_count * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
    const bool attempted = uploaded && omni_mini_cuda_packed_f64_v1(raw, packed_bytes, m, n, rank, residual, batch,
        incoming, input_count, out, output_count, work, work_count, status, nullptr) == 0;
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    if (!attempted) return 1;
    uint32_t bits = 0;
    if (cudaMemcpy(&bits, status, sizeof(bits), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    if (bits) return bits == 2 ? 2 : 1;
    return cudaMemcpy(host_output, out, output_count * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : 1;
}

MINI_CUDA_EXPORT int omni_mini_cuda_direct_close(MiniDirect* session) {
    if (!session) return 0;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != session->index) return 1;
    // The official worker is CPU-only Torch, and this adapter owns its only
    // CUDA context. Reset retires the arena and the cold context together.
    if (cudaDeviceReset() != cudaSuccess) return 1;
    delete session;
    return 0;
}
#endif
