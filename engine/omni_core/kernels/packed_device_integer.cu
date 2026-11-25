// Direct packed integer kernel for CUDA and HIP. Fixed packed tiles:
// https://github.com/ashhart/TensorFold/blob/main/zig/kernels/cuda/qmm_group.cu
// Subgroup butterfly adapted from CUDA common/reduce.cuh and HIP ops/norms.hpp.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define OMNI_DEVICE_BACKEND 2
#define OMNI_DEVICE_STREAM hipStream_t
#define OMNI_DEVICE_LAUNCH_ERROR() hipGetLastError()
#define OMNI_DEVICE_SUCCESS hipSuccess
#else
#include <cuda_runtime.h>
#include <new>
#define OMNI_DEVICE_BACKEND 1
#define OMNI_DEVICE_STREAM cudaStream_t
#define OMNI_DEVICE_LAUNCH_ERROR() cudaGetLastError()
#define OMNI_DEVICE_SUCCESS cudaSuccess
#endif

#include "packed_device_integer.h"

#if defined(_WIN32)
#define OMNI_DEVICE_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_DEVICE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
__device__ __forceinline__ int32_t subgroup_sum(int32_t value) {
    using namespace omni_packed_device;
    // Every lane participates, including lanes past a partial column tile.
    // HIP's explicit width also splits a 64-lane wave into two groups of 32.
#pragma unroll
    for (int delta = subgroup_threads / 2; delta > 0; delta >>= 1) {
#if defined(__HIPCC__)
        value += __shfl_xor(value, delta, subgroup_threads);
#else
        value += __shfl_xor_sync(0xffffffffu, value, delta, subgroup_threads);
#endif
    }
    return value;
}

template <bool Indirect = false>
__global__ void standard_i8_tile(const int8_t* input, const uint8_t* signs, const uint8_t* states,
        int64_t width, int64_t rows, int64_t sample_first, int64_t row_first, int64_t column_first,
        int64_t rows_here, int64_t columns_here, int64_t* output, int32_t* error,
        const omni_packed_device::SmallDecodeBank* bank) {
    using namespace omni_packed_device;
    if constexpr (Indirect) graph_offsets(bank->ordinal, width, row_first, column_first);
    const int64_t sample = sample_first + int64_t(blockIdx.x) / rows_here;
    const int64_t row = row_first + int64_t(blockIdx.x) % rows_here;
    if constexpr (Indirect) {
        input = reinterpret_cast<const int8_t*>(bank->input[sample]);
        output = reinterpret_cast<int64_t*>(bank->output[sample]);
    }
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    // TensorFold deepseek_v41/l2pf.cu's line hint, restricted to the next
    // fully owned strength line in this launch's existing column tile.
    // The subview may start unaligned, and a short tail need not own a line.
    constexpr uintptr_t line_bytes = 128;
    static_assert(column_tile - threads == line_bytes);
    if (states && columns_here == column_tile && threadIdx.x == 0) {
        const uint8_t* next = states + row * width + column_first + threads;
        if ((reinterpret_cast<uintptr_t>(next) & (line_bytes - 1)) == 0)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(next));
    }
#endif
    int32_t sum = 0;
    for (int64_t lane = threadIdx.x; lane < columns_here; lane += threads) {
        const int64_t column = column_first + lane;
        const int weight = standard_weight(signs, states, width, row, column);
        if (weight == 32) atomicOr(reinterpret_cast<unsigned*>(error), 1u);
        else sum += int32_t(input[(Indirect ? 0 : sample * width) + column]) * weight;
    }
    // All subgroup/block sums cover disjoint products. The header checks
    // the signed-32 tile bound; only the cross-tile sum needs signed 64 bits.
    __shared__ int32_t partial[subgroups];
    sum = subgroup_sum(sum);
    if (threadIdx.x % subgroup_threads == 0) partial[threadIdx.x / subgroup_threads] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int64_t tile_sum = 0;
#pragma unroll
        for (int group = 0; group < subgroups; ++group) tile_sum += partial[group];
        const int64_t at = (Indirect ? 0 : sample * rows) + row;
        output[at] = column_first == 0 ? tile_sum : output[at] + tile_sum;
    }
}

#if !defined(__HIPCC__)
template <bool Replay = false>
__global__ void standard_i8_aligned_stage(const int8_t* input, const uint8_t* signs, const uint8_t* states,
        int64_t width, int64_t rows, int64_t sample_first, int64_t row_first, int64_t column_first,
        int64_t rows_here, int64_t* output, int32_t* error, const int32_t* ordinal) {
    using namespace omni_packed_device;
    static_assert(cuda_sample_tile % subgroups == 0 && column_tile % 128 == 0);
    if constexpr (Replay) graph_offsets(*ordinal, width, row_first, column_first);
    // TensorFold affine_prefill.cu's aligned shared operand stage, using
    // exact decoded Standard16 int8 coefficients instead of affine weights.
    alignas(128) __shared__ int8_t weights[column_tile];
    const int64_t row = row_first + int64_t(blockIdx.x) % rows_here;
    const int64_t sample = sample_first + int64_t(blockIdx.x) / rows_here * subgroups
        + threadIdx.x / subgroup_threads;
    for (int offset = threadIdx.x; offset < column_tile; offset += threads) {
        const int weight = standard_weight(signs, states, width, row, column_first + offset);
        if (weight == 32) atomicOr(reinterpret_cast<unsigned*>(error), 1u);
        weights[offset] = static_cast<int8_t>(weight == 32 ? 0 : weight);
    }
    __syncthreads();
    const int lane = threadIdx.x % subgroup_threads;
    int32_t sum = 0;
    for (int offset = lane; offset < column_tile; offset += subgroup_threads)
        sum += int32_t(input[sample * width + column_first + offset]) * int32_t(weights[offset]);
    sum = subgroup_sum(sum);
    if (lane == 0) {
        const int64_t at = sample * rows + row;
        output[at] = column_first == 0 ? int64_t(sum) : output[at] + int64_t(sum);
    }
}

__global__ void advance_projection_tile(int32_t* ordinal) { ++*ordinal; }

__global__ void stage_small_decode_rows(omni_packed_device::SmallDecodeBank* bank, const int8_t* input,
        int64_t* output, int64_t samples, int64_t width, int64_t rows) {
    const int64_t sample = threadIdx.x;
    if (sample < samples) {
        bank->input[sample] = reinterpret_cast<uint64_t>(input + sample * width);
        bank->output[sample] = reinterpret_cast<uint64_t>(output + sample * rows);
    }
}

struct ProjectionGraph {
    cudaStream_t capture = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStream_t owner_stream = nullptr;
    int32_t* small_host_status = nullptr;
    int64_t replays = 0;
};

int capture_status(cudaError_t error) {
    if (error == cudaSuccess) return 0;
    if (error == cudaErrorMemoryAllocation || error == cudaErrorNotSupported
            || error == cudaErrorStreamCaptureUnsupported || error == cudaErrorStreamCaptureInvalidated
            || error == cudaErrorStreamCaptureImplicit) return 4;
    return 3; // Never downgrade a prior asynchronous device fault to fallback.
}
#endif
} // namespace

OMNI_DEVICE_EXPORT int omni_packed_device_integer_abi() { return 1; }
OMNI_DEVICE_EXPORT int omni_packed_device_integer_backend() { return OMNI_DEVICE_BACKEND; }

// Status1 dimensions,2 required pointer,3 launch failure. The caller's device
// error word records reserved learned codes. This function allocates no memory
// and uses the caller's current stream, never a global/private default stream.
OMNI_DEVICE_EXPORT int omni_packed_device_integer_tile(
        const int8_t* input, const uint8_t* signs, const uint8_t* states,
        int64_t samples, int64_t width, int64_t rows,
        int64_t sample_first, int64_t row_first, int64_t column_first,
        int64_t samples_here, int64_t rows_here, int64_t columns_here,
        int64_t* output, int32_t* error, void* stream_pointer) {
    using namespace omni_packed_device;
    // Group sample work in one launch, as in TensorFold qmm_group.cu; each
    // block still owns the exact same independent sample/output-row sum.
    constexpr int64_t launch_samples = OMNI_DEVICE_BACKEND == 1 ? cuda_sample_tile : sample_tile;
    if (!geometry<launch_samples>(samples, width, rows, sample_first, row_first, column_first,
                  samples_here, rows_here, columns_here)) return 1;
    if (!input || !signs || !output || !error) return 2;
    const auto stream = reinterpret_cast<OMNI_DEVICE_STREAM>(stream_pointer);
    const unsigned blocks = static_cast<unsigned>(samples_here * rows_here);
#if defined(__HIPCC__)
    hipLaunchKernelGGL(standard_i8_tile<false>, dim3(blocks), dim3(threads), 0, stream,
        input, signs, states, width, rows, sample_first, row_first, column_first,
        rows_here, columns_here, output, error, nullptr);
#else
    if (states && samples_here == cuda_sample_tile && columns_here == column_tile) {
        standard_i8_aligned_stage<false><<<blocks / subgroups, threads, 0, stream>>>(input, signs, states, width, rows,
            sample_first, row_first, column_first, rows_here, output, error, nullptr);
    } else {
        standard_i8_tile<false><<<blocks, threads, 0, stream>>>(input, signs, states, width, rows,
            sample_first, row_first, column_first, rows_here, columns_here, output, error, nullptr);
    }
#endif
    return OMNI_DEVICE_LAUNCH_ERROR() == OMNI_DEVICE_SUCCESS ? 0 : 3;
}

#if !defined(__HIPCC__)
// TensorFold flashnext/cuda_round_graph.zig's capture-once/replay pattern:
// https://github.com/ashhart/TensorFold/blob/main/zig/src/families/flashnext/cuda_round_graph.zig
// Each replay is exactly one original row/column tile. Stable device operands,
// output, status and ordinal belong to the caller's already admitted window.
OMNI_DEVICE_EXPORT int omni_packed_cuda_graph_create(const int8_t* input, const uint8_t* signs,
        const uint8_t* states, int64_t samples, int64_t width, int64_t rows,
        int64_t* output, int32_t* status, void* owner_stream, void** owner) {
    using namespace omni_packed_device;
    if (!owner || *owner || !input || !signs || !states || !output || !status) return 2;
    const int64_t count = graph_tiles(samples, width, rows);
    if (!count) return 1;
    auto* lane = new(std::nothrow) ProjectionGraph;
    if (!lane) return 4;
    *owner = lane; // Publish cleanup custody before acquiring any CUDA handle.
    lane->owner_stream = reinterpret_cast<cudaStream_t>(owner_stream);
    lane->replays = count;
    // The caller can use the legacy/default stream, where capture is not legal.
    // No work executes on this non-blocking capture stream. Replay uses the
    // original stream, after its uploads and initialization, without a copy.
    int code = capture_status(cudaStreamCreateWithFlags(&lane->capture, cudaStreamNonBlocking));
    if (code) return code;
    code = capture_status(cudaStreamBeginCapture(lane->capture, cudaStreamCaptureModeThreadLocal));
    if (code) return code;
    for (int64_t sample = 0; sample < samples; sample += cuda_sample_tile)
        standard_i8_aligned_stage<true><<<cuda_sample_tile * row_tile / subgroups, threads, 0, lane->capture>>>(
            input, signs, states, width, rows, sample, 0, 0, row_tile, output, status, status + 1);
    advance_projection_tile<<<1, 1, 0, lane->capture>>>(status + 1);
    const auto last = cudaGetLastError();
    const auto ended = cudaStreamEndCapture(lane->capture, &lane->graph);
    const int last_code = capture_status(last), end_code = capture_status(ended);
    if (last_code == 3 || end_code == 3) return 3;
    if (last_code || end_code || !lane->graph) return 4;
    return capture_status(cudaGraphInstantiateWithFlags(&lane->exec, lane->graph, 0));
}

// TensorFold deepseek_v41/batch_graph.zig's fixed device row-table pattern.
// Here the input/output are already on CUDA, so stage the lane addresses by a
// device kernel instead of uploading host-built metadata. The pinned house-
// keeping word is touched only by replay and read after its actual fence.
OMNI_DEVICE_EXPORT int omni_packed_cuda_small_graph_create(const int8_t* input, const uint8_t* signs,
        const uint8_t* states, int64_t samples, int64_t width, int64_t rows,
        int64_t* output, omni_packed_device::SmallDecodeBank* bank, void* owner_stream, void** owner) {
    using namespace omni_packed_device;
    if (!owner || *owner || !input || !signs || !output || !bank) return 2;
    const int64_t count = small_graph_tiles(samples, width, rows);
    if (!count) return 1;
    auto* lane = new(std::nothrow) ProjectionGraph;
    if (!lane) return 4;
    *owner = lane;
    lane->owner_stream = reinterpret_cast<cudaStream_t>(owner_stream);
    lane->replays = count;
    void* pinned = nullptr;
    int code = capture_status(cudaHostAlloc(&pinned, sizeof(int32_t), cudaHostAllocDefault));
    lane->small_host_status = static_cast<int32_t*>(pinned);
    if (code) return code;
    code = capture_status(cudaStreamCreateWithFlags(&lane->capture, cudaStreamNonBlocking));
    if (code) return code;
    code = capture_status(cudaStreamBeginCapture(lane->capture, cudaStreamCaptureModeThreadLocal));
    if (code) return code;
    auto* status = reinterpret_cast<int32_t*>(bank);
    standard_i8_tile<true><<<samples * row_tile, threads, 0, lane->capture>>>(nullptr, signs, states,
        width, rows, 0, 0, 0, row_tile, column_tile, nullptr, status, bank);
    advance_projection_tile<<<1, 1, 0, lane->capture>>>(status + 1);
    const auto last = cudaGetLastError();
    const auto copied = last == cudaSuccess ? cudaMemcpyAsync(lane->small_host_status, status,
        sizeof(int32_t), cudaMemcpyDeviceToHost, lane->capture) : last;
    const auto ended = cudaStreamEndCapture(lane->capture, &lane->graph);
    const int copy_code = capture_status(copied), end_code = capture_status(ended);
    if (copy_code == 3 || end_code == 3) return 3;
    if (copy_code || end_code || !lane->graph) return 4;
    code = capture_status(cudaGraphInstantiateWithFlags(&lane->exec, lane->graph, 0));
    if (code) return code;
    stage_small_decode_rows<<<1, cuda_sample_tile, 0, lane->owner_stream>>>(bank, input, output, samples, width, rows);
    // A stage submission, even a failed one, is not optional/fallback work.
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

OMNI_DEVICE_EXPORT int omni_packed_cuda_graph_replay(void* owner, void* stream_pointer) {
    auto* lane = static_cast<ProjectionGraph*>(owner);
    const auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
    if (!lane || !lane->exec || !lane->replays || stream != lane->owner_stream) return 2;
    if (cudaGraphLaunch(lane->exec, stream) != cudaSuccess) return 3;
    --lane->replays;
    if (lane->small_host_status) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) return 3;
        if (*lane->small_host_status) return 5;
    }
    return 0;
}

OMNI_DEVICE_EXPORT int omni_packed_cuda_graph_destroy(void* owner) {
    auto* lane = static_cast<ProjectionGraph*>(owner);
    if (!lane) return 0;
    // Only called when no replay was issued or after the caller's real fence.
    // Retain partially retired handles for a retry if destruction is refused.
    if (lane->exec) {
        if (cudaGraphExecDestroy(lane->exec) != cudaSuccess) return 3;
        lane->exec = nullptr;
    }
    if (lane->graph) {
        if (cudaGraphDestroy(lane->graph) != cudaSuccess) return 3;
        lane->graph = nullptr;
    }
    if (lane->capture) {
        if (cudaStreamDestroy(lane->capture) != cudaSuccess) return 3;
        lane->capture = nullptr;
    }
    if (lane->small_host_status) {
        if (cudaFreeHost(lane->small_host_status) != cudaSuccess) return 3;
        lane->small_host_status = nullptr;
    }
    delete lane;
    return 0;
}
#endif
