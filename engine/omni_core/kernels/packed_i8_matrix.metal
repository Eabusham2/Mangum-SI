// Exact packed integer projection through FP32 SIMD-group matrix operations.
// MSL 6.8.2 defines float8x8 d = a*b+c; all operands and every intermediate
// integer here are exactly representable. No model value is quantized.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Worst raw (validation-skipped) Ultra coefficient is 2*32=64. Every partial
// absolute sum is <=128*64*1024=2^23, independently of summation order.
constant uint OMNI_MATRIX_K = 64;
constant uint OMNI_INTEGER_CHUNK = 1024;

inline uint omni_read5(const device uchar* bytes, uint row, uint column, uint width) {
    const uint stride = (width * 5u + 7u) / 8u;
    const uint bit = column * 5u, offset = bit / 8u, shift = bit % 8u;
    uint value = uint(bytes[row * stride + offset]);
    if (shift > 3u) value |= uint(bytes[row * stride + offset + 1u]) << 8u;
    return (value >> shift) & 31u;
}

inline int omni_coefficient(const device uchar* signs, const device uchar* strengths,
                            uint row, uint column, uint width, uint codec, uint has_strengths) {
    const uint stride = (width + 3u) / 4u;
    const int sign = int((uint(signs[row * stride + column / 4u]) >> ((column % 4u) * 2u)) & 3u) - 1;
    const int strength = codec == 1u ? int(omni_read5(strengths, row, column, width) + 1u)
        : has_strengths ? int((strengths[row * width + column] & 15u) + 1u) : 1;
    return sign * strength;
}

inline void omni_add_signed(thread uint2& total, int value) {
    const uint low = total.x + as_type<uint>(value);
    total.y += (value < 0 ? 0xffffffffu : 0u) + uint(low < total.x);
    total.x = low;
}

inline void omni_integer_matrix_body(device uint2* output, const device char* activity,
                                     const device uchar* signs, const device uchar* strengths,
                                     uint width, uint rows, uint samples, uint codec, uint has_strengths,
                                     threadgroup float* left, threadgroup float* right, threadgroup float* partial,
                                     uint lane, uint thread_index, uint simdgroup, uint block_samples, uint block_threads, uint3 group) {
    uint2 totals[2] = {uint2(0u), uint2(0u)};
    const uint first_row = group.x * 8u, first_sample = group.y * block_samples;

    for (uint chunk = 0; chunk < width; chunk += OMNI_INTEGER_CHUNK) {
        simdgroup_float8x8 accumulated(0.0f);
        const uint chunk_end = min(width, chunk + OMNI_INTEGER_CHUNK);
        for (uint start = chunk; start < chunk_end; start += OMNI_MATRIX_K) {
            for (uint index = thread_index; index < block_samples * OMNI_MATRIX_K; index += block_threads) {
                const uint sample = first_sample + index / OMNI_MATRIX_K;
                const uint column = start + index % OMNI_MATRIX_K;
                left[index] = sample < samples && column < chunk_end
                    ? float(activity[sample * width + column]) : 0.0f;
            }
            for (uint index = thread_index; index < OMNI_MATRIX_K * 8u; index += block_threads) {
                const uint target = first_row + index % 8u;
                const uint inner = start + index / 8u;
                right[index] = target < rows && inner < chunk_end
                    ? float(omni_coefficient(signs, strengths, target, inner, width, codec, has_strengths)) : 0.0f;
            }
            if (block_samples == 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
            else threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint inner = 0; inner < OMNI_MATRIX_K; inner += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, left + simdgroup * 8u * OMNI_MATRIX_K + inner, OMNI_MATRIX_K);
                simdgroup_load(b, right + inner * 8u, 8u);
                simdgroup_multiply_accumulate(accumulated, a, b, accumulated);
            }
            if (block_samples == 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
            else threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(accumulated, partial + simdgroup * 64u, 8u);
        if (block_samples == 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint item = 0; item < 2u; ++item) omni_add_signed(totals[item], int(partial[simdgroup * 64u + lane + item * 32u]));
        if (block_samples == 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint item = 0; item < 2u; ++item) {
        const uint index = lane + item * 32u;
        const uint sample = first_sample + simdgroup * 8u + index / 8u, row = first_row + index % 8u;
        if (sample < samples && row < rows) output[sample * rows + row] = totals[item];
    }
}

kernel void omni_packed_i8_matrix(device uint2* output [[buffer(0)]],
                                  const device char* activity [[buffer(1)]],
                                  const device uchar* signs [[buffer(2)]],
                                  const device uchar* strengths [[buffer(3)]],
                                  constant uint& width [[buffer(4)]], constant uint& rows [[buffer(5)]],
                                  constant uint& samples [[buffer(6)]], constant uint& codec [[buffer(7)]],
                                  constant uint& has_strengths [[buffer(8)]],
                                  uint lane [[thread_index_in_simdgroup]], uint thread_index [[thread_index_in_threadgroup]],
                                  uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float left[8 * OMNI_MATRIX_K], right[OMNI_MATRIX_K * 8], partial[64];
    omni_integer_matrix_body(output, activity, signs, strengths, width, rows, samples, codec, has_strengths,
        left, right, partial, lane, thread_index, 0u, 8u, 32u, group);
}

// Four sample tiles share one decoded weight tile; no extra persistent buffer.
kernel void omni_packed_i8_matrix32(device uint2* output [[buffer(0)]],
                                    const device char* activity [[buffer(1)]],
                                    const device uchar* signs [[buffer(2)]],
                                    const device uchar* strengths [[buffer(3)]],
                                    constant uint& width [[buffer(4)]], constant uint& rows [[buffer(5)]],
                                    constant uint& samples [[buffer(6)]], constant uint& codec [[buffer(7)]],
                                    constant uint& has_strengths [[buffer(8)]],
                                    uint lane [[thread_index_in_simdgroup]], uint thread_index [[thread_index_in_threadgroup]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float left[32 * OMNI_MATRIX_K], right[OMNI_MATRIX_K * 8], partial[256];
    omni_integer_matrix_body(output, activity, signs, strengths, width, rows, samples, codec, has_strengths,
        left, right, partial, lane, thread_index, simdgroup, 32u, 128u, group);
}
