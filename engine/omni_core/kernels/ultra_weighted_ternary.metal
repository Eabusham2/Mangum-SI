#include <metal_stdlib>
using namespace metal;

// Ultra-only ABI2 entrypoints. The host validates canonical sign2, strength5
// and resistance4 streams, finite activity and admitted uint32 geometry before
// dispatch. shape = [width, rows, samples]; existing ABI1 shaders are unchanged.
// Each learned value is decoded into a register, never an expanded weight map.
inline uint ultra26_stride(uint width, uint bits) {
    return (width / 8) * bits + ((width % 8) * bits + 7) / 8;
}

inline uint ultra26_code(device const uchar* stream, uint row, uint column,
                         uint width, uint bits) {
    const uint offset = row * ultra26_stride(width, bits) + (column / 8) * bits
                      + ((column % 8) * bits) / 8;
    const uint shift = ((column % 8) * bits) % 8;
    uint value = uint(stream[offset]) >> shift;
    if (shift + bits > 8) value |= uint(stream[offset + 1]) << (8 - shift);
    return value & ((1u << bits) - 1u);
}

inline int ultra26_weight(device const uchar* signs, device const uchar* strengths,
                           uint row, uint column, uint width) {
    return (int(ultra26_code(signs, row, column, width, 2)) - 1)
         * (int(ultra26_code(strengths, row, column, width, 5)) + 1);
}

kernel void ultra26_forward_i8(
    device uint2* output, device const char* activity,
    device const uchar* signs, device const uchar* strengths,
    device const uint* shape,
    uint lane [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 group_size [[threads_per_threadgroup]]) {
    const uint width = shape[0], rows = shape[1], samples = shape[2];
    const uint index = group.x;
    // Required uniform group size also bounds the threadgroup allocation.
    if (group_size.x != 128 || !rows || index >= samples * rows) return;
    const uint sample = index / rows, row = index % rows;
    threadgroup uint2 partial[128];
    uint low = 0, high = 0;
    const uint pack = width >= 512 ? 4 : 1;
    for (uint column = lane * pack; column < width;) {
        int product = 0;
        if (pack == 4 && width - column >= 4) {
            const uint codes = signs[row * ultra26_stride(width, 2) + column / 4];
            const uint offset = row * ultra26_stride(width, 5) + (column / 8) * 5
                              + ((column % 8) * 5) / 8;
            // Four strength5 values occupy three bytes at either bit 0 or 4;
            // a complete four-column group always owns all three bytes.
            const uint gains = (uint(strengths[offset]) | uint(strengths[offset + 1]) << 8
                | uint(strengths[offset + 2]) << 16) >> ((column % 8) * 5 % 8);
            for (uint k = 0; k < 4; ++k)
                product += int(activity[sample * width + column + k]) *
                    (int((codes >> (k * 2)) & 3) - 1) * (int((gains >> (k * 5)) & 31) + 1);
        } else {
            for (uint k = 0; k < min(pack, width - column); ++k)
                product += int(activity[sample * width + column + k])
                    * ultra26_weight(signs, strengths, row, column + k, width);
        }
        const uint previous = low;
        low += uint(product);
        high += product < 0 ? 0xffffffffu : 0u;
        high += uint(low < previous);
        if (width - column <= 128 * pack) break;  // Prevent uint32 wrap at large widths.
        column += 128 * pack;
    }
    partial[lane] = uint2(low, high);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64; stride; stride /= 2) {
        if (lane < stride) {
            const uint2 left = partial[lane], right = partial[lane + stride];
            const uint next_low = left.x + right.x;
            partial[lane] = uint2(next_low, left.y + right.y + uint(next_low < left.x));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Exact two's-complement int64 output without native GPU int64 arithmetic.
    if (lane == 0) output[index] = partial[0];
}

kernel void ultra26_forward_f32(
    device float* output, device const float* activity,
    device const uchar* signs, device const uchar* strengths,
    device const uint* shape, uint index [[thread_position_in_grid]]) {
    const uint width = shape[0], rows = shape[1], samples = shape[2];
    if (!rows || index >= samples * rows) return;
    const uint sample = index / rows, row = index % rows;
    float sum = 0;
    for (uint column = 0; column < width; ++column)
        sum += activity[sample * width + column]
             * float(ultra26_weight(signs, strengths, row, column, width));
    output[index] = sum;
}

kernel void ultra26_input_gradient_f32(
    device float* output, device const float* gradient,
    device const uchar* signs, device const uchar* strengths,
    device const uint* shape, uint index [[thread_position_in_grid]]) {
    const uint width = shape[0], rows = shape[1], samples = shape[2];
    if (!width || index >= samples * width) return;
    const uint sample = index / width, column = index % width;
    float sum = 0;
    for (uint row = 0; row < rows; ++row)
        sum += gradient[sample * rows + row]
             * float(ultra26_weight(signs, strengths, row, column, width));
    output[index] = sum;
}

// Same ascending float operations as ultra26_forward_f32. Only coefficient
// decoding changes: four sign2/strength5 contacts share register loads. No
// floating dot reduction, unrolled/reassociated sum or activity conversion.
kernel void ultra26_forward_f32_grouped(
    device float* output, device const float* activity,
    device const uchar* signs, device const uchar* strengths,
    device const uint* shape, uint index [[thread_position_in_grid]]) {
    const uint width = shape[0], rows = shape[1], samples = shape[2];
    if (!rows || index >= samples * rows) return;
    const uint sample = index / rows, row = index % rows;
    const uint sign_stride = ultra26_stride(width, 2), gain_stride = ultra26_stride(width, 5);
    uint sign_word = 0u, gain_word = 0u, cached_end = 0u;
    float sum = 0;
    for (uint column = 0; column < width; ++column) {
        const uint within = column % 4u;
        if (within == 0u && width - column >= 4u) {
            sign_word = signs[row * sign_stride + column / 4u];
            const uint position = row * gain_stride + (column / 8u) * 5u + ((column % 8u) * 5u) / 8u;
            gain_word = (uint(strengths[position]) | (uint(strengths[position + 1u]) << 8u)
                | (uint(strengths[position + 2u]) << 16u)) >> (((column % 8u) * 5u) % 8u);
            cached_end = column + 4u;
        }
        const int coefficient = column < cached_end
            ? (int((sign_word >> (within * 2u)) & 3u) - 1) * (int((gain_word >> (within * 5u)) & 31u) + 1)
            : ultra26_weight(signs, strengths, row, column, width);
        sum += activity[sample * width + column] * float(coefficient);
    }
    output[index] = sum;
}
