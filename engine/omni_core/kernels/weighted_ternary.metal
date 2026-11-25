#include <metal_stdlib>
using namespace metal;

inline int packed_weight(device const uchar* signs, device const uchar* states,
                         uint row, uint column, uint width, uint has_state) {
    const uint code = (signs[row * ((width + 3) / 4) + column / 4] >> (2 * (column % 4))) & 3;
    const int strength = has_state ? int(states[row * width + column] & 15) + 1 : 1;
    return (int(code) - 1) * strength;
}

inline void packed_forward_i8_row(
    device uint2* output, device const char* activity,
    device const uchar* signs, device const uchar* states,
    const uint width, const uint rows, const uint has_state,
    uint lane, uint3 group, uint3 group_size, threadgroup uint2* partial) {
    const uint index = group.x;
    const uint sample = index / rows, row = index % rows;
    uint low = 0, high = 0;
    // Decode a sign byte once for four adjacent products on wide rows. Their
    // signed sum fits int32 (4 * 128 * 16), then joins the same exact int64
    // limb accumulator. Narrow rows keep all lanes busy on the old schedule.
    const uint pack = width >= 1024 ? 4 : 1;
    for (uint column = lane * pack; column < width;) {
        int product = 0;
        if (pack == 4 && width - column >= 4) {
            const uint codes = signs[row * ((width + 3) / 4) + column / 4];
            for (uint k = 0; k < 4; ++k) {
                const int strength = has_state ? int(states[row * width + column + k] & 15) + 1 : 1;
                product += int(activity[sample * width + column + k]) *
                    (int((codes >> (k * 2)) & 3) - 1) * strength;
            }
        } else {
            for (uint k = 0; k < min(pack, width - column); ++k)
                product += int(activity[sample * width + column + k]) *
                    packed_weight(signs, states, row, column + k, width, has_state);
        }
        const uint previous = low;
        low += uint(product);
        high += product < 0 ? 0xffffffffu : 0u;
        high += low < previous ? 1u : 0u;
        if (width - column <= group_size.x * pack) break;
        column += group_size.x * pack;
    }
    partial[lane] = uint2(low, high);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = group_size.x / 2; stride; stride /= 2) {
        if (lane < stride) {
            const uint2 left = partial[lane], right = partial[lane + stride];
            const uint next_low = left.x + right.x;
            partial[lane] = uint2(next_low, left.y + right.y + uint(next_low < left.x));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Exact two's-complement int64 without requiring native GPU int64 math.
    if (lane == 0) output[index] = partial[0];
}

kernel void packed_forward_i8(
    device uint2* output, device const char* activity,
    device const uchar* signs, device const uchar* states, device const uint* shape,
    uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    uint3 size [[threads_per_threadgroup]]) {
    threadgroup uint2 partial[128];
    packed_forward_i8_row(output, activity, signs, states, shape[0], shape[1], shape[2], lane, group, size, partial);
}

// Baseline dispatch decodes one column per lane step even for wide rows.
kernel void packed_forward_i8_literal(
    device uint2* output, device const char* activity,
    device const uchar* signs, device const uchar* states, device const uint* shape,
    uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    uint3 size [[threads_per_threadgroup]]) {
    const uint width = shape[0], rows = shape[1];
    const uint index = group.x;
    const uint sample = index / rows, row = index % rows;
    threadgroup uint2 partial[128];
    uint low = 0, high = 0;
    for (uint column = lane; column < width;) {
        const int product = int(activity[sample * width + column]) *
            packed_weight(signs, states, row, column, width, shape[2]);
        const uint previous = low;
        low += uint(product);
        high += product < 0 ? 0xffffffffu : 0u;
        high += low < previous ? 1u : 0u;
        if (width - column <= size.x) break;  // Prevent uint32 wrap.
        column += size.x;
    }
    partial[lane] = uint2(low, high);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = size.x / 2; stride; stride /= 2) {
        if (lane < stride) {
            const uint2 left = partial[lane], right = partial[lane + stride];
            const uint next_low = left.x + right.x;
            partial[lane] = uint2(next_low, left.y + right.y + uint(next_low < left.x));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) output[index] = partial[0];
}

// Inline launch constants remove a blocking CPU->MPS descriptor copy. All
// original packed arithmetic, signed64 limbs and per-block order are shared.
kernel void packed_i8_inline_shape(
    device uint2* output, device const char* activity,
    device const uchar* signs, device const uchar* states, constant const uint* shape,
    uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    uint3 size [[threads_per_threadgroup]]) {
    threadgroup uint2 partial[128];
    packed_forward_i8_row(output, activity, signs, states, shape[0], shape[1], shape[2], lane, group, size, partial);
}

// The qualified single-sample path gives each SIMD group one output row.
// Keep the original codes, strength nibbles and int64 destination layout.
inline int standard_signed_four(device const char4* activity, device const uchar* signs,
                                device const uchar4* states, uint at, uint idx, bool use_strength) {
    const int4 x = int4(activity[at]);
    const uint c = signs[idx];
    const int4 sign = int4((uint4(c) >> uint4(0, 2, 4, 6)) & uint4(3)) - 1;
    const int4 strength = use_strength ? int4(states[idx] & uchar4(15)) + 1 : int4(1);
    const int4 p = x * sign * strength;
    return p.x + p.y + p.z + p.w;
}

kernel void packed_decode_simdquad4(device uint2* output, device const char4* activity,
                                   device const uchar* signs, device const uchar4* states,
                                   device const uint* shape,
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint3 group [[threadgroup_position_in_grid]]) {
    const uint width = shape[0], rows = shape[1];
    const uint row = group.x * 4 + simd;
    if (row >= rows) return;
    const uint packs = width / 4, offset = row * packs;
    int acc = 0;
    for (uint base = lane; base < packs; base += 32)
        acc += standard_signed_four(activity, signs, states, base, offset + base, shape[2] != 0);
    // The admitted widths are <=4096: every partial is bounded by
    // 4096 * 128 * 2 * 16 == 2^24, even for the raw reserved code 3.
    const int total = simd_sum(acc);
    if (lane == 0) output[row] = uint2(uint(total), total < 0 ? 0xffffffffu : 0u);
}

kernel void packed_input_gradient_f32(
    device float* output, device const float* gradient,
    device const uchar* signs, device const uchar* states,
    device const uint* shape, uint index [[thread_position_in_grid]]) {
    const uint width = shape[0], rows = shape[1];
    const uint sample = index / width, column = index % width;
    float sum = 0;
    for (uint row = 0; row < rows; ++row) {
        sum += gradient[sample * rows + row] *
            float(packed_weight(signs, states, row, column, width, shape[2]));
    }
    output[index] = sum;
}

kernel void packed_forward_f32(
    device float* output, device const float* activity,
    device const uchar* signs, device const uchar* states,
    device const uint* shape, uint index [[thread_position_in_grid]]) {
    const uint width = shape[0], rows = shape[1];
    const uint sample = index / rows, row = index % rows;
    float sum = 0;
    // Fixed ascending-column accumulation; activity remains an arbitrary
    // floating rate, while each packed sign and integer gain stays a register.
    for (uint column = 0; column < width; ++column) {
        sum += activity[sample * width + column] *
            float(packed_weight(signs, states, row, column, width, shape[2]));
    }
    output[index] = sum;
}
