#include <cstdint>
#include <cmath>
#include <limits>

#if !defined(OMNI_DISABLE_CPU_SIMD) && defined(__aarch64__) && defined(__ARM_NEON) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#include <arm_neon.h>
#if defined(__APPLE__)
#include <cstring>
#endif
#define OMNI_PACKED_ARM_NEON 1
#define OMNI_PACKED_CPU_SIMD 1
#elif !defined(OMNI_DISABLE_CPU_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#include <emmintrin.h>
#define OMNI_PACKED_X86_SSE2 1
#define OMNI_PACKED_CPU_SIMD 1
#endif

#if defined(_WIN32)
#define OMNI_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Four native ternary signs per byte, with independent strength in a byte's
// low nibble. Decode only the current value into a register, never a weight
// matrix. The high nibble is learning resistance, not a forward multiplier.
static inline int weight_at(const uint8_t* signs, const uint8_t* states,
                            int64_t row, int64_t column, int64_t width) {
    const int code = (signs[row * ((width + 3) / 4) + column / 4] >> (2 * (column % 4))) & 3;
    if (code == 3) return 32; // Reserved code, distinct from every valid value.
    const int strength = states ? (states[row * width + column] & 15) + 1 : 1;
    return (code - 1) * strength;
}

// Register tiling changes write order. Use it only for disjoint buffers and
// valid USED sign lanes; otherwise preserve the old partial-output/error and
// alias behavior by falling through to its original loop order.
static bool byte_extent(int64_t count, int64_t width, uintptr_t unit, uintptr_t& bytes) {
    const uintptr_t limit = std::numeric_limits<uintptr_t>::max() / unit;
    if (uint64_t(count) > limit || (count && uint64_t(width) > limit / uint64_t(count))) return false;
    bytes = uintptr_t(count) * uintptr_t(width) * unit;
    return true;
}
static bool disjoint_bytes(const void* left, uintptr_t left_size, const void* right, uintptr_t right_size) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(left), b = reinterpret_cast<uintptr_t>(right);
    const uintptr_t limit = std::numeric_limits<uintptr_t>::max();
    return a <= limit - left_size && b <= limit - right_size
        && (a + left_size <= b || b + right_size <= a);
}
static bool independent_output(const void* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t input_width, int64_t output_width, int64_t width, int64_t rows,
    uintptr_t input_unit, uintptr_t output_unit, const void* output) {
    uintptr_t input_bytes, output_bytes, sign_bytes, state_bytes;
    if (!byte_extent(samples, input_width, input_unit, input_bytes)
        || !byte_extent(samples, output_width, output_unit, output_bytes)
        || !byte_extent(rows, width / 4 + (width % 4 != 0), 1, sign_bytes)
        || !byte_extent(rows, width, 1, state_bytes)) return false;
    return disjoint_bytes(input, input_bytes, output, output_bytes)
        && disjoint_bytes(signs, sign_bytes, output, output_bytes)
        && (!states || disjoint_bytes(states, state_bytes, output, output_bytes));
}
static bool valid_used_signs(const uint8_t* signs, int64_t width, int64_t rows) {
    const int64_t full = width / 4, tail = width % 4, stride = full + (tail != 0);
    for (int64_t row = 0; row < rows; ++row) {
        const uint8_t* packed = signs + row * stride;
        for (int64_t byte = 0; byte < full; ++byte)
            if ((packed[byte] & (packed[byte] >> 1)) & 0x55) return false;
        if (tail && ((packed[full] & (packed[full] >> 1)) & ((1u << (2 * tail)) - 1) & 0x55)) return false;
    }
    return true;
}

#if defined(OMNI_PACKED_ARM_NEON)
#if defined(__APPLE__)
__attribute__((noinline, cold)) static int64_t skip_neutral_batches(const int8_t* input,
    const uint8_t* signs, const uint8_t* states, int64_t samples, int64_t width, int64_t rows, int64_t* output) {
    if (!independent_output(input, signs, states, samples, width, rows, width, rows, 1, 8, output)) return 0;
    const int64_t full = width / 4, tail = width % 4, stride = full + (tail != 0);
    const uint8x16_t neutral = vdupq_n_u8(0x55);
    for (int64_t row = 0; row < rows; ++row) {
        const uint8_t* packed = signs + row * stride;
        int64_t byte = 0;
        for (; full - byte >= 16; byte += 16)
            if (vmaxvq_u8(veorq_u8(vld1q_u8(packed + byte), neutral))) return 0;
        for (; byte < full; ++byte)
            if (packed[byte] != 0x55) return 0;
        if (tail && ((packed[full] ^ 0x55u) & ((1u << (2 * tail)) - 1u))) return 0;
    }
    // The complete used-lane proof above also proves no reserved code. The
    // four-sample integral sums are exactly zero for any strengths/activity.
    const int64_t count = samples - samples % 4;
    std::memset(output, 0, static_cast<size_t>(count * rows) * sizeof(*output));
    return count;
}
#endif

using PackedWeights8 = int8x8_t;
static inline bool weights8_at(const uint8_t* packed_row, const uint8_t* states,
                               int64_t row, int64_t column, int64_t width, PackedWeights8& weight) {
    const uint8_t low = packed_row[column / 4], high = packed_row[column / 4 + 1];
    if (((low & (low >> 1)) | (high & (high >> 1))) & 0x55) return false;
    const uint8x8_t packed = vcreate_u8(uint64_t(low) * UINT64_C(0x0000000001010101)
        | uint64_t(high) * UINT64_C(0x0101010100000000));
    const int8x8_t sign = vsub_s8(vreinterpret_s8_u8(vand_u8(
        vshl_u8(packed, vcreate_s8(UINT64_C(0xfafcfe00fafcfe00))), vdup_n_u8(3))), vdup_n_s8(1));
    const uint8x8_t gain = states
        ? vadd_u8(vand_u8(vld1_u8(states + row * width + column), vdup_n_u8(15)), vdup_n_u8(1))
        : vdup_n_u8(1);
    weight = vmul_s8(sign, vreinterpret_s8_u8(gain));
    return true;
}
static inline int32_t packed_dot8(const int8_t* activity, PackedWeights8 weight) {
    return vaddlvq_s16(vmull_s8(vld1_s8(activity), weight));
}
#elif defined(OMNI_PACKED_X86_SSE2)
// Compile-time codec lookup only, never learned values or a decoded matrix.
struct SignByteLookup {
    uint32_t words[256] = {};
    constexpr SignByteLookup() {
        for (unsigned byte = 0; byte < 256; ++byte)
            for (unsigned lane = 0; lane < 4; ++lane)
                words[byte] |= (uint32_t(int((byte >> (2 * lane)) & 3) - 1) & 255u) << (8 * lane);
    }
};
static constexpr SignByteLookup sign_bytes;
using PackedWeights8 = __m128i;  // Eight signed16 register coefficients.
static inline bool weights8_at(const uint8_t* packed_row, const uint8_t* states,
                               int64_t row, int64_t column, int64_t width, PackedWeights8& weight) {
    const uint8_t low = packed_row[column / 4], high = packed_row[column / 4 + 1];
    if (((low & (low >> 1)) | (high & (high >> 1))) & 0x55) return false;
    const uint64_t bytes = uint64_t(sign_bytes.words[low]) | uint64_t(sign_bytes.words[high]) << 32;
    const __m128i zero = _mm_setzero_si128();
    const __m128i sign8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&bytes));
    const __m128i sign16 = _mm_unpacklo_epi8(sign8, _mm_cmpgt_epi8(zero, sign8));
    __m128i gain16 = _mm_set1_epi16(1);
    if (states) {
        const __m128i state8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(states + row * width + column));
        const __m128i gain8 = _mm_add_epi8(_mm_and_si128(state8, _mm_set1_epi8(15)), _mm_set1_epi8(1));
        gain16 = _mm_unpacklo_epi8(gain8, zero);
    }
    weight = _mm_mullo_epi16(sign16, gain16);
    return true;
}
static inline int32_t packed_dot8(const int8_t* activity, PackedWeights8 weight) {
    const __m128i input8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(activity));
    const __m128i input16 = _mm_unpacklo_epi8(input8, _mm_cmpgt_epi8(_mm_setzero_si128(), input8));
    __m128i sum = _mm_madd_epi16(input16, weight);
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}
#endif

OMNI_EXPORT int omni_packed_kernel_abi() { return 1; }

static int weighted_ternary_forward_i8(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output, bool accelerated) {
    if (samples < 0 || width < 0 || rows < 0 || width > std::numeric_limits<int64_t>::max() / 2048) return 2;
    int64_t sample = 0;
#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
    if (accelerated && samples >= 4 && width >= 8 && rows > 0 && signs[0] == 0x55)
        sample = skip_neutral_batches(input, signs, states, samples, width, rows, output);
#endif
#if defined(OMNI_PACKED_CPU_SIMD)
    // Four independent prompt rows share each register-only weight decode.
    // Each output still accumulates exactly in signed64; no neural state,
    // decoded weight buffer, worker thread or extra heap allocation exists.
    if (accelerated && width >= 8 &&
#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
            samples - sample >= 4 &&
#else
            samples >= 4 &&
#endif
            rows > 0
            && independent_output(input, signs, states, samples, width, rows, width, rows, 1, 8, output)
            && valid_used_signs(signs, width, rows)) for (; samples - sample >= 4; sample += 4) {
        for (int64_t row = 0; row < rows; ++row) {
            const uint8_t* packed_row = signs + row * ((width + 3) / 4);
            int64_t sums[4] = {0, 0, 0, 0};
            int64_t column = 0;
            for (; width - column >= 8; column += 8) {
                PackedWeights8 weight;
                if (!weights8_at(packed_row, states, row, column, width, weight)) return 1;
                for (int k = 0; k < 4; ++k)
                    sums[k] += static_cast<int64_t>(packed_dot8(input + (sample + k) * width + column, weight));
            }
            for (; column < width; ++column) {
                const int weight = weight_at(signs, states, row, column, width);
                if (weight == 32) return 1;
                for (int k = 0; k < 4; ++k)
                    sums[k] += static_cast<int64_t>(input[(sample + k) * width + column]) * weight;
            }
            for (int k = 0; k < 4; ++k) output[(sample + k) * rows + row] = sums[k];
        }
    }
#endif
    for (; sample < samples; ++sample) {
        for (int64_t row = 0; row < rows; ++row) {
            int64_t sum = 0;
            int64_t column = 0;
#if defined(OMNI_PACKED_CPU_SIMD)
            const uint8_t* packed_row = accelerated && width >= 8 ? signs + row * ((width + 3) / 4) : signs;
            for (; accelerated && width - column >= 8; column += 8) {
                PackedWeights8 weight;
                if (!weights8_at(packed_row, states, row, column, width, weight)) return 1;
                // Products fit signed16 and the eight-product sum signed32.
                // Widen before the running sum; neither precision nor weights
                // are changed and there is no decoded learned-weight buffer.
                sum += static_cast<int64_t>(packed_dot8(input + sample * width + column, weight));
            }
#endif
            for (; column < width; ++column) {
                const int weight = weight_at(signs, states, row, column, width);
                if (weight == 32) return 1;
                sum += static_cast<int64_t>(input[sample * width + column]) * weight;
            }
            output[sample * rows + row] = sum;
        }
    }
    return 0;
}

OMNI_EXPORT int omni_weighted_ternary_forward_i8(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output) {
    return weighted_ternary_forward_i8(input, signs, states, samples, width, rows, output, true);
}

OMNI_EXPORT int omni_weighted_ternary_forward_i8_literal(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output) {
    return weighted_ternary_forward_i8(input, signs, states, samples, width, rows, output, false);
}

static int weighted_ternary_input_gradient_f32(
    const float* gradient, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, float* output, bool accelerated) {
    if (samples < 0 || width < 0 || rows < 0) return 2;
    const bool group_columns = accelerated && width >= 4 && samples > 0 && rows > 0
        && independent_output(gradient, signs, states, samples, rows, width, width, rows, 4, 4, output)
        && valid_used_signs(signs, width, rows);
    for (int64_t sample = 0; sample < samples; ++sample) {
        int64_t column = 0;
        // Independent columns share the sign byte and incoming rate. Each
        // double sum retains exactly its original ascending-row expression.
        const int64_t stride = width / 4 + (width % 4 != 0);
        for (; group_columns && width - column >= 4; column += 4) {
            double sums[4] = {0, 0, 0, 0};
            for (int64_t row = 0; row < rows; ++row) {
                const uint8_t codes = signs[row * stride + column / 4];
                if ((codes & (codes >> 1)) & 0x55) return 1;
                const double incoming = static_cast<double>(gradient[sample * rows + row]);
                for (int lane = 0; lane < 4; ++lane) {
                    const int strength = states ? (states[row * width + column + lane] & 15) + 1 : 1;
                    const int weight = (int((codes >> (2 * lane)) & 3) - 1) * strength;
                    sums[lane] += incoming * weight;
                }
            }
            for (int lane = 0; lane < 4; ++lane)
                output[sample * width + column + lane] = static_cast<float>(sums[lane]);
        }
        for (; column < width; ++column) {
            double sum = 0;
            for (int64_t row = 0; row < rows; ++row) {
                const int weight = weight_at(signs, states, row, column, width);
                if (weight == 32) return 1;
                sum += static_cast<double>(gradient[sample * rows + row]) * weight;
            }
            output[sample * width + column] = static_cast<float>(sum);
        }
    }
    return 0;
}

OMNI_EXPORT int omni_weighted_ternary_input_gradient_f32(
    const float* gradient, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, float* output) {
    return weighted_ternary_input_gradient_f32(gradient, signs, states, samples, width, rows, output, true);
}

OMNI_EXPORT int omni_weighted_ternary_input_gradient_f32_literal(
    const float* gradient, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, float* output) {
    return weighted_ternary_input_gradient_f32(gradient, signs, states, samples, width, rows, output, false);
}

// Activity stays floating point: recurrent rates are not quantized to int8.
// Only one sign/gain is decoded in a register. No dense weight tile exists.
template <typename Value>
static int weighted_ternary_forward_float(
    const Value* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, Value* output) {
    if (samples < 0 || width < 0 || rows < 0 || width > std::numeric_limits<int64_t>::max() - 3) return 2;
    const int64_t stride = (width + 3) / 4;
    if ((stride && rows > std::numeric_limits<int64_t>::max() / stride)
        || (width && rows > std::numeric_limits<int64_t>::max() / width)
        || (width && samples > std::numeric_limits<int64_t>::max() / width)
        || (rows && samples > std::numeric_limits<int64_t>::max() / rows)) return 2;
    // Include unused padding lanes in reserved-code validation, matching the
    // old native-router tile reader without expanding the packed bytes.
    for (int64_t offset = 0; offset < rows * stride; ++offset) {
        const uint8_t byte = signs[offset];
        for (int shift = 0; shift < 8; shift += 2)
            if (((byte >> shift) & 3) == 3) return 1;
    }
    for (int64_t sample = 0; sample < samples; ++sample) {
        for (int64_t row = 0; row < rows; ++row) {
            double sum = 0.0;
            for (int64_t column = 0; column < width; ++column) {
                const int weight = weight_at(signs, states, row, column, width);
                sum += static_cast<double>(input[sample * width + column]) * weight;
            }
            output[sample * rows + row] = static_cast<Value>(sum);
        }
    }
    return 0;
}

OMNI_EXPORT int omni_weighted_ternary_forward_f32(
    const float* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, float* output) {
    return weighted_ternary_forward_float(input, signs, states, samples, width, rows, output);
}

OMNI_EXPORT int omni_weighted_ternary_forward_f64(
    const double* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, double* output) {
    return weighted_ternary_forward_float(input, signs, states, samples, width, rows, output);
}

#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
// TensorFold's independent-output serial expert combine (#4894), for Omni's
// existing ordered CPU wave. The products must round before the additions;
// the FMA/tree variants in other TensorFold families are not equivalent.
OMNI_EXPORT int omni_ordered_expert_pair_f32(float* mixed, const float* first, const float* second,
        const float* gates, int64_t batch, int64_t lane, int64_t experts, int64_t left, int64_t right) {
#pragma clang fp contract(off)
    uintptr_t bytes, gate_bytes;
    if (!mixed || !first || !second || !gates || batch <= 0 || lane <= 0 || left < 0 || right <= left || right >= experts
            || !byte_extent(batch, lane, sizeof(float), bytes) || !byte_extent(batch, experts, sizeof(float), gate_bytes)
            || !disjoint_bytes(mixed, bytes, first, bytes) || !disjoint_bytes(mixed, bytes, second, bytes)
            || !disjoint_bytes(mixed, bytes, gates, gate_bytes)) return 1;
    for (int64_t item = 0; item < batch; ++item) {
        const float a = gates[item * experts + left], b = gates[item * experts + right];
        if (!(a >= 0.0f && a <= 1.0f && b >= 0.0f && b <= 1.0f)) return 1;
    }
    // Hand exceptional values back to the original operations before any
    // write: exact NaN payload choice is not an arithmetic invariant.
    const uint32_t inf = 0x7f800000u;
    const auto exponent = vdupq_n_u32(inf);
    int64_t end = 0;
    for (; batch * lane - end >= 4; end += 4) {
        const auto a = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(mixed + end)), exponent);
        const auto b = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(first + end)), exponent);
        const auto c = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(second + end)), exponent);
        if (vmaxvq_u32(vmaxq_u32(vmaxq_u32(a, b), c)) == inf) return 1;
    }
    for (; end < batch * lane; ++end)
        if (!std::isfinite(mixed[end]) || !std::isfinite(first[end]) || !std::isfinite(second[end])) return 1;
    for (int64_t item = 0; item < batch; ++item) {
        const float a = gates[item * experts + left], b = gates[item * experts + right];
        const int64_t start = item * lane;
        int64_t column = 0;
        for (; lane - column >= 4; column += 4) {
            const int64_t at = start + column;
            const auto p = vmulq_n_f32(vld1q_f32(first + at), a);
            const auto q = vmulq_n_f32(vld1q_f32(second + at), b);
            vst1q_f32(mixed + at, vaddq_f32(vaddq_f32(vld1q_f32(mixed + at), p), q));
        }
        for (; column < lane; ++column) {
            const int64_t at = start + column;
            mixed[at] = (mixed[at] + first[at] * a) + second[at] * b;
        }
    }
    return 0;
}
#endif

#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
static inline bool weights16_at(const uint8_t* packed_row, const uint8_t* states,
    int64_t row, int64_t column, int64_t width, int8x16_t& weight) {
    uint32_t packed;
    std::memcpy(&packed, packed_row + column / 4, sizeof(packed));
    if ((packed & (packed >> 1)) & UINT32_C(0x55555555)) return false;
    const uint8x16_t replicated = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(packed)),
        uint8x16_t{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3});
    const int8x16_t sign = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(
        vshlq_u8(replicated, int8x16_t{0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6}),
        vdupq_n_u8(3))), vdupq_n_s8(1));
    const uint8x16_t gain = states
        ? vaddq_u8(vandq_u8(vld1q_u8(states + row * width + column), vdupq_n_u8(15)), vdupq_n_u8(1))
        : vdupq_n_u8(1);
    weight = vmulq_s8(sign, vreinterpretq_s8_u8(gain));
    return true;
}
static inline int32_t packed_dot16(const int8_t* activity, int8x16_t weight) {
    const int8x16_t input = vld1q_s8(activity);
    // Each product is bounded by 2048, and each lane joins just two.
    // Widen the horizontal sum (which can be +32768) before accumulating
    // into the original signed64 row result.
    const int16x8_t low = vmull_s8(vget_low_s8(input), vget_low_s8(weight));
    return vaddlvq_s16(vaddq_s16(low, vmull_high_s8(input, weight)));
}
OMNI_EXPORT int omni_weighted_ternary_forward_i8_wide(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output) {
    if (samples < 0 || width < 0 || rows < 0 || width > std::numeric_limits<int64_t>::max() / 2048) return 2;
    // Preserve the original entry for tiny and potentially neutral groups.
    if (width < 128 || rows == 0 || samples == 0 || (samples >= 4 && signs[0] == 0x55))
        return omni_weighted_ternary_forward_i8(input, signs, states, samples, width, rows, output);
    int64_t sample = 0;
#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
    if (samples >= 4 && width >= 8 && rows > 0 && signs[0] == 0x55)
        sample = skip_neutral_batches(input, signs, states, samples, width, rows, output);
#endif
#if defined(OMNI_PACKED_CPU_SIMD)
    // Four independent prompt rows share each register-only weight decode.
    // Each output still accumulates exactly in signed64; no neural state,
    // decoded weight buffer, worker thread or extra heap allocation exists.
    if (width >= 8 &&
#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
            samples - sample >= 4 &&
#else
            samples >= 4 &&
#endif
            rows > 0
            && independent_output(input, signs, states, samples, width, rows, width, rows, 1, 8, output)
            && valid_used_signs(signs, width, rows)) for (; samples - sample >= 4; sample += 4) {
        for (int64_t row = 0; row < rows; ++row) {
            const uint8_t* packed_row = signs + row * ((width + 3) / 4);
            int64_t sums[4] = {0, 0, 0, 0};
            int64_t column = 0;
#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
            for (; width - column >= 16; column += 16) {
                int8x16_t weight;
                if (!weights16_at(packed_row, states, row, column, width, weight)) return 1;
                for (int k = 0; k < 4; ++k)
                    sums[k] += static_cast<int64_t>(packed_dot16(input + (sample + k) * width + column, weight));
            }
#endif
            for (; width - column >= 8; column += 8) {
                PackedWeights8 weight;
                if (!weights8_at(packed_row, states, row, column, width, weight)) return 1;
                for (int k = 0; k < 4; ++k)
                    sums[k] += static_cast<int64_t>(packed_dot8(input + (sample + k) * width + column, weight));
            }
            for (; column < width; ++column) {
                const int weight = weight_at(signs, states, row, column, width);
                if (weight == 32) return 1;
                for (int k = 0; k < 4; ++k)
                    sums[k] += static_cast<int64_t>(input[(sample + k) * width + column]) * weight;
            }
            for (int k = 0; k < 4; ++k) output[(sample + k) * rows + row] = sums[k];
        }
    }
#endif
    for (; sample < samples; ++sample) {
        for (int64_t row = 0; row < rows; ++row) {
            int64_t sum = 0;
            int64_t column = 0;
#if defined(OMNI_PACKED_CPU_SIMD)
            const uint8_t* packed_row = width >= 8 ? signs + row * ((width + 3) / 4) : signs;
#if defined(OMNI_PACKED_ARM_NEON) && defined(__APPLE__)
            // No writes to this output row occur until the complete dot.
            // A reserved used lane anywhere in this packet therefore
            // leaves the same sample-major prefix as the two old packets.
            for (; width - column >= 16; column += 16) {
                int8x16_t weight;
                if (!weights16_at(packed_row, states, row, column, width, weight)) return 1;
                sum += static_cast<int64_t>(packed_dot16(input + sample * width + column, weight));
            }
#endif
            for (; width - column >= 8; column += 8) {
                PackedWeights8 weight;
                if (!weights8_at(packed_row, states, row, column, width, weight)) return 1;
                // Products fit signed16 and the eight-product sum signed32.
                // Widen before the running sum; neither precision nor weights
                // are changed and there is no decoded learned-weight buffer.
                sum += static_cast<int64_t>(packed_dot8(input + sample * width + column, weight));
            }
#endif
            for (; column < width; ++column) {
                const int weight = weight_at(signs, states, row, column, width);
                if (weight == 32) return 1;
                sum += static_cast<int64_t>(input[sample * width + column]) * weight;
            }
            output[sample * rows + row] = sum;
        }
    }
    return 0;
}
#endif
