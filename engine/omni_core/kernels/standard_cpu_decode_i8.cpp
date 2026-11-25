#include <arm_neon.h>
#include <cstdint>
#include <cstring>

namespace {

constexpr int64_t MAX_WIDTH = 8192;
static_assert(MAX_WIDTH * 128 * 16 == (1 << 24));

bool disjoint(const void* a, uint64_t as, const void* b, uint64_t bs) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= UINTPTR_MAX - as && y <= UINTPTR_MAX - bs && (x + as <= y || y + bs <= x);
}

inline int8x16_t decode_signs(const uint8_t* bits) {
    uint32_t packed;
    std::memcpy(&packed, bits, sizeof(packed));
    const auto replicated = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(packed)),
        uint8x16_t{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3});
    const auto lanes = vshlq_u8(replicated, int8x16_t{0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6});
    return vsubq_s8(vreinterpretq_s8_u8(vandq_u8(lanes, vdupq_n_u8(3))), vdupq_n_s8(1));
}

template <bool UseStates>
inline int32x4_t accumulate(int32x4_t dest, const int8_t* input, const uint8_t* bits, const uint8_t* states) {
    auto weight = decode_signs(bits);
    if constexpr (UseStates) {
        const auto magnitude = vaddq_u8(vandq_u8(vld1q_u8(states), vdupq_n_u8(15)), vdupq_n_u8(1));
        weight = vmulq_s8(weight, vreinterpretq_s8_u8(magnitude));
    }
    return vdotq_s32(dest, vld1q_s8(input), weight);
}

template <bool UseStates, bool HalfGroup = false>
void forward(const int8_t* input, const uint8_t* signs, const uint8_t* states, int64_t width, int64_t rows, int64_t* output) {
    for (int64_t row = 0; row < rows; ++row) {
        const auto* packed = signs + row * width / 4;
        const auto* state = UseStates ? states + row * width : nullptr;
        // Keep independent lane accumulators until the row boundary, like
        // TensorFold's scalar decode tiles. No unpacked weights are stored.
        auto a = vdupq_n_s32(0), b = a, c = a, d = a;
        const int64_t full = HalfGroup ? width - 32 : width;
        for (int64_t col = 0; col < full; col += 64) {
            a = accumulate<UseStates>(a, input + col, packed + col / 4, UseStates ? state + col : nullptr);
            b = accumulate<UseStates>(b, input + col + 16, packed + col / 4 + 4, UseStates ? state + col + 16 : nullptr);
            c = accumulate<UseStates>(c, input + col + 32, packed + col / 4 + 8, UseStates ? state + col + 32 : nullptr);
            d = accumulate<UseStates>(d, input + col + 48, packed + col / 4 + 12, UseStates ? state + col + 48 : nullptr);
        }
        if constexpr (HalfGroup) {
            // The proved half-group has two complete 16-column vectors.
            // Do not pad or read beyond the original packed row.
            a = accumulate<UseStates>(a, input + full, packed + full / 4, UseStates ? state + full : nullptr);
            b = accumulate<UseStates>(b, input + full + 16, packed + full / 4 + 4, UseStates ? state + full + 16 : nullptr);
        }
        output[row] = static_cast<int64_t>(vaddvq_s32(vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d))));
    }
}

} // namespace

extern "C" __attribute__((visibility("default"))) int omni_standard_cpu_decode_i8(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output) {
    // Half-groups need even rows so each sign-validation load stays within
    // the complete stream: the packed row size is then 8 modulo 16 bytes.
    if (!input || !signs || !output || samples != 1 || width < 64 || width > MAX_WIDTH || (width % 64 && (width % 32 || rows % 2))
        || rows < 1 || rows > 4096) return 10;
    if (!disjoint(output, rows * 8, input, width) || !disjoint(output, rows * 8, signs, rows * width / 4)
        || (states && !disjoint(output, rows * 8, states, rows * width))) return 10;
    // Decline with the destination untouched before any reserved-code write
    // or overlap. This geometry has no padding lanes to validate separately.
    auto reserved = vdupq_n_u8(0);
    for (int64_t i = 0; i < rows * width / 4; i += 16) {
        const auto data = vld1q_u8(signs + i);
        reserved = vorrq_u8(reserved, vandq_u8(data, vshrq_n_u8(data, 1)));
    }
    if (vmaxvq_u8(vandq_u8(reserved, vdupq_n_u8(0x55)))) return 10;
    // Both subtotal trees and the full sum are bounded by 2^24 in magnitude,
    // including activity -128 and strength 16. Widen once to stock int64.
    if (width % 64) {
        if (states) forward<true, true>(input, signs, states, width, rows, output);
        else forward<false, true>(input, signs, nullptr, width, rows, output);
        return 0;
    }
    if (states) forward<true>(input, signs, states, width, rows, output);
    else forward<false>(input, signs, nullptr, width, rows, output);
    return 0;
}
