#include <arm_neon.h>
#include <atomic>
#include <cstdint>
#include <limits>

#if !defined(__APPLE__) || !defined(__aarch64__)
#error "The exact Standard SwiGLU sidecar requires Apple arm64"
#endif

#define OMNI_EXPORT extern "C" __attribute__((visibility("default")))

namespace {
constexpr int64_t tile_rows = 64, max_samples = 16;
using Exp4 = float32x4_t (*)(float32x4_t);
using Stock = int (*)(const int8_t*, const uint8_t*, const uint8_t*, int64_t, int64_t, int64_t, int64_t*);
static_assert(std::atomic<Stock>::is_always_lock_free);
std::atomic<Stock> stock{nullptr};

bool disjoint(const void* left, uintptr_t left_size, const void* right, uintptr_t right_size) {
    const auto a = reinterpret_cast<uintptr_t>(left), b = reinterpret_cast<uintptr_t>(right);
    constexpr uintptr_t limit = std::numeric_limits<uintptr_t>::max();
    return a <= limit - left_size && b <= limit - right_size && (a + left_size <= b || b + right_size <= a);
}

bool valid_signs(const uint8_t* signs, int64_t width, int64_t rows) {
    const int64_t full = width / 4, tail = width % 4, stride = full + (tail != 0);
    const uint8x16_t used = vdupq_n_u8(0x55);
    // A complete row never includes its neighbor's partially used padding.
    // When aligned, validate one contiguous span instead.
    for (int64_t j = 0; j < (tail ? rows : 1); ++j) {
        const uint8_t* row = signs + j * stride;
        const int64_t bytes = tail ? full : rows * full;
        int64_t i = 0;
        for (; bytes - i >= 16; i += 16) {
            const auto codes = vld1q_u8(row + i);
            if (vmaxvq_u8(vandq_u8(vandq_u8(codes, vshrq_n_u8(codes, 1)), used))) return false;
        }
        for (; i < bytes; ++i) if ((row[i] & (row[i] >> 1)) & 0x55) return false;
        if (tail && ((row[full] & (row[full] >> 1)) & ((1u << (2 * tail)) - 1) & 0x55)) return false;
    }
    return true;
}

float32x4_t as_f32(const int64_t* sums) {
    // Width < 4096 at <=2048 per product gives |sum| < 2^23. The intermediate
    // narrowing is exact before the original signed64 -> FP32 boundary.
    return vcvtq_f32_s32(vcombine_s32(vmovn_s64(vld1q_s64(sums)), vmovn_s64(vld1q_s64(sums + 2))));
}

float32x4_t mul(float32x4_t left, float32x4_t right) {
    // Disallow compiler contraction or commuting distinct NaN payloads.
    float32x4_t result;
    __asm__("fmul %0.4s, %1.4s, %2.4s" : "=w"(result) : "w"(left), "w"(right));
    return result;
}

float32x4_t add(float32x4_t left, float32x4_t right) {
    float32x4_t result;
    __asm__("fadd %0.4s, %1.4s, %2.4s" : "=w"(result) : "w"(left), "w"(right));
    return result;
}

bool default_fpcr() {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr == 0;
}
} // namespace

OMNI_EXPORT int omni_standard_cpu_swiglu_abi() { return 1; }

OMNI_EXPORT int omni_standard_cpu_swiglu_bind_i8(Stock operation) {
    if (!operation) return 2;
    Stock empty = nullptr;
    return stock.compare_exchange_strong(empty, operation, std::memory_order_release, std::memory_order_relaxed)
        || empty == operation ? 0 : 2;
}

// Same 64-row integer operations, called via the authenticated original
// ABI1 symbol. Emit the exact public FP32 up tensor without materializing
// int64 cat/scale intermediates. SiLU stays after the real up observer.
// 1 = reserved used code, 2 = invalid extent/binding/alias, 3 = FPCR fallback.
// With immutable pinned inputs all rejections precede any change to raw_up.
OMNI_EXPORT int omni_weighted_ternary_forward_swiglu_up_f32(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    const float* scale, const float* weight_scale, const float* bias,
    float* raw_up, int64_t samples, int64_t width, int64_t hidden) {
    const Stock ordinary = stock.load(std::memory_order_acquire);
    if (!ordinary || !input || !signs || !scale || !weight_scale || !raw_up
        || samples < 1 || samples > max_samples || width < 1 || width >= 4096
        || hidden < tile_rows || hidden > 4096 || hidden % tile_rows != 0) return 2;
    const int64_t rows = 2 * hidden, sign_stride = (width + 3) / 4;
    if ((reinterpret_cast<uintptr_t>(scale) | reinterpret_cast<uintptr_t>(weight_scale)
        | reinterpret_cast<uintptr_t>(bias) | reinterpret_cast<uintptr_t>(raw_up)) % alignof(float)) return 2;
    const uintptr_t bytes = samples * rows * sizeof(float);
    if (!disjoint(input, samples * width, raw_up, bytes)
        || !disjoint(signs, rows * sign_stride, raw_up, bytes)
        || (states && !disjoint(states, rows * width, raw_up, bytes))
        || !disjoint(scale, samples * sizeof(float), raw_up, bytes)
        || !disjoint(weight_scale, sizeof(float), raw_up, bytes)
        || (bias && !disjoint(bias, rows * sizeof(float), raw_up, bytes))) return 2;
    if (!default_fpcr()) return 3;
    if (!valid_signs(signs, width, rows)) return 1;

    // Fixed 8 KiB private stack; never publish a partial integer tile.
    alignas(16) int64_t tile[max_samples * tile_rows];
    const auto gain = vdupq_n_f32(*weight_scale);
    for (int64_t start = 0; start < rows; start += tile_rows) {
        const int status = ordinary(input, signs + start * sign_stride,
            states ? states + start * width : nullptr, samples, width, tile_rows, tile);
        if (status) return status;
        for (int64_t sample = 0; sample < samples; ++sample) {
            const auto activation_scale = vdupq_n_f32(scale[sample]);
            for (int64_t col = 0; col < tile_rows; col += 4) {
                const int64_t tile_pos = sample * tile_rows + col;
                auto value = mul(mul(as_f32(tile + tile_pos), activation_scale), gain);
                if (bias) value = add(value, vld1q_f32(bias + start + col));
                vst1q_f32(raw_up + sample * rows + start + col, value);
            }
        }
    }
    return 0;
}

// ATen groups eight values and can use scalar tails at parallel shard
// boundaries. This requires whole groups below the default ATen grain.
// exp4 is the owner-bound exact ATen Apple arm64 Sleef_expf4_u10 export.
OMNI_EXPORT int omni_swiglu_activation_f32(const float* raw_up, float* activation,
    int64_t samples, int64_t hidden, Exp4 exp4) {
    if (!raw_up || !activation || !exp4 || samples < 1 || samples > max_samples
        || hidden < tile_rows || hidden > 4096 || hidden % tile_rows != 0
        || samples * hidden >= 32768) return 2;
    if ((reinterpret_cast<uintptr_t>(raw_up) | reinterpret_cast<uintptr_t>(activation)) % alignof(float)
        || !disjoint(raw_up, 2 * samples * hidden * sizeof(float), activation,
            samples * hidden * sizeof(float))) return 2;
    if (!default_fpcr()) return 3;
    const auto one = vdupq_n_f32(1.f);
    for (int64_t sample = 0; sample < samples; ++sample) {
        const float* gate = raw_up + 2 * sample * hidden;
        const float* value = gate + hidden;
        float* out = activation + sample * hidden;
        for (int64_t col = 0; col < hidden; col += 4) {
            const auto g = vld1q_f32(gate + col);
            const auto silu = vdivq_f32(g, add(exp4(vnegq_f32(g)), one));
            vst1q_f32(out + col, mul(silu, vld1q_f32(value + col)));
        }
    }
    return 0;
}

// Pair the original Torch SiLU result with the raw value half into a
// *fresh* output, preserving its observable version counter at down entry.
OMNI_EXPORT int omni_swiglu_stock_value_mul_f32(const float* activated_gate,
    const float* raw_up, float* output, int64_t samples, int64_t hidden) {
    if (!activated_gate || !raw_up || !output || samples < 1 || samples > max_samples
        || hidden < tile_rows || hidden > 4096 || hidden % tile_rows != 0
        || samples * hidden >= 32768) return 2;
    const uintptr_t bytes = samples * hidden * sizeof(float);
    if ((reinterpret_cast<uintptr_t>(activated_gate) | reinterpret_cast<uintptr_t>(raw_up)
        | reinterpret_cast<uintptr_t>(output)) % alignof(float)
        || !disjoint(activated_gate, bytes, output, bytes)
        || !disjoint(raw_up, 2 * bytes, output, bytes)) return 2;
    if (!default_fpcr()) return 3;
    // The stock ATen path retains all NaN/Inf handling. Here the original
    // FP32 value multiplication is a single ordered IEEE operation on
    // finite operands; no assumption about ATen's NaN payload choices.
    const auto exponent = vdupq_n_u32(0x7f800000u);
    uint32x4_t nonfinite = vdupq_n_u32(0);
    for (int64_t row = 0; row < samples; ++row) {
        const float* value = raw_up + (2 * row + 1) * hidden;
        const float* gate = activated_gate + row * hidden;
        for (int64_t column = 0; column < hidden; column += 4) {
            const auto x = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(gate + column)), exponent);
            const auto y = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(value + column)), exponent);
            nonfinite = vorrq_u32(nonfinite, vorrq_u32(vceqq_u32(x, exponent), vceqq_u32(y, exponent)));
        }
    }
    if (vmaxvq_u32(nonfinite)) return 4;
    for (int64_t row = 0; row < samples; ++row) {
        const float* value = raw_up + (2 * row + 1) * hidden;
        const int64_t offset = row * hidden;
        for (int64_t column = 0; column < hidden; column += 4)
            vst1q_f32(output + offset + column,
                mul(vld1q_f32(activated_gate + offset + column), vld1q_f32(value + column)));
    }
    return 0;
}
