#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#define OMNI_BASIC_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_BASIC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Basic ABI5: no legacy/Ultra codes, strength pointer, heap/vector,
// resident 2-bit cache or floating learned-weight array.
// Independent copy of the canonical decoder; ABI3/4 sources are untouched.
static_assert(sizeof(void*) == 8, "Basic kernels require a 64-bit process");
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "Basic activity must use IEEE binary32");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "Basic accumulation must use IEEE binary64");

namespace {
constexpr uint64_t kSafe = (uint64_t(1) << 53) - 1;
constexpr uint64_t kGroup = 128, kFullBits = 203;
// Compile-time constants only: never compute 3**matrix_size at runtime.
struct BitsTable {
    uint8_t values[129]{};
    constexpr BitsTable() {
        uint32_t power[7] = {1, 0, 0, 0, 0, 0, 0};
        for (unsigned count = 1; count <= 128; ++count) {
            uint64_t carry = 0;
            for (unsigned limb = 0; limb < 7; ++limb) {
                const uint64_t product = uint64_t(power[limb]) * 3 + carry;
                power[limb] = static_cast<uint32_t>(product);
                carry = product >> 32;
            }
            unsigned top = 6;
            while (top && !power[top]) --top;
            uint32_t high = power[top];
            unsigned bits = top * 32;
            while (high) { ++bits; high >>= 1; }
            // 3**count is odd and >1, so subtracting1 preserves its bit width.
            values[count] = static_cast<uint8_t>(bits);
        }
    }
};
constexpr BitsTable kBits{};
static_assert(kBits.values[128] == 203, "Basic full rank width must be203");
constexpr uint32_t kSmallPowers[6] = {1, 3, 9, 27, 81, 243};

enum Status {
    ok = 0, dimensions = 1, extent = 2, rank = 3, padding = 4,
    scale = 5, scratch = 6, pointer_or_alias = 7, activity = 8, result = 9
};
struct GroupScratch { uint32_t limbs[7]; int8_t trits[128]; float shared_scale; };
static_assert(sizeof(GroupScratch) == 160 && alignof(GroupScratch) == 4,
              "Basic group scratch has a fixed caller-admitted extent");
struct Layout { uint64_t count, groups, bits, codes, scales; };
struct Span { uintptr_t first, end; uint64_t bytes; };

static bool multiply(uint64_t left, uint64_t right, uint64_t* output) {
    if (left > kSafe || right > kSafe || (right && left > kSafe / right)) return false;
    *output = left * right;
    return true;
}
static int layout_for(uint64_t count, uint64_t codes, uint64_t scales, Layout* value) {
    if (count > kSafe) return dimensions;
    const uint64_t full = count / kGroup, tail = count % kGroup;
    if (full > (kSafe - kBits.values[tail]) / kFullBits) return dimensions;
    const uint64_t bits = full * kFullBits + kBits.values[tail];
    const uint64_t groups = full + uint64_t(tail != 0);
    const uint64_t code_count = bits / 8 + uint64_t(bits % 8 != 0);
    if (groups > kSafe / 2) return dimensions;
    const uint64_t scale_count = groups * 2;
    if (codes != code_count || scales != scale_count) return extent;
    *value = {count, groups, bits, codes, scales};
    return ok;
}
static bool span_for(const void* pointer, uint64_t bytes, Span* span) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(pointer);
    if ((bytes && !pointer) || bytes > std::numeric_limits<uintptr_t>::max() - first) return false;
    *span = {first, first + static_cast<uintptr_t>(bytes), bytes};
    return true;
}
static bool overlaps(const Span& left, const Span& right) {
    return left.bytes && right.bytes && left.first < right.end && right.first < left.end;
}
static int prepare_scratch(void* data, uint64_t bytes, GroupScratch** value, Span* span) {
    if (bytes < sizeof(GroupScratch) || reinterpret_cast<uintptr_t>(data) % alignof(GroupScratch)) return scratch;
    if (!span_for(data, bytes, span)) return pointer_or_alias;
    *value = static_cast<GroupScratch*>(data);
    return ok;
}

// Divide a seven-limb rank by3**take (take<=5). Remainder<=242, so
// (remainder<<32)|limb fits uint64. No heap/hidden matrix is involved.
static uint32_t divide_small(GroupScratch* work, uint32_t divisor) {
    uint64_t remainder = 0;
    for (int limb = 6; limb >= 0; --limb) {
        const uint64_t current = (remainder << 32) | work->limbs[limb];
        work->limbs[limb] = static_cast<uint32_t>(current / divisor);
        remainder = current % divisor;
    }
    return static_cast<uint32_t>(remainder);
}
static int decode_group(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
                        uint64_t group, GroupScratch* work) {
    const uint64_t start = group * kGroup;
    const uint64_t trits = spec.count - start < kGroup ? spec.count - start : kGroup;
    const uint64_t first_bit = group * kFullBits;
    std::memset(work->limbs, 0, sizeof(work->limbs));
    for (uint64_t bit = 0; bit < kBits.values[trits]; ++bit) {
        const uint64_t source = first_bit + bit;
        work->limbs[bit / 32] |= uint32_t((codes[source / 8] >> (source % 8)) & 1u) << (bit % 32);
    }
    for (uint64_t position = 0; position < trits;) {
        const uint32_t take = static_cast<uint32_t>(trits - position < 5 ? trits - position : 5);
        uint32_t digits = divide_small(work, kSmallPowers[take]);
        for (uint32_t index = 0; index < take; ++index) {
            work->trits[position++] = static_cast<int8_t>(int(digits % 3) - 1);
            digits /= 3;
        }
    }
    for (uint32_t limb : work->limbs) if (limb) return rank;
    const uint16_t encoded = uint16_t(scales[2 * group]) | (uint16_t(scales[2 * group + 1]) << 8);
    if (encoded == 0 || encoded >= 0x7c00) return scale;
    const int exponent = (encoded >> 10) & 31, fraction = encoded & 1023;
    work->shared_scale = exponent == 0 ? std::ldexp(float(fraction), -24)
        : std::ldexp(float(1024 + fraction), exponent - 25);
    return ok;
}
static int validate_streams(const uint8_t* codes, const uint8_t* scales,
                            const Layout& spec, GroupScratch* work) {
    if (spec.bits % 8 && (codes[spec.codes - 1] >> (spec.bits % 8))) return padding;
    for (uint64_t group = 0; group < spec.groups; ++group) {
        const int code = decode_group(codes, scales, spec, group, work);
        if (code) return code;
    }
    return ok;
}
static int finite_activity(const float* input, uint64_t count) {
    for (uint64_t index = 0; index < count; ++index) if (!std::isfinite(input[index])) return activity;
    return ok;
}

static bool finite_f32(double value) {
    return std::isfinite(value) && std::fabs(value) <= std::numeric_limits<float>::max();
}

#if defined(__APPLE__) && defined(__aarch64__)
// Independent channels share one chronological traversal, not one reduction.
// An unsuccessful attempt has no output and restores the original FPSR before
// the scalar path diagnoses the original channel/sample failure.
[[gnu::noinline]] static bool tiled_gain_gradient(const float* input, const float* gradient,
    const double* statistics, uint64_t samples, uint64_t width, float* output) {
    uint64_t control, flags;
    asm volatile("mrs %0, fpcr" : "=r"(control) :: "memory");
    if (control != 0) return false;
    asm volatile("mrs %0, fpsr" : "=r"(flags) :: "memory");
    const uint32x4_t abs_bits = vdupq_n_u32(0x7fffffffu);
    const uint32x4_t finite_limit = vdupq_n_u32(0x7f800000u);
    float staged[kGroup];
    for (uint64_t channel = 0; channel < kGroup; channel += 8) {
        float64x2_t sums[4] = {};
        uint32x4_t nonfinite = {};
        for (uint64_t sample = 0; sample < samples; ++sample) {
            const uint64_t offset = sample * width + channel;
            const float64x2_t statistic = vdupq_n_f64(statistics[sample]);
            for (unsigned part = 0; part != 2; ++part) {
                const float32x4_t x = vld1q_f32(input + offset + 4 * part);
                const float32x4_t g = vld1q_f32(gradient + offset + 4 * part);
                const uint32x4_t words = vmaxq_u32(vandq_u32(vreinterpretq_u32_f32(x), abs_bits),
                    vandq_u32(vreinterpretq_u32_f32(g), abs_bits));
                nonfinite = vorrq_u32(nonfinite, vcgeq_u32(words, finite_limit));
                const float64x2_t xlo = vmulq_f64(vcvt_f64_f32(vget_low_f32(x)), statistic);
                const float64x2_t xhi = vmulq_f64(vcvt_high_f64_f32(x), statistic);
                sums[2 * part] = vaddq_f64(sums[2 * part], vmulq_f64(xlo, vcvt_f64_f32(vget_low_f32(g))));
                sums[2 * part + 1] = vaddq_f64(sums[2 * part + 1], vmulq_f64(xhi, vcvt_high_f64_f32(g)));
            }
        }
        double values[8];
        for (unsigned lane = 0; lane != 4; ++lane) vst1q_f64(values + 2 * lane, sums[lane]);
        if (vmaxvq_u32(nonfinite)) {
            asm volatile("msr fpsr, %0" :: "r"(flags) : "memory");
            return false;
        }
        for (unsigned lane = 0; lane != 8; ++lane) {
            if (!finite_f32(values[lane])) {
                asm volatile("msr fpsr, %0" :: "r"(flags) : "memory");
                return false;
            }
            staged[channel + lane] = static_cast<float>(values[lane]);
        }
    }
    std::memcpy(output, staged, sizeof(staged));
    return true;
}
#endif
static int bind(const void* input, uint64_t input_bytes, const void* gradient, uint64_t gradient_bytes,
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    float* output, uint64_t output_bytes, double* statistics, uint64_t stat_bytes,
    void* temporary, uint64_t temporary_bytes, GroupScratch** work) {
    Span in, grad, packed, shared, out, stats, scratch_span;
    int code = prepare_scratch(temporary, temporary_bytes, work, &scratch_span);
    if (code) return code;
    if (!span_for(input, input_bytes, &in) || !span_for(gradient, gradient_bytes, &grad)
        || !span_for(codes, code_bytes, &packed) || !span_for(scales, scale_bytes, &shared)
        || !span_for(output, output_bytes, &out) || !span_for(statistics, stat_bytes, &stats)
        || (input_bytes && reinterpret_cast<uintptr_t>(input) % alignof(float))
        || (gradient_bytes && reinterpret_cast<uintptr_t>(gradient) % alignof(float))
        || (output_bytes && reinterpret_cast<uintptr_t>(output) % alignof(float))
        || (stat_bytes && reinterpret_cast<uintptr_t>(statistics) % alignof(double))) return pointer_or_alias;
    const Span read[] = {in, grad, packed, shared}, write[] = {out, stats, scratch_span};
    for (const Span& destination : write) for (const Span& source : read)
        if (overlaps(destination, source)) return pointer_or_alias;
    for (unsigned left = 0; left < 3; ++left) for (unsigned right = left + 1; right < 3; ++right)
        if (overlaps(write[left], write[right])) return pointer_or_alias;
    *work = ::new (temporary) GroupScratch; // Trivial construction AFTER all alias checks.
    return ok;
}
static int weight(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
    uint64_t channel, uint64_t* loaded, GroupScratch* work, double* value) {
    if (*loaded != channel / kGroup) {
        int code = decode_group(codes, scales, spec, channel / kGroup, work);
        if (code) return code;
        *loaded = channel / kGroup;
    }
    *value = double(work->trits[channel % kGroup]) * double(work->shared_scale);
    return ok;
}
static double inv_rms(const float* input, uint64_t width, double epsilon) {
    double sum = 0;
    for (uint64_t channel = 0; channel < width; ++channel) sum += double(input[channel]) * double(input[channel]);
    return 1 / std::sqrt(sum / double(width) + epsilon);
}
static int geometry(int64_t samples_arg, int64_t width_arg, uint64_t elements, uint64_t* samples,
    uint64_t* width, uint64_t* bytes) {
    if (samples_arg < 0 || width_arg <= 0) return dimensions;
    *samples = uint64_t(samples_arg); *width = uint64_t(width_arg);
    uint64_t count;
    if (!multiply(*samples, *width, &count) || !multiply(count, sizeof(float), bytes)) return dimensions;
    return count == elements ? ok : extent;
}
static int rms(const float* input, uint64_t elements, const float* gradient, uint64_t gradient_elements,
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    int64_t samples_arg, int64_t width_arg, double epsilon, float* output, uint64_t output_elements,
    double* statistics, uint64_t stat_elements, void* temporary, uint64_t temporary_bytes, bool backward) {
    uint64_t samples, width, bytes, stat_bytes;
    int code = geometry(samples_arg, width_arg, elements, &samples, &width, &bytes);
    if (code) return code;
    if (!std::isfinite(epsilon) || epsilon <= 0) return dimensions;
    if (output_elements != elements || gradient_elements != (backward ? elements : 0)
        || stat_elements != (backward ? samples : 0)) return extent;
    if (!multiply(stat_elements, sizeof(double), &stat_bytes)) return dimensions;
    Layout spec;
    code = layout_for(width, code_bytes, scale_bytes, &spec); if (code) return code;
    GroupScratch* work;
    code = bind(input, bytes, gradient, backward ? bytes : 0, codes, code_bytes, scales, scale_bytes,
        output, bytes, statistics, stat_bytes, temporary, temporary_bytes, &work);
    if (code) return code;
    code = validate_streams(codes, scales, spec, work); if (code) return code;
    code = finite_activity(input, elements); if (code) return code;
    if (backward) { code = finite_activity(gradient, elements); if (code) return code; }
    for (int emit = 0; emit != 2; ++emit) for (uint64_t sample = 0; sample < samples; ++sample) {
        const float* row = input + sample * width;
        const double inverse = inv_rms(row, width, epsilon);
        if (!std::isfinite(inverse) || inverse <= 0) return result;
        double dot = 0;
        uint64_t loaded = std::numeric_limits<uint64_t>::max();
        if (backward) for (uint64_t channel = 0; channel < width; ++channel) {
            double delta;
            code = weight(codes, scales, spec, channel, &loaded, work, &delta); if (code) return code;
            dot += double(gradient[sample * width + channel]) * (1 + delta) * (double(row[channel]) * inverse);
        }
        loaded = std::numeric_limits<uint64_t>::max();
        for (uint64_t channel = 0; channel < width; ++channel) {
            double delta;
            code = weight(codes, scales, spec, channel, &loaded, work, &delta); if (code) return code;
            const double normalized = double(row[channel]) * inverse;
            const double value = backward ? inverse * (double(gradient[sample * width + channel]) * (1 + delta)
                - normalized * dot / double(width)) : normalized * (1 + delta);
            if (!finite_f32(value)) return result;
            if (emit) output[sample * width + channel] = static_cast<float>(value);
        }
        if (emit && backward) statistics[sample] = inverse;
    }
    return ok;
}
static int scalar(const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    int64_t digits_arg, double base, const float* gradient, uint64_t gradient_elements,
    float* output, uint64_t output_elements, void* temporary, uint64_t temporary_bytes, bool backward) {
    if (digits_arg <= 0 || !std::isfinite(base)) return dimensions;
    if (output_elements != 1 || gradient_elements != (backward ? 1u : 0u)) return extent;
    Layout spec;
    int code = layout_for(uint64_t(digits_arg), code_bytes, scale_bytes, &spec); if (code) return code;
    GroupScratch* work;
    code = bind(nullptr, 0, gradient, backward ? sizeof(float) : 0, codes, code_bytes, scales, scale_bytes,
        output, sizeof(float), nullptr, 0, temporary, temporary_bytes, &work); if (code) return code;
    code = validate_streams(codes, scales, spec, work); if (code) return code;
    if (backward && !std::isfinite(gradient[0])) return activity;
    double sum = 0;
    for (uint64_t group = 0; group < spec.groups; ++group) {
        code = decode_group(codes, scales, spec, group, work); if (code) return code;
        const uint64_t take = spec.count - group * 128 < 128 ? spec.count - group * 128 : 128;
        for (uint64_t index = 0; index < take; ++index) sum += double(work->trits[index]) * double(work->shared_scale);
    }
    const double value = std::tanh(base + sum);
    const double answer = backward ? double(gradient[0]) * (1 - value * value) : value;
    if (!finite_f32(answer)) return result;
    output[0] = static_cast<float>(answer);
    return ok;
}
} // namespace

OMNI_BASIC_EXPORT int omni_basic_radix3_gains_kernel_abi() { return 5; }

OMNI_BASIC_EXPORT int omni_basic_radix3_rms_forward_f32(const float* input, uint64_t elements,
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    int64_t samples, int64_t width, double epsilon, float* output, uint64_t output_elements,
    void* temporary, uint64_t temporary_bytes) {
    return rms(input, elements, nullptr, 0, codes, code_bytes, scales, scale_bytes, samples, width, epsilon,
        output, output_elements, nullptr, 0, temporary, temporary_bytes, false);
}
OMNI_BASIC_EXPORT int omni_basic_radix3_rms_backward_f32(const float* input, uint64_t elements,
    const float* gradient, uint64_t gradient_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples, int64_t width, double epsilon,
    float* output, uint64_t output_elements, double* statistics, uint64_t stat_elements,
    void* temporary, uint64_t temporary_bytes) {
    return rms(input, elements, gradient, gradient_elements, codes, code_bytes, scales, scale_bytes, samples,
        width, epsilon, output, output_elements, statistics, stat_elements, temporary, temporary_bytes, true);
}
OMNI_BASIC_EXPORT int omni_basic_radix3_scalar_forward_f32(const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t digits, double base, float* output,
    uint64_t output_elements, void* temporary, uint64_t temporary_bytes) {
    return scalar(codes, code_bytes, scales, scale_bytes, digits, base, nullptr, 0, output,
        output_elements, temporary, temporary_bytes, false);
}
OMNI_BASIC_EXPORT int omni_basic_radix3_scalar_backward_f32(const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t digits, double base, const float* gradient,
    uint64_t gradient_elements, float* output, uint64_t output_elements, void* temporary, uint64_t temporary_bytes) {
    return scalar(codes, code_bytes, scales, scale_bytes, digits, base, gradient, gradient_elements, output,
        output_elements, temporary, temporary_bytes, true);
}
// This derivative depends on original activity/inverse-RMS ONLY, not learned
// weights. Per-group reads are bounded to128 channels; full unchanged-source
// checks belong to the actual pinned read/Step and every resource boundary.
OMNI_BASIC_EXPORT int omni_basic_radix3_rms_gain_gradient_f32(const float* input, uint64_t elements,
    const float* gradient, uint64_t gradient_elements, const double* statistics, uint64_t stat_elements,
    int64_t samples_arg, int64_t width_arg, int64_t first_arg, int64_t count_arg,
    float* output, uint64_t output_elements) {
    uint64_t samples, width, bytes, stat_bytes, output_bytes;
    int code = geometry(samples_arg, width_arg, elements, &samples, &width, &bytes); if (code) return code;
    if (gradient_elements != elements || stat_elements != samples) return extent;
    if (first_arg < 0 || count_arg < 0 || count_arg > 128) return dimensions;
    const uint64_t first = uint64_t(first_arg), count = uint64_t(count_arg);
    if (first > width || count > width - first || !multiply(samples, sizeof(double), &stat_bytes)
        || !multiply(count, sizeof(float), &output_bytes)) return dimensions;
    if (output_elements != count) return extent;
    Span in, grad, stats, out;
    if (!span_for(input, bytes, &in) || !span_for(gradient, bytes, &grad) || !span_for(statistics, stat_bytes, &stats)
        || !span_for(output, output_bytes, &out) || (bytes && (reinterpret_cast<uintptr_t>(input) % 4
            || reinterpret_cast<uintptr_t>(gradient) % 4)) || (stat_bytes && reinterpret_cast<uintptr_t>(statistics) % 8)
        || (output_bytes && reinterpret_cast<uintptr_t>(output) % 4)
        || overlaps(out, in) || overlaps(out, grad) || overlaps(out, stats)) return pointer_or_alias;
    for (uint64_t sample = 0; sample < samples; ++sample)
        if (!std::isfinite(statistics[sample]) || statistics[sample] <= 0) return activity;
#if defined(__APPLE__) && defined(__aarch64__)
    // Only the complete shapes that qualified at the owned learning boundary.
    if (count == kGroup && first % kGroup == 0 &&
        ((samples == 512 && width == 384) || (samples == 1024 && width == 256)) &&
        tiled_gain_gradient(input + first, gradient + first, statistics, samples, width, output)) return ok;
#endif
    for (int emit = 0; emit != 2; ++emit) for (uint64_t offset = 0; offset < count; ++offset) {
        double sum = 0;
        for (uint64_t sample = 0; sample < samples; ++sample) {
            const uint64_t index = sample * width + first + offset;
            if (!std::isfinite(input[index]) || !std::isfinite(gradient[index])) return activity;
            sum += double(input[index]) * statistics[sample] * double(gradient[index]);
        }
        if (!finite_f32(sum)) return result;
        if (emit) output[offset] = static_cast<float>(sum);
    }
    return ok;
}

