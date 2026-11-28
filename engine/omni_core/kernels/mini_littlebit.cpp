#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0) || defined(_M_FP_FAST)
#error "Mini LittleBit requires strict binary64 arithmetic"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#elif defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#elif defined(_M_ARM64) && defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_WIN32)
#define OMNI_MINI_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_MINI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static_assert(sizeof(void*) == 8, "Mini LittleBit requires a 64-bit process");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "Mini LittleBit requires IEEE binary64");
#if defined(FLT_EVAL_METHOD)
static_assert(FLT_EVAL_METHOD == 0, "Mini LittleBit may not use extended precision");
#endif

namespace {
constexpr uint64_t max_batch = 32;
constexpr uint64_t max_count = std::numeric_limits<uint64_t>::max();
constexpr uint64_t f64_exponent = uint64_t{0x7ff} << 52;

enum Status { ok, layout_or_extent, pointer_or_alias, encoding, floating_mode, activity, result };

bool add_count(uint64_t a, uint64_t b, uint64_t& sum) {
    if (a > max_count - b) return false;
    sum = a + b;
    return true;
}

bool multiply_count(uint64_t a, uint64_t b, uint64_t& product) {
    if (b && a > max_count / b) return false;
    product = a * b;
    return true;
}

uint64_t sign_bytes(uint64_t bits) {
    return bits / 8 + uint64_t(bits % 8 != 0);
}

struct Span { uintptr_t first, end; };

bool span_for(const void* data, uint64_t bytes, size_t alignment, Span& span) {
    const auto first = reinterpret_cast<uintptr_t>(data);
    if (!data || first % alignment || bytes > uint64_t(std::numeric_limits<std::ptrdiff_t>::max())
        || bytes > std::numeric_limits<uintptr_t>::max() - first) return false;
    span = {first, first + static_cast<uintptr_t>(bytes)};
    return true;
}

bool overlaps(const Span& a, const Span& b) {
    return a.first < b.end && b.first < a.end;
}

bool default_fp_control() {
#if defined(__x86_64__) || defined(_M_X64)
    // Ignore sticky flags; require masked exceptions, nearest-even, gradual underflow.
    return (_mm_getcsr() & 0xffc0u) == 0x1f80u;
#elif defined(_M_ARM64) && defined(_MSC_VER)
    // _ReadStatusReg encoding of FPCR (S3_3_C4_C4_0).
    constexpr int fpcr = (1 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
    return _ReadStatusReg(fpcr) == 0;
#elif defined(__aarch64__)
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr == 0;
#else
    return false;
#endif
}

bool finite(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & f64_exponent) != f64_exponent;
}

// Called only on prevalidated little-endian finite binary16. Constructing
// the normal binary64 representation needs no hardware half conversion.
double half(const uint8_t* value) {
    const unsigned bits = unsigned(value[0]) | (unsigned(value[1]) << 8);
    const unsigned exponent = (bits >> 10) & 31u, fraction = bits & 1023u;
    if (!exponent) {
        const double magnitude = double(fraction) * 0x1p-24;
        return bits & 0x8000u ? -magnitude : magnitude;
    }
    const uint64_t decoded = (uint64_t(bits & 0x8000u) << 48)
        | (uint64_t(exponent + 1008u) << 52) | (uint64_t(fraction) << 42);
    double result;
    std::memcpy(&result, &decoded, sizeof(result));
    return result;
}

bool canonical_signs(const uint8_t* signs, uint64_t bits, uint64_t bytes) {
    const unsigned tail = unsigned(bits % 8);
    return !tail || (signs[bytes - 1] >> tail) == 0;
}

double ordered_dot(const uint8_t* signs, uint64_t first, const double* values, uint64_t count) {
    double sum = 0.0;
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t bit = first + i;
        // Sign-bit inversion is exact multiplication by -1 for binary64,
        // including signed zero. Each term is then added in the original order.
        const double term = ((signs[bit / 8] >> (bit % 8)) & 1u) ? values[i] : -values[i];
        sum += term;
    }
    return sum;
}
} // namespace

OMNI_MINI_EXPORT int omni_mini_littlebit_kernel_abi() { return 1; }

// h[m], g[n], l[rank], U and V per path; one row-major input/output tile.
// The caller owns live, disjoint spans of the exact declared sizes and must
// discard output and scratch on refusal. Only arithmetic refusal may follow
// a write; all structural, encoding and input checks precede every write.
OMNI_MINI_EXPORT int omni_mini_littlebit_linear_f64_v1(
    const uint8_t* packed, uint64_t packed_len, uint64_t m, uint64_t n, uint64_t rank0, uint64_t rank1,
    const double* input, uint64_t input_count, uint64_t batch, double* output, uint64_t output_count,
    double* scratch, uint64_t scratch_count) {
    if (!m || !n || !rank0 || !batch || batch > max_batch || (rank1 && rank1 != rank0)) return layout_or_extent;
    const uint64_t paths = rank1 ? 2 : 1;
    const uint64_t capacity = m < n ? m : n;
    if (rank0 > capacity / paths) return layout_or_extent;

    uint64_t mn, scale_count, scale_bytes, u_bits, v_bits, work_count, inputs, outputs;
    if (!add_count(m, n, mn) || !add_count(mn, rank0, scale_count)
        || !multiply_count(2, scale_count, scale_bytes)
        || !multiply_count(m, rank0, u_bits) || !multiply_count(n, rank0, v_bits)
        || !add_count(n, rank0, work_count) || work_count != scratch_count
        || !multiply_count(batch, n, inputs) || inputs != input_count
        || !multiply_count(batch, m, outputs) || outputs != output_count) return layout_or_extent;
    const uint64_t u_bytes = sign_bytes(u_bits), v_bytes = sign_bytes(v_bits);
    uint64_t through_u, path_bytes, expected_bytes, input_bytes, output_bytes, scratch_bytes;
    if (!add_count(scale_bytes, u_bytes, through_u) || !add_count(through_u, v_bytes, path_bytes)
        || !multiply_count(paths, path_bytes, expected_bytes) || expected_bytes != packed_len
        || !multiply_count(input_count, sizeof(double), input_bytes)
        || !multiply_count(output_count, sizeof(double), output_bytes)
        || !multiply_count(scratch_count, sizeof(double), scratch_bytes)) return layout_or_extent;

    Span spans[4];
    if (!span_for(packed, packed_len, alignof(uint8_t), spans[0])
        || !span_for(input, input_bytes, alignof(double), spans[1])
        || !span_for(output, output_bytes, alignof(double), spans[2])
        || !span_for(scratch, scratch_bytes, alignof(double), spans[3])) return pointer_or_alias;
    for (unsigned a = 0; a < 4; ++a) {
        for (unsigned b = a + 1; b < 4; ++b) {
            if (overlaps(spans[a], spans[b])) return pointer_or_alias;
        }
    }
    if (!default_fp_control()) return floating_mode;

    for (uint64_t p = 0; p < paths; ++p) {
        const uint8_t* h = packed + p * path_bytes;
        for (uint64_t high = 1; high < scale_bytes; high += 2) {
            if ((h[high] & 0x7cu) == 0x7cu) return encoding;
        }
        if (!canonical_signs(h + scale_bytes, u_bits, u_bytes)
            || !canonical_signs(h + through_u, v_bits, v_bytes)) return encoding;
    }
    for (uint64_t i = 0; i < input_count; ++i) {
        if (!finite(input[i])) return activity;
    }

    double* scaled = scratch;
    double* inner = scratch + n;
    for (uint64_t row = 0; row < batch; ++row) {
        const double* x = input + row * n;
        double* y = output + row * m;
        for (uint64_t i = 0; i < m; ++i) y[i] = 0.0;
        for (uint64_t p = 0; p < paths; ++p) {
            const uint8_t* h = packed + p * path_bytes;
            const uint8_t* g = h + 2 * m;
            const uint8_t* l = h + 2 * mn;
            const uint8_t* u = h + scale_bytes;
            const uint8_t* v = h + through_u;
            for (uint64_t j = 0; j < n; ++j) {
                const double value = half(g + 2 * j) * x[j];
                if (!finite(value)) return result;
                scaled[j] = value;
            }
            // With finite terms, an overflowing partial sum cannot become
            // finite again through an add or a later finite scale multiply.
            for (uint64_t k = 0; k < rank0; ++k) {
                const double sum = ordered_dot(v, k * n, scaled, n);
                const double value = half(l + 2 * k) * sum;
                if (!finite(value)) return result;
                inner[k] = value;
            }
            for (uint64_t i = 0; i < m; ++i) {
                const double sum = ordered_dot(u, i * rank0, inner, rank0);
                const double contribution = half(h + 2 * i) * sum;
                const double value = y[i] + contribution;
                if (!finite(value)) return result;
                y[i] = value;
            }
        }
    }
    return ok;
}
