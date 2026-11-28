#pragma once

#include <cstdint>
#include <cmath>
#include <limits>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0)
#error "Mini device projections require strict binary64 arithmetic"
#endif
#if defined(__CUDACC__)
#define MINI_CUDA_BOTH __host__ __device__ inline
#else
#define MINI_CUDA_BOTH inline
#endif

namespace omni_mini_cuda {

// Both paths, including their separately byte-padded sign streams, have the
// existing Mini wire layout. Neither dense weights nor device scratch are
// allocated by the candidate.
struct Geometry {
    uint32_t m, n, r, parts;
    uint64_t packed_bytes, path_bytes, u_start, v_start;
    uint64_t input_count, output_count, scaled_count, latent_count, scratch_count;
};

constexpr uint32_t bad_encoding = 1, bad_arithmetic = 2;
constexpr uint32_t max_dimension = 65536, max_rank = 8192, max_batch = 32;

inline bool layout(Geometry& result, uint64_t bytes, uint32_t m, uint32_t n, uint32_t r, uint32_t residual,
                   uint32_t batch, uint64_t in_count, uint64_t out_count, uint64_t scratch_count) {
    if (!m || !n || !r || !batch || m > max_dimension || n > max_dimension || r > max_rank || batch > max_batch
        || (residual && residual != r)) return false;
    const uint32_t parts = residual ? 2 : 1;
    if (r > (m < n ? m : n) / parts) return false;
    // The preceding bounds make all products and offsets exact in uint64_t.
    const uint64_t u_start = 2 * (uint64_t(m) + n + r);
    const uint64_t v_start = u_start + (uint64_t(m) * r + 7) / 8;
    const uint64_t per_path = v_start + (uint64_t(n) * r + 7) / 8;
    const uint64_t scaled = uint64_t(batch) * parts * n, latent = uint64_t(batch) * parts * r;
    if (bytes != parts * per_path || in_count != uint64_t(batch) * n ||
        out_count != uint64_t(batch) * m || scratch_count != scaled + latent) return false;
    result = {m, n, r, parts, bytes, per_path, u_start, v_start, in_count, out_count, scaled, latent, scratch_count};
    return true;
}

inline bool disjoint_buffers(const Geometry& g, const uint8_t* packed, const double* input,
                             const double* output, const double* scratch, const uint32_t* status) {
    static_assert(sizeof(uintptr_t) == 8 && sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "Mini CUDA requires 64-bit addressing and IEEE binary64");
    const uintptr_t starts[] = {reinterpret_cast<uintptr_t>(packed), reinterpret_cast<uintptr_t>(input),
                                reinterpret_cast<uintptr_t>(output), reinterpret_cast<uintptr_t>(scratch),
                                reinterpret_cast<uintptr_t>(status)};
    const uintptr_t bytes[] = {g.packed_bytes, g.input_count * 8, g.output_count * 8, g.scratch_count * 8, 4};
    const uintptr_t alignment[] = {1, alignof(double), alignof(double), alignof(double), alignof(uint32_t)};
    uintptr_t ends[5];
    for (unsigned i = 0; i < 5; ++i) {
        if (!starts[i] || !bytes[i] || starts[i] % alignment[i] ||
            bytes[i] > std::numeric_limits<uintptr_t>::max() - starts[i]) return false;
        ends[i] = starts[i] + bytes[i];
    }
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = i + 1; j < 5; ++j)
            if (starts[i] < ends[j] && starts[j] < ends[i]) return false;
    return true;
}

MINI_CUDA_BOTH double add(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
MINI_CUDA_BOTH double multiply(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
MINI_CUDA_BOTH double finite(double value, uint32_t& errors) {
#if defined(__CUDA_ARCH__)
    if (!isfinite(value)) errors |= bad_arithmetic;
#else
    if (!std::isfinite(value)) errors |= bad_arithmetic;
#endif
    return value;
}
MINI_CUDA_BOTH double half(const uint8_t* address, uint32_t& errors) {
    const uint32_t bits = uint32_t(address[0]) | (uint32_t(address[1]) << 8);
    const int exponent = int((bits >> 10) & 31u);
    if (exponent == 31) {
        errors |= bad_encoding;
        return 0.0;
    }
    const uint32_t mantissa = (bits & 1023u) + (exponent ? 1024u : 0u);
    const int scale = exponent ? exponent - 25 : -24;
#if defined(__CUDA_ARCH__)
    const double magnitude = ldexp(double(mantissa), scale);
#else
    const double magnitude = std::ldexp(double(mantissa), scale);
#endif
    return bits & 0x8000u ? -magnitude : magnitude;
}
MINI_CUDA_BOTH bool canonical_tail(const uint8_t* bits, uint64_t length) {
    const unsigned unused = unsigned(length % 8);
    return unused == 0 || (bits[length / 8] >> unused) == 0;
}
MINI_CUDA_BOTH double signed_value(const uint8_t* bits, uint64_t index, double value) {
    return bits[index / 8] & (1u << (index % 8)) ? value : -value;
}

MINI_CUDA_BOTH double scale_one(const Geometry& g, const uint8_t* packed, const double* input,
                               uint64_t flat, uint32_t& errors) {
    const uint64_t group = flat / g.n, column = flat % g.n;
    const uint8_t* path = packed + (group % g.parts) * g.path_bytes;
    // One validation of each path's two sign tails, independent of batch size.
    if (column == 0 && group < g.parts &&
        (!canonical_tail(path + g.u_start, uint64_t(g.m) * g.r) ||
         !canonical_tail(path + g.v_start, uint64_t(g.n) * g.r))) errors |= bad_encoding;
    const double activity = finite(input[(group / g.parts) * g.n + column], errors);
    return finite(multiply(half(path + 2 * (uint64_t(g.m) + column), errors), activity), errors);
}

MINI_CUDA_BOTH double latent_one(const Geometry& g, const uint8_t* packed, const double* scaled,
                                uint64_t flat, uint32_t& errors) {
    const uint64_t group = flat / g.r, k = flat % g.r;
    const uint8_t* path = packed + (group % g.parts) * g.path_bytes;
    const uint8_t* v = path + g.v_start;
    const double* x = scaled + group * g.n;
    double dot = 0.0;
    for (uint64_t j = 0; j < g.n; ++j) dot = add(dot, signed_value(v, k * g.n + j, x[j]));
    return finite(multiply(half(path + 2 * (uint64_t(g.m) + g.n + k), errors), dot), errors);
}

MINI_CUDA_BOTH double output_one(const Geometry& g, const uint8_t* packed, const double* latents,
                                uint64_t flat, uint32_t& errors) {
    const uint64_t sample = flat / g.m, row = flat % g.m;
    double y = 0.0;
    // Keep both the original latent order and the original path order.
    for (uint64_t p = 0; p < g.parts; ++p) {
        const uint8_t* path = packed + p * g.path_bytes;
        const uint8_t* u = path + g.u_start;
        const double* latent = latents + (sample * g.parts + p) * g.r;
        double dot = 0.0;
        for (uint64_t k = 0; k < g.r; ++k) dot = add(dot, signed_value(u, row * g.r + k, latent[k]));
        y = add(y, multiply(half(path + 2 * row, errors), dot));
    }
    return finite(y, errors);
}

}  // namespace omni_mini_cuda

#undef MINI_CUDA_BOTH
