#include <metal_stdlib>
using namespace metal;

// Binary64 values are represented as integer bits. A scale multiplication
// always has one binary16 operand, so its exact significand product fits
// in 64 bits. The final rounding never uses Metal floating arithmetic.
constant ulong MINI_SIGN = 0x8000000000000000UL;
constant ulong MINI_FRAC = 0x000fffffffffffffUL;
constant ulong MINI_HIDDEN = 0x0010000000000000UL;
constant ulong MINI_INVALID = 0x7ff8000000000000UL;
constant uint MINI_RESERVED = 2047u;
constant int MINI_ORDERED_ONLY = 0x7fffffff;

inline uint mini_exp(ulong x) { return uint((x >> 52) & MINI_RESERVED); }

inline ulong mini_shift_jam(ulong value, uint shift) {
    if (shift == 0) return value;
    if (shift >= 64) return value ? 1UL : 0UL;
    return (value >> shift) | ((value << (64 - shift)) ? 1UL : 0UL);
}

inline ulong mini_round_shift(ulong value, int shift) {
    if (shift <= 0) return shift < -63 ? 0UL : value << uint(-shift);
    if (shift > 64) return 0;
    if (shift == 64) return value > (1UL << 63) ? 1UL : 0UL;
    ulong upper = value >> uint(shift);
    ulong remainder = value & ((1UL << uint(shift)) - 1UL);
    const ulong half_way = 1UL << uint(shift - 1);
    if (remainder > half_way || (remainder == half_way && (upper & 1UL))) ++upper;
    return upper;
}

inline ulong mini_finish(ulong sign, uint exp, ulong significand) {
    if (significand >= (MINI_HIDDEN << 1)) {
        significand >>= 1;
        ++exp;
    }
    if (exp >= MINI_RESERVED) return MINI_INVALID;
    // Only the minimum exponent may retain a subnormal significand.
    if (significand < MINI_HIDDEN) exp = 0;
    return sign | (ulong(exp) << 52) | (significand & MINI_FRAC);
}

inline ulong mini_add(ulong a, ulong b) {
    ulong magnitude_a = a & ~MINI_SIGN, magnitude_b = b & ~MINI_SIGN;
    if (mini_exp(a) == MINI_RESERVED || mini_exp(b) == MINI_RESERVED) return MINI_INVALID;
    if (!magnitude_a && !magnitude_b) return a & b & MINI_SIGN;
    if (!magnitude_a) return b;
    if (!magnitude_b) return a;
    if (magnitude_a < magnitude_b) {
        const ulong old = a;
        a = b;
        b = old;
        const ulong old_magnitude = magnitude_a;
        magnitude_a = magnitude_b;
        magnitude_b = old_magnitude;
    }
    const ulong sign = a & MINI_SIGN;
    const bool adding = ((a ^ b) & MINI_SIGN) == 0;
    if (!adding && magnitude_a == magnitude_b) return 0;
    const uint a_field = mini_exp(a), b_field = mini_exp(b);
    uint exp = max(a_field, 1u);
    // Use three low bits for guard, round and sticky before normalizing.
    const ulong upper = ((a & MINI_FRAC) | (a_field ? MINI_HIDDEN : 0UL)) << 3;
    const ulong lower = mini_shift_jam(((b & MINI_FRAC) | (b_field ? MINI_HIDDEN : 0UL)) << 3,
                                      exp - max(b_field, 1u));
    ulong joined = adding ? upper + lower : upper - lower;
    if (joined >= (MINI_HIDDEN << 4)) {
        joined = mini_shift_jam(joined, 1);
        ++exp;
    }
    while (exp > 1u && joined < (MINI_HIDDEN << 3)) {
        joined <<= 1;
        --exp;
    }
    return mini_finish(sign, exp, mini_round_shift(joined, 3));
}

inline int mini_high_bit(ulong x) {
    int p = 0;
    if (x >> 32) { x >>= 32; p += 32; }
    if (x >> 16) { x >>= 16; p += 16; }
    if (x >> 8) { x >>= 8; p += 8; }
    if (x >> 4) { x >>= 4; p += 4; }
    if (x >> 2) { x >>= 2; p += 2; }
    if (x >> 1) { p += 1; }
    return p;
}

inline ulong mini_scaled_integer(ulong magnitude, int unit, ulong sign) {
    if (!magnitude) return sign;
    const int top = mini_high_bit(magnitude), exp = top + unit + 1023;
    if (exp < 1) return mini_finish(sign, 1, mini_round_shift(magnitude, -1074 - unit));
    return mini_finish(sign, uint(exp), mini_round_shift(magnitude, top - 52));
}

inline ulong mini_mul_half(ulong a, uint b) {
    const uint a_field = mini_exp(a), b_field = (b >> 10) & 31u;
    if (a_field == MINI_RESERVED || b_field == 31u) return MINI_INVALID;
    const ulong sign = (a & MINI_SIGN) ^ (b & 0x8000u ? MINI_SIGN : 0UL);
    const ulong am = (a & MINI_FRAC) | (a_field ? MINI_HIDDEN : 0UL);
    const ulong bm = ulong((b & 1023u) + (b_field ? 1024u : 0u));
    const int unit = int(max(a_field, 1u)) - 1075 + (b_field ? int(b_field) - 25 : -24);
    return mini_scaled_integer(am * bm, unit, sign);
}

inline uint mini_scale_word(const device uchar* path, uint index) {
    return uint(path[2u * index]) | (uint(path[2u * index + 1u]) << 8);
}

inline ulong mini_signed(const device uchar* packed, uint position, ulong value) {
    if ((uint(packed[position / 8u]) & (1u << (position % 8u))) == 0) return value ^ MINI_SIGN;
    return value;
}

// Each dispatch receives a validated fixed-width geometry block from the
// caller. The private intermediates use the same ordered paths as stock.
kernel void mini_scale(device ulong* dst, const device uchar* factors, const device ulong* input,
                       const device uint* g, uint id [[thread_position_in_grid]]) {
    const uint m = g[0], n = g[1], parts = g[3], batch = g[4];
    if (id >= batch * parts * n) return;
    const uint group = id / n, column = id % n;
    const device uchar* path = factors + (group % parts) * g[5];
    dst[id] = mini_mul_half(input[(group / parts) * n + column], mini_scale_word(path, m + column));
}

// One proof shared by all signed V rows of an already-scaled sample path.
// The absolute bound covers every prefix, so stock binary64 never rounds
// or overflows in this strictly admitted integer case.
kernel void mini_latent_units(device int* units, const device ulong* scaled, const device uint* g,
                             uint group [[thread_position_in_grid]]) {
    const uint n = g[1];
    if (group >= g[4] * g[3]) return;
    int lowest = 1024, highest = -1075;
    for (uint j = 0; j < n; ++j) {
        const ulong x = scaled[group * n + j];
        const uint exponent = mini_exp(x);
        if (exponent == MINI_RESERVED) { units[group] = MINI_ORDERED_ONLY; return; }
        const ulong mantissa = (x & MINI_FRAC) | (exponent ? MINI_HIDDEN : 0UL);
        if (!mantissa) continue;
        const int unit = int(max(exponent, 1u)) - 1075;
        lowest = min(lowest, unit + mini_high_bit(mantissa & (0UL - mantissa)));
        highest = max(highest, unit + (exponent ? 52 : mini_high_bit(mantissa)));
    }
    if (highest == -1075) { units[group] = 0; return; }
    const int growth = n <= 1 ? 0 : mini_high_bit(ulong(n - 1u)) + 1;
    const int highest_sum = highest + growth;
    units[group] = highest_sum - lowest + 1 <= 53 && highest_sum <= 1023 ? lowest : MINI_ORDERED_ONLY;
}

inline long mini_exact_units(ulong x, int common_unit) {
    const uint exponent = mini_exp(x);
    const ulong mantissa = (x & MINI_FRAC) | (exponent ? MINI_HIDDEN : 0UL);
    if (!mantissa) return 0;
    const int shift = int(max(exponent, 1u)) - 1075 - common_unit;
    const long magnitude = long(shift >= 0 ? mantissa << uint(shift) : mantissa >> uint(-shift));
    return x & MINI_SIGN ? -magnitude : magnitude;
}

kernel void mini_latent(device ulong* dst, const device uchar* factors, const device ulong* scaled,
                        const device int* units, const device uint* g, uint id [[thread_position_in_grid]]) {
    const uint m = g[0], n = g[1], r = g[2], parts = g[3], batch = g[4];
    if (id >= batch * parts * r) return;
    const uint group = id / r, k = id % r;
    const device uchar* path = factors + (group % parts) * g[5];
    const device uchar* v = path + g[7];
    const int unit = units[group];
    ulong acc = 0;
    if (unit == MINI_ORDERED_ONLY) {
        for (uint j = 0; j < n; ++j) acc = mini_add(acc, mini_signed(v, k * n + j, scaled[group * n + j]));
    } else {
        long sum = 0;
        for (uint j = 0; j < n; ++j)
            sum += mini_exact_units(mini_signed(v, k * n + j, scaled[group * n + j]), unit);
        const ulong magnitude = sum < 0 ? 0UL - ulong(sum) : ulong(sum);
        acc = mini_scaled_integer(magnitude, unit, sum < 0 ? MINI_SIGN : 0UL);
    }
    dst[id] = mini_mul_half(acc, mini_scale_word(path, m + n + k));
}

kernel void mini_project(device ulong* dst, const device uchar* factors, const device ulong* latent,
                         const device uint* g, uint id [[thread_position_in_grid]]) {
    const uint m = g[0], r = g[2], parts = g[3], batch = g[4];
    if (id >= batch * m) return;
    const uint sample = id / m, row = id % m;
    ulong result = 0;
    for (uint p = 0; p < parts; ++p) {
        const device uchar* path = factors + p * g[5];
        const device uchar* u = path + g[6];
        ulong acc = 0;
        for (uint k = 0; k < r; ++k) acc = mini_add(acc, mini_signed(u, row * r + k, latent[(sample * parts + p) * r + k]));
        result = mini_add(result, mini_mul_half(acc, mini_scale_word(path, row)));
    }
    dst[id] = result;
}
