#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

#if defined(__APPLE__) && defined(__aarch64__)
#include <cerrno>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define OMNI_BASIC_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_BASIC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Basic ABI3: no legacy/Ultra codes, strength pointer, heap/vector,
// resident 2-bit cache or floating learned-weight array.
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
// A fixed radix3 digit lookup, not a cache of any learned weights. Like
// ternary lookup kernels, it removes repeated scalar digit extraction while
// keeping the canonical 203-bit rank and shared scale untouched.
// Independent implementation; lookup-first inspiration:
// https://github.com/microsoft/BitNet/blob/main/src/ggml-bitnet-lut.cpp
struct TritLookup {
    int8_t values[243][5]{};
    constexpr TritLookup() {
        for (unsigned encoded = 0; encoded < 243; ++encoded) {
            unsigned digits = encoded;
            for (unsigned lane = 0; lane < 5; ++lane) {
                values[encoded][lane] = static_cast<int8_t>(int(digits % 3) - 1);
                digits /= 3;
            }
        }
    }
};
constexpr TritLookup kTrits{};

#if defined(__APPLE__) && defined(__aarch64__)
// An immutable little-endian digit table, not learned state. Each word
// materializes precisely eight output trit bytes with one bounded copy.
struct OctetLookup {
    uint64_t values[6561]{};  // 3**8
    constexpr OctetLookup() {
        for (unsigned encoded = 0; encoded < 6561; ++encoded) {
            unsigned digits = encoded;
            for (unsigned lane = 0; lane < 8; ++lane) {
                values[encoded] |= uint64_t(uint8_t(int(digits % 3) - 1)) << (8 * lane);
                digits /= 3;
            }
        }
    }
};
constexpr OctetLookup kOctets{};

static bool qualified_octet_host() {
    static const bool measured = [] {
        char brand[32]{};
        size_t length = sizeof(brand);
        const int previous = errno;
        const int status = sysctlbyname("machdep.cpu.brand_string", brand, &length, nullptr, 0);
        errno = previous;
        return status == 0
            && length == sizeof("Apple M1") && std::memcmp(brand, "Apple M1", length) == 0;
    }();
    return measured;
}
#endif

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

// Divide a seven-limb rank by a fixed divisor below2**32. Remainder is
// smaller than that divisor, so (remainder<<32)|limb fits uint64 and its
// quotient fits uint32. No heap/hidden matrix is involved.
template <uint32_t Divisor>
static uint32_t divide_small(GroupScratch* work) {
    uint64_t remainder = 0;
    for (int limb = 6; limb >= 0; --limb) {
        const uint64_t current = (remainder << 32) | work->limbs[limb];
        work->limbs[limb] = static_cast<uint32_t>(current / Divisor);
        remainder = current % Divisor;
    }
    return static_cast<uint32_t>(remainder);
}
static uint32_t divide_trits(GroupScratch* work, uint32_t take) {
    // The divisor is compile-time constant in every arm. A native compiler can
    // use reciprocal multiplication instead of seven runtime integer divides.
    switch (take) {
        case 1: return divide_small<3>(work);
        case 2: return divide_small<9>(work);
        case 3: return divide_small<27>(work);
        case 4: return divide_small<81>(work);
        default: return divide_small<243>(work);
    }
}
template <bool WholeOctets = false>
static int decode_group(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
                        uint64_t group, GroupScratch* work) {
    const uint64_t start = group * kGroup;
    const uint64_t trits = spec.count - start < kGroup ? spec.count - start : kGroup;
    const uint64_t first_bit = group * kFullBits;
    std::memset(work->limbs, 0, sizeof(work->limbs));
    const uint64_t bits = kBits.values[trits];
    for (uint64_t limb = 0; limb * 32 < bits; ++limb) {
        const uint64_t source = first_bit + limb * 32;
        const unsigned shift = static_cast<unsigned>(source % 8);
        const unsigned take = static_cast<unsigned>(bits - limb * 32 < 32 ? bits - limb * 32 : 32);
        const unsigned bytes = (shift + take + 7) / 8;
        uint64_t packed = 0;
        // Read exactly the bytes intersecting this limb, including the partial
        // final group. No unaligned/native-endian load or read-ahead is needed.
        for (unsigned byte = 0; byte < bytes; ++byte)
            packed |= uint64_t(codes[source / 8 + byte]) << (8 * byte);
        const uint64_t mask = (uint64_t(1) << take) - 1;
        work->limbs[limb] = static_cast<uint32_t>((packed >> shift) & mask);
    }
    uint64_t position = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    if constexpr (WholeOctets) {
        // Only forward on a stream of complete 128-trit ranks selects this
        // specialization. Each 20-trit remainder is split as 8+8+4;
        // the terminal eight trits need one, rather than two, divisions.
        for (; position < 120; position += 20) {
            const uint32_t digits = divide_small<3486784401u>(work);
            const uint32_t upper = digits / 6561u;
            std::memcpy(work->trits + position, &kOctets.values[digits % 6561u], 8);
            std::memcpy(work->trits + position + 8, &kOctets.values[upper % 6561u], 8);
            std::memcpy(work->trits + position + 16, kTrits.values[upper / 6561u], 4);
        }
        const uint32_t tail = divide_small<6561u>(work);
        std::memcpy(work->trits + position, &kOctets.values[tail], 8);
    } else
#endif
    {
    // Four existing five-trit lookups share one seven-limb division. Since
    // 3**20=3486784401<2**32, the same exact uint64 limb division applies.
    // Consume only complete twenty-trit chunks; partial tails remain below.
        while (trits - position >= 20) {
            uint32_t digits = divide_small<3486784401u>(work);
            for (uint32_t chunk = 0; chunk < 4; ++chunk) {
                const uint32_t lookup = digits % 243;
                digits /= 243;
                for (uint32_t index = 0; index < 5; ++index)
                    work->trits[position++] = kTrits.values[lookup][index];
            }
        }
        for (; position < trits;) {
            const uint32_t take = static_cast<uint32_t>(trits - position < 5 ? trits - position : 5);
            const uint32_t digits = divide_trits(work, take);
            for (uint32_t index = 0; index < take; ++index)
                work->trits[position++] = kTrits.values[digits][index];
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
static int decode_group_literal(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
                                uint64_t group, GroupScratch* work) {
    constexpr uint32_t powers[6] = {1, 3, 9, 27, 81, 243};
    const uint64_t start = group * kGroup;
    const uint64_t trits = spec.count - start < kGroup ? spec.count - start : kGroup;
    const uint64_t first_bit = group * kFullBits;
    std::memset(work->limbs, 0, sizeof(work->limbs));
    for (uint64_t bit = 0; bit < kBits.values[trits]; ++bit) {
        const uint64_t source = first_bit + bit;
        work->limbs[bit / 32] |= uint32_t((codes[source / 8] >> (source % 8)) & 1u) << (bit % 32);
    }
    for (uint64_t position = 0; position < trits;) {
        const auto take = static_cast<uint32_t>(trits - position < 5 ? trits - position : 5);
        const uint32_t divisor = powers[take];
        uint64_t remainder = 0;
        for (int limb = 6; limb >= 0; --limb) {
            const uint64_t value = (remainder << 32) | work->limbs[limb];
            work->limbs[limb] = static_cast<uint32_t>(value / divisor);
            remainder = value % divisor;
        }
        for (uint32_t index = 0; index < take; ++index) {
            work->trits[position++] = static_cast<int8_t>(int(remainder % 3) - 1);
            remainder /= 3;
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
                            const Layout& spec, GroupScratch* work, bool accelerated = true) {
    if (spec.bits % 8 && (codes[spec.codes - 1] >> (spec.bits % 8))) return padding;
    for (uint64_t group = 0; group < spec.groups; ++group) {
        const int code = accelerated ? decode_group(codes, scales, spec, group, work)
            : decode_group_literal(codes, scales, spec, group, work);
        if (code) return code;
    }
    return ok;
}

#if defined(__APPLE__) && defined(__aarch64__)
// Like the ABI4 gather preflight, compare complete groups with the exact
// radix3 domain bound; there is no need to expand trits for validation.
constexpr unsigned kRankBytes = (kFullBits + 7) / 8;
struct FullRankLimit {
    uint8_t bytes[kRankBytes]{1};
    constexpr FullRankLimit() {
        for (unsigned trit = 0; trit < kGroup; ++trit) {
            unsigned carry = 0;
            for (unsigned byte = 0; byte < kRankBytes; ++byte) {
                const unsigned next = 3 * unsigned(bytes[byte]) + carry;
                bytes[byte] = static_cast<uint8_t>(next);
                carry = next >> 8;
            }
        }
    }
};
constexpr FullRankLimit kFullRankLimit{};

// Exactly the rank whose 128 radix3 digits are all one (zero trits).
// The aligned constants are not learned data or a new packing format.
struct NeutralRanks {
    uint8_t bytes[8][kRankBytes + 1]{};
    constexpr NeutralRanks() {
        for (unsigned bit = 0; bit + 1 < kFullBits; ++bit) {
            const unsigned digit = (kFullRankLimit.bytes[(bit + 1) / 8] >> ((bit + 1) % 8)) & 1;
            for (unsigned shift = 0; shift < 8; ++shift)
                bytes[shift][(bit + shift) / 8] |= uint8_t(digit << ((bit + shift) % 8));
        }
    }
};
constexpr NeutralRanks kNeutralRanks{};

// Called only after exact stream, activity and FPCR validation has succeeded.
// That same validator has already reconstructed the original final scratch,
// including the last full group's retained suffix if the terminal group is short.
__attribute__((noinline)) static bool emit_neutral_forward(const uint8_t* codes,
    const Layout& spec, const GroupScratch* work, uint64_t output_bytes, float* output) {
    const uint64_t terminal = spec.groups - 1;
    const size_t length = size_t(spec.count - terminal * kGroup);
    constexpr int8_t zero_trits[kGroup]{};
    if (std::memcmp(work->trits, zero_trits, length) != 0) return false;
    for (uint64_t group = 0; group < terminal; ++group) {
        const uint64_t bit = group * kFullBits;
        const unsigned shift = unsigned(bit % 8), count = (shift + kFullBits + 7) / 8;
        const uint8_t* source = codes + bit / 8;
        const uint8_t* neutral = kNeutralRanks.bytes[shift];
        const unsigned last_bits = (shift + kFullBits - 1) % 8 + 1;
        if (((source[0] ^ neutral[0]) & (0xffu << shift))
                || std::memcmp(source + 1, neutral + 1, count - 2) != 0
                || ((source[count - 1] ^ neutral[count - 1]) & ((1u << last_bits) - 1u)))
            return false;
    }
    // Each finite term is only signed zero; ascending additions from +0 in
    // RN remain +0. No IEEE exception, trit expansion or scratch write needed.
    std::memset(output, 0, size_t(output_bytes));
    return true;
}

static bool valid_full_rank(const uint8_t* codes, uint64_t first_bit) {
    const uint8_t* source = codes + first_bit / 8;
    const unsigned shift = unsigned(first_bit % 8);
    for (unsigned byte = kRankBytes; byte != 0;) {
        --byte;
        const unsigned remaining = kFullBits - byte * 8;
        const unsigned used = remaining < 8 ? remaining : 8;
        unsigned encoded = unsigned(source[byte]) >> shift;
        // A read across the byte boundary must own at least one of its bits.
        if (shift + used > 8) encoded |= unsigned(source[byte + 1]) << (8 - shift);
        encoded &= (1u << used) - 1;
        const unsigned limit = kFullRankLimit.bytes[byte];
        if (encoded != limit) return encoded < limit;
    }
    return false;
}

__attribute__((noinline)) static int validate_forward_streams(const uint8_t* codes, const uint8_t* scales,
                              const Layout& spec, GroupScratch* work) {
    if (spec.groups < 8) return validate_streams(codes, scales, spec, work);
    if (spec.bits % 8 && (codes[spec.codes - 1] >> (spec.bits % 8))) return padding;
    const uint64_t terminal = spec.groups - 1;
    uint64_t group = 0;
    for (; group < terminal; ++group) {
        if (!valid_full_rank(codes, group * kFullBits)) break;
        const uint16_t scale_bits = uint16_t(scales[2 * group]) | (uint16_t(scales[2 * group + 1]) << 8);
        if (scale_bits == 0 || scale_bits >= 0x7c00) break;
    }
    // A refused group inherits the last valid scale, and a partial group
    // inherits its predecessor's untouched trit suffix. Reconstitute those
    // exact scratch bytes using the existing literal decoder before return.
    if (group) {
        const int code = decode_group(codes, scales, spec, group - 1, work);
        if (code) return code;
    }
    return decode_group(codes, scales, spec, group, work);
}
#endif

static int finite_activity(const float* input, uint64_t count) {
    for (uint64_t index = 0; index < count; ++index) if (!std::isfinite(input[index])) return activity;
    return ok;
}

#if defined(__APPLE__) && defined(__aarch64__)
static bool forward_output_is_bounded(const float* input, uint64_t count, uint64_t width) {
    if (width > (uint64_t(1) << 20)) return false;
    uint64_t floating_control;
    // No traps, flush mode or nondefault rounding. Sticky flags can still
    // be set normally by the identical emitting arithmetic below.
    __asm__ volatile("mrs %0, fpcr" : "=r"(floating_control));
    if (floating_control != 0) return false;
    for (uint64_t index = 0; index < count; ++index) {
        if (std::fabs(input[index]) > 0x1p90f) return false;
    }
    // A weight has magnitude <=65504 <2**16. Each rounded double term
    // is bounded by 2**106. After j terms j*2**106 is exactly representable
    // (j<=2**20), so induction on the original addition order also bounds
    // every rounded partial sum. The final magnitude <=2**126 fits F32.
    return true;
}
#endif

// Scale is selected by FLAT logical index, not a whole-row multiplier.
template <bool WholeOctets = false>
static int forward_pass(const float* input, const uint8_t* codes, const uint8_t* scales,
                        const Layout& spec, uint64_t samples, uint64_t width, uint64_t rows,
                        float* output, GroupScratch* work, bool emit) {
    uint64_t sample = 0;
    // Four independent prompt samples share the decoded trits/scales. Every
    // sum keeps the identical ascending-column double multiplication/addition
    // sequence. Both validation/emission passes retain the caller's scratch.
    for (; samples - sample >= 4; sample += 4) {
        uint64_t loaded = std::numeric_limits<uint64_t>::max();
        for (uint64_t row = 0; row < rows; ++row) {
            double sums[4] = {0, 0, 0, 0};
            for (uint64_t column = 0; column < width; ++column) {
                const uint64_t logical = row * width + column, group = logical / kGroup;
                if (loaded != group) {
                    const int code = decode_group(codes, scales, spec, group, work);
                    if (code) return code;
                    loaded = group;
                }
                for (uint64_t lane = 0; lane < 4; ++lane)
                    sums[lane] += double(input[(sample + lane) * width + column])
                        * double(work->trits[logical % kGroup]) * double(work->shared_scale);
            }
            for (uint64_t lane = 0; lane < 4; ++lane) {
                if (!std::isfinite(sums[lane]) || std::fabs(sums[lane]) > std::numeric_limits<float>::max()) return result;
                if (emit) output[(sample + lane) * rows + row] = static_cast<float>(sums[lane]);
            }
        }
    }
    for (; sample < samples; ++sample) {
        uint64_t loaded = std::numeric_limits<uint64_t>::max();
        for (uint64_t row = 0; row < rows; ++row) {
            double sum = 0;
            for (uint64_t column = 0; column < width; ++column) {
                const uint64_t logical = row * width + column, group = logical / kGroup;
                if (loaded != group) {
                    const int code = decode_group<WholeOctets>(codes, scales, spec, group, work);
                    if (code) return code;
                    loaded = group;
                }
                sum += double(input[sample * width + column]) * double(work->trits[logical % kGroup])
                    * double(work->shared_scale);
            }
            if (!std::isfinite(sum) || std::fabs(sum) > std::numeric_limits<float>::max()) return result;
            if (emit) output[sample * rows + row] = static_cast<float>(sum);
        }
    }
    return ok;
}
static int adjoint_pass(const float* gradient, const uint8_t* codes, const uint8_t* scales,
                        const Layout& spec, uint64_t samples, uint64_t width, uint64_t rows,
                        float* output, GroupScratch* work, bool emit) {
    for (uint64_t sample = 0; sample < samples; ++sample) {
        uint64_t column = 0;
        // Four independent output columns share each current decoded group.
        // Every column still accumulates rows in precisely ascending order;
        // there is no horizontal floating reduction or learned-weight tile.
        for (; width - column >= 4; column += 4) {
            uint64_t loaded = std::numeric_limits<uint64_t>::max();
            double sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
            for (uint64_t row = 0; row < rows; ++row) {
                const auto add_lane = [&](uint64_t lane, double& sum) {
                    const uint64_t logical = row * width + column + lane, group = logical / kGroup;
                    if (loaded != group) {
                        const int code = decode_group(codes, scales, spec, group, work);
                        if (code) return code;
                        loaded = group;
                    }
                    sum += double(gradient[sample * rows + row]) * double(work->trits[logical % kGroup])
                        * double(work->shared_scale);
                    return int(ok);
                };
                int code = add_lane(0, sum0);
                if (code) return code;
                code = add_lane(1, sum1);
                if (code) return code;
                code = add_lane(2, sum2);
                if (code) return code;
                code = add_lane(3, sum3);
                if (code) return code;
            }
            if (!std::isfinite(sum0) || !std::isfinite(sum1) || !std::isfinite(sum2) || !std::isfinite(sum3)
                    || std::fabs(sum0) > std::numeric_limits<float>::max() || std::fabs(sum1) > std::numeric_limits<float>::max()
                    || std::fabs(sum2) > std::numeric_limits<float>::max() || std::fabs(sum3) > std::numeric_limits<float>::max()) return result;
            if (emit) {
                output[sample * width + column] = static_cast<float>(sum0);
                output[sample * width + column + 1] = static_cast<float>(sum1);
                output[sample * width + column + 2] = static_cast<float>(sum2);
                output[sample * width + column + 3] = static_cast<float>(sum3);
            }
        }
        for (; column < width; ++column) {
            uint64_t loaded = std::numeric_limits<uint64_t>::max();
            double sum = 0;
            for (uint64_t row = 0; row < rows; ++row) {
                const uint64_t logical = row * width + column, group = logical / kGroup;
                if (loaded != group) {
                    const int code = decode_group(codes, scales, spec, group, work);
                    if (code) return code;
                    loaded = group;
                }
                sum += double(gradient[sample * rows + row]) * double(work->trits[logical % kGroup])
                    * double(work->shared_scale);
            }
            if (!std::isfinite(sum) || std::fabs(sum) > std::numeric_limits<float>::max()) return result;
            if (emit) output[sample * width + column] = static_cast<float>(sum);
        }
    }
    return ok;
}

static int literal_pass(bool transpose, const float* input, const uint8_t* codes, const uint8_t* scales,
                        const Layout& spec, uint64_t samples, uint64_t width, uint64_t rows,
                        float* output, GroupScratch* work, bool emit) {
    const uint64_t incoming = transpose ? rows : width, outgoing = transpose ? width : rows;
    for (uint64_t sample = 0; sample < samples; ++sample) {
        uint64_t loaded = std::numeric_limits<uint64_t>::max();
        for (uint64_t out = 0; out < outgoing; ++out) {
            // The original forward keeps its decoded group across output
            // rows; the adjoint starts a fresh group for each output column.
            if (transpose) loaded = std::numeric_limits<uint64_t>::max();
            double sum = 0;
            for (uint64_t in = 0; in < incoming; ++in) {
                const uint64_t logical = transpose ? in * width + out : out * width + in;
                const uint64_t group = logical / kGroup;
                if (loaded != group) {
                    const int code = decode_group_literal(codes, scales, spec, group, work);
                    if (code) return code;
                    loaded = group;
                }
                sum += double(input[sample * incoming + in]) * double(work->trits[logical % kGroup])
                    * double(work->shared_scale);
            }
            if (!std::isfinite(sum) || std::fabs(sum) > std::numeric_limits<float>::max()) return result;
            if (emit) output[sample * outgoing + out] = static_cast<float>(sum);
        }
    }
    return ok;
}

#if defined(__APPLE__) && defined(__aarch64__)
template <bool BoundedForward = false, bool BoundedAdjoint = false, bool WholeOctets = false>
#endif
static int compute(bool transpose, const float* input, uint64_t input_elements,
                   const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
                   int64_t samples_arg, int64_t width_arg, int64_t rows_arg,
                   float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes,
                   bool accelerated = true) {
    if (samples_arg < 0 || width_arg <= 0 || rows_arg <= 0) return dimensions;
    const uint64_t samples = static_cast<uint64_t>(samples_arg), width = static_cast<uint64_t>(width_arg),
        rows = static_cast<uint64_t>(rows_arg);
    uint64_t count, expected_input, expected_output, input_bytes, output_bytes;
    if (!multiply(width, rows, &count)
        || !multiply(samples, transpose ? rows : width, &expected_input)
        || !multiply(samples, transpose ? width : rows, &expected_output)
        || !multiply(expected_input, sizeof(float), &input_bytes)
        || !multiply(expected_output, sizeof(float), &output_bytes)) return dimensions;
    if (input_elements != expected_input || output_elements != expected_output) return extent;
    Layout spec;
    int code = layout_for(count, code_bytes, scale_bytes, &spec);
    if (code) return code;
    Span in_span, codes_span, scales_span, out_span, scratch_span;
    GroupScratch* work;
    code = prepare_scratch(scratch_data, scratch_bytes, &work, &scratch_span);
    if (code) return code;
    if (!span_for(input, input_bytes, &in_span) || !span_for(codes, code_bytes, &codes_span)
        || !span_for(scales, scale_bytes, &scales_span) || !span_for(output, output_bytes, &out_span)
        || (input_bytes && reinterpret_cast<uintptr_t>(input) % alignof(float))
        || (output_bytes && reinterpret_cast<uintptr_t>(output) % alignof(float))) return pointer_or_alias;
    // Before ANY scratch/output write, reject writable/readable overlap.
    if (overlaps(out_span, scratch_span) || overlaps(out_span, in_span)
        || overlaps(out_span, codes_span) || overlaps(out_span, scales_span)
        || overlaps(scratch_span, in_span) || overlaps(scratch_span, codes_span)
        || overlaps(scratch_span, scales_span)) return pointer_or_alias;
    // Begin the trivial object's C++17 lifetime in caller-owned raw storage.
    // Default initialization has no writes/heap allocation; aliases were
    // rejected above, before even this placement construction.
    work = ::new (scratch_data) GroupScratch;
#if defined(__APPLE__) && defined(__aarch64__)
    if constexpr (BoundedForward) code = validate_forward_streams(codes, scales, spec, work);
    else
#endif
    code = validate_streams(codes, scales, spec, work, accelerated);
    if (code) return code;
    code = finite_activity(input, input_elements);
    if (code) return code;
    if (!accelerated) {
        code = literal_pass(transpose, input, codes, scales, spec, samples, width, rows, output, work, false);
        if (code) return code;
        return literal_pass(transpose, input, codes, scales, spec, samples, width, rows, output, work, true);
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if constexpr (BoundedForward) {
        if (samples && forward_output_is_bounded(input, input_elements, width)) {
            // Full source validation and the original nonalias/pin contract
            // already preclude a decode error. The proved bound precludes a
            // result error, so no dry run is needed before any output write.
            if (width >= 256 && codes[0] == kNeutralRanks.bytes[0][0]
                    && emit_neutral_forward(codes, spec, work, output_bytes, output)) return ok;
            if constexpr (WholeOctets)
                return forward_pass<true>(input, codes, scales, spec, samples, width, rows, output, work, true);
            return forward_pass(input, codes, scales, spec, samples, width, rows, output, work, true);
        }
    }
    if constexpr (BoundedAdjoint) {
        // The original adjoint reduces across rows, not width. The same
        // magnitude/FPCR proof bounds each ascending-row FP64 sum. Keep
        // literal rank/scale validation and the non-neutral emitting pass.
        if (forward_output_is_bounded(input, input_elements, rows)) {
            // A neutral stream also makes the terminal scratch suffix
            // identical even if transpose encounters a different penultimate
            // group from the validator.
            if (codes[0] == kNeutralRanks.bytes[0][0]
                    && emit_neutral_forward(codes, spec, work, output_bytes, output)) return ok;
            return adjoint_pass(input, codes, scales, spec, samples, width, rows, output, work, true);
        }
    }
#endif
    // First pass rejects an unrepresentable result before ANY output write.
    // Caller must keep source/input storage pinned and unchanged for both passes.
    code = transpose ? adjoint_pass(input, codes, scales, spec, samples, width, rows, output, work, false)
        : forward_pass(input, codes, scales, spec, samples, width, rows, output, work, false);
    if (code) return code;
    return transpose ? adjoint_pass(input, codes, scales, spec, samples, width, rows, output, work, true)
        : forward_pass(input, codes, scales, spec, samples, width, rows, output, work, true);
}
#if defined(__APPLE__) && defined(__aarch64__)
// Keep the selected specialization out of the ordinary ABI entry's frame.
__attribute__((noinline)) static int multi_sample_adjoint(
    const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples, int64_t width, int64_t rows,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    return compute<false, true>(true, input, input_elements, codes, code_bytes, scales, scale_bytes,
        samples, width, rows, output, output_elements, scratch_data, scratch_bytes);
}
#endif
} // namespace

OMNI_BASIC_EXPORT int omni_basic_radix3_kernel_abi() { return 3; }

OMNI_BASIC_EXPORT int omni_basic_radix3_validate(
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    uint64_t count, void* scratch_data, uint64_t scratch_bytes) {
    Layout spec;
    int code = layout_for(count, code_bytes, scale_bytes, &spec);
    if (code) return code;
    Span codes_span, scales_span, scratch_span;
    GroupScratch* work;
    code = prepare_scratch(scratch_data, scratch_bytes, &work, &scratch_span);
    if (code) return code;
    if (!span_for(codes, code_bytes, &codes_span) || !span_for(scales, scale_bytes, &scales_span)
        || overlaps(scratch_span, codes_span) || overlaps(scratch_span, scales_span)) return pointer_or_alias;
    work = ::new (scratch_data) GroupScratch;
    return validate_streams(codes, scales, spec, work);
}

OMNI_BASIC_EXPORT int omni_basic_radix3_forward_f32(
    const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples, int64_t width, int64_t rows,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
#if defined(__APPLE__) && defined(__aarch64__)
    // Measured Basic SwiGLU up projection; all its ranks are full groups.
    // Keep the original caller validation, neutral shortcut and FP sum.
    if (samples == 1 && width == 1024 && rows == 6144 && qualified_octet_host()) {
        return compute<true, false, true>(false, input, input_elements, codes, code_bytes, scales, scale_bytes,
            samples, width, rows, output, output_elements, scratch_data, scratch_bytes);
    }
    // The separate forward specialization leaves adjoint and small calls
    // in the original implementation. Test the group cutoff without ever
    // multiplying unvalidated signed dimensions.
    if (samples >= 0 && width > 0 && width <= (int64_t(1) << 20) && rows > 0
            && uint64_t(width) > (7 * kGroup) / uint64_t(rows)) {
        return compute<true>(false, input, input_elements, codes, code_bytes, scales, scale_bytes,
            samples, width, rows, output, output_elements, scratch_data, scratch_bytes);
    }
#endif
    return compute(false, input, input_elements, codes, code_bytes, scales, scale_bytes,
        samples, width, rows, output, output_elements, scratch_data, scratch_bytes);
}

OMNI_BASIC_EXPORT int omni_basic_radix3_input_gradient_f32(
    const float* gradient, uint64_t gradient_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples, int64_t width, int64_t rows,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (samples >= 2 && width >= 16 && rows > 0 && rows <= (int64_t(1) << 20)
            && uint64_t(width) > (7 * kGroup) / uint64_t(rows)) {
        return multi_sample_adjoint(gradient, gradient_elements, codes, code_bytes, scales, scale_bytes,
            samples, width, rows, output, output_elements, scratch_data, scratch_bytes);
    }
#endif
    return compute(true, gradient, gradient_elements, codes, code_bytes, scales, scale_bytes,
        samples, width, rows, output, output_elements, scratch_data, scratch_bytes);
}

OMNI_BASIC_EXPORT int omni_basic_radix3_forward_f32_literal(
    const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples, int64_t width, int64_t rows,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    return compute(false, input, input_elements, codes, code_bytes, scales, scale_bytes,
        samples, width, rows, output, output_elements, scratch_data, scratch_bytes, false);
}

OMNI_BASIC_EXPORT int omni_basic_radix3_input_gradient_f32_literal(
    const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples, int64_t width, int64_t rows,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    return compute(true, input, input_elements, codes, code_bytes, scales, scale_bytes,
        samples, width, rows, output, output_elements, scratch_data, scratch_bytes, false);
}
