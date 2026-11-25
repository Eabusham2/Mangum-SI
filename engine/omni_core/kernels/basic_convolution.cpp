#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

#if defined(_WIN32)
#define OMNI_BASIC_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_BASIC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Separate Basic CONVOLUTION ABI6, numeric zero padding only. No old ABI
// source/artifact, floating learned master, strength, cache, heap or im2col.
// The caller must pin/fence ALL readable operands through BOTH output passes.
static_assert(sizeof(void*) == 8, "Basic kernels require a64-bit process");
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "Basic activity must use IEEE binary32");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "Basic accumulation must use IEEE binary64");

namespace {
constexpr uint64_t kSafe = (uint64_t(1) << 53) - 1, kGroup = 128, kFullBits = 203;
constexpr uint64_t kGeometryWords = 25;
struct BitsTable {
    uint8_t values[129]{};
    constexpr BitsTable() {
        uint32_t power[7] = {1, 0, 0, 0, 0, 0, 0};
        for (unsigned count = 1; count <= 128; ++count) {
            uint64_t carry = 0;
            for (unsigned limb = 0; limb < 7; ++limb) {
                const uint64_t product = uint64_t(power[limb]) * 3 + carry;
                power[limb] = static_cast<uint32_t>(product); carry = product >> 32;
            }
            unsigned top = 6;
            while (top && !power[top]) --top;
            uint32_t high = power[top]; unsigned bits = top * 32;
            while (high) { ++bits; high >>= 1; }
            values[count] = static_cast<uint8_t>(bits);
        }
    }
};
constexpr BitsTable kBits{};
static_assert(kBits.values[128] == 203, "Basic full rank width must be203");
constexpr uint32_t kSmallPowers[6] = {1, 3, 9, 27, 81, 243};
enum Status { ok = 0, dimensions = 1, extent = 2, rank = 3, padding = 4,
    scale = 5, scratch = 6, pointer_or_alias = 7, activity = 8, result = 9 };
struct GroupScratch { uint32_t limbs[7]; int8_t trits[128]; float shared_scale; };
static_assert(sizeof(GroupScratch) == 160 && alignof(GroupScratch) == 4,
              "ABI6 has one fixed caller-admitted group decode window");
struct Layout { uint64_t count, groups, bits, codes, scales; };
struct Span { uintptr_t first, end; uint64_t bytes; };
struct Geometry {
    uint64_t dimensions, batch, inputs, outputs, groups, in_group, out_group;
    uint64_t input[3], kernel[3], stride[3], pad[3], dilation[3], extra[3], output[3];
    uint64_t input_positions, output_positions, kernel_count, columns, rows, weights;
    uint64_t input_elements, output_elements, input_bytes, output_bytes;
    bool transposed;
};
static bool multiply(uint64_t left, uint64_t right, uint64_t* output) {
    if (left > kSafe || right > kSafe || (right && left > kSafe / right)) return false;
    *output = left * right; return true;
}
static bool add(uint64_t left, uint64_t right, uint64_t* output) {
    if (left > kSafe || right > kSafe || left > kSafe - right) return false;
    *output = left + right; return true;
}
static bool span_for(const void* pointer, uint64_t bytes, Span* span) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(pointer);
    if ((bytes && !pointer) || bytes > std::numeric_limits<uintptr_t>::max() - first) return false;
    *span = {first, first + static_cast<uintptr_t>(bytes), bytes}; return true;
}
static bool overlaps(const Span& left, const Span& right) {
    return left.bytes && right.bytes && left.first < right.end && right.first < left.end;
}
static bool safe_word(int64_t value, uint64_t minimum, uint64_t* output) {
    if (value < 0 || uint64_t(value) < minimum || uint64_t(value) > kSafe) return false;
    *output = uint64_t(value); return true;
}
static int geometry_for(const int64_t* words, uint64_t count, Geometry* g, Span* source) {
    if (count != kGeometryWords) return extent;
    if (!span_for(words, kGeometryWords * sizeof(int64_t), source)
        || reinterpret_cast<uintptr_t>(words) % alignof(int64_t)) return pointer_or_alias;
    if (words[0] != 1 || words[1] < 1 || words[1] > 3 || (words[2] != 0 && words[2] != 1)) return dimensions;
    g->dimensions = uint64_t(words[1]); g->transposed = words[2] != 0;
    if (!safe_word(words[3], 0, &g->batch) || !safe_word(words[4], 1, &g->inputs)
        || !safe_word(words[5], 1, &g->outputs) || !safe_word(words[6], 1, &g->groups)
        || g->inputs % g->groups || g->outputs % g->groups) return dimensions;
    g->in_group = g->inputs / g->groups; g->out_group = g->outputs / g->groups;
    g->input_positions = g->output_positions = g->kernel_count = 1;
    for (uint64_t axis = 0; axis < 3; ++axis) {
        if (!safe_word(words[7 + axis], 1, &g->input[axis])
            || !safe_word(words[10 + axis], 1, &g->kernel[axis])
            || !safe_word(words[13 + axis], 1, &g->stride[axis])
            || !safe_word(words[16 + axis], 0, &g->pad[axis])
            || !safe_word(words[19 + axis], 1, &g->dilation[axis])
            || !safe_word(words[22 + axis], 0, &g->extra[axis])) return dimensions;
        if (axis >= g->dimensions && (g->input[axis] != 1 || g->kernel[axis] != 1 || g->stride[axis] != 1
            || g->pad[axis] != 0 || g->dilation[axis] != 1 || g->extra[axis] != 0)) return dimensions;
        if ((!g->transposed && g->extra[axis]) || (g->transposed
            && g->extra[axis] >= (g->stride[axis] > g->dilation[axis] ? g->stride[axis] : g->dilation[axis]))) return dimensions;
        uint64_t reach, twice_pad, expanded;
        if (!multiply(g->dilation[axis], g->kernel[axis] - 1, &reach)
            || !multiply(2, g->pad[axis], &twice_pad)) return dimensions;
        if (g->transposed) {
            if (!multiply(g->input[axis] - 1, g->stride[axis], &expanded)
                || !add(expanded, reach, &expanded) || !add(expanded, g->extra[axis], &expanded)
                || !add(expanded, 1, &expanded) || expanded <= twice_pad) return dimensions;
            g->output[axis] = expanded - twice_pad;
        } else {
            if (!add(g->input[axis], twice_pad, &expanded) || expanded <= reach) return dimensions;
            g->output[axis] = (expanded - reach - 1) / g->stride[axis] + 1;
        }
        if (!multiply(g->input_positions, g->input[axis], &g->input_positions)
            || !multiply(g->output_positions, g->output[axis], &g->output_positions)
            || !multiply(g->kernel_count, g->kernel[axis], &g->kernel_count)) return dimensions;
    }
    g->columns = g->in_group; g->rows = g->outputs;
    if (g->transposed) {
        if (!multiply(g->rows, g->kernel_count, &g->rows)) return dimensions;
    } else if (!multiply(g->columns, g->kernel_count, &g->columns)) return dimensions;
    if (!multiply(g->rows, g->columns, &g->weights)
        || !multiply(g->inputs, g->input_positions, &g->input_elements)
        || !multiply(g->batch, g->input_elements, &g->input_elements)
        || !multiply(g->outputs, g->output_positions, &g->output_elements)
        || !multiply(g->batch, g->output_elements, &g->output_elements)
        || !multiply(g->input_elements, sizeof(float), &g->input_bytes)
        || !multiply(g->output_elements, sizeof(float), &g->output_bytes)) return dimensions;
    // Even the activity-only derivative must describe a representable exact
    // canonical flat128 stream; it cannot admit a wider phantom learned owner.
    if (g->weights / kGroup > (kSafe - kBits.values[g->weights % kGroup]) / kFullBits) return dimensions;
    return ok;
}
static int layout_for(uint64_t count, uint64_t codes, uint64_t scales, Layout* spec) {
    const uint64_t full = count / kGroup, tail = count % kGroup;
    if (count > kSafe || full > (kSafe - kBits.values[tail]) / kFullBits) return dimensions;
    const uint64_t bits = full * kFullBits + kBits.values[tail], groups = full + uint64_t(tail != 0);
    if (groups > kSafe / 2) return dimensions;
    const uint64_t code_count = bits / 8 + uint64_t(bits % 8 != 0), scale_count = groups * 2;
    if (codes != code_count || scales != scale_count) return extent;
    *spec = {count, groups, bits, code_count, scale_count}; return ok;
}
static uint32_t divide_small(GroupScratch* work, uint32_t divisor) {
    uint64_t remainder = 0;
    for (int limb = 6; limb >= 0; --limb) {
        const uint64_t current = (remainder << 32) | work->limbs[limb];
        work->limbs[limb] = static_cast<uint32_t>(current / divisor); remainder = current % divisor;
    }
    return static_cast<uint32_t>(remainder);
}
static int decode_group(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
                        uint64_t group, GroupScratch* work) {
    const uint64_t start = group * kGroup, trits = spec.count - start < kGroup ? spec.count - start : kGroup;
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
            work->trits[position++] = static_cast<int8_t>(int(digits % 3) - 1); digits /= 3;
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
static int validate_streams(const uint8_t* codes, const uint8_t* scales, const Layout& spec, GroupScratch* work) {
    if (spec.bits % 8 && (codes[spec.codes - 1] >> (spec.bits % 8))) return padding;
    for (uint64_t group = 0; group < spec.groups; ++group) {
        const int code = decode_group(codes, scales, spec, group, work); if (code) return code;
    }
    return ok;
}
static int finite_activity(const float* input, uint64_t count) {
    for (uint64_t index = 0; index < count; ++index) if (!std::isfinite(input[index])) return activity;
    return ok;
}
static int weight_at(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
                     uint64_t logical, uint64_t* loaded, GroupScratch* work, double* value) {
    const uint64_t group = logical / kGroup;
    if (*loaded != group) {
        const int code = decode_group(codes, scales, spec, group, work); if (code) return code;
        *loaded = group;
    }
    *value = double(work->trits[logical % kGroup]) * double(work->shared_scale); return ok;
}
static void unravel(uint64_t index, const uint64_t* shape, uint64_t* coordinate) {
    for (int axis = 2; axis >= 0; --axis) { coordinate[axis] = index % shape[axis]; index /= shape[axis]; }
}
static uint64_t flatten(const uint64_t* coordinate, const uint64_t* shape) {
    return (coordinate[0] * shape[1] + coordinate[1]) * shape[2] + coordinate[2];
}
static bool direct_position(const Geometry& g, const uint64_t* source, const uint64_t* kernel,
                            const uint64_t* target_shape, uint64_t* target) {
    for (uint64_t axis = 0; axis < 3; ++axis) {
        const int64_t location = int64_t(source[axis] * g.stride[axis] + kernel[axis] * g.dilation[axis]) - int64_t(g.pad[axis]);
        if (location < 0 || uint64_t(location) >= target_shape[axis]) return false;
        target[axis] = uint64_t(location);
    }
    return true;
}
static bool inverse_position(const Geometry& g, const uint64_t* target, const uint64_t* kernel,
                             const uint64_t* source_shape, uint64_t* source) {
    for (uint64_t axis = 0; axis < 3; ++axis) {
        const int64_t numerator = int64_t(target[axis] + g.pad[axis]) - int64_t(kernel[axis] * g.dilation[axis]);
        if (numerator < 0 || uint64_t(numerator) % g.stride[axis]) return false;
        const uint64_t location = uint64_t(numerator) / g.stride[axis];
        if (location >= source_shape[axis]) return false;
        source[axis] = location;
    }
    return true;
}
static uint64_t weight_index(const Geometry& g, uint64_t output, uint64_t input, uint64_t kernel) {
    return g.transposed ? (output * g.kernel_count + kernel) * g.in_group + input
        : output * g.columns + input * g.kernel_count + kernel;
}
static bool representable(double value) {
    return std::isfinite(value) && std::fabs(value) <= std::numeric_limits<float>::max();
}
static int projection_pass(bool adjoint, const Geometry& g, const float* input, const uint8_t* codes,
                            const uint8_t* scales, const Layout& spec, float* output, GroupScratch* work, bool emit) {
    const uint64_t channels = adjoint ? g.inputs : g.outputs, positions = adjoint ? g.input_positions : g.output_positions;
    const uint64_t* shape = adjoint ? g.input : g.output;
    for (uint64_t batch = 0; batch < g.batch; ++batch) {
        for (uint64_t channel = 0; channel < channels; ++channel) {
            const uint64_t group = channel / (adjoint ? g.in_group : g.out_group);
            for (uint64_t position = 0; position < positions; ++position) {
                uint64_t coordinate[3], kernel[3], source[3]; unravel(position, shape, coordinate);
                uint64_t loaded = std::numeric_limits<uint64_t>::max(); double sum = 0;
                const uint64_t opposite = adjoint ? g.out_group : g.in_group;
                for (uint64_t local = 0; local < opposite; ++local) {
                    const uint64_t in_channel = adjoint ? channel : group * g.in_group + local;
                    const uint64_t out_channel = adjoint ? group * g.out_group + local : channel;
                    for (uint64_t item = 0; item < g.kernel_count; ++item) {
                        unravel(item, g.kernel, kernel);
                        // Ordinary forward / transpose dx use the direct map;
                        // transpose forward / ordinary dx use its divisibility-aware inverse.
                        const bool direct = adjoint == g.transposed;
                        const uint64_t* opposite_shape = adjoint ? g.output : g.input;
                        if (!(direct ? direct_position(g, coordinate, kernel, opposite_shape, source)
                            : inverse_position(g, coordinate, kernel, opposite_shape, source))) continue;
                        const uint64_t logical = weight_index(g, out_channel, in_channel % g.in_group, item);
                        double weight; const int code = weight_at(codes, scales, spec, logical, &loaded, work, &weight);
                        if (code) return code;
                        const uint64_t source_index = adjoint
                            ? (batch * g.outputs + out_channel) * g.output_positions + flatten(source, g.output)
                            : (batch * g.inputs + in_channel) * g.input_positions + flatten(source, g.input);
                        sum += double(input[source_index]) * weight;
                    }
                }
                if (!representable(sum)) return result;
                if (emit) output[(batch * channels + channel) * positions + position] = static_cast<float>(sum);
            }
        }
    }
    return ok;
}

#if defined(__APPLE__) && defined(__aarch64__)
enum class ABI6SpatialRoute { literal, bounded, checked_dry };

__attribute__((noinline)) static ABI6SpatialRoute abi6_spatial_route(const Geometry& g, const float* input) {
    // Same original flat packed stream/pointers, and only the K3/S2/P1/D1
    // even-axis geometry whose right/bottom/output-final contacts are valid.
    if (g.transposed || g.batch != 1 || g.groups != 1 || g.columns > 512
            || g.stride[0] != 2 || g.stride[1] != 2 || g.pad[0] != 1 || g.pad[1] != 1
            || g.dilation[0] != 1 || g.dilation[1] != 1 || g.input[0] < 8 || g.input[1] < 8
            || g.input_elements < 256 || (g.input[0] & 1) || (g.input[1] & 1)) return ABI6SpatialRoute::literal;
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    if (fpcr != 0) return ABI6SpatialRoute::literal;
    // IEEE little-endian Darwin. No floating conversion (or exception) when
    // classifying. Follow original scalar validation for non-finite data.
    // The original bound for skipping the dry pass has not moved. Above the
    // bound, validate every original finite F32 sum in a genuine dry pass.
    constexpr uint32_t bound = (127u + 96u) << 23;
    bool in_range = true;
    for (uint64_t i = 0; i < g.input_elements; ++i) {
        uint32_t word;
        std::memcpy(&word, input + i, sizeof(word));
        const uint32_t magnitude = word & 0x7fffffffu;
        if (magnitude >= 0x7f800000u) return ABI6SpatialRoute::literal;
        if (magnitude > bound) in_range = false;
    }
    return in_range ? ABI6SpatialRoute::bounded : ABI6SpatialRoute::checked_dry;
}

template <bool Emit>
__attribute__((noinline)) static int abi6_spatial_pass(
        const Geometry& g, const float* input, const uint8_t* codes, const uint8_t* scales,
        const Layout& spec, float* output, GroupScratch* work) {
    constexpr uint64_t lane_count = 8;
    const uint64_t input_width = g.input[1], output_width = g.output[1];
    for (uint64_t channel = 0; channel < g.outputs; ++channel) {
        for (uint64_t oy = 0; oy < g.output[0]; ++oy) {
            const int64_t top = int64_t(2 * oy) - 1;
            for (uint64_t ox = 0; ox < output_width; ox += lane_count) {
                const uint64_t width_left = output_width - ox;
                const uint64_t lanes = width_left < lane_count ? width_left : lane_count;
                uint64_t loaded = std::numeric_limits<uint64_t>::max();
                double sums[lane_count] = {};
                // Preserve the input-channel/ky/kx order for each output.
                // Only the reads of identical radix3 group data are shared.
                for (uint64_t c = 0; c < g.inputs; ++c) {
                    const uint64_t source_base = c * g.input_positions;
                    const uint64_t weight_base = channel * g.columns + c * 9;
                    for (uint64_t ky = top < 0 ? 1 : 0; ky < 3; ++ky) {
                        const uint64_t y_offset = source_base + uint64_t(top + int64_t(ky)) * input_width;
                        for (uint64_t kx = 0; kx < 3; ++kx) {
                            const int64_t left = int64_t(2 * ox + kx) - 1;
                            const uint64_t first_lane = left < 0 ? 1 : 0;
                            if (first_lane == lanes) continue;
                            double weight;
                            const int code = weight_at(codes, scales, spec, weight_base + ky * 3 + kx,
                                                       &loaded, work, &weight);
                            if (code) return code;
                            for (uint64_t lane = first_lane; lane < lanes; ++lane) {
                                const uint64_t ix = uint64_t(left + int64_t(2 * lane));
                                sums[lane] += double(input[y_offset + ix]) * weight;
                            }
                        }
                    }
                }
                const uint64_t dest = channel * g.output_positions + oy * output_width + ox;
                for (uint64_t lane = 0; lane < lanes; ++lane) {
                    if (!representable(sums[lane])) return result;
                    if constexpr (Emit) output[dest + lane] = static_cast<float>(sums[lane]);
                }
            }
        }
    }
    return ok;
}

__attribute__((noinline)) static bool abi6_spatial_dry_ok(
        const Geometry& g, const float* input, const uint8_t* codes, const uint8_t* scales,
        const Layout& spec, GroupScratch* work) {
    // No writes to the output are possible here. A failure can be observed
    // in a different internal tile order, so publish its *literal* failure:
    // restore the exact byte representation and FP state before old dry run.
    uint8_t prior[sizeof(GroupScratch)];
    std::memcpy(prior, work, sizeof(prior));
    uint64_t status;
    __asm__ volatile("mrs %0, fpsr" : "=r"(status) :: "memory");
    if (abi6_spatial_pass<false>(g, input, codes, scales, spec, nullptr, work) == ok) return true;
    std::memcpy(work, prior, sizeof(prior));
    __asm__ volatile("msr fpsr, %0" :: "r"(status) : "memory");
    return false;
}
#endif

static int projection(bool adjoint, const int64_t* words, uint64_t words_count,
                        const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
                        const uint8_t* scales, uint64_t scale_bytes, float* output, uint64_t output_elements,
                        void* scratch_data, uint64_t scratch_bytes, bool accelerated = true) {
    Geometry g; Span geometry_span; int code = geometry_for(words, words_count, &g, &geometry_span); if (code) return code;
    if (input_elements != (adjoint ? g.output_elements : g.input_elements)
        || output_elements != (adjoint ? g.input_elements : g.output_elements)) return extent;
    Layout spec; code = layout_for(g.weights, code_bytes, scale_bytes, &spec); if (code) return code;
    if (scratch_bytes != sizeof(GroupScratch) || reinterpret_cast<uintptr_t>(scratch_data) % alignof(GroupScratch)) return scratch;
    Span in, packed, shared, out, temporary;
    if (!span_for(input, adjoint ? g.output_bytes : g.input_bytes, &in)
        || !span_for(codes, code_bytes, &packed) || !span_for(scales, scale_bytes, &shared)
        || !span_for(output, adjoint ? g.input_bytes : g.output_bytes, &out)
        || !span_for(scratch_data, scratch_bytes, &temporary)
        || (in.bytes && reinterpret_cast<uintptr_t>(input) % alignof(float))
        || (out.bytes && reinterpret_cast<uintptr_t>(output) % alignof(float))
        || overlaps(out, in) || overlaps(out, packed) || overlaps(out, shared) || overlaps(out, geometry_span)
        || overlaps(out, temporary) || overlaps(temporary, in) || overlaps(temporary, packed)
        || overlaps(temporary, shared) || overlaps(temporary, geometry_span)) return pointer_or_alias;
    GroupScratch* work = ::new (scratch_data) GroupScratch; // AFTER all writable overlap checks.
    code = validate_streams(codes, scales, spec, work); if (code) return code;
#if defined(__APPLE__) && defined(__aarch64__)
    const auto route = accelerated && !adjoint && g.dimensions == 2 && g.kernel[0] == 3 && g.kernel[1] == 3
        ? abi6_spatial_route(g, input) : ABI6SpatialRoute::literal;
    if (route == ABI6SpatialRoute::bounded)
        return abi6_spatial_pass<true>(g, input, codes, scales, spec, output, work);
#endif
    code = finite_activity(input, input_elements); if (code) return code;
#if defined(__APPLE__) && defined(__aarch64__)
    if (route == ABI6SpatialRoute::checked_dry && abi6_spatial_dry_ok(g, input, codes, scales, spec, work))
        return abi6_spatial_pass<true>(g, input, codes, scales, spec, output, work);
#endif
    code = projection_pass(adjoint, g, input, codes, scales, spec, output, work, false); if (code) return code;
    return projection_pass(adjoint, g, input, codes, scales, spec, output, work, true);
}
#if defined(__APPLE__) && defined(__aarch64__)
template <bool Capture = false>
#endif
static int derivative_pass(const Geometry& g, const float* input, const float* downstream,
                            uint64_t first, uint64_t count, float* output, bool emit
#if defined(__APPLE__) && defined(__aarch64__)
                            , double* approved = nullptr
#endif
                            ) {
    for (uint64_t offset = 0; offset < count; ++offset) {
        const uint64_t logical = first + offset, row = logical / g.columns, column = logical % g.columns;
        const uint64_t out_channel = g.transposed ? row / g.kernel_count : row;
        const uint64_t item = g.transposed ? row % g.kernel_count : column % g.kernel_count;
        const uint64_t local_input = g.transposed ? column : column / g.kernel_count;
        const uint64_t in_channel = (out_channel / g.out_group) * g.in_group + local_input;
        uint64_t kernel[3]; unravel(item, g.kernel, kernel); double sum = 0;
        const uint64_t positions = g.transposed ? g.input_positions : g.output_positions;
        const uint64_t* shape = g.transposed ? g.input : g.output;
        for (uint64_t batch = 0; batch < g.batch; ++batch) {
            for (uint64_t position = 0; position < positions; ++position) {
                uint64_t coordinate[3], mapped[3]; unravel(position, shape, coordinate);
                if (!direct_position(g, coordinate, kernel, g.transposed ? g.output : g.input, mapped)) continue;
                const uint64_t input_position = g.transposed ? position : flatten(mapped, g.input);
                const uint64_t output_position = g.transposed ? flatten(mapped, g.output) : position;
                sum += double(input[(batch * g.inputs + in_channel) * g.input_positions + input_position])
                    * double(downstream[(batch * g.outputs + out_channel) * g.output_positions + output_position]);
            }
        }
        if (!representable(sum)) return result;
#if defined(__APPLE__) && defined(__aarch64__)
        if constexpr (Capture) approved[offset] = sum;
        else
#endif
        if (emit) output[offset] = static_cast<float>(sum);
    }
    return ok;
}

#if defined(__APPLE__) && defined(__aarch64__)
__attribute__((noinline)) static int buffered_derivative(
    const Geometry& g, const float* input, const float* downstream, uint64_t first,
    uint64_t count, float* output) {
    // One bounded binary64 group, covered by the existing per-call native
    // workspace admission. Preserve accumulation and reject-before-output;
    // narrow only after the entire group has passed the same checks.
    double approved[kGroup];
    const int code = derivative_pass<true>(g, input, downstream, first, count, nullptr, false, approved);
    if (code) return code;
    for (uint64_t offset = 0; offset < count; ++offset) output[offset] = static_cast<float>(approved[offset]);
    return ok;
}
#endif
// One exact canonical flat128 tail/full group. No learned codes/scales or
// averaging, optimizer, RNG, allocation or canonical write is involved.
static int derivative_group(
    const int64_t* geometry, uint64_t geometry_words, const float* input, uint64_t input_elements,
    const float* downstream, uint64_t downstream_elements, int64_t group_index,
    float* output, uint64_t output_elements, bool accelerated) {
    Geometry g; Span geometry_span; int code = geometry_for(geometry, geometry_words, &g, &geometry_span); if (code) return code;
    if (input_elements != g.input_elements || downstream_elements != g.output_elements) return extent;
    const uint64_t groups = g.weights / kGroup + uint64_t(g.weights % kGroup != 0);
    if (group_index < 0 || uint64_t(group_index) >= groups) return dimensions;
    const uint64_t first = uint64_t(group_index) * kGroup, count = g.weights - first < kGroup ? g.weights - first : kGroup;
    if (output_elements != count) return extent;
    Span in, down, out;
    if (!span_for(input, g.input_bytes, &in) || !span_for(downstream, g.output_bytes, &down)
        || !span_for(output, count * sizeof(float), &out)
        || (in.bytes && reinterpret_cast<uintptr_t>(input) % alignof(float))
        || (down.bytes && reinterpret_cast<uintptr_t>(downstream) % alignof(float))
        || reinterpret_cast<uintptr_t>(output) % alignof(float)
        || overlaps(out, in) || overlaps(out, down) || overlaps(out, geometry_span)) return pointer_or_alias;
    code = finite_activity(input, input_elements); if (code) return code;
    code = finite_activity(downstream, downstream_elements); if (code) return code;
#if defined(__APPLE__) && defined(__aarch64__)
    if (accelerated && count >= 32 && g.batch != 0 && (g.transposed ? g.input_positions : g.output_positions) >= 8) {
        uint64_t floating_control;
        __asm__ volatile("mrs %0, fpcr" : "=r"(floating_control));
        if (floating_control == 0) return buffered_derivative(g, input, downstream, first, count, output);
    }
#endif
    code = derivative_pass(g, input, downstream, first, count, output, false); if (code) return code;
    return derivative_pass(g, input, downstream, first, count, output, true);
}
} // namespace

OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_kernel_abi() { return 6; }

OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_forward_f32(
    const int64_t* geometry, uint64_t geometry_words, const float* input, uint64_t input_elements,
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    return projection(false, geometry, geometry_words, input, input_elements, codes, code_bytes,
        scales, scale_bytes, output, output_elements, scratch_data, scratch_bytes);
}

OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_input_gradient_f32(
    const int64_t* geometry, uint64_t geometry_words, const float* downstream, uint64_t downstream_elements,
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    return projection(true, geometry, geometry_words, downstream, downstream_elements, codes, code_bytes,
        scales, scale_bytes, output, output_elements, scratch_data, scratch_bytes);
}

OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_derivative_group_f32(
    const int64_t* geometry, uint64_t geometry_words, const float* input, uint64_t input_elements,
    const float* downstream, uint64_t downstream_elements, int64_t group_index,
    float* output, uint64_t output_elements) {
    return derivative_group(geometry, geometry_words, input, input_elements, downstream, downstream_elements,
        group_index, output, output_elements, true);
}

// Explicit literal entries share ABI6 geometry, validation and buffers. No
// process-global setting can leak between concurrent operations or brains.
OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_forward_f32_literal(
    const int64_t* geometry, uint64_t geometry_words, const float* input, uint64_t input_elements,
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    return projection(false, geometry, geometry_words, input, input_elements, codes, code_bytes,
        scales, scale_bytes, output, output_elements, scratch_data, scratch_bytes, false);
}

OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_derivative_group_f32_literal(
    const int64_t* geometry, uint64_t geometry_words, const float* input, uint64_t input_elements,
    const float* downstream, uint64_t downstream_elements, int64_t group_index,
    float* output, uint64_t output_elements) {
    return derivative_group(geometry, geometry_words, input, input_elements, downstream, downstream_elements,
        group_index, output, output_elements, false);
}
