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

// Separate Basic TABLE ABI4. The canonical radix3 codec mirrors ABI3;
// the original ABI3 source/artifact is not modified. No strength/mirror/heap.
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
    scale = 5, scratch = 6, pointer_or_alias = 7, activity = 8, result = 9, bad_index = 10
};
struct GroupScratch { uint32_t limbs[7]; int8_t trits[128]; float shared_scale; };
static_assert(sizeof(GroupScratch) == 160 && alignof(GroupScratch) == 4,
              "Basic group scratch has a fixed caller-admitted extent");
struct TableScratch { GroupScratch group; double product[128]; double norm[128]; };
static_assert(sizeof(TableScratch) == 2208 && alignof(TableScratch) == 8,
              "Table ABI4 has bounded derived statistics, not a learned matrix");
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
    if (bytes < sizeof(TableScratch) || reinterpret_cast<uintptr_t>(data) % alignof(TableScratch)) return scratch;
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

#if defined(__APPLE__) && defined(__aarch64__)
// Gather usually touches only a few groups, but the full packed authority
// must still validate before any output. Compare each rank with 3**trits
// without materializing the trits of groups the caller did not select.
constexpr unsigned kRankBytes = (kFullBits + 7) / 8;
struct RankLimits {
    uint8_t values[kGroup + 1][kRankBytes]{};
    constexpr RankLimits() {
        values[0][0] = 1;
        for (unsigned count = 1; count <= kGroup; ++count) {
            unsigned carry = 0;
            for (unsigned byte = 0; byte < kRankBytes; ++byte) {
                const unsigned product = 3 * unsigned(values[count - 1][byte]) + carry;
                values[count][byte] = static_cast<uint8_t>(product);
                carry = product >> 8;
            }
        }
    }
};
constexpr RankLimits kRankLimits{};

static bool valid_gather_rank(const uint8_t* codes, uint64_t first_bit, uint64_t trits) {
    const uint8_t* source = codes + first_bit / 8;
    const unsigned shift = unsigned(first_bit % 8);
    const unsigned bits = kBits.values[trits];
    for (unsigned byte = (bits + 7) / 8; byte != 0;) {
        --byte;
        const unsigned remaining = bits - byte * 8;
        const unsigned used = remaining < 8 ? remaining : 8;
        unsigned value = unsigned(source[byte]) >> shift;
        // Do not touch the next byte unless this rank owns some of its bits.
        if (shift + used > 8) value |= unsigned(source[byte + 1]) << (8 - shift);
        value &= (1u << used) - 1;
        const unsigned limit = kRankLimits.values[trits][byte];
        if (value != limit) return value < limit;
    }
    return false; // Rank equal to 3**trits is not representable.
}

static int validate_gather_streams(const uint8_t* codes, const uint8_t* scales,
                                  const Layout& spec, GroupScratch* work) {
    if (spec.groups <= 2) return validate_streams(codes, scales, spec, work);
    if (spec.bits % 8 && (codes[spec.codes - 1] >> (spec.bits % 8))) return padding;
    uint64_t group = 0;
    for (; group < spec.groups; ++group) {
        const uint64_t remaining = spec.count - group * kGroup;
        const uint64_t trits = remaining < kGroup ? remaining : kGroup;
        if (!valid_gather_rank(codes, group * kFullBits, trits)) break;
        const uint16_t encoded = uint16_t(scales[2 * group]) | (uint16_t(scales[2 * group + 1]) << 8);
        if (encoded == 0 || encoded >= 0x7c00) break;
    }
    const bool invalid = group < spec.groups;
    const uint64_t last = invalid ? group : group - 1;
    // A partial group leaves the preceding full group's trit suffix intact;
    // a rejected group also preserves its preceding shared scale. Rebuild the
    // exact original terminal scratch (including on failure), not an estimate.
    if (last && (invalid || spec.count - last * kGroup < kGroup)) {
        const int code = decode_group(codes, scales, spec, last - 1, work);
        if (code) return code;
    }
    return decode_group(codes, scales, spec, last, work);
}
#endif

static int finite_activity(const float* input, uint64_t count) {
    for (uint64_t index = 0; index < count; ++index) if (!std::isfinite(input[index])) return activity;
    return ok;
}

static bool window_for(int64_t first_arg, int64_t count_arg, uint64_t extent_value,
                       uint64_t* first, uint64_t* count) {
    if (first_arg < 0 || count_arg < 0) return false;
    *first = static_cast<uint64_t>(first_arg); *count = static_cast<uint64_t>(count_arg);
    return *first <= kSafe && *count <= kSafe && *first <= extent_value && *count <= extent_value - *first;
}
static int table_layout(int64_t rows_arg, int64_t columns_arg, uint64_t code_bytes,
                        uint64_t scale_bytes, Layout* value) {
    if (rows_arg <= 0 || columns_arg <= 0) return dimensions;
    uint64_t count;
    if (!multiply(static_cast<uint64_t>(rows_arg), static_cast<uint64_t>(columns_arg), &count)) return dimensions;
    return layout_for(count, code_bytes, scale_bytes, value);
}
static int bind_operands(const void* input, uint64_t input_bytes, uint64_t input_alignment,
                         const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
                         void* output, uint64_t output_bytes, uint64_t output_alignment,
                         void* scratch_data, uint64_t scratch_bytes, GroupScratch** work) {
    Span in, packed, shared, out, temporary;
    int code = prepare_scratch(scratch_data, scratch_bytes, work, &temporary);
    if (code) return code;
    if (!span_for(input, input_bytes, &in) || !span_for(codes, code_bytes, &packed)
        || !span_for(scales, scale_bytes, &shared) || !span_for(output, output_bytes, &out)
        || (input_bytes && reinterpret_cast<uintptr_t>(input) % input_alignment)
        || (output_bytes && reinterpret_cast<uintptr_t>(output) % output_alignment)
        || overlaps(out, in) || overlaps(out, packed) || overlaps(out, shared) || overlaps(out, temporary)
        || overlaps(temporary, in) || overlaps(temporary, packed) || overlaps(temporary, shared)) return pointer_or_alias;
    TableScratch* whole = ::new (scratch_data) TableScratch; // AFTER every writable overlap check.
    *work = &whole->group;
    return ok;
}
static int weight_at(const uint8_t* codes, const uint8_t* scales, const Layout& spec,
                     uint64_t logical, uint64_t* loaded, GroupScratch* work, double* value) {
    const uint64_t group = logical / kGroup;
    if (*loaded != group) {
        const int code = decode_group(codes, scales, spec, group, work);
        if (code) return code;
        *loaded = group;
    }
    *value = double(work->trits[logical % kGroup]) * double(work->shared_scale);
    return ok;
}
static int64_t index_at(const void* values, uint64_t position, int32_t width) {
    if (width == 4) {
        int32_t value; std::memcpy(&value, static_cast<const uint8_t*>(values) + position * 4, 4);
        return value;
    }
    int64_t value; std::memcpy(&value, static_cast<const uint8_t*>(values) + position * 8, 8);
    return value;
}
static int statistics_window(const float* input, uint64_t sample, uint64_t features, uint64_t codes_count,
                              uint64_t first, uint64_t count, const uint8_t* codes, const uint8_t* scales,
                              const Layout& spec, TableScratch* whole) {
    if (count > 128) return dimensions;
    uint64_t loaded = std::numeric_limits<uint64_t>::max();
    for (uint64_t offset = 0; offset < count; ++offset) whole->product[offset] = whole->norm[offset] = 0;
    // Row-major [features,codes]: stream adjacent candidates rather than
    // redecoding a 128-trit group separately for every scalar code/feature.
    for (uint64_t feature = 0; feature < features; ++feature) {
        for (uint64_t offset = 0; offset < count; ++offset) {
            double weight;
            const int code = weight_at(codes, scales, spec, feature * codes_count + first + offset,
                &loaded, &whole->group, &weight);
            if (code) return code;
            if (input) whole->product[offset] += double(input[sample * features + feature]) * weight;
            whole->norm[offset] += weight * weight;
        }
    }
    for (uint64_t offset = 0; offset < count; ++offset) {
        const double value = input ? 2 * whole->product[offset] - whole->norm[offset] : whole->norm[offset];
        if (!std::isfinite(value) || std::fabs(value) > std::numeric_limits<float>::max()) return result;
    }
    return ok;
}
} // namespace

OMNI_BASIC_EXPORT int omni_basic_radix3_tables_kernel_abi() { return 4; }

// axis0 selects ordinary embedding ROWS [entries,features]. axis1 selects
// codebook COLUMNS of [features,codes]. Indices remain I32/I64; never one-hot.
OMNI_BASIC_EXPORT int omni_basic_radix3_gather_f32(
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    int64_t rows_arg, int64_t columns_arg, const void* indices, uint64_t index_count, int32_t index_width,
    int32_t axis, int64_t padding_index, int64_t first_arg, int64_t count_arg,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    Layout spec;
    int code = table_layout(rows_arg, columns_arg, code_bytes, scale_bytes, &spec);
    if (code) return code;
    if ((axis != 0 && axis != 1) || (index_width != 4 && index_width != 8)) return dimensions;
    const uint64_t rows = static_cast<uint64_t>(rows_arg), columns = static_cast<uint64_t>(columns_arg);
    const uint64_t entries = axis == 0 ? rows : columns, features = axis == 0 ? columns : rows;
    uint64_t first, count, wanted, input_bytes, output_bytes;
    if (!window_for(first_arg, count_arg, features, &first, &count)
        || padding_index < -1 || (axis == 1 && padding_index != -1)
        || (padding_index >= 0 && static_cast<uint64_t>(padding_index) >= entries)
        || !multiply(index_count, count, &wanted) || !multiply(index_count, uint64_t(index_width), &input_bytes)
        || !multiply(wanted, sizeof(float), &output_bytes)) return dimensions;
    if (output_elements != wanted) return extent;
    GroupScratch* work;
    code = bind_operands(indices, input_bytes, uint64_t(index_width), codes, code_bytes, scales, scale_bytes,
        output, output_bytes, alignof(float), scratch_data, scratch_bytes, &work);
    if (code) return code;
#if defined(__APPLE__) && defined(__aarch64__)
    code = validate_gather_streams(codes, scales, spec, work); if (code) return code;
#else
    code = validate_streams(codes, scales, spec, work); if (code) return code;
#endif
    for (uint64_t index = 0; index < index_count; ++index) {
        const int64_t value = index_at(indices, index, index_width);
        if (value < 0 || static_cast<uint64_t>(value) >= entries) return bad_index;
    }
    if (padding_index >= 0) {
        uint64_t loaded = std::numeric_limits<uint64_t>::max();
        for (uint64_t feature = 0; feature < features; ++feature) {
            double value;
            code = weight_at(codes, scales, spec, uint64_t(padding_index) * columns + feature, &loaded, work, &value);
            if (code) return code;
            if (value != 0) return padding; // A fixed zero row, not hidden unused learned bytes.
        }
    }
    // Every possible failure is validated before the first output write.
    uint64_t loaded = std::numeric_limits<uint64_t>::max();
    for (uint64_t outer = 0; outer < (axis == 0 ? index_count : count); ++outer) {
        for (uint64_t inner = 0; inner < (axis == 0 ? count : index_count); ++inner) {
            const uint64_t sample = axis == 0 ? outer : inner, offset = axis == 0 ? inner : outer;
            const uint64_t selected = static_cast<uint64_t>(index_at(indices, sample, index_width));
            double value;
            const uint64_t logical = axis == 0 ? selected * columns + first + offset : (first + offset) * columns + selected;
            code = weight_at(codes, scales, spec, logical, &loaded, work, &value);
            if (code) return code; // Source/indices must remain stable for the actual call.
            output[sample * count + offset] = static_cast<float>(value);
        }
    }
    return ok;
}

OMNI_BASIC_EXPORT int omni_basic_radix3_column_norms_f32(
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    int64_t features_arg, int64_t codes_arg, int64_t first_arg, int64_t count_arg,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    Layout spec;
    int code = table_layout(features_arg, codes_arg, code_bytes, scale_bytes, &spec);
    if (code) return code;
    const uint64_t features = uint64_t(features_arg), candidates = uint64_t(codes_arg);
    uint64_t first, count, output_bytes;
    if (!window_for(first_arg, count_arg, candidates, &first, &count) || !multiply(count, sizeof(float), &output_bytes)) return dimensions;
    if (output_elements != count) return extent;
    GroupScratch* work;
    code = bind_operands(nullptr, 0, 1, codes, code_bytes, scales, scale_bytes, output, output_bytes,
        alignof(float), scratch_data, scratch_bytes, &work);
    if (code) return code;
    code = validate_streams(codes, scales, spec, work); if (code) return code;
    TableScratch* whole = static_cast<TableScratch*>(scratch_data);
    for (int emit = 0; emit != 2; ++emit) {
        for (uint64_t offset = 0; offset < count; offset += 128) {
            const uint64_t selected = count - offset < 128 ? count - offset : 128;
            code = statistics_window(nullptr, 0, features, candidates, first + offset, selected, codes, scales, spec, whole);
            if (code) return code;
            if (emit) for (uint64_t index = 0; index < selected; ++index)
                output[offset + index] = static_cast<float>(whole->norm[index]);
        }
    }
    return ok;
}

OMNI_BASIC_EXPORT int omni_basic_radix3_column_scores_f32(
    const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples_arg, int64_t features_arg, int64_t codes_arg,
    int64_t first_arg, int64_t count_arg, float* output, uint64_t output_elements,
    void* scratch_data, uint64_t scratch_bytes) {
    Layout spec;
    int code = table_layout(features_arg, codes_arg, code_bytes, scale_bytes, &spec);
    if (code) return code;
    if (samples_arg < 0) return dimensions;
    const uint64_t samples = uint64_t(samples_arg), features = uint64_t(features_arg), candidates = uint64_t(codes_arg);
    uint64_t first, count, wanted_input, wanted_output, input_bytes, output_bytes;
    if (!window_for(first_arg, count_arg, candidates, &first, &count)
        || !multiply(samples, features, &wanted_input) || !multiply(samples, count, &wanted_output)
        || !multiply(wanted_input, sizeof(float), &input_bytes) || !multiply(wanted_output, sizeof(float), &output_bytes)) return dimensions;
    if (input_elements != wanted_input || output_elements != wanted_output) return extent;
    GroupScratch* work;
    code = bind_operands(input, input_bytes, alignof(float), codes, code_bytes, scales, scale_bytes,
        output, output_bytes, alignof(float), scratch_data, scratch_bytes, &work);
    if (code) return code;
    code = validate_streams(codes, scales, spec, work); if (code) return code;
    code = finite_activity(input, input_elements); if (code) return code;
    TableScratch* whole = static_cast<TableScratch*>(scratch_data);
    for (int emit = 0; emit != 2; ++emit) for (uint64_t sample = 0; sample < samples; ++sample) {
        for (uint64_t offset = 0; offset < count; offset += 128) {
            const uint64_t selected = count - offset < 128 ? count - offset : 128;
            code = statistics_window(input, sample, features, candidates, first + offset, selected, codes, scales, spec, whole);
            if (code) return code;
            if (emit) for (uint64_t index = 0; index < selected; ++index)
                output[sample * count + offset + index] = static_cast<float>(2 * whole->product[index] - whole->norm[index]);
        }
    }
    return ok;
}

OMNI_BASIC_EXPORT int omni_basic_radix3_nearest_i64(
    const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples_arg, int64_t features_arg, int64_t codes_arg,
    int64_t* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    Layout spec;
    int code = table_layout(features_arg, codes_arg, code_bytes, scale_bytes, &spec);
    if (code) return code;
    if (samples_arg < 0) return dimensions;
    const uint64_t samples = uint64_t(samples_arg), features = uint64_t(features_arg), candidates = uint64_t(codes_arg);
    uint64_t wanted, input_bytes, output_bytes;
    if (!multiply(samples, features, &wanted) || !multiply(wanted, sizeof(float), &input_bytes)
        || !multiply(samples, sizeof(int64_t), &output_bytes)) return dimensions;
    if (input_elements != wanted || output_elements != samples) return extent;
    GroupScratch* work;
    code = bind_operands(input, input_bytes, alignof(float), codes, code_bytes, scales, scale_bytes,
        output, output_bytes, alignof(int64_t), scratch_data, scratch_bytes, &work);
    if (code) return code;
    code = validate_streams(codes, scales, spec, work); if (code) return code;
    code = finite_activity(input, input_elements); if (code) return code;
    TableScratch* whole = static_cast<TableScratch*>(scratch_data);
    for (int emit = 0; emit != 2; ++emit) for (uint64_t sample = 0; sample < samples; ++sample) {
        float best = -std::numeric_limits<float>::infinity(); uint64_t selected = 0;
        for (uint64_t first = 0; first < candidates; first += 128) {
            const uint64_t count = candidates - first < 128 ? candidates - first : 128;
            code = statistics_window(input, sample, features, candidates, first, count, codes, scales, spec, whole);
            if (code) return code;
            for (uint64_t offset = 0; offset < count; ++offset) {
                const float score = static_cast<float>(2 * whole->product[offset] - whole->norm[offset]);
                if (score > best) { best = score; selected = first + offset; } // Ascending windows/strict> preserve F32 tie.
            }
        }
        if (emit) output[sample] = static_cast<int64_t>(selected);
    }
    return ok;
}

OMNI_BASIC_EXPORT int omni_basic_radix3_score_input_gradient_f32(
    const float* gradient, uint64_t gradient_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples_arg, int64_t features_arg, int64_t codes_arg,
    int64_t first_arg, int64_t count_arg, float* output, uint64_t output_elements,
    void* scratch_data, uint64_t scratch_bytes) {
    Layout spec;
    int code = table_layout(features_arg, codes_arg, code_bytes, scale_bytes, &spec);
    if (code) return code;
    if (samples_arg < 0) return dimensions;
    const uint64_t samples = uint64_t(samples_arg), features = uint64_t(features_arg), candidates = uint64_t(codes_arg);
    uint64_t first, count, wanted_input, wanted_output, input_bytes, output_bytes;
    if (!window_for(first_arg, count_arg, features, &first, &count) || !multiply(samples, candidates, &wanted_input)
        || !multiply(samples, count, &wanted_output) || !multiply(wanted_input, sizeof(float), &input_bytes)
        || !multiply(wanted_output, sizeof(float), &output_bytes)) return dimensions;
    if (gradient_elements != wanted_input || output_elements != wanted_output) return extent;
    GroupScratch* work;
    code = bind_operands(gradient, input_bytes, alignof(float), codes, code_bytes, scales, scale_bytes,
        output, output_bytes, alignof(float), scratch_data, scratch_bytes, &work);
    if (code) return code;
    code = validate_streams(codes, scales, spec, work); if (code) return code;
    code = finite_activity(gradient, gradient_elements); if (code) return code;
    for (int emit = 0; emit != 2; ++emit) for (uint64_t sample = 0; sample < samples; ++sample) {
        for (uint64_t offset = 0; offset < count; ++offset) {
            uint64_t loaded = std::numeric_limits<uint64_t>::max(); double sum = 0;
            for (uint64_t candidate = 0; candidate < candidates; ++candidate) {
                double value;
                code = weight_at(codes, scales, spec, (first + offset) * candidates + candidate, &loaded, work, &value);
                if (code) return code;
                sum += 2 * double(gradient[sample * candidates + candidate]) * value;
            }
            if (!std::isfinite(sum) || std::fabs(sum) > std::numeric_limits<float>::max()) return result;
            if (emit) output[sample * count + offset] = static_cast<float>(sum);
        }
    }
    return ok;
}

