#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#include <arm_neon.h>
#define OMNI_ULTRA_ARM_NEON 1
#endif

#if defined(_WIN32)
#define OMNI_ULTRA_EXPORT extern "C" __declspec(dllexport)
#else
#define OMNI_ULTRA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Separate Ultra ABI2. ABI1 symbols and nibble-state interpretation are not
// replaced. Each row has independently padded sign2/strength5/resistance4
// streams, with byte lengths supplied explicitly. No expanded weight buffer
// or floating master copy is allocated. Return codes: 1 codec corruption,
// 2 dimensions/length overflow, 3 missing pointer, 4 non-finite activity.
namespace {
constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

int64_t row_stride(int64_t width, int bits) {
    // Avoid overflow in width * bits + 7 for large validated dimensions.
    return (width / 8) * bits + ((width % 8) * bits + 7) / 8;
}

bool product_fits(int64_t a, int64_t b) {
    return a == 0 || b <= kMax / a;
}

unsigned code_at(const uint8_t* stream, int64_t stride, int64_t row,
                 int64_t column, int bits) {
    const int64_t offset = row * stride + (column / 8) * bits + ((column % 8) * bits) / 8;
    const unsigned shift = static_cast<unsigned>((column % 8) * bits) % 8;
    unsigned value = stream[offset] >> shift;
    if (shift + bits > 8) value |= static_cast<unsigned>(stream[offset + 1]) << (8 - shift);
    return value & ((1u << bits) - 1u);
}

uint64_t read_strength_group(const uint8_t* source) {
    uint64_t packed = 0;
    for (unsigned byte = 0; byte < 5; ++byte) packed |= uint64_t(source[byte]) << (8 * byte);
    return packed;
}

#if defined(OMNI_ULTRA_ARM_NEON)
uint8x8_t strength_codes8(uint64_t packed) {
    const uint8x8_t bytes = vcreate_u8(packed);
    const uint8x8_t low = vtbl1_u8(bytes, vcreate_u8(UINT64_C(0x0403030201010000)));
    const uint8x8_t high = vtbl1_u8(bytes, vcreate_u8(UINT64_C(0x0504040302020101)));
    // Eight fields start at bits0,5,2,7,4,1,6,3 of their lower byte.
    return vand_u8(vorr_u8(vshl_u8(low, vcreate_s8(UINT64_C(0xfdfafffcf9fefb00))),
        vshl_u8(high, vcreate_s8(UINT64_C(0x0502070401060308)))), vdup_n_u8(31));
}

int8x8_t weights8(uint16_t signs, uint64_t strengths) {
    const uint8x8_t packed = vcreate_u8(uint64_t(signs & 255) * UINT64_C(0x0000000001010101)
        | uint64_t(signs >> 8) * UINT64_C(0x0101010100000000));
    const int8x8_t sign = vsub_s8(vreinterpret_s8_u8(vand_u8(
        vshl_u8(packed, vcreate_s8(UINT64_C(0xfafcfe00fafcfe00))), vdup_n_u8(3))), vdup_n_s8(1));
    return vmul_s8(sign, vreinterpret_s8_u8(vadd_u8(strength_codes8(strengths), vdup_n_u8(1))));
}
#endif

int validate_stream(const uint8_t* stream, int64_t length, int64_t rows,
                    int64_t width, int bits, unsigned largest, unsigned padding, bool accelerated) {
    const int64_t stride = row_stride(width, bits);
    if (length < 0 || !product_fits(rows, stride) || length != rows * stride) return 2;
    if (length && !stream) return 3;
    if (!width) return 0;
    const unsigned used = static_cast<unsigned>((width % 8) * bits) % 8;
    const unsigned padding_mask = used ? (255u << used) & 255u : 0u;
    for (int64_t row = 0; row < rows; ++row) {
        if (padding_mask && (stream[(row + 1) * stride - 1] & padding_mask) != (padding & padding_mask)) return 1;
        // Every resistance nibble is valid. Its canonical tail padding above
        // still matters, but decoding every connection cannot reject a code.
        if (accelerated && bits == 4 && largest == 15) continue;
        if (accelerated && bits == 2 && largest == 2) {
            for (int64_t byte = 0; byte < stride; ++byte) {
                const unsigned packed = stream[row * stride + byte];
                if ((packed & (packed >> 1)) & 0x55) return 1;
            }
            continue;
        }
        if (accelerated && bits == 5 && largest == 25) {
            int64_t column = 0;
            for (; width - column >= 8; column += 8) {
                const uint64_t packed = read_strength_group(stream + row * stride + (column / 8) * 5);
#if defined(OMNI_ULTRA_ARM_NEON)
                if (vmaxv_u8(strength_codes8(packed)) > 25) return 1;
#else
                for (unsigned lane = 0; lane < 8; ++lane)
                    if (((packed >> (5 * lane)) & 31) > 25) return 1;
#endif
            }
            for (; column < width; ++column)
                if (code_at(stream, stride, row, column, bits) > largest) return 1;
            continue;
        }
        for (int64_t column = 0; column < width; ++column)
            if (code_at(stream, stride, row, column, bits) > largest) return 1;
    }
    return 0;
}

int validate(const uint8_t* signs, int64_t sign_length,
             const uint8_t* strengths, int64_t strength_length,
             const uint8_t* resistance, int64_t resistance_length,
             int64_t width, int64_t rows, bool accelerated = true) {
    if (width < 0 || rows < 0) return 2;
    int code = validate_stream(signs, sign_length, rows, width, 2, 2, 0x55, accelerated);
    if (code) return code;
    code = validate_stream(strengths, strength_length, rows, width, 5, 25, 0, accelerated);
    if (code) return code;
    return validate_stream(resistance, resistance_length, rows, width, 4, 15, 0, accelerated);
}

int weight_at(const uint8_t* signs, const uint8_t* strengths,
              int64_t row, int64_t column, int64_t width) {
    const int sign = static_cast<int>(code_at(signs, row_stride(width, 2), row, column, 2)) - 1;
    const int strength = static_cast<int>(code_at(strengths, row_stride(width, 5), row, column, 5)) + 1;
    return sign * strength;
}

// Eight strengths occupy exactly five bytes, and eight signs two bytes. Read
// only complete groups; the scalar tail retains its original bounded decoder.
// This is register-local packed access, not an expanded weight cache.
uint64_t strength_group(const uint8_t* strengths, int64_t stride, int64_t row, int64_t column) {
    return read_strength_group(strengths + row * stride + (column / 8) * 5);
}

int group_weight(uint16_t signs, uint64_t strengths, unsigned lane) {
    return (int((signs >> (2 * lane)) & 3) - 1) * (int((strengths >> (5 * lane)) & 31) + 1);
}

bool disjoint_bytes(const void* left, uint64_t left_bytes, const void* right, uint64_t right_bytes) {
    if (!left_bytes || !right_bytes) return true;
    const auto a = reinterpret_cast<uintptr_t>(left), b = reinterpret_cast<uintptr_t>(right);
    const auto maximum = std::numeric_limits<uintptr_t>::max();
    if (left_bytes > maximum || right_bytes > maximum || a > maximum - left_bytes || b > maximum - right_bytes) return false;
    return a + left_bytes <= b || b + right_bytes <= a;
}

bool independent_i8_outputs(const int8_t* input, const uint8_t* signs, const uint8_t* strengths,
                            const uint8_t* resistance, int64_t samples, int64_t width, int64_t rows,
                            int64_t sign_length, int64_t strength_length, int64_t resistance_length,
                            int64_t* output) {
    // Invocation validation already proved the element products. Unproved
    // byte spans/overlap keep the original sample-major loop, not a new error.
    const uint64_t count = uint64_t(samples) * uint64_t(rows);
    if (count > std::numeric_limits<uintptr_t>::max() / sizeof(int64_t)) return false;
    const uint64_t bytes = count * sizeof(int64_t);
    return disjoint_bytes(output, bytes, input, uint64_t(samples) * uint64_t(width))
        && disjoint_bytes(output, bytes, signs, uint64_t(sign_length))
        && disjoint_bytes(output, bytes, strengths, uint64_t(strength_length))
        && disjoint_bytes(output, bytes, resistance, uint64_t(resistance_length));
}

void forward_i8_four(const int8_t* input, const uint8_t* signs, const uint8_t* strengths,
                     int64_t sample, int64_t width, int64_t rows, int64_t* output) {
    const int64_t signs_stride = row_stride(width, 2), strengths_stride = row_stride(width, 5);
    const int8_t* activity[4] = {input + sample * width, input + (sample + 1) * width,
        input + (sample + 2) * width, input + (sample + 3) * width};
    for (int64_t row = 0; row < rows; ++row) {
        int64_t sums[4] = {0, 0, 0, 0};
        int64_t column = 0;
        for (; width - column >= 8; column += 8) {
            const uint8_t* packed = signs + row * signs_stride + column / 4;
            const uint16_t packed_signs = uint16_t(packed[0]) | uint16_t(packed[1]) << 8;
            const uint64_t packed_strengths = strength_group(strengths, strengths_stride, row, column);
#if defined(OMNI_ULTRA_ARM_NEON)
            const int8x8_t weight = weights8(packed_signs, packed_strengths);
            for (int k = 0; k < 4; ++k)
                sums[k] += static_cast<int64_t>(vaddlvq_s16(vmull_s8(vld1_s8(activity[k] + column), weight)));
#else
            for (unsigned lane = 0; lane < 8; ++lane) {
                const int weight = group_weight(packed_signs, packed_strengths, lane);
                for (int k = 0; k < 4; ++k)
                    sums[k] += static_cast<int64_t>(activity[k][column + lane]) * weight;
            }
#endif
        }
        for (; column < width; ++column) {
            const int weight = weight_at(signs, strengths, row, column, width);
            for (int k = 0; k < 4; ++k) sums[k] += static_cast<int64_t>(activity[k][column]) * weight;
        }
        for (int k = 0; k < 4; ++k) output[(sample + k) * rows + row] = sums[k];
    }
}

int validate_invocation(const void* input, const void* output,
                        const uint8_t* signs, const uint8_t* strengths, const uint8_t* resistance,
                        int64_t samples, int64_t width, int64_t rows,
                        int64_t sign_length, int64_t strength_length, int64_t resistance_length,
                        bool transpose, bool accelerated = true) {
    if (samples < 0 || width < 0 || rows < 0 || !product_fits(samples, width) || !product_fits(samples, rows)) return 2;
    if ((samples && (transpose ? rows : width) && !input)
            || (samples && (transpose ? width : rows) && !output)) return 3;
    // Validate all learned bytes before touching output: corrupt late rows may
    // not appear as a successful partial invocation to an outer state owner.
    return validate(signs, sign_length, strengths, strength_length, resistance,
                    resistance_length, width, rows, accelerated);
}

template <typename Value>
int forward_float(const Value* input, const uint8_t* signs, const uint8_t* strengths,
                  const uint8_t* resistance, int64_t samples, int64_t width, int64_t rows,
                  int64_t sign_length, int64_t strength_length, int64_t resistance_length,
                  Value* output, bool accelerated = true) {
    int code = validate_invocation(input, output, signs, strengths, resistance, samples, width, rows,
                                  sign_length, strength_length, resistance_length, false, accelerated);
    if (code) return code;
    for (int64_t index = 0; index < samples * width; ++index)
        if (!std::isfinite(input[index])) return 4;
    for (int64_t sample = 0; sample < samples; ++sample) {
        for (int64_t row = 0; row < rows; ++row) {
            double sum = 0.0;
            int64_t column = 0;
            for (; accelerated && width - column >= 8; column += 8) {
                const uint8_t* sign_source = signs + row * row_stride(width, 2) + column / 4;
                const uint16_t packed_signs = uint16_t(sign_source[0]) | (uint16_t(sign_source[1]) << 8);
                const uint64_t packed_strengths = strength_group(strengths, row_stride(width, 5), row, column);
                // Ascending lane order retains the original binary64 sum and
                // floating multiply/add boundaries, including cancellation.
                for (unsigned lane = 0; lane < 8; ++lane)
                    sum += static_cast<double>(input[sample * width + column + lane])
                        * group_weight(packed_signs, packed_strengths, lane);
            }
            for (; column < width; ++column)
                sum += static_cast<double>(input[sample * width + column]) * weight_at(signs, strengths, row, column, width);
            output[sample * rows + row] = static_cast<Value>(sum);
        }
    }
    return 0;
}

template <typename Value>
int transpose_float(const Value* gradient, const uint8_t* signs, const uint8_t* strengths,
                    const uint8_t* resistance, int64_t samples, int64_t width, int64_t rows,
                    int64_t sign_length, int64_t strength_length, int64_t resistance_length,
                    Value* output) {
    int code = validate_invocation(gradient, output, signs, strengths, resistance, samples, width, rows,
                                  sign_length, strength_length, resistance_length, true);
    if (code) return code;
    for (int64_t index = 0; index < samples * rows; ++index)
        if (!std::isfinite(gradient[index])) return 4;
    for (int64_t sample = 0; sample < samples; ++sample) {
        for (int64_t column = 0; column < width; ++column) {
            double sum = 0.0;
            for (int64_t row = 0; row < rows; ++row)
                sum += static_cast<double>(gradient[sample * rows + row]) * weight_at(signs, strengths, row, column, width);
            output[sample * width + column] = static_cast<Value>(sum);
        }
    }
    return 0;
}
}  // namespace

OMNI_ULTRA_EXPORT int omni_ultra_packed_kernel_abi() { return 2; }

OMNI_ULTRA_EXPORT int omni_ultra26_validate(
    const uint8_t* signs, int64_t sign_length, const uint8_t* strengths, int64_t strength_length,
    const uint8_t* resistance, int64_t resistance_length, int64_t width, int64_t rows) {
    return validate(signs, sign_length, strengths, strength_length, resistance, resistance_length, width, rows);
}

static int forward_i8(
    const int8_t* input, const uint8_t* signs, const uint8_t* strengths, const uint8_t* resistance,
    int64_t samples, int64_t width, int64_t rows,
    int64_t sign_length, int64_t strength_length, int64_t resistance_length, int64_t* output, bool accelerated) {
    int code = validate_invocation(input, output, signs, strengths, resistance, samples, width, rows,
                                  sign_length, strength_length, resistance_length, false, accelerated);
    if (code) return code;
    if (width > kMax / (128 * 26)) return 2;
    int64_t sample = 0;
    // Four independent Ultra prompt samples share each register-only packed
    // decode. All corruption was rejected before any output write. Accepted
    // aliasing/unproved spans preserve the original sample-major invocation.
    if (accelerated && samples >= 4 && rows > 0 && width >= 8 && independent_i8_outputs(input, signs, strengths, resistance,
            samples, width, rows, sign_length, strength_length, resistance_length, output)) {
        for (; samples - sample >= 4; sample += 4)
            forward_i8_four(input, signs, strengths, sample, width, rows, output);
    }
    for (; sample < samples; ++sample) {
        for (int64_t row = 0; row < rows; ++row) {
            int64_t sum = 0;
            int64_t column = 0;
            for (; accelerated && width - column >= 8; column += 8) {
                const uint8_t* sign_source = signs + row * row_stride(width, 2) + column / 4;
                const uint16_t packed_signs = uint16_t(sign_source[0]) | (uint16_t(sign_source[1]) << 8);
                const uint64_t packed_strengths = strength_group(strengths, row_stride(width, 5), row, column);
#if defined(OMNI_ULTRA_ARM_NEON)
                // Eight products fit signed16; widen their sum before adding
                // to the dimension-checked signed64 result.
                sum += static_cast<int64_t>(vaddlvq_s16(vmull_s8(vld1_s8(input + sample * width + column),
                    weights8(packed_signs, packed_strengths))));
#else
                for (unsigned lane = 0; lane < 8; ++lane)
                    sum += static_cast<int64_t>(input[sample * width + column + lane])
                        * group_weight(packed_signs, packed_strengths, lane);
#endif
            }
            for (; column < width; ++column)
                sum += static_cast<int64_t>(input[sample * width + column]) * weight_at(signs, strengths, row, column, width);
            output[sample * rows + row] = sum;
        }
    }
    return 0;
}

OMNI_ULTRA_EXPORT int omni_ultra26_forward_i8(
    const int8_t* input, const uint8_t* signs, const uint8_t* strengths, const uint8_t* resistance,
    int64_t samples, int64_t width, int64_t rows,
    int64_t sign_length, int64_t strength_length, int64_t resistance_length, int64_t* output) {
    return forward_i8(input, signs, strengths, resistance, samples, width, rows,
                      sign_length, strength_length, resistance_length, output, true);
}

OMNI_ULTRA_EXPORT int omni_ultra26_forward_i8_literal(
    const int8_t* input, const uint8_t* signs, const uint8_t* strengths, const uint8_t* resistance,
    int64_t samples, int64_t width, int64_t rows,
    int64_t sign_length, int64_t strength_length, int64_t resistance_length, int64_t* output) {
    return forward_i8(input, signs, strengths, resistance, samples, width, rows,
                      sign_length, strength_length, resistance_length, output, false);
}

#define OMNI_ULTRA_FLOAT_ENTRY(NAME, TYPE, IMPLEMENTATION) \
OMNI_ULTRA_EXPORT int NAME( \
    const TYPE* input, const uint8_t* signs, const uint8_t* strengths, const uint8_t* resistance, \
    int64_t samples, int64_t width, int64_t rows, \
    int64_t sign_length, int64_t strength_length, int64_t resistance_length, TYPE* output) { \
    return IMPLEMENTATION(input, signs, strengths, resistance, samples, width, rows, \
                          sign_length, strength_length, resistance_length, output); \
}

OMNI_ULTRA_FLOAT_ENTRY(omni_ultra26_forward_f32, float, forward_float)
OMNI_ULTRA_FLOAT_ENTRY(omni_ultra26_forward_f64, double, forward_float)
OMNI_ULTRA_FLOAT_ENTRY(omni_ultra26_input_gradient_f32, float, transpose_float)
OMNI_ULTRA_FLOAT_ENTRY(omni_ultra26_input_gradient_f64, double, transpose_float)

#define OMNI_ULTRA_LITERAL_FLOAT_ENTRY(NAME, TYPE) \
OMNI_ULTRA_EXPORT int NAME( \
    const TYPE* input, const uint8_t* signs, const uint8_t* strengths, const uint8_t* resistance, \
    int64_t samples, int64_t width, int64_t rows, \
    int64_t sign_length, int64_t strength_length, int64_t resistance_length, TYPE* output) { \
    return forward_float(input, signs, strengths, resistance, samples, width, rows, \
                         sign_length, strength_length, resistance_length, output, false); \
}

OMNI_ULTRA_LITERAL_FLOAT_ENTRY(omni_ultra26_forward_f32_literal, float)
OMNI_ULTRA_LITERAL_FLOAT_ENTRY(omni_ultra26_forward_f64_literal, double)
