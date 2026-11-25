// Separate Darwin arm64 image. Neither compile nor link this file into the
// ordinary ABI6 image. The companion manifest binds both source files.
#if !defined(__APPLE__) || !defined(__aarch64__)
#error Basic bounded vision forward is only qualified for Darwin arm64
#endif

#include "basic_convolution.cpp"

namespace {
static bool vision_shape(const Geometry& g) {
    return g.dimensions == 2 && !g.transposed && g.columns <= 512
        && g.kernel[0] == 3 && g.kernel[1] == 3
        && g.stride[0] == 2 && g.stride[1] == 2
        && g.input[0] >= 8 && g.input[1] >= 8 && g.input_elements >= 256;
}

static bool finite_vision_range(const Geometry& g, const float* input) {
    // The stream is already validated. Each term has magnitude <= 2^112
    // (binary32 input <= 2^96, binary16 gain < 2^16). Under round-to-nearest
    // the sum of n terms is bounded by n * 2^113, an exactly representable
    // upper bound: even at n=512 this is only 2^122, below FP32 overflow.
    // The same ordered emit pass cannot reject any output for magnitude.
    uint64_t control;
    __asm__ volatile("mrs %0, fpcr" : "=r"(control));
    if (control != 0) return false;
    constexpr uint32_t bound = (127u + 96u) << 23;
    for (uint64_t i = 0; i < g.input_elements; ++i) {
        uint32_t encoding;
        std::memcpy(&encoding, input + i, sizeof(encoding));
        if ((encoding & 0x7fffffffu) > bound) return false;
    }
    return true;
}
} // namespace

OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_vision_kernel_abi() {
    return omni_basic_radix3_convolution_kernel_abi();
}

OMNI_BASIC_EXPORT int omni_basic_radix3_convolution_vision_forward_f32(
    const int64_t* words, uint64_t words_count, const float* input, uint64_t input_elements,
    const uint8_t* codes, uint64_t code_bytes, const uint8_t* scales, uint64_t scale_bytes,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes) {
    Geometry g;
    Span geometry_span;
    const int geometry_status = geometry_for(words, words_count, &g, &geometry_span);
    if (geometry_status) return geometry_status;
    if (!vision_shape(g)) {
        return projection(false, words, words_count, input, input_elements, codes, code_bytes,
            scales, scale_bytes, output, output_elements, scratch_data, scratch_bytes);
    }
    // Same extent, span/alias, and wire validation order as ordinary ABI6.
    if (input_elements != g.input_elements || output_elements != g.output_elements) return extent;
    Layout spec;
    int code = layout_for(g.weights, code_bytes, scale_bytes, &spec);
    if (code) return code;
    if (scratch_bytes != sizeof(GroupScratch) || reinterpret_cast<uintptr_t>(scratch_data) % alignof(GroupScratch)) return scratch;
    Span in, packed, shared, out, temporary;
    if (!span_for(input, g.input_bytes, &in)
        || !span_for(codes, code_bytes, &packed) || !span_for(scales, scale_bytes, &shared)
        || !span_for(output, g.output_bytes, &out)
        || !span_for(scratch_data, scratch_bytes, &temporary)
        || (in.bytes && reinterpret_cast<uintptr_t>(input) % alignof(float))
        || (out.bytes && reinterpret_cast<uintptr_t>(output) % alignof(float))
        || overlaps(out, in) || overlaps(out, packed) || overlaps(out, shared) || overlaps(out, geometry_span)
        || overlaps(out, temporary) || overlaps(temporary, in) || overlaps(temporary, packed)
        || overlaps(temporary, shared) || overlaps(temporary, geometry_span)) return pointer_or_alias;
    GroupScratch* work = ::new (scratch_data) GroupScratch;
    code = validate_streams(codes, scales, spec, work);
    if (code) return code;
    if (!finite_vision_range(g, input)) {
        code = finite_activity(input, input_elements);
        if (code) return code;
        code = projection_pass(false, g, input, codes, scales, spec, output, work, false);
        if (code) return code;
    }
    // No candidate allocation or conversion here: this is the shared stock
    // emitter over the original owner inputs, scratch and promised output.
    return projection_pass(false, g, input, codes, scales, spec, output, work, true);
}
