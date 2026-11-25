#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
// Match the measured three panel geometries. The physical working buffer
// contains one sampled-input panel, one decoded coefficient panel and one
// temporary output panel. It is never a retained floating-point weight copy.
constexpr int SAMPLES_TILE = 128;
constexpr int ROWS_TILE = 64;
constexpr int COLS_TILE = 512;
constexpr size_t SCRATCH_BYTES = sizeof(float) * (
    SAMPLES_TILE * COLS_TILE + ROWS_TILE * COLS_TILE + SAMPLES_TILE * ROWS_TILE);
static_assert(COLS_TILE % 16 == 0 && COLS_TILE * 128 * 16 <= (1 << 24));
static_assert(SCRATCH_BYTES == 425984);

static bool separate(const void* a, size_t x, const void* b, size_t y) {
    const auto l = reinterpret_cast<uintptr_t>(a), r = reinterpret_cast<uintptr_t>(b);
    return l <= UINTPTR_MAX - x && r <= UINTPTR_MAX - y && (l + x <= r || r + y <= l);
}

static inline void write_eight(int8x8_t value, float* out) {
    const int16x8_t wide = vmovl_s8(value);
    vst1q_f32(out, vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))));
    vst1q_f32(out + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide))));
}

} // namespace

extern "C" __attribute__((visibility("default"))) int omni_standard_cpu_tiled_i8_abi() { return 1; }

extern "C" __attribute__((visibility("default"))) size_t omni_standard_cpu_tiled_i8_scratch() { return SCRATCH_BYTES; }

// Return 10 before touching the output on a declined request. Return 11 if
// Accelerate unexpectedly cannot restore the current thread's prior mode.
extern "C" __attribute__((visibility("default"))) int omni_standard_cpu_tiled_i8_forward(
    const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output, float* scratch) {
    if (!input || !signs || !output || !scratch || samples < 8 || samples > 512 || width < COLS_TILE
        || width > 8192 || width % COLS_TILE || rows < ROWS_TILE || rows > 768 || rows % ROWS_TILE
        || reinterpret_cast<uintptr_t>(output) % alignof(int64_t)
        || reinterpret_cast<uintptr_t>(scratch) % alignof(float)) return 10;
    uint64_t fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    if (fpcr != 0) return 10;
    const size_t out_bytes = size_t(samples * rows) * sizeof(int64_t), in_bytes = size_t(samples * width);
    const size_t state_bytes = size_t(rows * width), sign_bytes = state_bytes / 4, temp_bytes = SCRATCH_BYTES;
    if (!separate(output, out_bytes, input, in_bytes) || !separate(output, out_bytes, signs, sign_bytes)
        || (states && !separate(output, out_bytes, states, state_bytes)) || !separate(output, out_bytes, scratch, temp_bytes)
        || !separate(input, in_bytes, scratch, temp_bytes) || !separate(signs, sign_bytes, scratch, temp_bytes)
        || (states && !separate(states, state_bytes, scratch, temp_bytes))) return 10;
    // Caller can fall back literally on reserved signs, before this function
    // writes even its first output group. All of these widths are 4-aligned.
    const uint8x16_t lo = vdupq_n_u8(0x55);
    for (size_t p = 0; p < sign_bytes; p += 16) {
        const auto v = vld1q_u8(signs + p);
        if (vmaxvq_u8(vandq_u8(vandq_u8(v, vshrq_n_u8(v, 1)), lo))) return 10;
    }
    uint64_t fpsr;
    asm volatile("mrs %0, fpsr" : "=r"(fpsr));
    const auto threads = BLASGetThreading();
    if (threads != BLAS_THREADING_SINGLE_THREADED && BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) != 0) {
        asm volatile("msr fpsr, %0" :: "r"(fpsr));
        return 10;
    }
    auto* a = scratch;
    auto* w = a + SAMPLES_TILE * COLS_TILE;
    auto* c = w + ROWS_TILE * COLS_TILE;
    std::memset(output, 0, out_bytes);
    std::memset(c, 0, SAMPLES_TILE * ROWS_TILE * sizeof(float));
    for (int64_t kb = 0; kb < width; kb += COLS_TILE) {
        for (int64_t sb = 0; sb < samples; sb += SAMPLES_TILE) {
            const int s = static_cast<int>(samples - sb < SAMPLES_TILE ? samples - sb : SAMPLES_TILE);
            for (int i = 0; i < s; ++i)
                for (int k = 0; k < COLS_TILE; k += 8)
                    write_eight(vld1_s8(input + (sb + i) * width + kb + k), a + i * COLS_TILE + k);
            for (int64_t rb = 0; rb < rows; rb += ROWS_TILE) {
                for (int i = 0; i < ROWS_TILE; ++i) {
                    const auto* packed = signs + ((rb + i) * width + kb) / 4;
                    const auto* strength = states ? states + (rb + i) * width + kb : nullptr;
                    for (int k = 0; k < COLS_TILE; k += 8) {
                        const uint64_t low = packed[k / 4], high = packed[k / 4 + 1];
                        const auto bits = vcreate_u8(low * UINT64_C(0x0000000001010101)
                            | high * UINT64_C(0x0101010100000000));
                        const auto signs8 = vsub_s8(vreinterpret_s8_u8(vand_u8(
                            vshl_u8(bits, vcreate_s8(UINT64_C(0xfafcfe00fafcfe00))), vdup_n_u8(3))), vdup_n_s8(1));
                        const auto gain = strength ? vadd_u8(vand_u8(vld1_u8(strength + k), vdup_n_u8(15)), vdup_n_u8(1)) : vdup_n_u8(1);
                        write_eight(vmul_s8(signs8, vreinterpret_s8_u8(gain)), w + i * COLS_TILE + k);
                    }
                }
                // Every product is a small signed integer. The absolute sum
                // of one panel is <= COLS_TILE*128*16 <= 2^24, regardless
                // of the vendor's summation order or whether it uses FMA.
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, s, ROWS_TILE, COLS_TILE,
                    1.0f, a, COLS_TILE, w, COLS_TILE, 0.0f, c, ROWS_TILE);
                for (int i = 0; i < s; ++i)
                    for (int j = 0; j < ROWS_TILE; ++j)
                        output[(sb + i) * rows + rb + j] += static_cast<int64_t>(c[i * ROWS_TILE + j]);
            }
        }
    }
    const int settled = threads == BLAS_THREADING_SINGLE_THREADED ? 0 : BLASSetThreading(threads);
    asm volatile("msr fpsr, %0" :: "r"(fpsr));
    return settled == 0 ? 0 : 11;
}
