#pragma once
#include <cstdint>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define OMNI_INTEGER_HOST_DEVICE __host__ __device__
#else
#define OMNI_INTEGER_HOST_DEVICE
#endif

// Fixed launch tiles match the existing admitted cooperative GPU operation.
// No BLAS workspace, expanded weight matrix or device-side allocation exists.
namespace omni_packed_device {
constexpr int threads = 128;
constexpr int subgroup_threads = 32;
constexpr int subgroups = threads / subgroup_threads;
constexpr int64_t sample_tile = 8, row_tile = 64, column_tile = 256;
constexpr int64_t cuda_sample_tile = 32;
static_assert(threads % subgroup_threads == 0);
static_assert(column_tile * 128 * 16 <= std::numeric_limits<int32_t>::max());

inline bool product_fits(int64_t left, int64_t right) {
    return left >= 0 && right >= 0 && (left == 0 || right <= std::numeric_limits<int64_t>::max() / left);
}

template <int64_t batch_limit = sample_tile>
inline bool geometry(int64_t samples, int64_t width, int64_t rows,
                     int64_t sample, int64_t row, int64_t column,
                     int64_t samples_here, int64_t rows_here, int64_t columns_here) {
    static_assert(batch_limit == sample_tile || batch_limit == cuda_sample_tile);
    return samples >= 0 && width >= 0 && rows >= 0
        && width <= std::numeric_limits<int64_t>::max() / (128 * 16)
        && product_fits(samples, width) && product_fits(rows, width) && product_fits(samples, rows)
        && (samples == 0 || rows <= (std::numeric_limits<int64_t>::max() / int64_t(sizeof(int64_t))) / samples)
        && sample >= 0 && sample <= samples && samples_here > 0 && samples_here <= batch_limit && samples_here <= samples - sample
        && row >= 0 && row <= rows && rows_here > 0 && rows_here <= row_tile && rows_here <= rows - row
        && column >= 0 && column <= width && columns_here > 0 && columns_here <= column_tile && columns_here <= width - column;
}

OMNI_INTEGER_HOST_DEVICE inline int standard_weight(const uint8_t* signs, const uint8_t* states,
                                                   int64_t width, int64_t row, int64_t column) {
    const unsigned code = (signs[row * ((width + 3) / 4) + column / 4] >> ((column % 4) * 2)) & 3;
    if (code == 3) return 32;
    const int gain = states ? (states[row * width + column] & 15) + 1 : 1;
    return (int(code) - 1) * gain;
}

// Replays have one fixed full tile shape and the original Stop boundary.
// Bound graph metadata and the device-side ordinal independently of tensor size.
inline int64_t graph_tiles(int64_t samples, int64_t width, int64_t rows) {
    if (samples < 2 * cuda_sample_tile || samples > 512 || samples % cuda_sample_tile
            || width < column_tile || width % column_tile || rows < row_tile || rows % row_tile
            || !geometry<cuda_sample_tile>(samples, width, rows, 0, 0, 0,
                cuda_sample_tile, row_tile, column_tile)) return 0;
    const int64_t count = (width / column_tile) * (rows / row_tile);
    return count >= 4 && count <= 65536 ? count : 0;
}

// Dedicated small decode bank: the graph binds this address, while a stage
// kernel fills the independent lane rows on the same caller stream.
struct SmallDecodeBank {
    int32_t status, ordinal;
    uint64_t input[cuda_sample_tile], output[cuda_sample_tile];
};
static_assert(sizeof(SmallDecodeBank) == (1 + 2 * cuda_sample_tile) * sizeof(uint64_t));

inline int64_t small_graph_tiles(int64_t samples, int64_t width, int64_t rows) {
    if (width < column_tile || width % column_tile || rows < row_tile || rows % row_tile
            || !geometry<cuda_sample_tile>(samples, width, rows, 0, 0, 0, samples, row_tile, column_tile)) return 0;
    const int64_t count = (width / column_tile) * (rows / row_tile);
    return count >= 4 && count <= 65536 ? count : 0;
}

OMNI_INTEGER_HOST_DEVICE inline void graph_offsets(int32_t ordinal, int64_t width,
                                                   int64_t& row, int64_t& column) {
    const int64_t columns = width / column_tile;
    row = (ordinal / columns) * row_tile;
    column = (ordinal % columns) * column_tile;
}
} // namespace omni_packed_device
