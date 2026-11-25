//! TensorFold's core/wav.zig PCM24 sample conversion, without its RIFF parser,
//! allocator, downmix, or resampler. The caller owns both bounded spans.
const std = @import("std");

export fn omni_pcm24_f32(source: ?[*]const u8, source_bytes: usize, destination: ?[*]f32, samples: usize) c_int {
    const input = source orelse return 1;
    const output = destination orelse return 1;
    if (samples == 0 or source_bytes > 65536 or source_bytes % 3 != 0 or samples != source_bytes / 3) return 1;
    for (output[0..samples], 0..) |*value, i| {
        const signed = std.mem.readInt(i24, input[3 * i ..][0..3], .little);
        value.* = @as(f32, @floatFromInt(signed)) / 8388608.0;
    }
    return 0;
}
