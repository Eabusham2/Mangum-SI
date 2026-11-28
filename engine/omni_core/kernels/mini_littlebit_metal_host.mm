// Mini's Intel macOS bridge. This transport neither uses MPS/Torch nor
// changes the packed arithmetic. Every command returns after its real fence.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
constexpr uint64_t max_safe = (1ull << 53) - 1;
constexpr uint64_t limit_bytes = 8ull << 20;
constexpr uint64_t limit_work = 2000000;
constexpr size_t widths[] = {4, 1, 8, 8, 8, 8, 4};

id<MTLDevice> device_for(uint64_t registry) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device || !device.registryID || (registry && registry != device.registryID)
            || ![device supportsFamily:MTLGPUFamilyMac2]) return nil;
    return device;
}

bool has_room(id<MTLDevice> device, uint64_t ceiling, uint64_t extra = 0) {
    const uint64_t used = device.currentAllocatedSize;
    return ceiling && ceiling <= device.recommendedMaxWorkingSetSize && used < ceiling && extra <= ceiling - used;
}

struct Program {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipelines[4];
};

struct Arena {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipelines[4];
    id<MTLBuffer> buffers[7];
    uint32_t counts[7];
    bool unified;
};

bool dispatch(id<MTLCommandBuffer> command, id<MTLComputePipelineState> pipeline, uint32_t count,
              std::initializer_list<id<MTLBuffer>> buffers) {
    id<MTLComputeCommandEncoder> encode = [command computeCommandEncoder];
    if (!encode) return false;
    [encode setComputePipelineState:pipeline];
    unsigned index = 0;
    for (id<MTLBuffer> buffer : buffers) [encode setBuffer:buffer offset:0 atIndex:index++];
    const NSUInteger block = std::min<NSUInteger>(count, std::min(pipeline.threadExecutionWidth,
                                                                    pipeline.maxTotalThreadsPerThreadgroup));
    [encode dispatchThreadgroups:MTLSizeMake((count + block - 1) / block, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(block, 1, 1)];
    [encode endEncoding];
    return true;
}
} // namespace

extern "C" int omni_mini_metal_abi_v1() { return 1; }

extern "C" int omni_mini_metal_observe_v1(uint64_t registry, uint64_t *out) {
    if (!out) return -1;
    @autoreleasepool {
        id<MTLDevice> device = device_for(registry);
        if (!device) return -1;
        const uint64_t recommended = device.recommendedMaxWorkingSetSize;
        const uint64_t allocated = device.currentAllocatedSize;
        if (!recommended || recommended > max_safe || allocated > max_safe) return -1;
        out[0] = device.registryID;
        out[1] = recommended;
        out[2] = allocated;
        out[3] = device.hasUnifiedMemory ? 1 : 0;
        return 0;
    }
}

extern "C" void *omni_mini_metal_create_v1(uint64_t registry, const char *source, uint64_t length, uint64_t ceiling) {
    if (!registry || !source || !length || length > 65536) return nullptr;
    @autoreleasepool {
        id<MTLDevice> device = device_for(registry);
        if (!device || !has_room(device, ceiling)) return nullptr;
        NSString *text = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
        if (!text) return nullptr;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion2_3; // 64-bit integer buffers require MSL 2.3.
        // MSL contains only integer math; the compiler can't introduce FP rounding.
        id<MTLLibrary> library = [device newLibraryWithSource:text options:options error:nil];
        if (!library || !has_room(device, ceiling)) return nullptr;
        Program *state = new (std::nothrow) Program{};
        if (!state) return nullptr;
        state->device = device;
        state->queue = [device newCommandQueue];
        if (!state->queue) { delete state; return nullptr; }
        NSArray<NSString *> *names = @[@"mini_scale", @"mini_latent_units", @"mini_latent", @"mini_project"];
        for (unsigned i = 0; i < 4; ++i) {
            id<MTLFunction> kernel = [library newFunctionWithName:names[i]];
            if (!kernel) { delete state; return nullptr; }
            state->pipelines[i] = [device newComputePipelineStateWithFunction:kernel error:nil];
            if (!state->pipelines[i] || !has_room(device, ceiling)) { delete state; return nullptr; }
        }
        return state;
    }
}

extern "C" void omni_mini_metal_destroy_v1(void *program) { delete static_cast<Program *>(program); }

extern "C" void *omni_mini_metal_arena_v1(void *program, const uint32_t *counts, uint64_t ceiling) {
    if (!program || !counts || counts[0] != 8) return nullptr;
    auto &state = *static_cast<Program *>(program);
    uint64_t total = 0;
    for (unsigned i = 0; i < 7; ++i) {
        if (!counts[i]) return nullptr;
        total += uint64_t(counts[i]) * widths[i];
    }
    if (total > limit_bytes) return nullptr;
    @autoreleasepool {
        if (!device_for(state.device.registryID) || !has_room(state.device, ceiling, total)) return nullptr;
        Arena *arena = new (std::nothrow) Arena{};
        if (!arena) return nullptr;
        arena->queue = state.queue;
        arena->unified = state.device.hasUnifiedMemory;
        for (unsigned i = 0; i < 4; ++i) arena->pipelines[i] = state.pipelines[i];
        for (unsigned i = 0; i < 7; ++i) {
            // Geometry/payload/input and the returned bits need CPU visibility.
            // Private scratch is never copied into RAM on discrete hardware.
            const auto storage = i < 3 || i == 5
                ? (arena->unified ? MTLResourceStorageModeShared : MTLResourceStorageModeManaged)
                : MTLResourceStorageModePrivate;
            arena->counts[i] = counts[i];
            arena->buffers[i] = [state.device newBufferWithLength:counts[i] * widths[i] options:storage];
            if (!arena->buffers[i] || !has_room(state.device, ceiling)) { delete arena; return nullptr; }
        }
        return arena;
    }
}

extern "C" void omni_mini_metal_free_arena_v1(void *arena) { delete static_cast<Arena *>(arena); }

extern "C" int omni_mini_metal_project_v1(void *value, const uint32_t *dimensions, const void *packed,
                                          const void *input, void *output) {
    if (!value || !dimensions || !packed || !input || !output) return -1;
    auto &a = *static_cast<Arena *>(value);
    const uint64_t m = dimensions[0], n = dimensions[1], r = dimensions[2], p = dimensions[3], b = dimensions[4];
    if (!m || m > 65536 || !n || n > 65536 || !r || r > 8192 || !p || p > 2 || !b || b > 32
            || b * p * r * (m + n) > limit_work) return -1;
    const uint64_t u = 2 * (m + n + r), v = u + (m * r + 7) / 8, path = v + (n * r + 7) / 8;
    const uint64_t counts[] = {8, path * p, b * n, b * p * n, b * p * r, b * m, b * p};
    for (unsigned i = 0; i < 7; ++i) if (counts[i] > a.counts[i]) return -1;
    const uint32_t geometry[] = {uint32_t(m), uint32_t(n), uint32_t(r), uint32_t(p), uint32_t(b),
                                uint32_t(path), uint32_t(u), uint32_t(v)};
    @autoreleasepool {
        const void *const sources[] = {geometry, packed, input};
        for (unsigned i = 0; i < 3; ++i) {
            std::memcpy(a.buffers[i].contents, sources[i], counts[i] * widths[i]);
            if (!a.unified) [a.buffers[i] didModifyRange:NSMakeRange(0, counts[i] * widths[i])];
        }
        id<MTLCommandBuffer> command = [a.queue commandBuffer];
        auto &g = a.buffers;
        if (!command || !dispatch(command, a.pipelines[0], counts[3], {g[3], g[1], g[2], g[0]})
            || !dispatch(command, a.pipelines[1], counts[6], {g[6], g[3], g[0]})
            || !dispatch(command, a.pipelines[2], counts[4], {g[4], g[1], g[3], g[6], g[0]})
            || !dispatch(command, a.pipelines[3], counts[5], {g[5], g[1], g[4], g[0]})) return -2;
        if (!a.unified) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (!blit) return -2;
            [blit synchronizeResource:g[5]];
            [blit endEncoding];
        }
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) return -3;
        std::memcpy(output, g[5].contents, counts[5] * widths[5]);
        return 0;
    }
}
