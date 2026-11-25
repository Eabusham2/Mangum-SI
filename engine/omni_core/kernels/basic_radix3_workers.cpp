// Optional Darwin arm64 Basic forward companion. The literal ABI3 language,
// packed bytes, and kernels are reused in this separate translation unit.
// The builder exports only the two companion symbols, never any ABI3 names.
#define omni_basic_radix3_kernel_abi omni_basic_workers_private_radix3_kernel_abi
#define omni_basic_radix3_validate omni_basic_workers_private_radix3_validate
#define omni_basic_radix3_forward_f32 omni_basic_workers_private_radix3_forward_f32
#define omni_basic_radix3_input_gradient_f32 omni_basic_workers_private_radix3_input_gradient_f32
#include "basic_radix3.cpp"
#undef omni_basic_radix3_kernel_abi
#undef omni_basic_radix3_validate
#undef omni_basic_radix3_forward_f32
#undef omni_basic_radix3_input_gradient_f32

#if defined(__APPLE__) && defined(__aarch64__)
#include <atomic>
#include <numeric>
#include <pthread.h>
#include <sched.h>

namespace {

constexpr int kWorkersUnavailable = 10;
constexpr uint64_t kMinWork = uint64_t(1) << 20;
// Three possible private pthreads. The caller owns part 0 and its old stack.
constexpr size_t kWorkerStack = size_t(1) << 20;
constexpr size_t kWorkerGuard = size_t(1) << 14;
constexpr unsigned kMaxWorkers = 4;
enum class Publication : unsigned { waiting, abort, go };

static uint64_t vl_fpcr() noexcept {
    uint64_t value;
    __asm__ volatile("mrs %0, fpcr" : "=r"(value) :: "memory");
    return value;
}

static uint64_t vl_fpsr() noexcept {
    uint64_t value;
    __asm__ volatile("mrs %0, fpsr" : "=r"(value) :: "memory");
    return value;
}

static void vl_set_fpsr(uint64_t value) noexcept {
    __asm__ volatile("msr fpsr, %0" :: "r"(value) : "memory");
}

struct CallerStatus {
    uint64_t flags = vl_fpsr();
    ~CallerStatus() { vl_set_fpsr(flags); }
};

struct ForwardPart {
    std::atomic<Publication>* publication{};
    const float* input{};
    const uint8_t* codes{};
    const uint8_t* scales{};
    float* output{};
    Layout layout{};
    uint64_t width{}, rows{}, samples{};
    GroupScratch work{};
    uint64_t flags{};
    int status = ok;
    std::atomic<bool> done{false};
};

// Keep emitting arithmetic between the two actual FPSR accesses. This is
// the same per-cell evaluation order as ABI3; no horizontal reductions.
__attribute__((noinline)) static int emit_part(ForwardPart& part) noexcept {
    return forward_pass(part.input, part.codes, part.scales, part.layout,
        part.samples, part.width, part.rows, part.output, &part.work, true);
}

static void run_part(ForwardPart& part) noexcept {
    vl_set_fpsr(0);
    part.status = emit_part(part);
    part.flags = vl_fpsr();
}

static void* worker_forward(void* pointer) noexcept {
    auto& part = *static_cast<ForwardPart*>(pointer);
    Publication gate;
    while ((gate = part.publication->load(std::memory_order_acquire)) == Publication::waiting)
        sched_yield();
    if (gate == Publication::go) {
        // Own fresh terminating thread only, never the caller's FPCR or a
        // borrowed worker's. Run under the proven serial FP environment.
        __asm__ volatile("msr fpcr, xzr\n\tisb" ::: "memory");
        run_part(part);
    }
    part.done.store(true, std::memory_order_release);
    return nullptr;
}

static bool join_workers(pthread_t* threads, ForwardPart* parts, unsigned started) noexcept {
    bool joined = true;
    for (unsigned index = 0; index < started; ++index) {
        if (pthread_join(threads[index], nullptr) == 0) continue;
        // Only our exact, distinct, explicitly joinable handles are passed
        // here. Do not acknowledge a soft fallback if a host nevertheless
        // refuses a join. Never let one of them access a returned frame.
        joined = false;
        while (!parts[index + 1].done.load(std::memory_order_acquire)) sched_yield();
    }
    return joined;
}

static bool make_parts(ForwardPart* parts, unsigned workers, std::atomic<Publication>& publication,
    const float* input, const uint8_t* codes, const uint8_t* scales, float* output,
    const Layout& spec, uint64_t samples, uint64_t width, uint64_t rows) noexcept {
    // 8 consecutive G128 runs have 1624 bits, a whole number of bytes.
    // A row start at a multiple of this quantum may borrow original codes
    // and scales with ABI3's exact padding and terminal group arithmetic.
    const uint64_t quantum = (kGroup * 8) / std::gcd(width, kGroup * 8);
    const uint64_t tiles = samples == 1 ? 1 + (rows - 1) / quantum : samples / 4;
    if (tiles < workers) return false;
    for (unsigned index = 0; index < workers; ++index) {
        auto& part = parts[index];
        part.publication = &publication;
        part.width = width;
        if (samples != 1) {
            const uint64_t first = 4 * (tiles * index / workers);
            const uint64_t past = index + 1 == workers ? samples : 4 * (tiles * (index + 1) / workers);
            part.samples = past - first;
            part.rows = rows;
            part.layout = spec;
            part.input = input + first * width;
            part.codes = codes;
            part.scales = scales;
            part.output = output + first * rows;
        } else {
            const uint64_t first = quantum * (tiles * index / workers);
            const uint64_t past = index + 1 == workers ? rows : quantum * (tiles * (index + 1) / workers);
            const uint64_t group = first * width / kGroup;
            const uint64_t code_offset = group * kFullBits / 8;
            const uint64_t scale_offset = group * 2;
            const uint64_t past_codes = past == rows ? spec.codes : (past * width / kGroup) * kFullBits / 8;
            const uint64_t past_scales = past == rows ? spec.scales : (past * width / kGroup) * 2;
            part.samples = 1;
            part.rows = past - first;
            if (layout_for(part.rows * width, past_codes - code_offset, past_scales - scale_offset,
                    &part.layout) != ok) return false;
            part.input = input;
            part.codes = codes + code_offset;
            part.scales = scales + scale_offset;
            part.output = output + first;
        }
    }
    return true;
}

static int forward_workers(const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples_arg, int64_t width_arg, int64_t rows_arg,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes, int worker_count) noexcept {
    if ((worker_count != 2 && worker_count != 4) || samples_arg < 1 || width_arg < 1 || rows_arg < 1
            || vl_fpcr() != 0) return kWorkersUnavailable;
    const unsigned workers = static_cast<unsigned>(worker_count);
    const uint64_t samples = static_cast<uint64_t>(samples_arg), width = static_cast<uint64_t>(width_arg),
        rows = static_cast<uint64_t>(rows_arg);
    uint64_t count, work, expected_input, expected_output, input_bytes, output_bytes;
    if (width > (uint64_t(1) << 20) || (samples != 1 && samples < 4 * workers)
            || !multiply(width, rows, &count) || count <= 7 * kGroup
            || !multiply(count, samples, &work) || work < kMinWork
            || !multiply(samples, width, &expected_input) || !multiply(samples, rows, &expected_output)
            || !multiply(expected_input, sizeof(float), &input_bytes)
            || !multiply(expected_output, sizeof(float), &output_bytes)
            || input_elements != expected_input || output_elements != expected_output) return kWorkersUnavailable;
    Layout spec;
    Span in_span, codes_span, scales_span, out_span, scratch_span;
    GroupScratch* original_scratch = nullptr;
    // Optional refusal leaves BOTH caller buffers as they were. Let ABI3
    // perform its own exact validation and error effects on fallback.
    if (layout_for(count, code_bytes, scale_bytes, &spec) != ok
            || prepare_scratch(scratch_data, scratch_bytes, &original_scratch, &scratch_span) != ok
            || !span_for(input, input_bytes, &in_span) || !span_for(codes, code_bytes, &codes_span)
            || !span_for(scales, scale_bytes, &scales_span) || !span_for(output, output_bytes, &out_span)
            || reinterpret_cast<uintptr_t>(input) % alignof(float)
            || reinterpret_cast<uintptr_t>(output) % alignof(float)
            || overlaps(out_span, scratch_span) || overlaps(out_span, in_span)
            || overlaps(out_span, codes_span) || overlaps(out_span, scales_span)
            || overlaps(scratch_span, in_span) || overlaps(scratch_span, codes_span)
            || overlaps(scratch_span, scales_span)) return kWorkersUnavailable;
    ForwardPart parts[kMaxWorkers];
    std::atomic<Publication> publication{Publication::waiting};
    if (!make_parts(parts, workers, publication, input, codes, scales, output, spec, samples, width, rows))
        return kWorkersUnavailable;
    CallerStatus caller;
    GroupScratch checked{};
    if (validate_forward_streams(codes, scales, spec, &checked) != ok
            || finite_activity(input, input_elements) != ok || !forward_output_is_bounded(input, input_elements, width))
        return kWorkersUnavailable;
    // Reuse the exact neutral proof without writing a byte. Only a confirmed
    // neutral source (not a first-byte collision) stays on ABI3's cheaper path.
    float unused_output;
    if (width >= 256 && codes[0] == kNeutralRanks.bytes[0][0]
            && emit_neutral_forward(codes, spec, &checked, 0, &unused_output)) return kWorkersUnavailable;
    const uint64_t preflight_flags = vl_fpsr();
    // If a final decode sees only the partial last rank, its retained suffix
    // is the original predecessor trits already reconstructed by validation.
    for (unsigned index = 0; index < workers; ++index) parts[index].work = checked;

    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return kWorkersUnavailable;
    const bool attr_ok = pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE) == 0
        && pthread_attr_setstacksize(&attr, kWorkerStack) == 0 && pthread_attr_setguardsize(&attr, kWorkerGuard) == 0;
    pthread_t threads[kMaxWorkers - 1]{};
    unsigned started = 0;
    if (attr_ok) for (unsigned index = 1; index < workers; ++index) {
        if (pthread_create(&threads[started], &attr, worker_forward, &parts[index]) != 0) break;
        ++started;
    }
    const int attr_retired = pthread_attr_destroy(&attr);
    if (started != workers - 1 || attr_retired != 0 || vl_fpcr() != 0) {
        publication.store(Publication::abort, std::memory_order_release);
        return join_workers(threads, parts, started) ? kWorkersUnavailable : result;
    }

    // All allocatable workers, global rank validity, and the exact finite
    // output bound are now proved. No route refusal is possible after this
    // point under the existing pinned-source ABI: each lane writes disjoint
    // output and only private scratch, and the original spans remain held.
    publication.store(Publication::go, std::memory_order_release);
    run_part(parts[0]);
    if (!join_workers(threads, parts, started)) return result;
    uint64_t flags = preflight_flags;
    for (unsigned index = 0; index < workers; ++index) {
        if (parts[index].status != ok) return parts[index].status;
        flags |= parts[index].flags;
    }
    original_scratch = ::new (scratch_data) GroupScratch;
    std::memcpy(original_scratch, &parts[workers - 1].work, sizeof(GroupScratch));
    caller.flags = flags;
    return ok;
}
} // namespace
#endif

OMNI_BASIC_EXPORT int omni_basic_radix3_workers_kernel_abi() { return 1; }

OMNI_BASIC_EXPORT int omni_basic_radix3_forward_workers_f32(
    const float* input, uint64_t input_elements, const uint8_t* codes, uint64_t code_bytes,
    const uint8_t* scales, uint64_t scale_bytes, int64_t samples, int64_t width, int64_t rows,
    float* output, uint64_t output_elements, void* scratch_data, uint64_t scratch_bytes, int workers) {
#if defined(__APPLE__) && defined(__aarch64__)
    return forward_workers(input, input_elements, codes, code_bytes, scales, scale_bytes, samples, width, rows,
        output, output_elements, scratch_data, scratch_bytes, workers);
#else
    return 10;
#endif
}
