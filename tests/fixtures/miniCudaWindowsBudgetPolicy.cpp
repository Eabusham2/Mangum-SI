#include "mini_littlebit_cuda_windows_budget.h"

using namespace omni_mini_cuda::windows_budget;

static_assert(cuda_node_index(0x1) == 0);
static_assert(cuda_node_index(0x8) == 3);
static_assert(cuda_node_index(0x80000000u) == 31);
static_assert(cuda_node_index(0) == -1);
static_assert(cuda_node_index(0x5) == -1);

static_assert(has_room({400, 8}, 392));
static_assert(!has_room({400, 9}, 392));
static_assert(!has_room({0, 0}, 0));
static_assert(!has_room({9, 10}, 1));  // An over-budget reading cannot underflow into free space.
static_assert(!has_room({1ull << 53, 1}, 392));

static_assert(within_growth({1000, 100}, {1000, 492}, 392));
static_assert(!within_growth({1000, 100}, {1000, 493}, 392));
static_assert(!within_growth({1000, 100}, {300, 493}, 392));
static_assert(within_growth({1000, 100}, {900, 90}, 392));  // Reclaiming other local pages is not growth.

#if defined(_WIN32)
// Force compilation of the actual SDK calls on the target, without calling
// DXGI or initializing CUDA on the build or test host.
bool compile_wddm_query(const char* luid, uint32_t node_mask, Reading& value) {
    return native_arm64_host() && read_local_budget(luid, node_mask, value);
}
#endif
