"""Bind the six Mini module roots and the learned substrate under one pager."""
from .mini_native_forest import _ISSUED, _MEMORIES, _bind_memory, _memory_owners, construct_mini_forest
from .mini_substrate import construct_mini_substrate


_KEY = object()


class MiniNativeHost:
    __slots__ = ("_forest", "_memory")

    def __init__(self, key, forest, memory):
        if key is not _KEY:
            raise TypeError("Mini host requires an issued native closure")
        self._forest, self._memory = forest, memory

    @property
    def forest(self):
        return self._forest

    @property
    def memory(self):
        return self._memory

    def owners(self):
        binding = _ISSUED[self._forest]
        with binding.weights._lock:
            if _MEMORIES.get(self._forest) is not self._memory:
                raise RuntimeError("Mini host lost its actual associative memory")
            return self._forest.owners() + _memory_owners(self._forest, binding.weights)

    def close(self):
        from .mini_solo_metal_acceleration import close_solo_projection
        close_solo_projection(self._forest.decoder)
        self._forest.close()


def _attach_mini_host(forest, memory):
    _bind_memory(forest, memory)
    return MiniNativeHost(_KEY, forest, memory)


def construct_mini_host(plan, weights, working, *, growth_guard=None, runtime_profile=None):
    forest = construct_mini_forest(plan, weights, working, runtime_profile=runtime_profile)
    try:
        with weights._lock:
            memory = construct_mini_substrate(weights, plan.config.vsa_dim, seed=plan.seed, growth_guard=growth_guard)
            return _attach_mini_host(forest, memory)
    except BaseException as error:
        try:
            forest.close()
        except BaseException as cleanup:
            error.mini_cleanup_error = cleanup
        raise
