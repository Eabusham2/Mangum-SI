"""A deterministic UTF-8 byte tokenizer with no external model files."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
import inspect
import re
import sys
from types import BuiltinFunctionType, CodeType, FunctionType
from typing import Iterable, Iterator, List

from .acceleration import acceleration_enabled
from .execution_instrumentation import python_callbacks_clear as _python_callbacks_clear

import torch


_REUSE_BYTES = 512 * 1024
_REUSE_ENTRIES = 16
_REUSE_MIN_CHARACTERS = 512
_CONTROLS = ("pad_id", "bos_id", "eos_id", "byte_offset", "human_id", "brain_id", "vocab_size")


class _TokenizationReuse:
    """One request's exact-input DATA, never a saved or cross-brain cache.

    A pending high-water lease covers later insertions for this whole scope.
    It is deliberately not marked allocated: a residency sample must not
    retire an envelope which the request can still fill after that sample.
    """

    def __init__(self, tokenizer, owner, reserve_ram, refused, maximum_bytes, minimum_characters, state):
        self.tokenizer, self.owner, self.reserve_ram = tokenizer, owner, reserve_ram
        self.state = state
        self.refused, self.maximum_bytes = refused, maximum_bytes
        self.minimum_characters = minimum_characters
        self.entries, self.used, self.lease = {}, 0, None
        self.signature, self.closed, self.disabled = None, False, False
        self.hits, self.misses = 0, 0

    def lookup(self, tokenizer, text, add_bos, add_eos, max_length):
        # Below the existing retention threshold there is no reuse to prove.
        # Read only exact private cache metadata, never tokenizer controls or
        # overridable .get/attribute hooks, then retain the literal formatter.
        namespace = _REUSE_CLASS.__dict__
        if (_COLD_TYPE(self) is _REUSE_CLASS and _COLD_TYPE(text) is _COLD_STR
                and namespace.get("__dict__") is _REUSE_DICT):
            state = _REUSE_DICT.__get__(self, _REUSE_CLASS)
            minimum = state.get("minimum_characters") if _COLD_TYPE(state) is _FORMAT_DICT else None
            if _COLD_TYPE(minimum) is _COLD_INT and minimum >= 0 and _COLD_LEN(text) < minimum:
                return None, None
        current = _formatter_state(tokenizer, add_bos, add_eos, max_length)
        if current is None:
            return None, None
        if (self.closed or self.disabled or tokenizer is not self.tokenizer or type(text) is not str
                or type(add_bos) is not bool or type(add_eos) is not bool or type(max_length) is not int
                or abs(max_length) > (1 << 53) - 1 or len(text) < self.minimum_characters):
            return None, None
        _state, signature = current
        if signature != self.signature:
            self.entries.clear()
            self.used, self.signature = 0, signature
        key = (text, add_bos, add_eos, max_length)
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return key, None
        # A hit never gives a caller mutable access to retained token DATA.
        self.hits += 1
        self.entries.pop(key)
        self.entries[key] = entry
        return key, entry[0]

    def remember(self, key, ids):
        if key is None or self.closed or self.disabled:
            return
        # A custom strict codec handler may be nondeterministic even when it
        # leaves every control unchanged. Only scan once, before retention;
        # such text can never become a cache hit which skips the handler.
        current = _formatter_state(self.tokenizer, key[1], key[2], key[3])
        if current is None or current[1] != self.signature:
            return
        # Includes retained text, key/table metadata, tuple slots and integer
        # objects even when the ordinary caller releases its first output.
        size = 2048 + sys.getsizeof(key[0]) + len(ids) * 48
        if size + 4096 > self.maximum_bytes:
            return  # Large input still takes the complete ordinary encode.
        if _SURROGATES.search(key[0]) is not None:
            return
        if self.lease is None:
            try:
                self.lease = self.reserve_ram(self.maximum_bytes, "Request-local exact tokenization reuse")
            except InterruptedError:
                raise
            except self.refused:
                self.disabled = True
                return  # Optional reuse cannot create a new resource pause.
        while self.entries and (self.used + size + 4096 > self.maximum_bytes or len(self.entries) >= _REUSE_ENTRIES):
            _tokens, prior_size = self.entries.pop(next(iter(self.entries)))
            self.used -= prior_size
        try:
            self.entries[key] = (tuple(ids), size)
            self.used += size
        except MemoryError:
            self.entries.clear()
            self.used, self.disabled = 0, True

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.entries.clear()
        self.used = 0
        lease, self.lease = self.lease, None
        state, self.state = self.state, None
        self.tokenizer = self.owner = self.reserve_ram = None
        if lease is not None:
            try:
                lease.release()
            except InterruptedError:
                state.setdefault("_tokenization_reuse_retired_leases", []).append(lease)
                raise
            except Exception:
                # Retain conservative accounting for retry, never raw input,
                # and never turn an already completed reply into a failure.
                state.setdefault("_tokenization_reuse_retired_leases", []).append(lease)


@contextmanager
def tokenization_reuse_scope(tokenizer, reserve_ram, *, owner, maximum_bytes=_REUSE_BYTES,
                             minimum_characters=_REUSE_MIN_CHARACTERS, refused=(MemoryError,)):
    """Temporarily memoize exact formatting within this owner's real request.

    Context-local slots prevent two concurrent callers of the same tokenizer
    from seeing each other's inputs. Only the empty slot survives the scope;
    no text/tokens are serialized, looked up from history or held for a retry.
    """
    current = _formatter_state(tokenizer, False, False, 0)
    if current is None or not callable(reserve_ram):
        yield None
        return
    state, _signature = current
    if type(maximum_bytes) is not int or maximum_bytes < 4096:
        raise ValueError("tokenization reuse needs a bounded positive RAM envelope")
    if type(minimum_characters) is not int or minimum_characters < 0:
        raise ValueError("tokenization reuse threshold must be a nonnegative integer")
    retired = state.get("_tokenization_reuse_retired_leases", [])
    for lease in tuple(retired):
        try:
            lease.release()
        except InterruptedError:
            raise  # Keep this real lease in the existing retirement list.
        except Exception:
            continue
        retired.remove(lease)
    if not acceleration_enabled():
        yield None
        return
    slots = state.setdefault("_tokenization_reuse", ContextVar("owned_tokenization_reuse", default=None))
    if _COLD_TYPE(slots) is not _CONTEXT_VAR:
        yield None
        return
    prior = slots.get()
    if _COLD_TYPE(prior) is _REUSE_CLASS and not prior.closed and prior.owner is owner and prior.reserve_ram == reserve_ram:
        yield prior
        return
    cache = _TokenizationReuse(tokenizer, owner, reserve_ram, refused, maximum_bytes, minimum_characters, state)
    token = slots.set(cache)
    try:
        yield cache
    finally:
        slots.reset(token)
        cache.close()


def request_tokenization(method):
    """Scope actual chat/resume tokenization, including a lazy generator body."""
    @contextmanager
    def scope(brain):
        tokenizer = getattr(brain, "tokenizer", None)
        reserve = getattr(getattr(brain, "resource_policy", None), "reserve_ram", None)
        if type(tokenizer) is not ByteTokenizer or not callable(reserve):
            yield
            return
        from .offload import NeuralStateResourcePause
        with tokenization_reuse_scope(tokenizer, reserve, owner=brain, refused=(MemoryError, NeuralStateResourcePause)):
            yield

    if inspect.isgeneratorfunction(method):
        @wraps(method)
        def wrapped(brain, *args, **kwargs):
            with scope(brain):
                yield from method(brain, *args, **kwargs)
    else:
        @wraps(method)
        def wrapped(brain, *args, **kwargs):
            with scope(brain):
                return method(brain, *args, **kwargs)
    return wrapped


class ByteTokenizer:
    """Maps 256 UTF-8 byte values plus PAD/BOS/EOS and two speaker markers."""

    pad_id = 0
    bos_id = 1
    eos_id = 2
    byte_offset = 3
    human_id = 259
    brain_id = 260
    vocab_size = 261

    def __getstate__(self):
        # Runtime scopes/ledger handles must not enter a copied/exported
        # tokenizer, including a copy requested while chat is still active.
        return {name: value for name, value in self.__dict__.items()
            if name not in {"_tokenization_reuse", "_tokenization_reuse_retired_leases"}}

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int = 0,
    ) -> List[int]:
        # Unknown attribute machinery must see the literal formatter before
        # any cache-only instance-dictionary/descriptor access.
        accelerated = acceleration_enabled()
        state = self.__dict__ if accelerated and _plain_attributes(self) else None
        if _COLD_TYPE(state) is not _FORMAT_DICT:
            state = None
        slots = None if state is None else state.get("_tokenization_reuse")
        reuse = slots.get() if _COLD_TYPE(slots) is _CONTEXT_VAR else None
        if _COLD_TYPE(reuse) is not _REUSE_CLASS or reuse.tokenizer is not self:
            reuse = None
        # The memo checks provenance BEFORE its own length/control reads.
        # This threshold never limits accepted input or token output.
        key = None
        if reuse is not None:
            key, cached = reuse.lookup(self, text, add_bos, add_eos, max_length)
            if cached is not None:
                try:
                    return list(cached)
                except MemoryError:
                    reuse.close()  # Release optional retention before retrying the ordinary encode.
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        # Encoding may invoke a user-replaced strict error handler. Qualify
        # controls AFTER that callback, and retain the original payload for
        # either mapping; never encode it a second time.
        payload = text.encode("utf-8")
        if (accelerated and _COLD_TYPE(text) is _COLD_STR and _COLD_LEN(text) >= _COLD_MIN_CHARACTERS
                and _cold_byte_mapping is _COLD_MAPPING_METHOD
                and _COLD_MAPPING_METHOD.__code__ is _COLD_MAPPING_CODE
                and _cold_byte_mapping(self, add_bos, add_eos, max_length)):
            ids.extend(_COLD_MAP(_COLD_BYTE_GET, payload))
        else:
            ids.extend(int(value) + self.byte_offset for value in payload)
        del payload  # Do not overlap UTF-8 storage with slicing/cache copies.
        if add_eos:
            ids.append(self.eos_id)
        if max_length and len(ids) > max_length:
            ids = ids[:max_length]
            if add_eos:
                ids[-1] = self.eos_id
        if reuse is not None:
            reuse.remember(key, ids)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        values = []
        for token_id in ids:
            token = int(token_id)
            if token < self.byte_offset:
                if skip_special:
                    continue
                continue
            if token < self.human_id:
                values.append(token - self.byte_offset)
        return bytes(values).decode("utf-8", errors="replace")

    def dialogue(self, human: str, brain: str = "", complete: bool = True) -> List[int]:
        ids = [self.bos_id, self.human_id]
        # Keep extension/subclass overrides' former behavior unchanged. The
        # canonical request path can reuse the already encoded chat payload.
        state = self.__dict__ if acceleration_enabled() and _plain_attributes(self) else None
        if _COLD_TYPE(state) is not _FORMAT_DICT:
            state = None
        slots = None if state is None else state.get("_tokenization_reuse")
        reuse = slots.get() if _COLD_TYPE(slots) is _CONTEXT_VAR else None
        if _COLD_TYPE(reuse) is not _REUSE_CLASS or reuse.tokenizer is not self:
            reuse = None
        reuse_human = (reuse is not None and not reuse.closed and _COLD_TYPE(human) is _COLD_STR
            and _COLD_LEN(human) >= reuse.minimum_characters and _formatter_state(self, False, False, 0) is not None)
        ids.extend(_ENCODE_METHOD(self, human) if reuse_human else (value + self.byte_offset for value in human.encode("utf-8")))
        ids.append(self.brain_id)
        reuse_brain = (reuse is not None and not reuse.closed and _COLD_TYPE(brain) is _COLD_STR
            and _COLD_LEN(brain) >= reuse.minimum_characters and _formatter_state(self, False, False, 0) is not None)
        ids.extend(_ENCODE_METHOD(self, brain) if reuse_brain else (value + self.byte_offset for value in brain.encode("utf-8")))
        if complete:
            ids.append(self.eos_id)
        return ids

    def tensor(
        self,
        text: str,
        device: torch.device,
        max_length: int,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> torch.Tensor:
        return torch.tensor(
            [
                self.encode(
                    text,
                    add_bos=add_bos,
                    add_eos=add_eos,
                    max_length=max_length,
                )
            ],
            dtype=torch.long,
            device=device,
        )

    def windows(
        self,
        text: str,
        max_length: int,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> Iterator[List[int]]:
        """Yield an exhaustive conceptual stream with one-token overlap.

        BOS/EOS belong to the whole experience, not to every physical window.
        The shared last/first token provides context, so shifted-label targets
        cover every source token exactly once even for two-token windows.
        """

        maximum = int(max_length)
        if maximum < 2:
            raise ValueError("max_length needs at least two tokens for overlapping labels")
        # Keep one compact byte buffer and materialize only the current model
        # window. The previous list-of-Python-ints representation amplified a
        # large Parquet/JSON record by roughly an order of magnitude before
        # the first training step.
        payload = text.encode("utf-8")
        total = len(payload) + int(add_bos) + int(add_eos)
        offsets = (0,) if total < 2 else range(0, total - 1, maximum - 1)
        long_windows = _COLD_TYPE(maximum) is _COLD_INT and maximum >= _COLD_MIN_CHARACTERS
        for offset in offsets:
            values: List[int] = []
            positions = range(offset, min(total, offset + maximum))
            if (long_windows and _COLD_TYPE(positions) is _WINDOW_RANGE and positions.step == 1 and _COLD_TYPE(total) is _COLD_INT
                    and 0 <= positions.start <= positions.stop <= total
                    and positions.stop - positions.start >= _COLD_MIN_CHARACTERS
                    and _COLD_TYPE(text) is _COLD_STR and _COLD_TYPE(payload) is _WINDOW_BYTES
                    and range is _WINDOW_RANGE and min is _WINDOW_MIN and memoryview is _WINDOW_VIEW
                    and _COLD_TYPE(add_bos) is _COLD_BOOL and _COLD_TYPE(add_eos) is _COLD_BOOL
                    and _cold_byte_mapping is _COLD_MAPPING_METHOD
                    and _COLD_MAPPING_METHOD.__code__ is _COLD_MAPPING_CODE
                    and _formatter_state is _WINDOW_FORMATTER and _WINDOW_FORMATTER.__code__ is _WINDOW_FORMATTER_CODE
                    and _plain_attributes is _WINDOW_ATTRIBUTES and _WINDOW_ATTRIBUTES.__code__ is _WINDOW_ATTRIBUTES_CODE
                    and _FORMAT_CODES is _WINDOW_CHECK_CODES
                    and _WINDOW_OBSERVER_QUERIES and sys.getprofile is _WINDOW_PROFILE and sys.gettrace is _WINDOW_TRACE
                    and _WINDOW_PROFILE_CALL() is None and _WINDOW_TRACE_CALL() is None):
                # The consumer can install a callback or replace controls
                # between any two yields. Check the live window, including
                # local events on the existing qualifier, before entering it.
                clear = False
                if sys.version_info < (3, 12):
                    clear = getattr(sys, "monitoring", None) is None
                elif (_WINDOW_MONITOR_QUERIES and getattr(sys, "monitoring", None) is _WINDOW_MONITOR
                        and _WINDOW_MONITOR.get_events is _WINDOW_EVENTS
                        and _WINDOW_MONITOR.get_local_events is _WINDOW_LOCAL):
                    clear = True
                    for slot in _WINDOW_SLOTS:
                        if _WINDOW_EVENTS(slot):
                            clear = False
                            break
                        for code in _FORMAT_CODES:
                            if _WINDOW_LOCAL(slot, code):
                                clear = False
                                break
                        if not clear:
                            break
                if clear:
                    try:
                        # The total survives across yields. Current builtins
                        # alone cannot qualify arithmetic formed earlier.
                        clear = total == _COLD_LEN(payload) + add_bos + add_eos and _COLD_MAPPING_METHOD(self, add_bos, add_eos, 0)
                        if clear:
                            begin, end = positions.start, positions.stop
                            if add_bos and begin == 0:
                                values.append(self.bos_id)
                                begin = 1
                            eos = add_eos and end == total
                            shift = int(add_bos)
                            # Constant-size views only; cap each C loop to
                            # keep long windows interruptible between chunks.
                            with _WINDOW_VIEW(payload) as raw:
                                limit = end - shift - int(eos)
                                for start in _WINDOW_RANGE(begin - shift, limit, 16384):
                                    values.extend(_COLD_MAP(_COLD_BYTE_GET, raw[start:_WINDOW_MIN(start + 16384, limit)]))
                            if eos:
                                values.append(self.eos_id)
                    except MemoryError:
                        values.clear()  # Private scratch may fall back before yield.
                    else:
                        if clear:
                            yield values
                            continue
            for position in positions:
                if add_bos and position == 0:
                    values.append(self.bos_id)
                elif add_eos and position == total - 1:
                    values.append(self.eos_id)
                else:
                    values.append(int(payload[position - int(add_bos)]) + self.byte_offset)
            yield values

    def window_tensors(
        self,
        text: str,
        device: torch.device,
        max_length: int,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> Iterator[torch.Tensor]:
        for values in self.windows(
            text,
            max_length=max_length,
            add_bos=add_bos,
            add_eos=add_eos,
        ):
            yield torch.tensor(
                [values],
                dtype=torch.long,
                device=device,
            )


# A fixed UTF-8 byte codec, not learned or retained input DATA. Only the
# canonical plain tokenizer can use it; extension behavior remains literal.
_COLD_TYPE, _COLD_INT, _COLD_STR, _COLD_BOOL, _COLD_LEN = type, int, str, bool, len
_FORMAT_LIST, _FORMAT_TUPLE, _FORMAT_ABS, _FORMAT_ANY, _FORMAT_DICT = list, tuple, abs, any, dict
# Full callback/provenance checks are worthwhile only for long cold inputs.
# This selects an implementation, never an accepted-input or output limit.
_COLD_MIN_CHARACTERS = 2048
_COLD_BYTE_IDS = tuple(range(3, 259))
_COLD_BYTE_GET, _COLD_MAP = _COLD_BYTE_IDS.__getitem__, map
_COLD_CLASS = ByteTokenizer
_COLD_DICT = ByteTokenizer.__dict__["__dict__"]
_CONTEXT_VAR, _REUSE_CLASS = ContextVar, _TokenizationReuse
_REUSE_DICT = _TokenizationReuse.__dict__["__dict__"]
_ENCODE_METHOD = ByteTokenizer.encode
_SURROGATES = re.compile("[\ud800-\udfff]")
_SURROGATE_ORIGIN = _SURROGATES
_COLD_DEFAULTS = (("pad_id", 0), ("bos_id", 1), ("eos_id", 2), ("byte_offset", 3),
    ("human_id", 259), ("brain_id", 260), ("vocab_size", 261))
_COLD_METHODS = tuple((name, method, method.__code__, method.__defaults__, method.__kwdefaults__)
    for name, method in ByteTokenizer.__dict__.items() if hasattr(method, "__code__"))
_COLD_CODEC = (_COLD_BYTE_IDS, _COLD_BYTE_GET, _COLD_MAP, _COLD_DEFAULTS)
_REUSE_METHODS = tuple((name, method, method.__code__, method.__defaults__, method.__kwdefaults__)
    for name, method in _TokenizationReuse.__dict__.items() if hasattr(method, "__code__"))
_CALLBACK_ORIGIN, _CALLBACK_CODE = _python_callbacks_clear, _python_callbacks_clear.__code__
_CALLBACK_HELPERS = tuple((name, method, method.__code__)
    for name, method in _CALLBACK_ORIGIN.__globals__.items()
    if type(method) is FunctionType and method.__module__ == _CALLBACK_ORIGIN.__module__)
_FORMAT_CONTROLS = _CONTROLS


def _plain_attributes(tokenizer):
    """Metadata only: do not touch unknown instance attribute machinery."""
    if _COLD_TYPE(tokenizer) is not _COLD_CLASS or ByteTokenizer is not _COLD_CLASS:
        return False
    namespace = _COLD_CLASS.__dict__
    return (namespace.get("__dict__") is _COLD_DICT
        and "__getattribute__" not in namespace and "__getattr__" not in namespace)


def _formatter_state(tokenizer, add_bos, add_eos, max_length):
    """Exact formatter eligibility BEFORE raw-control reads or a memo hit."""
    if (type is not _COLD_TYPE or int is not _COLD_INT or str is not _COLD_STR
            or bool is not _COLD_BOOL or len is not _COLD_LEN
            or list is not _FORMAT_LIST or tuple is not _FORMAT_TUPLE or abs is not _FORMAT_ABS or any is not _FORMAT_ANY
            or _CONTROLS is not _FORMAT_CONTROLS
            or type(add_bos) is not bool or type(add_eos) is not bool or type(max_length) is not int
            or not _plain_attributes(tokenizer) or _TokenizationReuse is not _REUSE_CLASS or ContextVar is not _CONTEXT_VAR
            or _ENCODE_METHOD is not _COLD_CLASS.__dict__.get("encode")
            or _SURROGATES is not _SURROGATE_ORIGIN
            or _python_callbacks_clear is not _CALLBACK_ORIGIN or _CALLBACK_ORIGIN.__code__ is not _CALLBACK_CODE):
        return None
    namespace = _COLD_CLASS.__dict__
    for name, method, code, defaults, keywords in _COLD_METHODS:
        if (namespace.get(name) is not method or method.__code__ is not code
                or method.__defaults__ is not defaults or method.__kwdefaults__ is not keywords):
            return None
    reuse_namespace = _REUSE_CLASS.__dict__
    if "__getattribute__" in reuse_namespace or "__getattr__" in reuse_namespace:
        return None
    for name, method, code, defaults, keywords in _REUSE_METHODS:
        if (reuse_namespace.get(name) is not method or method.__code__ is not code
                or method.__defaults__ is not defaults or method.__kwdefaults__ is not keywords):
            return None
    for name, method, code in _CALLBACK_HELPERS:
        if _CALLBACK_ORIGIN.__globals__.get(name) is not method or method.__code__ is not code:
            return None
    # Reject class descriptors before ANY instance dictionary/control access.
    for name in _CONTROLS:
        if type(namespace.get(name)) is not int:
            return None
    if not _CALLBACK_ORIGIN(_FORMAT_CODES, include_future_threads=False):
        return None
    state = tokenizer.__dict__
    if type(state) is not dict or any(name in state for name, *_rest in _COLD_METHODS):
        return None
    signature = tuple(state.get(name, namespace[name]) for name in _CONTROLS)
    if any(type(value) is not int or not 0 <= value <= (1 << 53) - 1 for value in signature):
        return None
    return state, signature


def _cold_byte_mapping(tokenizer, add_bos, add_eos, max_length):
    if (_COLD_BYTE_IDS is not _COLD_CODEC[0] or _COLD_BYTE_GET is not _COLD_CODEC[1]
            or _COLD_MAP is not _COLD_CODEC[2] or _COLD_DEFAULTS is not _COLD_CODEC[3]):
        return False
    current = _formatter_state(tokenizer, add_bos, add_eos, max_length)
    return current is not None and current[1] == tuple(value for _name, value in _COLD_DEFAULTS)


_COLD_MAPPING_METHOD, _COLD_MAPPING_CODE = _cold_byte_mapping, _cold_byte_mapping.__code__

_WINDOW_RANGE, _WINDOW_MIN, _WINDOW_VIEW, _WINDOW_BYTES = range, min, memoryview, bytes
_WINDOW_PROFILE, _WINDOW_TRACE = sys.getprofile, sys.gettrace
# CPython's C partial calls these pinned official getters without delivering
# a new c_call event to the very profiler being checked.
_WINDOW_PROFILE_CALL, _WINDOW_TRACE_CALL = partial(_WINDOW_PROFILE), partial(_WINDOW_TRACE)
_WINDOW_FORMATTER, _WINDOW_FORMATTER_CODE = _formatter_state, _formatter_state.__code__
_WINDOW_ATTRIBUTES, _WINDOW_ATTRIBUTES_CODE = _plain_attributes, _plain_attributes.__code__
_WINDOW_MONITOR = getattr(sys, "monitoring", None)
_WINDOW_EVENTS = getattr(_WINDOW_MONITOR, "get_events", None)
_WINDOW_LOCAL = getattr(_WINDOW_MONITOR, "get_local_events", None)
_WINDOW_SLOTS = (0, 1, 2, 3, 4, 5)
_WINDOW_OBSERVER_QUERIES = sys.implementation.name == "cpython" and all(type(query) is BuiltinFunctionType and query.__self__ is sys
    and query.__name__ == name for query, name in ((_WINDOW_PROFILE, "getprofile"), (_WINDOW_TRACE, "gettrace")))
_WINDOW_MONITOR_QUERIES = all(type(query) is BuiltinFunctionType and query.__self__ is _WINDOW_MONITOR
    and query.__name__ == name for query, name in ((_WINDOW_EVENTS, "get_events"), (_WINDOW_LOCAL, "get_local_events")))

# Bounded code metadata only, never a cached callbacks-clear result. Include
# the actual literal generators and added caller/helper code for LOCAL PEP669
# events; structural CodeType equality must not collapse distinct identities.
_code_stack = [method.__code__ for _name, method, *_rest in (*_COLD_METHODS, *_REUSE_METHODS)]
_code_stack += [tokenization_reuse_scope.__code__, tokenization_reuse_scope.__wrapped__.__code__,
    request_tokenization.__code__, _plain_attributes.__code__, _formatter_state.__code__,
    _cold_byte_mapping.__code__, _CALLBACK_CODE]
_code_stack += [code for _name, _method, code in _CALLBACK_HELPERS]
_code_ids, _code_closure = set(), []
while _code_stack:
    _code = _code_stack.pop()
    if id(_code) in _code_ids:
        continue
    _code_ids.add(id(_code))
    _code_closure.append(_code)
    _code_stack.extend(value for value in _code.co_consts if type(value) is CodeType)
_FORMAT_CODES = tuple(_code_closure)
_WINDOW_CHECK_CODES = _FORMAT_CODES
del _code_stack, _code_ids, _code_closure, _code
