"""One request-local copy/suffix/n-gram proposal source.

Inputs are already-admitted immutable token IDs. This helper does not read
history, retain an index, issue target reads, authorize reuse, or sample.
The caller still needs the actual target at each accepted prefix. The
last-token indexing and target-match ideas come from TensorFold's
`zig/src/core/copy_index.zig` and `zig/src/core/lanes/accept.zig`; this code
does not import its index, cross-request Recall, or sampler.
"""
from array import array
import gc
import sys
from threading import Lock
from types import BuiltinFunctionType

from .acceleration import acceleration_enabled
from .utf8_text_boundary import Utf8TextBoundary


MAX_WINDOW = 1024       # Drafter footprint only, not a target context limit.
MAX_DEPTH = 8
MAX_COMPETITORS = 3
MIN_COPY_SUFFIX = 2
NGRAM_CONTEXT = 4
NATIVE_VOCABULARY = 261
_UNITS = "utf-32-le" if sys.byteorder == "little" else "utf-32-be"
_FIXED_WIDTH = array("I").itemsize == 4
_TEXT_FIELDS = ("remaining", "minimum", "maximum", "ended")
_TEXT_FIELD_SET = frozenset(_TEXT_FIELDS)
_TEXT_CLASS = Utf8TextBoundary
_TEXT_BASES = _TEXT_CLASS.__bases__
_TEXT_DICT = vars(_TEXT_CLASS)["__dict__"]
_TEXT_MASK = Utf8TextBoundary.allowed_token_ids
_TEXT_ACCEPT = Utf8TextBoundary.accept
_TEXT_COMPLETE = Utf8TextBoundary.complete
_TEXT_MISSING = object()
_TEXT_MEMBERS = tuple((name, vars(_TEXT_CLASS).get(name, _TEXT_MISSING))
    for name in ("allowed_token_ids", "accept", "complete", "__getattribute__", "__setattr__", "__new__"))
_TEXT_CODES = (_TEXT_MASK.__code__, _TEXT_ACCEPT.__code__, _TEXT_COMPLETE.fget.__code__)
_TEXT_BUILTINS = (("list", list), ("range", range), ("int", int), ("ValueError", ValueError))
_TEXT_PROFILE, _TEXT_TRACE = sys.getprofile, sys.gettrace


def _packed_copy_lookup():
    # This binary is part of the ordinary worker package, not a provider or
    # user library. Keep the source path on targets not measured for the port.
    if (sys.platform != "darwin" or sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 11, 9)):
        return None
    from .execution_compatibility import _darwin_hardware_value
    if _darwin_hardware_value("machdep.cpu.brand_string") != "Apple M1":
        return None
    try:
        from . import _native_draft_copy
    except ImportError:
        return None
    abi = getattr(_native_draft_copy, "ABI", None)
    lookup = getattr(_native_draft_copy, "lookup", None)
    if (type(abi) is int and abi == 1 and type(lookup) is BuiltinFunctionType
            and lookup.__self__ is _native_draft_copy):
        return lookup
    return None


_PACKED_COPY = None
_PACKED_DEPTHS = None
_PACKED_READY = False
_PACKED_LOCK = Lock()
_COPY_OBSERVERS_QUALIFIED = lambda: False


def _initialize_packed_copy():
    global _PACKED_COPY, _PACKED_DEPTHS, _PACKED_READY, _COPY_OBSERVERS_QUALIFIED
    if not acceleration_enabled() or _PACKED_READY:
        return
    with _PACKED_LOCK:
        if _PACKED_READY: return
        lookup = _packed_copy_lookup()
        if lookup is not None:
            from .trusted_backend_extensions import ordinary_native_observers_qualified
            depths = getattr(lookup.__self__, "lookup_depths", None)
            _COPY_OBSERVERS_QUALIFIED = ordinary_native_observers_qualified
            if type(depths) is BuiltinFunctionType and depths.__self__ is lookup.__self__:
                _PACKED_DEPTHS = depths
            _PACKED_COPY = lookup
        _PACKED_READY = True


def _native_lookup_shape(tokens, vocabulary):
    return (type(vocabulary) is int and vocabulary == 261 and type(tokens) is tuple and 3 <= len(tokens) <= MAX_WINDOW
        and NATIVE_VOCABULARY == 261 and NGRAM_CONTEXT == 4 and MIN_COPY_SUFFIX == 2
        and MAX_WINDOW == 1024 and MAX_DEPTH == 8
        and sys.getprofile is _TEXT_PROFILE and sys.gettrace is _TEXT_TRACE
        and _TEXT_PROFILE() is None and _TEXT_TRACE() is None and not gc.callbacks)


def _reverse_z(tokens):
    """Z[i] is the suffix match length at the earlier end N-i."""
    count = len(tokens)
    lengths = [0] * count
    if not count: return lengths
    last = count - 1
    lengths[0] = count
    left = right = 0
    for offset in range(1, count):
        shared = min(right - offset, lengths[offset - left]) if offset < right else 0
        while offset + shared < count and tokens[last - shared] == tokens[last - offset - shared]:
            shared += 1
        lengths[offset] = shared
        if offset + shared > right: left, right = offset, offset + shared
    return lengths


def _append_unique(output, path):
    if path and path not in output: output.append(path)


def _reference(tokens, *, vocabulary, depth, eos_id=2):
    """Literal integer matcher for other vocabularies/representations."""
    if (type(tokens) is not tuple or not 3 <= len(tokens) <= MAX_WINDOW
            or type(vocabulary) is not int or vocabulary < 1
            or type(depth) is not int or not 1 <= depth <= MAX_DEPTH
            or type(eos_id) is not int or not 0 <= eos_id < vocabulary
            or any(type(token) is not int or not 0 <= token < vocabulary for token in tokens)):
        return ()
    matches = _reverse_z(tokens)
    count = len(tokens)
    suffix, copy = None, None
    votes = {}
    for distance in range(1, count):
        shared = matches[distance]
        if shared < MIN_COPY_SUFFIX: continue
        end = count - distance
        if suffix is None or shared > suffix[0]: suffix = shared, end
        if distance >= depth and (copy is None or shared > copy[0]): copy = shared, end
        if shared >= NGRAM_CONTEXT:
            following = tokens[end]
            hits, latest = votes.get(following, (0, end))
            votes[following] = hits + 1, latest
    vote = None if not votes else max(votes.values())
    result = []
    for candidate in (copy, suffix, vote):
        if candidate is None: continue
        end = candidate[1]
        continuation = tokens[end:end + depth]
        if eos_id in continuation: continuation = continuation[:continuation.index(eos_id) + 1]
        _append_unique(result, continuation)
    return tuple(result)


def _nearest_longest(frame, end):
    # A match of length L implies a match for all shorter suffixes under
    # the very same end bound. Each rfind returns the newest tie at L.
    lower, upper = MIN_COPY_SUFFIX, end + 1
    result = 0
    while lower < upper:
        length = (lower + upper) // 2
        start = frame.rfind(frame[-length:], 0, end)
        if start < 0:
            upper = length
        else:
            result = start + length
            lower = length + 1
    return result


def lookup_competitors(tokens, *, vocabulary, depth, eos_id=2):
    """Offer strongest full copy, latest strongest suffix, and popular 4-gram.

    The fourth-token vote picks the most supported following ID. Recency
    breaks ties and supplies its continuation. Truncate a proposal at its
    first EOS and deduplicate identical paths, never target/cache receipts.
    """
    if not acceleration_enabled() or type(vocabulary) is not int or vocabulary != NATIVE_VOCABULARY or not _FIXED_WIDTH:
        return _reference(tokens, vocabulary=vocabulary, depth=depth, eos_id=eos_id)
    if (not _PACKED_READY or _PACKED_COPY is not None) and _native_lookup_shape(tokens, vocabulary):
        _initialize_packed_copy()
        if _PACKED_COPY is not None and _COPY_OBSERVERS_QUALIFIED():
            return _PACKED_COPY(tokens, depth, eos_id)
    if (type(tokens) is not tuple or not 3 <= len(tokens) <= MAX_WINDOW
            or type(depth) is not int or not 1 <= depth <= MAX_DEPTH
            or type(eos_id) is not int or not 0 <= eos_id < vocabulary
            or any(type(token) is not int or not 0 <= token < vocabulary for token in tokens)):
        return ()
    n = len(tokens)
    # Exactly one scalar per ID, not tokenizer text. No conversion of
    # user objects, language normalization, sentinel or hash collision.
    frame = str(array("I", tokens), _UNITS)
    earliest_candidate = frame.rfind(frame[-MIN_COPY_SUFFIX:], 0, n - 1)
    if earliest_candidate < 0:
        return ()
    gram_start = None
    if n >= 32:
        gram = frame[-NGRAM_CONTEXT:]
        gram_start = frame.rfind(gram, 0, n - 1)
    copy_limit = n - depth
    if gram_start == -1:
        # No four-token match: every longer match would contain it at the
        # same end, and all possible vote paths are absent. Resolve the
        # two remaining lengths directly at their original cutoffs.
        triple = frame[-3:]
        triple_start = frame.rfind(triple, 0, n - 1)
        shortest_end = earliest_candidate + MIN_COPY_SUFFIX
        end_suffix = triple_start + 3 if triple_start >= 0 else shortest_end
        end_copy = end_suffix
        if end_copy > copy_limit:
            start = frame.rfind(triple, 0, copy_limit) if triple_start >= 0 else -1
            if start >= 0:
                end_copy = start + 3
            elif shortest_end <= copy_limit:
                end_copy = shortest_end
            else:
                start = frame.rfind(frame[-MIN_COPY_SUFFIX:], 0, copy_limit)
                end_copy = start + MIN_COPY_SUFFIX if start >= 0 else 0
        end_vote = 0
    else:
        end_suffix = _nearest_longest(frame, n - 1)
        end_copy = end_suffix if end_suffix <= copy_limit else _nearest_longest(frame, copy_limit)
        votes = {}
        if n > NGRAM_CONTEXT:
            if gram_start is None:
                gram, stop = frame[-NGRAM_CONTEXT:], n - 1
            else:
                # The first, newest vote is the already-proven occurrence.
                end = gram_start + NGRAM_CONTEXT
                votes[tokens[end]] = 1, end
                stop = end - 1
            while stop >= NGRAM_CONTEXT:
                start = frame.rfind(gram, 0, stop)
                if start < 0:
                    break
                end = start + NGRAM_CONTEXT
                following = tokens[end]
                hits, latest = votes.get(following, (0, end))
                votes[following] = hits + 1, latest
                # Retain overlapping starts, but not the same occurrence.
                stop = end - 1
        end_vote = max(votes.values(), default=(0, 0))[1]
    result = []
    for end in (end_copy, end_suffix, end_vote):
        if end:
            path = tokens[end:end + depth]
            if eos_id in path:
                path = path[:path.index(eos_id) + 1]
            _append_unique(result, path)
    return tuple(result)


def lookup_competitors_by_depth(tokens, *, vocabulary, max_depth, eos_id=2):
    """Reuse one authorized source walk; each depth keeps its own copy cutoff."""
    if type(max_depth) is not int or not 1 <= max_depth <= MAX_DEPTH:
        return ()
    if (acceleration_enabled() and max_depth >= 2 and (not _PACKED_READY or _PACKED_DEPTHS is not None)
            and _native_lookup_shape(tokens, vocabulary)):
        _initialize_packed_copy()
        if _PACKED_DEPTHS is not None and _COPY_OBSERVERS_QUALIFIED():
            return _PACKED_DEPTHS(tokens, max_depth, eos_id) or ((),) * max_depth
    return tuple(lookup_competitors(tokens, vocabulary=vocabulary, depth=depth, eos_id=eos_id)
                 for depth in range(1, max_depth + 1))


def text_lookup_frontier(boundary):
    """Read only a canonical native output boundary, never the prompt bytes."""
    if (Utf8TextBoundary is not _TEXT_CLASS or type(boundary) is not _TEXT_CLASS
            or sys.getprofile is not _TEXT_PROFILE or sys.gettrace is not _TEXT_TRACE
            or _TEXT_PROFILE() is not None or _TEXT_TRACE() is not None
            or _TEXT_CLASS.__bases__ is not _TEXT_BASES):
        return None
    # The target reads these actual attributes. A class descriptor could
    # override the instance slots, and comparing a foreign marker can run
    # code even before the private grammar walk. Neither may authorize it.
    namespace = vars(_TEXT_CLASS)
    if (namespace.get("__dict__") is not _TEXT_DICT or not _TEXT_FIELD_SET.isdisjoint(namespace)
            or any(namespace.get(name, _TEXT_MISSING) is not member for name, member in _TEXT_MEMBERS)
            or _TEXT_MASK.__code__ is not _TEXT_CODES[0] or _TEXT_ACCEPT.__code__ is not _TEXT_CODES[1]
            or _TEXT_COMPLETE.fget.__code__ is not _TEXT_CODES[2]
            or type(offset := namespace.get("byte_offset")) is not int or offset != 3
            or type(eos := namespace.get("eos_id")) is not int or eos != 2):
        return None
    for name, original in _TEXT_BUILTINS:
        if (name in _TEXT_MASK.__globals__ or name in _TEXT_ACCEPT.__globals__
                or _TEXT_MASK.__builtins__.get(name) is not original or _TEXT_ACCEPT.__builtins__.get(name) is not original):
            return None
    fields = _TEXT_DICT.__get__(boundary, _TEXT_CLASS)
    if type(fields) is not dict or fields.keys() != _TEXT_FIELD_SET:
        return None
    values = tuple(fields[name] for name in _TEXT_FIELDS)
    remaining, minimum, maximum, ended = values
    if (type(remaining) is not int or not 0 <= remaining <= 3
            or type(minimum) is not int or type(maximum) is not int or not 0x80 <= minimum <= maximum <= 0xBF
            or type(ended) is not bool or ended):
        return None
    return values


def _walk_text_lookup(choices, frontier, remaining_tokens):
    """Walk the short candidate trie against the real native text constraint.

    Like TensorFold's grammar-window walk, do not stage an illegal edge or
    anything below it. The original mask and transition run only on private
    state; shared prefixes reuse that walk. No forced tokens or target masks
    are returned. Existing candidate priority wins when the path is legal.
    """
    if not choices:
        return ()
    scratch = object.__new__(Utf8TextBoundary)
    states = {(): frontier}
    masks = {}
    first_prefix = ()
    for path in choices:
        prefix = ()
        size = len(path) if remaining_tokens is None else min(len(path), remaining_tokens)
        for index in range(size):
            state = states[prefix]
            edge = path[:index + 1]
            if edge not in states:
                scratch.__dict__.update(zip(_TEXT_FIELDS, state))
                # Share code-only mask work when two proposal vertices have
                # the same exact byte frontier. The canonical target checks
                # budgets only at 2, 3 and 4; anything above 4 is equivalent.
                # Token paths, transitions and target receipts stay private.
                budget = 4 if remaining_tokens is None else min(4, remaining_tokens - index)
                key = state, budget
                mask = masks.get(key)
                if mask is None:
                    mask = masks[key] = _TEXT_MASK(scratch, budget)
                if path[index] not in mask:
                    break
                _TEXT_ACCEPT(scratch, path[index])
                states[edge] = tuple(scratch.__dict__[name] for name in _TEXT_FIELDS)
            prefix = edge
            if states[prefix][-1]:
                break
        if len(prefix) == size:
            return prefix
        if not first_prefix:
            first_prefix = prefix
    return first_prefix
