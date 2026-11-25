"""Weight-free hints for a private, already admitted byte-token frontier.

These are proposals only. UTF-8 validation and every actual sample remain
with the caller; nothing derived from the source survives the call.
"""
from types import MappingProxyType


# ByteTokenizer's literal range. The five structural IDs are not rule inputs.
_BYTE_BASE, _BYTE_END, _VOCABULARY = 3, 259, 261
_SUFFIX_BYTES = 64
_WORD_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def _word_trie():
    # Flatten the small trie by byte prefix. Each node lists its completions
    # in fixed order; even ties do not depend on a hash, seed or corpus.
    words = (b"the", b"that", b"this", b"with", b"from", b"and", b"for", b"you", b"would",
             b"return", b"import", b"export", b"const", b"function", b"class", b"def", b"async",
             b"await", b"else", b"while", b"except", b"raise", b"yield", b"public", b"private")
    nodes = {}
    for word in words:
        for width in range(1, len(word) + 1):
            nodes.setdefault(word[:width], []).append(word[width:] + b" ")
    return MappingProxyType({prefix: tuple(paths) for prefix, paths in nodes.items()})


_WORDS = _word_trie()
_FOLLOW = MappingProxyType({
    b"(": (b")",), b"[": (b"]",), b"{": (b"}", b"\n "),
    b",": (b" ",), b":": (b" ", b"\n "), b";": (b"\n",), b"=": (b" ",),
    b".": (b" ",), b"!": (b" ",), b"?": (b" ",), b" ": (b"th", b"in", b"re"),
})


def _rule_continuations(tokens):
    tail = bytearray()
    for token in reversed(tokens[-_SUFFIX_BYTES:]):
        if type(token) is not int or not _BYTE_BASE <= token < _BYTE_END:
            break
        tail.append(token - _BYTE_BASE)
    tail.reverse()
    suffix = bytes(tail)
    if not suffix:
        return

    before, newline, line = suffix.rpartition(b"\n")
    if newline and not line.strip(b" \t"):
        # Preserve the last nonempty line's indentation; guess one extra
        # tab/four spaces for a block introducer. This is never a constraint.
        for previous in reversed(before.split(b"\n")):
            body = previous.lstrip(b" \t")
            if body:
                indent = previous[:len(previous) - len(body)]
                if body.rstrip().endswith((b":", b"{")):
                    indent += b"\t" if indent.endswith(b"\t") else b"    "
                if len(indent) > len(line) and indent.startswith(line):
                    yield indent[len(line):]
                break

    start = len(suffix)
    while start and suffix[start - 1] in _WORD_BYTES:
        start -= 1
    if start < len(suffix):
        yield from _WORDS.get(suffix[start:], ())
    yield from _FOLLOW.get(suffix[-1:], ())


def mixed_lookup_paths(tokens, lookup_paths, *, depth):
    """Keep two lookup paths, add a distinct rule hint, or keep lookup's third."""
    if (type(tokens) is not tuple or type(lookup_paths) is not tuple or type(depth) is not int
            or not 1 <= depth <= 2):
        return ()
    distinct = []
    for offer in lookup_paths[:3]:
        if type(offer) is not tuple:
            continue
        path = offer[:depth]
        if path and all(type(token) is int and 0 <= token < _VOCABULARY for token in path):
            if 2 in path:
                path = path[:path.index(2) + 1]
            if path not in distinct:
                distinct.append(path)

    preferred = tuple(distinct[:2])
    for raw in _rule_continuations(tokens):
        path = tuple(byte + _BYTE_BASE for byte in raw[:depth])
        if path and path not in preferred:
            return (*preferred, path)
    return tuple(distinct)
