"""Stock PDF text projection on a closed, original local PDF."""
from contextlib import nullcontext
from io import BytesIO
import re
import zlib

from .datasets import _pdf_text_pages, _record
from .text_spool import DatasetResourcePause, INLINE_TEXT_BYTES


_NAME = re.compile(rb"/([^\0\t\n\f\r ()<>\[\]{}/%]+)")
_NAME_ESCAPE = re.compile(rb"#([0-9a-fA-F]{2})")
_UNSUPPORTED_NAMES = frozenset((b"FFilter", b"FDecodeParms", b"F", b"FS", b"EF", b"Filespec",
    b"ObjStm", b"XRef", b"XObject", b"Encrypt", b"JavaScript", b"JS", b"OpenAction", b"Launch", b"AA", b"RichMedia"))
_INLINE_IMAGE = re.compile(rb"(?<![^\0\t\n\f\r ()<>\[\]{}/%])BI(?![^\0\t\n\f\r ()<>\[\]{}/%])")
_BLOCK = 65536


def _require_literal_document(data, source):
    if not re.match(rb"%PDF-[12]\.[0-9][\r\n]", data) or not data.rstrip(b"\0\t\n\f\r ").endswith(b"%%EOF"):
        raise ValueError("Connected Mini PDF needs its original complete PDF header and EOF")
    filters = 0
    for index, match in enumerate(_NAME.finditer(data)):
        if index % 256 == 0:
            source.check()
        name = _NAME_ESCAPE.sub(lambda fragment: bytes((int(fragment[1], 16),)), match[1])
        if name in _UNSUPPORTED_NAMES:
            raise ValueError("Connected Mini PDF requires standalone text pages without external or opaque content")
        if name == b"Filter":
            filters += 1
    return filters


def _disallow_inline_images(data):
    if _INLINE_IMAGE.search(data):
        raise ValueError("Connected Mini PDF refuses inline images and OCR; no page data was dropped")


def _measure_flate(packed, cap, check):
    if type(cap) is not int or cap < 1 or type(packed) is not bytes or not packed:
        raise ValueError("Connected Mini PDF cannot price this stock Flate decoder")
    decoder = zlib.decompressobj()
    position = extent = 0
    tail = previous = b""
    while not decoder.eof:
        check()
        if tail:
            chunk = tail
        else:
            chunk = packed[position:position + _BLOCK]
            position += len(chunk)
        literal = decoder.decompress(chunk, _BLOCK)
        tail = decoder.unconsumed_tail
        extent += len(literal)
        if extent >= cap:
            raise DatasetResourcePause("Connected Mini PDF Flate page exceeds the stock decoder's admitted expansion",
                {"requiredPdfPageBytesAtLeast": extent, "stockPdfDecoderBytes": cap})
        _disallow_inline_images(previous + literal)
        previous = literal[-3:] if literal else previous
        if not chunk and not literal:
            break
    if not decoder.eof or decoder.unused_data or position != len(packed) or extent < 1:
        raise ValueError("Connected Mini PDF Flate page must exhaust one exact compressed stream")
    return extent


def pdf_records(source, coverage, working):
    source.guard()
    if source.complete:
        raise ValueError("Connected Mini PDF source pass was already consumed")
    policy = working.resource_policy
    with policy.reserve_ram(32 * 1024 * 1024, "Connected Mini PDF decoder import"):
        from pypdf import PdfReader, filters
        from pypdf.errors import PyPdfError
        from pypdf.generic import EncodedStreamObject, IndirectObject, NameObject, StreamObject

    # The approved subset has no page-form recursion or compressed object/xref
    # bootstrap. Price its PDF objects, then measure only its page streams.
    # No parser filename, external resource, or second unverified source.
    with policy.reserve_ram(131072 + 128 * source.extent, "Connected Mini PDF source and page extraction"):
        source.raw.seek(0)
        original = source.raw.read(source.extent)
        if len(original) != source.extent:
            raise ValueError("Connected Mini PDF source ended before its selected extent")
        declared_filters = _require_literal_document(original, source)
        source.guard()
        try:
            with BytesIO(original) as selected:
                reader = PdfReader(selected, strict=True)
                if reader.is_encrypted:
                    raise ValueError("Connected Mini PDF does not admit encrypted content")
                del original
                seen, compressed = set(), set()
                expansion = 0

                def verify_page(page):
                    nonlocal expansion
                    source.guard()
                    reference, member = page.indirect_reference, page.get("/Contents")
                    if (not isinstance(reference, IndirectObject) or reference.pdf is not reader or
                            (reference.idnum, reference.generation) in seen or
                            not isinstance(member, (IndirectObject, StreamObject))):
                        raise ValueError("Connected Mini PDF needs original distinct text pages with one inline stream each")
                    actual = page["/Contents"]
                    filter_name = actual.get("/Filter") if isinstance(actual, StreamObject) else None
                    if not isinstance(actual, StreamObject):
                        raise ValueError("Connected Mini PDF page content is not an original inline stream")
                    if filter_name is None and type(actual._data) is bytes:
                        _disallow_inline_images(actual._data)
                    elif (isinstance(actual, EncodedStreamObject) and isinstance(member, IndirectObject) and member.pdf is reader
                          and isinstance(filter_name, NameObject) and filter_name == "/FlateDecode"
                          and actual.get("/DecodeParms") is None and actual.get("/DP") is None):
                        identifier = (member.idnum, member.generation)
                        if identifier not in compressed:
                            with policy.reserve_ram(8 * _BLOCK, "Connected Mini PDF bounded Flate size census"):
                                expansion += _measure_flate(actual._data, getattr(filters, "ZLIB_MAX_OUTPUT_LENGTH", None), source.check)
                            compressed.add(identifier)
                    else:
                        raise ValueError("Connected Mini PDF supports only uncompressed or one direct Flate text stream per page")
                    seen.add((reference.idnum, reference.generation))

                for page in reader.pages:
                    verify_page(page)
                if not seen or len(compressed) != declared_filters:
                    raise ValueError("Connected Mini PDF refuses non-page compression or an unaccounted original page")
                # The only declared compression now has a measured, exact
                # extent. pypdf cannot decode a different opaque stream.
                with (policy.reserve_ram(128 * expansion, "Connected Mini PDF verified Flate page expansion") if expansion else nullcontext()):
                    for index, literal in _pdf_text_pages(reader, lambda _page: source.guard()):
                        if "\0" in literal:
                            raise ValueError("Connected Mini PDF refuses embedded NULs in literal text")
                        if len(literal.encode("utf-8")) > INLINE_TEXT_BYTES:
                            raise DatasetResourcePause("Connected Mini PDF requires an unadmitted inline text page")
                        row = _record(literal, f"verified PDF#page-{index + 1}", 0, coverage)
                        if row is None:
                            raise ValueError("Connected Mini PDF has a page without original inline text; no page was dropped")
                        yield row
                    if coverage.processed_records != len(seen):
                        raise ValueError("Connected Mini PDF did not traverse every original page")
        except (PyPdfError, IndexError, KeyError, RecursionError, UnicodeError, zlib.error) as error:
            raise ValueError("Connected Mini PDF could not decode its complete original text document") from error
    source.guard()
    coverage.processed_bytes += source.extent
    source.complete = True
