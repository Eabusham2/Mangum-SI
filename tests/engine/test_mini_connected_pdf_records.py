"""Genuine tiny PDF fixtures; no models, OCR or external resources."""
from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace

import pytest

from omni_core import mini_connected_file_text as connected
from omni_core.datasets import DatasetCoverage
from omni_core.text_spool import DatasetResourcePause


def _write(path, values, *, compressed=False, filter_array=False, external=False, encrypted=False):
    pdf = pytest.importorskip("pypdf")
    from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, TextStringObject

    writer, key = pdf.PdfWriter(), NameObject
    font = DictionaryObject({key("/Type"): key("/Font"), key("/Subtype"): key("/Type1"), key("/BaseFont"): key("/Helvetica")})
    for value in values:
        page = writer.add_blank_page(width=100, height=100)
        if value is None:
            continue
        content = DecodedStreamObject()
        content.set_data(b"BT /F1 10 Tf 10 10 Td (" + value.encode("ascii") + b") Tj ET")
        if compressed:
            content = content.flate_encode()
        if filter_array:
            content[key("/Filter")] = ArrayObject([key("/FlateDecode")])
        if external:
            content[key("/F")] = TextStringObject("not-admitted.pdf")
        page[key("/Contents")] = writer._add_object(content)
        page[key("/Resources")] = DictionaryObject({key("/Font"): DictionaryObject({key("/F1"): font})})
    if encrypted:
        writer.encrypt("private source")
    with path.open("wb") as output:
        writer.write(output)
    return path


def _select(path, reserve=lambda *_: nullcontext()):
    assert "pdf" in connected._ROW_READERS, "Connected Mini has no held PDF text parser"
    working = SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=reserve))
    return working, connected._verified_record_source(str(path), sha256(path.read_bytes()).hexdigest(), working, lambda: None, kind="pdf")


@pytest.mark.parametrize("compressed", [False, True])
def test_pdf_reads_all_original_literal_pages_through_the_held_file(tmp_path, compressed):
    path = _write(tmp_path / "two-pages.pdf", ["first page", "second page"], compressed=compressed)
    working, select = _select(path)
    coverage = DatasetCoverage()
    with select as (source, size, require_source, consumed, census):
        assert [row.text for row in connected._ROW_READERS["pdf"](source, coverage, working)] == ["first page", "second page"]
        require_source()
        consumed()
        assert size == path.stat().st_size == coverage.processed_bytes
        assert census[:2] == (2, 21)
        assert coverage.processed_records == 2 and coverage.rejected_records == 0


@pytest.mark.parametrize("case", ["blank", "compound-filter", "external", "encrypted", "trailing"])
def test_pdf_refuses_unbounded_or_nonliteral_sources_before_mutation(tmp_path, case):
    path = _write(tmp_path / "source.pdf", ["real first page", None if case == "blank" else "second page"],
        compressed=case == "compound-filter", filter_array=case == "compound-filter", external=case == "external", encrypted=case == "encrypted")
    if case == "trailing":
        with path.open("ab") as output:
            output.write(b"bytes outside the terminal PDF")
    _, select = _select(path)
    with pytest.raises(ValueError), select:
        pytest.fail("PDF reached mutation without exact inline source coverage")


def test_pdf_prices_the_exact_flate_expansion_before_extracting_text(tmp_path):
    path = _write(tmp_path / "compressed.pdf", ["one original page"], compressed=True)
    expected_extent = len(b"BT /F1 10 Tf 10 10 Td (one original page) Tj ET")

    def reserve(amount, label):
        if label == "Connected Mini PDF verified Flate page expansion":
            assert amount >= expected_extent
            raise DatasetResourcePause("fixture denied the verified decompressed page")
        return nullcontext()

    _, select = _select(path, reserve=reserve)
    with pytest.raises(DatasetResourcePause, match="denied the verified"), select:
        pytest.fail("PDF page text extraction bypassed the measured expansion")
