"""Read local Parquet rows through the exact held source, not an Arrow dataset.

The selected owner pays for the compressed container, declared native decoder
working set and bounded literals separately. Like the stock columnar reader,
the native decoder quote is a conservative metadata estimate, not an Arrow
allocator hard cap. Nothing is spooled or reopened by a source-supplied path.
"""
from __future__ import annotations

from base64 import b64decode
from binascii import Error as Base64Error
from contextlib import closing, contextmanager
from hashlib import sha256
from inspect import signature
import os
from struct import unpack

from .datasets import _TRAINING_TEXT_FIELDS, _require_pyarrow, _structured_record
from .text_spool import DatasetResourcePause, INLINE_TEXT_BYTES, parser_admission


_BLOCK = 65536
MAX_PARQUET_COUNT = (1 << 53) - 1  # Exact integers on the existing Main wire.


class _HeldParquetPass:
    def __init__(self, raw, extent, require_source, check):
        self.raw, self.extent, self.require_source, self.check = raw, extent, require_source, check
        self.complete = False

    def guard(self):
        self.check()
        self.require_source()


def verify_parquet_bytes(raw, extent, expected, require_source, check):
    check()
    require_source()
    raw.seek(0)
    digest, seen = sha256(), 0
    while seen < extent:
        check()
        block = raw.read(min(_BLOCK, extent - seen))
        if not block:
            break
        digest.update(block)
        seen += len(block)
    require_source()
    if not 12 < seen == extent <= MAX_PARQUET_COUNT or digest.hexdigest() != expected:
        raise ValueError("Connected Mini Parquet bytes do not match the declared source identity")


@contextmanager
def replay_parquet_source(raw, extent, expected, require_source, check, _label, *, rehash=False):
    source = _HeldParquetPass(raw, extent, require_source, check)
    source.guard()

    def consumed():
        source.guard()
        if not source.complete:
            raise ValueError("Connected Mini Parquet did not exhaust its declared records and row groups")
        if rehash:
            verify_parquet_bytes(raw, extent, expected, require_source, check)

    yield source, consumed


def _footer_extent(source):
    raw = source.raw
    raw.seek(0)
    header = raw.read(4)
    raw.seek(source.extent - 8)
    trailer = raw.read(8)
    if len(trailer) != 8:
        raise ValueError("Connected Mini Parquet footer is truncated")
    length, magic = unpack("<I4s", trailer)
    if header != b"PAR1" or magic != b"PAR1" or not 0 < length <= source.extent - 12:
        raise ValueError("Connected Mini Parquet needs a standalone PAR1 footer")
    return source.extent - 8 - length, length


def _plain_arrow_schema(source, position, length):
    """Block serialized Arrow extensions before the C++ reader sees a schema.

    The optional ARROW:schema value is a base64 IPC schema in a compact Thrift
    key/value entry. Recognize that exact string entry, not arbitrary Thrift
    objects. Ordinary Parquet files need not have the entry at all.
    """
    source.raw.seek(position)
    footer = source.raw.read(length)
    if len(footer) != length:
        raise ValueError("Connected Mini Parquet footer is truncated")
    key = b"ARROW:schema"
    index = footer.find(key)
    if index < 0:
        return
    start = index + len(key)
    if (index < 2 or footer[index - 2:index] != b"\x18\x0c"
            or footer[start:start + 1] != b"\x18" or footer.find(key, start) >= 0):
        raise ValueError("Connected Mini Parquet embedded Arrow schema is ambiguous")
    start += 1
    size = 0
    for shift in range(0, 32, 7):
        if start >= length:
            break
        digit = footer[start]
        start += 1
        size |= (digit & 0x7f) << shift
        if digit < 128:
            end = start + size
            if 0 < size and end < length and footer[end] == 0:
                try:
                    schema = b64decode(footer[start:end], validate=True)
                except Base64Error:
                    break
                if schema and b"ARROW:extension:" not in schema:
                    return
            break
    raise ValueError("Connected Mini Parquet refuses malformed or extension Arrow schemas")


def _selected_columns(schema, arrow, *, label="Parquet"):
    def literal(kind):
        return arrow.types.is_string(kind) or arrow.types.is_large_string(kind)

    names = schema.names
    if len(set(names)) != len(names):
        raise ValueError(f"Connected Mini {label} has ambiguous duplicate column names")
    selected = {name for name in _TRAINING_TEXT_FIELDS if name in names and literal(schema.field(name).type)}
    if "messages" in names:
        messages = schema.field("messages").type
        if not (arrow.types.is_list(messages) or arrow.types.is_large_list(messages)):
            raise ValueError(f"Connected Mini {label} messages must be an original ordered list")
        item = messages.value_type
        if (not arrow.types.is_struct(item) or item.num_fields != 2
                or {field.name for field in item} != {"role", "content"}
                or not all(literal(field.type) for field in item)):
            raise ValueError(f"Connected Mini {label} messages must have literal role and content columns")
        selected = {"messages"}  # Stock explicit messages always win, even on a null row.
    if not selected:
        raise ValueError(f"Connected Mini {label} needs an original literal text or typed dialogue column")
    if "format" in names:
        if not (literal(schema.field("format").type) or arrow.types.is_null(schema.field("format").type)):
            raise ValueError(f"Connected Mini {label} format metadata must be literal")
        selected.add("format")
    return [name for name in names if name in selected]


def _group_geometry(group, columns, cursor, page_stop):
    if group.num_columns != columns or not 0 < group.num_rows <= MAX_PARQUET_COUNT:
        raise ValueError("Connected Mini Parquet row-group declaration is invalid")
    compressed = uncompressed = values = 0
    for index in range(columns):
        column = group.column(index)
        if column.file_path not in (None, ""):
            raise ValueError("Connected Mini Parquet refuses an external column chunk")
        data = column.data_page_offset
        start = column.dictionary_page_offset if column.has_dictionary_page else data
        encoded, decoded = column.total_compressed_size, column.total_uncompressed_size
        if (type(start) is not int or type(data) is not int or not cursor <= start <= data < start + encoded <= page_stop
                or not 0 < decoded <= MAX_PARQUET_COUNT or not 0 < column.num_values <= MAX_PARQUET_COUNT):
            raise ValueError("Connected Mini Parquet column chunk does not fit its original file extent")
        cursor = start + encoded
        compressed += encoded
        uncompressed += decoded
        values += column.num_values
    if uncompressed != group.total_byte_size:
        raise ValueError("Connected Mini Parquet row-group expansion disagrees with its columns")
    # Stock 3× full-group quote, additionally price compressed overhead and
    # offsets/definition levels for large counts of tiny or repeated values.
    estimate = 3 * max(compressed, uncompressed) + 16 * (values + group.num_rows) + _BLOCK
    if not 0 < estimate <= MAX_PARQUET_COUNT:
        raise DatasetResourcePause("Connected Mini Parquet has an unadmitted native row-group expansion",
                                   {"requiredParquetRowGroupRamBytes": estimate})
    return cursor, estimate


def _inline_row(values, *, label="Parquet"):
    remaining = INLINE_TEXT_BYTES

    def spend(amount):
        nonlocal remaining
        remaining -= amount
        if remaining < 0:
            raise DatasetResourcePause(f"Connected Mini {label} requires an unadmitted inline row expansion",
                {f"required{label}RowBytesAtLeast": INLINE_TEXT_BYTES - remaining, f"inline{label}RowBytes": INLINE_TEXT_BYTES})

    def literal(value):
        if not value.is_valid:
            return None
        spend(len(value.as_buffer()))
        return value.as_py()

    row = {}
    for key, value in values:
        if key != "messages":
            row[key] = literal(value)
        elif not value.is_valid:
            row[key] = None
        else:
            entries = value.values
            spend(64 * len(entries))
            messages = []
            for entry in entries:
                if not entry.is_valid:
                    raise ValueError("missing original role/content")
                messages.append({part: literal(entry[part]) for part in ("role", "content")})
            row[key] = messages
    return row


def parquet_records(source, coverage, working):
    source.guard()
    if source.complete:
        raise ValueError("Connected Mini Parquet source pass was already consumed")
    page_stop, footer_size = _footer_extent(source)
    policy = working.resource_policy
    with policy.reserve_ram(32 * 1024 * 1024, "Connected Mini Parquet decoder import"):
        arrow = _require_pyarrow()
        import pyarrow.parquet as parquet

    def refuse_extra(stage, ram, disk):
        if ram or disk:
            raise DatasetResourcePause("Connected Mini Parquet requires an unadmitted parser phase",
                {"parserStage": stage, "requiredParquetParserRamBytes": ram, "requiredParquetSpoolBytes": disk})

    with (policy.reserve_ram(8 * footer_size + _BLOCK, "Connected Mini Parquet footer decode"),
          parser_admission(refuse_extra), os.fdopen(os.dup(source.raw.fileno()), "rb", buffering=0) as binary):
        _plain_arrow_schema(source, page_stop, footer_size)
        source.guard()
        options = {"arrow_extensions_enabled": False} if "arrow_extensions_enabled" in signature(parquet.ParquetFile).parameters else {}
        reader = None
        try:
            reader = parquet.ParquetFile(binary, memory_map=False, buffer_size=0, pre_buffer=False,
                thrift_string_size_limit=footer_size, thrift_container_size_limit=footer_size,
                page_checksum_verification=True, **options)
            metadata = reader.metadata
            declared_rows, groups, columns = metadata.num_rows, metadata.num_row_groups, metadata.num_columns
            if (metadata.serialized_size != footer_size or not 0 < groups <= declared_rows <= MAX_PARQUET_COUNT
                    or not 0 < columns <= footer_size):
                raise ValueError("Connected Mini Parquet footer record or column declaration is invalid")
            cursor, summed_rows = 4, 0
            # Validate the whole source layout before decoding even the first
            # group. Recompute the price when each group is actually entered.
            for index in range(groups):
                source.guard()
                group = metadata.row_group(index)
                cursor, _ = _group_geometry(group, columns, cursor, page_stop)
                summed_rows += group.num_rows
            if summed_rows != declared_rows:
                raise ValueError("Connected Mini Parquet row groups do not match the original footer count")
            selected = _selected_columns(reader.schema_arrow, arrow)
            observed, cursor = 0, 4
            for index in range(groups):
                source.guard()
                group = metadata.row_group(index)
                cursor, price = _group_geometry(group, columns, cursor, page_stop)
                seen = 0
                with (policy.reserve_ram(price, "Connected Mini Parquet native row-group decode"),
                      closing(reader.iter_batches(batch_size=256, row_groups=[index], columns=selected,
                                                  use_threads=False)) as batches):
                    for batch in batches:
                        source.guard()
                        if (batch.schema.names != selected or not 0 < batch.num_rows <= min(256, group.num_rows - seen)
                                or batch.nbytes > price):
                            raise ValueError("Connected Mini Parquet decoded batch disagrees with its admitted row group")
                        for row_index in range(batch.num_rows):
                            source.check()
                            try:
                                value = _inline_row((name, batch.column(column)[row_index]) for column, name in enumerate(selected))
                                record = _structured_record(value, f"verified Parquet#row-{observed + 1}", 0, coverage,
                                                            _strict_inline_connected=True)
                            except ValueError as error:
                                raise ValueError("Connected Mini Parquet has an invalid original text or dialogue row") from error
                            except DatasetResourcePause as error:
                                raise DatasetResourcePause("Connected Mini Parquet row needs an unadmitted inline parser phase",
                                    error.status) from error
                            if record is None or record.kind != "text" or record.text_payload is not None or not record.text:
                                raise ValueError("Connected Mini Parquet row has no original inline text or dialogue")
                            del value
                            seen += 1
                            observed += 1
                            yield record
                        del batch
                if seen != group.num_rows:
                    raise ValueError("Connected Mini Parquet row-group traversal ended before its declared rows")
            if observed != declared_rows:
                raise ValueError("Connected Mini Parquet traversal ended before its footer-declared rows")
        except arrow.ArrowMemoryError as error:
            raise DatasetResourcePause("Connected Mini Parquet native decoder could not admit the original expansion") from error
        except (arrow.ArrowException, OSError) as error:
            if isinstance(error, InterruptedError):
                raise
            raise ValueError("Connected Mini Parquet could not decode its original local columnar source") from error
        finally:
            if reader is not None:
                reader.close(force=True)
    source.guard()
    coverage.processed_bytes += source.extent
    source.complete = True
