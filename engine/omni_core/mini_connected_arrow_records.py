"""Decode only the complete original Arrow IPC file/stream on its held inode."""
from contextlib import contextmanager
from hashlib import sha256
import os
from struct import error as StructError, unpack, unpack_from

from .columnar_admission import ipc_message_allocation
from .datasets import _require_pyarrow, _structured_record
from .mini_connected_parquet_records import MAX_PARQUET_COUNT, _inline_row, _selected_columns
from .text_spool import DatasetResourcePause, parser_admission


_BLOCK = 65536


class HeldDocumentPass:
    def __init__(self, raw, extent, require_source, check):
        self.raw, self.extent, self.require_source, self.check = raw, extent, require_source, check
        self.complete = False

    def guard(self):
        self.check()
        self.require_source()


def verify_held_document(raw, extent, expected, require_source, check, label):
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
    if not 0 < seen == extent <= MAX_PARQUET_COUNT or digest.hexdigest() != expected:
        raise ValueError(f"Connected Mini {label} bytes do not match the declared source identity")


@contextmanager
def replay_held_document(raw, extent, expected, require_source, check, label, *, rehash=False):
    selected = HeldDocumentPass(raw, extent, require_source, check)
    selected.guard()

    def consumed():
        selected.guard()
        if not selected.complete:
            raise ValueError(f"Connected Mini {label} did not exhaust its declared records")
        if rehash:
            verify_held_document(raw, extent, expected, require_source, check, label)

    yield selected, consumed


def _field(data, table, slot, width):
    if not 4 <= table <= len(data) - 4:
        raise ValueError("Arrow IPC has malformed FlatBuffer coordinates")
    vtable = table - unpack_from("<i", data, table)[0]
    if not 0 <= vtable <= len(data) - 4:
        raise ValueError("Arrow IPC has malformed FlatBuffer coordinates")
    length, object_bytes = unpack_from("<HH", data, vtable)
    entry = 4 + 2 * slot
    if length < 4 or vtable + length > len(data) or table + object_bytes > len(data):
        raise ValueError("Arrow IPC has malformed FlatBuffer extent")
    offset = unpack_from("<H", data, vtable + entry)[0] if entry + 2 <= length else 0
    if offset and not 4 <= offset <= object_bytes - width:
        raise ValueError("Arrow IPC field exceeds its FlatBuffer object")
    return table + offset if offset else None


def _footer_blocks(footer, slot):
    field = _field(footer, unpack_from("<I", footer, 0)[0], slot, 4)
    if field is None:
        return
    first = field + unpack_from("<I", footer, field)[0]
    length = unpack_from("<I", footer, first)[0]
    if first + 4 + 24 * length > len(footer):
        raise ValueError("Arrow IPC footer block vector exceeds the original footer")
    for index in range(length):
        yield unpack_from("<qi4xq", footer, first + 4 + 24 * index)


def _arrow_frames(source, binary, native, ipc, policy):
    binary.seek(0)
    header = binary.read(8)
    is_file, start, stop, footer_size = header == b"ARROW1\0\0", 0, source.extent, 0
    if header.startswith(b"ARROW1") and not is_file:
        raise ValueError("Arrow IPC file has a different original magic/alignment")
    if is_file:
        if source.extent < 18:
            raise ValueError("Arrow IPC footer is truncated")
        binary.seek(source.extent - 10)
        footer_size, magic = unpack("<I6s", binary.read(10))
        if magic != b"ARROW1" or not 4 <= footer_size <= source.extent - 18:
            raise ValueError("Arrow IPC footer declaration is invalid")
        start, stop = 8, source.extent - 10 - footer_size
    position, schema, dictionary_allocation = start, False, 0
    blocks = {2: [], 3: []}
    while position < stop:
        source.guard()
        binary.seek(position)
        if stop - position < 4:
            raise ValueError("Arrow IPC frame prefix is truncated")
        metadata_size, = unpack("<I", binary.read(4))
        if metadata_size == 0xffffffff:
            if stop - position < 8:
                raise ValueError("Arrow IPC continuation is truncated")
            metadata_size, = unpack("<I", binary.read(4))
        metadata_start = binary.tell()
        if not metadata_size:
            if metadata_start != stop:
                raise ValueError("Arrow IPC has bytes beyond its terminal frame")
            break
        if not 4 <= metadata_size <= stop - metadata_start:
            raise ValueError("Arrow IPC metadata exceeds the selected source")
        with policy.reserve_ram(_BLOCK + 8 * metadata_size, "Connected Mini Arrow message metadata"):
            metadata = binary.read(metadata_size)
            if len(metadata) != metadata_size or b"ARROW:extension:" in metadata:
                raise ValueError("Connected Mini Arrow refuses incomplete or extension metadata")
            root, = unpack_from("<I", metadata, 0)
            body_field = _field(metadata, root, 3, 8)
            body = unpack_from("<q", metadata, body_field)[0] if body_field is not None else 0
            end = metadata_start + metadata_size + body
            if body < 0 or end > stop:
                raise ValueError("Arrow IPC frame body exceeds the selected source")
            del metadata
            with policy.reserve_ram(_BLOCK + 2 * body, "Connected Mini Arrow held frame bytes"):
                native.seek(position)
                message = ipc.read_message(native)  # Stock preflight does not decode the batch here.
                kind, price = ipc_message_allocation(message)
                del message
                if native.tell() != end:
                    raise ValueError("Arrow IPC native framing differs from its selected bytes")
        if not schema:
            if kind != 1 or body:
                raise ValueError("Arrow IPC needs its original schema as the first frame")
            schema = True
        elif kind not in blocks:
            raise ValueError("Connected Mini Arrow supports only its schema, dictionaries and record batches")
        else:
            if not 0 <= price <= MAX_PARQUET_COUNT:
                raise DatasetResourcePause("Connected Mini Arrow frame expansion cannot be admitted")
            blocks[kind].append((position, metadata_start + metadata_size - position, body, price))
            if kind == 2:
                dictionary_allocation += price + 2 * body
        position = end
    if not schema or not blocks[3] or dictionary_allocation > MAX_PARQUET_COUNT:
        raise ValueError("Connected Mini Arrow needs its schema and at least one complete record batch")
    if is_file:
        with policy.reserve_ram(_BLOCK + 8 * footer_size, "Connected Mini Arrow footer verification"):
            binary.seek(stop)
            footer = binary.read(footer_size)
            if len(footer) != footer_size or b"ARROW:extension:" in footer or any(
                list(_footer_blocks(footer, kind)) != [block[:3] for block in blocks[kind]] for kind in (2, 3)
            ):
                raise ValueError("Connected Mini Arrow footer does not select the original ordered native blocks")
    return is_file, footer_size, dictionary_allocation, blocks[3]


def arrow_records(source, coverage, working):
    source.guard()
    if source.complete:
        raise ValueError("Connected Mini Arrow source pass was already consumed")
    policy = working.resource_policy
    with policy.reserve_ram(32 * 1024 * 1024, "Connected Mini Arrow decoder import"):
        arrow = _require_pyarrow()
        import pyarrow.ipc as ipc

    def refuse_extra(stage, ram, disk):
        if ram or disk:
            raise DatasetResourcePause("Connected Mini Arrow needs an unadmitted inline parser phase",
                                       {"parserStage": stage, "requiredArrowParserRamBytes": ram, "requiredArrowSpoolBytes": disk})

    try:
        with (policy.reserve_ram(_BLOCK + 2 * source.extent, "Connected Mini Arrow frame receipt census"), parser_admission(refuse_extra),
              os.fdopen(os.dup(source.raw.fileno()), "rb", buffering=0) as binary,
              arrow.PythonFile(binary, mode="r") as native):
            is_file, footer_size, dictionaries, batches = _arrow_frames(source, binary, native, ipc, policy)
            with policy.reserve_ram(_BLOCK + 8 * footer_size + dictionaries, "Connected Mini Arrow native schema and dictionaries"):
                source.guard()
                native.seek(0)
                options = ipc.IpcReadOptions(use_threads=False)
                reader = (ipc.open_file if is_file else ipc.open_stream)(native, options=options)
                if is_file and reader.num_record_batches != len(batches):
                    raise ValueError("Connected Mini Arrow footer batch count differs from the original frames")
                selected = _selected_columns(reader.schema, arrow, label="Arrow")
                columns = tuple((name, reader.schema.get_field_index(name)) for name in selected)
                observed = 0
                for index, (_, _, encoded, estimate) in enumerate(batches):
                    source.guard()
                    with policy.reserve_ram(_BLOCK + estimate + 2 * encoded, "Connected Mini Arrow native batch decode"):
                        batch = reader.get_batch(index) if is_file else reader.read_next_batch()
                        if batch.num_rows < 0 or batch.nbytes > estimate:
                            raise ValueError("Connected Mini Arrow native batch exceeds its admitted frame")
                        for row_index in range(batch.num_rows):
                            source.check()
                            row = _inline_row(((name, batch.column(column)[row_index]) for name, column in columns), label="Arrow")
                            record = _structured_record(row, f"verified Arrow#row-{observed + 1}", 0, coverage,
                                                        _strict_inline_connected=True)
                            if record is None or record.kind != "text" or record.text_payload is not None or not record.text:
                                raise ValueError("Connected Mini Arrow row has no original inline text or dialogue")
                            observed += 1
                            yield record
                        del batch
                if not is_file:
                    try:
                        reader.read_next_batch()
                    except StopIteration:
                        pass
                    else:
                        raise ValueError("Connected Mini Arrow decoder produced an unaccounted batch")
                if not observed:
                    raise ValueError("Connected Mini Arrow has no usable original rows")
    except arrow.ArrowMemoryError as error:
        raise DatasetResourcePause("Connected Mini Arrow native decoder could not admit the original expansion") from error
    except InterruptedError:
        raise
    except (arrow.ArrowException, OSError, StructError, StopIteration, IndexError) as error:
        raise ValueError("Connected Mini Arrow could not decode its complete original IPC source") from error
    source.guard()
    coverage.processed_bytes += source.extent
    source.complete = True
