"""Complete bounded live-waveform perception through the current brain.

This performs signal decoding and native perception only. The ordinary live
observation caller owns retention/learning; no transcript or second model is
introduced here, and no raw packet is retained beyond this call.
"""
from __future__ import annotations

import array
from functools import partial
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import queue
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import stat
import subprocess
import threading
import sys
import time
import wave
from contextlib import closing, nullcontext
from types import BuiltinFunctionType

import torch
from torch.nn import functional as F

from .acceleration import acceleration_enabled
from .parameter_diagnostics import native_parameter_read_only
from .speech_training import StreamingSpeechResampler
from .trusted_backend_extensions import ordinary_native_observers_qualified


_IO_BYTES = 64 * 1024
_PCM_FLOAT = {"audio/pcm-f32le", "audio/x-pcm-f32le"}
_PCM_SHORT = {"audio/pcm-s16le", "audio/x-pcm-s16le"}
_WAV = {"audio/wav", "audio/x-wav", "audio/wave"}
_WIDE_SIGN = bytes(0 if byte < 128 else 255 for byte in range(256))
_FACTORY, _FROMBUFFER, _TO = torch.tensor, torch.frombuffer, torch.Tensor.to
_BYTEARRAY = bytearray
_SAFE_PROFILE, _SAFE_TRACE = partial(sys.getprofile), partial(sys.gettrace)
_GC_ENABLED, _GC_COUNT, _GC_THRESHOLD = partial(gc.isenabled), partial(gc.get_count), partial(gc.get_threshold)
_FUNCTION_COUNT = getattr(torch._C, "_len_torch_function_stack", None)
_DISPATCH_COUNT = getattr(torch._C, "_len_torch_dispatch_stack", None)
_TRANSFORMS = getattr(torch._C, "_are_functorch_transforms_active", None)
_TLS_KEY_IN = getattr(torch._C, "_dispatch_tls_is_dispatch_key_included", None)
_PRE_DISPATCH = getattr(getattr(torch._C, "DispatchKey", None), "PreDispatch", None)
_DEFAULT_DEVICE = getattr(torch._C, "_get_default_device", None)
_PCM24_READY = (sys.platform == "darwin" and os.uname().machine == "arm64"
    and sys.version_info[:3] == (3, 11, 9) and torch.__version__ == "2.10.0"
    and torch.version.git_version == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
    and sys.byteorder == "little" and _FUNCTION_COUNT is not None and _DEFAULT_DEVICE is not None
    and _DISPATCH_COUNT is not None and _TRANSFORMS is not None and _TLS_KEY_IN is not None and _PRE_DISPATCH is not None)


def _native_pcm24(directory=None):
    if not _PCM24_READY:
        return None
    from .execution_compatibility import _darwin_hardware_value, _digest
    if _darwin_hardware_value("machdep.cpu.brand_string") != "Apple M1":
        return None
    root = Path(__file__).with_name("_native_zig_pcm24.so").parent if directory is None else Path(directory)
    image, receipt = root / "_native_zig_pcm24.so", root / "_native_zig_pcm24.json"
    try:
        for path, bound in ((image, 2 * 1024 * 1024), (receipt, 4096)):
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= bound:
                return None
        stamp = json.loads(receipt.read_bytes())
        if (type(stamp) is not dict or stamp.keys() != {"abi", "file", "sha256", "machoPayloadSha256"}
                or type(stamp["abi"]) is not int or stamp["abi"] != 1 or stamp["file"] != image.name
                or stamp["sha256"] != _digest(image)):
            return None
        # Verify the final signed file before creating any extension loader.
        spec = importlib.util.spec_from_file_location(__package__ + "._native_zig_pcm24", image)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except (AttributeError, ImportError, OSError, ValueError):
        return None  # Unavailable/incompatible artifacts use the exact existing decoder.
    decode = getattr(module, "decode", None)
    return (decode if type(getattr(module, "ABI", None)) is int and module.ABI == 1
            and type(decode) is BuiltinFunctionType and decode.__self__ is module else None)


_ZIG_PCM24_UNCHECKED = object()
_ZIG_PCM24 = _ZIG_PCM24_UNCHECKED
_ZIG_PCM24_LOAD_LOCK = threading.Lock()


def _load_zig_pcm24():
    """Verify/map the optional image only when an accelerated decode needs it."""
    global _ZIG_PCM24
    if _ZIG_PCM24 is _ZIG_PCM24_UNCHECKED:
        with _ZIG_PCM24_LOAD_LOCK:
            if _ZIG_PCM24 is _ZIG_PCM24_UNCHECKED:
                _ZIG_PCM24 = _native_pcm24()
    return _ZIG_PCM24


def _pcm24_modes_clear():
    return (getattr(torch._C, "_len_torch_function_stack", None) is _FUNCTION_COUNT and not _FUNCTION_COUNT()
        and getattr(torch._C, "_len_torch_dispatch_stack", None) is _DISPATCH_COUNT and not _DISPATCH_COUNT()
        and getattr(torch._C, "_are_functorch_transforms_active", None) is _TRANSFORMS and not _TRANSFORMS()
        and getattr(torch._C, "_dispatch_tls_is_dispatch_key_included", None) is _TLS_KEY_IN and not _TLS_KEY_IN(_PRE_DISPATCH)
        and getattr(torch._C, "_get_default_device", None) is _DEFAULT_DEVICE and _DEFAULT_DEVICE() == "cpu"
        and ordinary_native_observers_qualified())


def _zig_pcm24_values(raw):
    if (not acceleration_enabled() or _SAFE_PROFILE() is not None or _SAFE_TRACE() is not None or gc.callbacks
            or (_GC_ENABLED() and _GC_COUNT()[0] + 32 >= _GC_THRESHOLD()[0])
            or torch.tensor is not _FACTORY or torch.frombuffer is not _FROMBUFFER or not _pcm24_modes_clear()):
        return None
    try:
        decode = _load_zig_pcm24()
        decoded = None if decode is None else decode(raw)
    except MemoryError:
        return None
    if decoded is None:
        return None
    if torch.frombuffer is not _FROMBUFFER or not _pcm24_modes_clear():
        return None
    return torch.frombuffer(decoded, dtype=torch.float32)


def _check(brain, cancelled):
    if cancelled():
        raise InterruptedError("live audio retired before complete perception")
    check = getattr(brain.resource_policy, "check_active_pressure", None)
    if callable(check):
        check("complete live audio perception")


def _pcm_values(raw, width, channels, *, floating=False):
    if len(raw) % (width * channels):
        raise ValueError("live PCM has an incomplete channel frame")
    if floating:
        samples = array.array("f")
        samples.frombytes(raw)
        if os.sys.byteorder != "little": samples.byteswap()
        values = torch.tensor(samples, dtype=torch.float32)
    elif width == 1:
        values = torch.tensor(list(raw), dtype=torch.float32).sub_(128).div_(128)
    elif width in (2, 4):
        samples = array.array("h" if width == 2 else "i")
        samples.frombytes(raw)
        if os.sys.byteorder != "little": samples.byteswap()
        values = torch.tensor(samples, dtype=torch.float32).div_(float(1 << (8 * width - 1)))
    elif width == 3:
        # Preserve the already measured byte-slicing path on its two shapes.
        # Zig wins other ordinary windows without changing the Torch downmix.
        accelerated = acceleration_enabled()
        vector_window = (type(channels) is int
            and (channels == 2 and len(raw) == 12288 or channels == 6 and len(raw) == 18432))
        values = (_zig_pcm24_values(raw) if accelerated and _PCM24_READY and not vector_window
            and type(width) is int and type(channels) is int and type(raw) is bytes
            and 768 <= len(raw) <= _IO_BYTES else None)
        expanded = None
        # 2,048 stereo frames and 1,024 six-channel frames are
        # the measured window shapes, not a limit on accepted WAV input.
        if (accelerated and _PCM24_READY and type(raw) is bytes and type(width) is int and type(channels) is int
                and vector_window
                and _SAFE_PROFILE() is None and _SAFE_TRACE() is None
                and not gc.callbacks and (not _GC_ENABLED() or _GC_COUNT()[0] + 32 < _GC_THRESHOLD()[0])
                and torch.tensor is _FACTORY and torch.frombuffer is _FROMBUFFER and torch.Tensor.to is _TO
                and bytearray is _BYTEARRAY and _pcm24_modes_clear()):
            try:
                # Sign-extend each 24-bit word in the original window's
                # scratch envelope. No float arithmetic is done here.
                expanded = bytearray(len(raw) // 3 * 4)
                expanded[0::4] = raw[0::3]
                expanded[1::4] = raw[1::3]
                high = raw[2::3]
                expanded[2::4] = high
                expanded[3::4] = high.translate(_WIDE_SIGN)
            except MemoryError:
                expanded = None
            high = None
            if (torch.tensor is not _FACTORY or torch.frombuffer is not _FROMBUFFER or torch.Tensor.to is not _TO
                    or _SAFE_PROFILE() is not None or _SAFE_TRACE() is not None or gc.callbacks
                    or (_GC_ENABLED() and _GC_COUNT()[0] + 16 >= _GC_THRESHOLD()[0]) or not _pcm24_modes_clear()):
                expanded = None
        if values is None:
            if expanded is None:
                values = torch.tensor([int.from_bytes(raw[index:index + 3], "little", signed=True)
                    for index in range(0, len(raw), 3)], dtype=torch.float32).div_(8388608.)
            else:
                # Every signed 24-bit integer is exactly representable as FP32.
                # The cast owns its result; only the temporary int32 view borrows.
                values = torch.frombuffer(expanded, dtype=torch.int32).to(dtype=torch.float32)
                expanded = None
                values.div_(8388608.)
    else:
        raise ValueError("live WAV PCM sample width is unsupported")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("live audio contains nonfinite PCM samples")
    return values.reshape(-1, channels).mean(dim=1).clamp_(-1, 1)


def _resampled_windows(brain, blocks, rate, receipt, cancelled):
    window = int(brain.config.audio_samples)
    resampler = StreamingSpeechResampler(rate, 16000, window)
    pending = torch.empty(0, dtype=torch.float32)

    def consume(piece):
        nonlocal pending
        pending = torch.cat((pending, piece))
        while pending.numel() >= window:
            current, pending = pending[:window], pending[window:]
            receipt["modelSamples"] += window
            receipt["decodedWindows"] += 1
            yield current.reshape(1, 1, -1).to(brain.device), window / 16000.

    receipt.update(sourceSampleRate=rate, sourceSampleFrames=0)
    for values in blocks:
        _check(brain, cancelled)
        receipt["sourceSampleFrames"] += values.numel()
        for piece in resampler.push(values):
            yield from consume(piece)
    for piece in resampler.push(torch.empty(0), final=True):
        yield from consume(piece)
    if pending.numel():
        actual = pending.numel()
        receipt["modelSamples"] += actual
        receipt["decodedWindows"] += 1
        yield F.pad(pending, (0, window - actual)).reshape(1, 1, -1).to(brain.device), actual / 16000.


def _pcm_windows(brain, payload, mime, settings, receipt, cancelled):
    window = int(brain.config.audio_samples)
    if mime in _WAV:
        if len(payload) < 12 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
            raise ValueError("live WAV MIME does not match its container")
        if int.from_bytes(payload[4:8], "little") + 8 > len(payload):
            raise ValueError("live WAV ended before its declared container")
        with wave.open(io.BytesIO(payload), "rb") as source:
            rate, channels, width, declared = (source.getframerate(), source.getnchannels(),
                source.getsampwidth(), source.getnframes())
            if rate < 1 or channels < 1 or width not in (1, 2, 3, 4) or declared < 1:
                raise ValueError("live WAV has invalid PCM metadata")
            def blocks():
                frames = 0
                while True:
                    _check(brain, cancelled)
                    raw = source.readframes(window)
                    if not raw: break
                    values = _pcm_values(raw, width, channels)
                    frames += values.numel()
                    yield values
                if frames != declared:
                    raise ValueError("live WAV ended before its declared sample coverage")
            with brain.resource_policy.reserve_ram(window * (channels * 32 + 192) + _IO_BYTES,
                    "live WAV decode and measured-rate resampling window"):
                yield from _resampled_windows(brain, blocks(), rate, receipt, cancelled)
        return
    rate, channels = settings.get("sampleRate"), settings.get("channels", 1)
    if type(rate) is not int or rate < 1 or type(channels) is not int or channels < 1:
        raise ValueError("live PCM needs its measured sample rate and channel count")
    width = 4 if mime in _PCM_FLOAT else 2
    if len(payload) % (width * channels):
        raise ValueError("live PCM packet has an incomplete channel frame")
    def blocks():
        stride = window * width * channels
        for offset in range(0, len(payload), stride):
            _check(brain, cancelled)
            yield _pcm_values(payload[offset:offset + stride], width, channels, floating=mime in _PCM_FLOAT)
    with brain.resource_policy.reserve_ram(window * (channels * 32 + 192) + _IO_BYTES,
            "live PCM decode and measured-rate resampling window"):
        yield from _resampled_windows(brain, blocks(), rate, receipt, cancelled)


def _encoded_format(payload, mime):
    if mime == "audio/webm" and payload.startswith(b"\x1aE\xdf\xa3"):
        return "matroska", "matroska,webm"
    if mime in {"audio/ogg", "audio/opus"} and payload.startswith(b"OggS"):
        return "ogg", "ogg"
    if mime in {"audio/mp4", "audio/x-m4a"} and payload[4:8] == b"ftyp":
        return "mov", "mov"
    if mime == "audio/aac" and len(payload) > 1 and payload[0] == 255 and payload[1] & 0xF6 == 0xF0:
        return "aac", "aac"
    if mime in {"audio/mpeg", "audio/mp3"} and (payload.startswith(b"ID3") or
            len(payload) > 1 and payload[0] == 255 and payload[1] & 0xE0 == 0xE0 and payload[1] & 6 != 0):
        return "mp3", "mp3"
    if mime in {"audio/flac", "audio/x-flac"} and payload.startswith(b"fLaC"):
        return "flac", "flac"
    raise ValueError("live audio MIME does not match a supported container")


def _posix_active_audio_blocks(process, source, count, check):
    incoming, outgoing = process.stdin.fileno(), process.stdout.fileno()
    os.set_blocking(incoming, False)
    os.set_blocking(outgoing, False)
    offset = 0
    with DefaultSelector() as ready:
        ready.register(incoming, EVENT_WRITE)
        ready.register(outgoing, EVENT_READ)
        while ready.get_map():
            check()
            for key, _ in ready.select(timeout=.05):
                check()
                if key.fd == incoming:
                    try:
                        offset += os.write(incoming, source[offset:offset + _IO_BYTES])
                    except BlockingIOError:
                        continue
                    except BrokenPipeError as error:
                        raise ValueError("live audio codec did not consume its complete capture") from error
                    if offset == len(source):
                        ready.unregister(incoming)
                        process.stdin.close()
                else:
                    try:
                        piece = os.read(outgoing, count())
                    except BlockingIOError:
                        continue
                    if piece:
                        yield piece
                    else:
                        ready.unregister(outgoing)


def _windows_active_audio_blocks(process, source, count, check):
    # On Windows CPython 3.11, select cannot wait on subprocess pipes and
    # os.set_blocking is not available. Configure only the parent's write end
    # for PIPE_NOWAIT; the read handle needs no access beyond PeekNamedPipe.
    from _winapi import ERROR_BROKEN_PIPE, ERROR_NO_DATA, PeekNamedPipe, ReadFile, SetNamedPipeHandleState, WriteFile
    from msvcrt import get_osfhandle

    incoming, outgoing = (get_osfhandle(stream.fileno()) for stream in (process.stdin, process.stdout))
    closed = (ERROR_BROKEN_PIPE, ERROR_NO_DATA, 233)  # ERROR_PIPE_NOT_CONNECTED

    def require_input(error):
        if getattr(error, "winerror", None) in closed:
            raise ValueError("live audio codec did not consume its complete capture") from error
        raise error

    try:
        SetNamedPipeHandleState(incoming, 1, None, None)  # PIPE_NOWAIT | PIPE_READMODE_BYTE
    except OSError as error:
        require_input(error)
    offset, eof = 0, False
    while offset < len(source) or not eof:
        check()
        progress = False
        if offset < len(source):
            # Windows can return zero rather than a partial write when the
            # whole request will not fit. Probe smaller chunks before waiting
            # so a clip larger than the pipe's quota never stalls on its size.
            request_size = min(_IO_BYTES, len(source) - offset)
            while request_size:
                try:
                    written, _ = WriteFile(incoming, source[offset:offset + request_size])
                except OSError as error:
                    require_input(error)
                if written:
                    offset += written
                    progress = True
                    break
                request_size //= 2
            if offset == len(source):
                process.stdin.close()
        if not eof:
            try:
                available, _ = PeekNamedPipe(outgoing)
                # This is the only reader of this handle. Never request more
                # than is already available or can fit the current PCM window.
                if available:
                    piece, _ = ReadFile(outgoing, min(count(), available))
                    if piece:
                        yield piece
                        progress = True
            except OSError as error:
                if getattr(error, "winerror", None) not in closed:
                    raise
                eof = True
        if not progress and (offset < len(source) or not eof):
            time.sleep(.01)


def _active_encoded_pipe(brain, process, payload, receipt, cancelled):
    """Transfer a pinned local clip on its serialized caller, with no pipe threads."""
    size = int(brain.config.audio_samples) * 4
    pending = bytearray()
    check = partial(_check, brain, cancelled)

    def receive():
        if len(pending) % 4:
            raise ValueError("live audio codec returned a partial PCM sample")
        values = _pcm_values(pending, 4, 1, floating=True)
        actual = values.numel()
        pending.clear()
        receipt["decodedWindows"] += 1
        receipt["modelSamples"] += actual
        return F.pad(values, (0, int(brain.config.audio_samples) - actual)).reshape(1, 1, -1).to(brain.device), actual / 16000.

    try:
        transfer = _windows_active_audio_blocks if os.name == "nt" else _posix_active_audio_blocks
        with memoryview(payload) as source, closing(transfer(process, source, lambda: size - len(pending), check)) as blocks:
            for piece in blocks:
                pending.extend(piece)
                if len(pending) == size:
                    yield receive()
        if pending:
            check()
            yield receive()
        while process.poll() is None:
            check()
            try: process.wait(timeout=.05)
            except subprocess.TimeoutExpired: pass
        check()
        if process.returncode != 0 or not receipt["modelSamples"]:
            raise ValueError("live audio codec did not completely traverse the capture")
    finally:
        # On every terminal path release the actual raw input/output handles
        # before yielding back to the containing chat. No reader can outlive it.
        try:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=2)
        finally:
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed: stream.close()


def _encoded_windows(brain, payload, mime, receipt, cancelled, *, used_codec=None, active_pipe=False):
    format_name, allowed_formats = _encoded_format(payload, mime)
    size = int(brain.config.audio_samples) * 4
    budget = 16 * 1024 ** 2 + len(payload) * 4 + size * 64
    with brain.resource_policy.reserve_ram(budget, "live audio codec process and bounded PCM buffers"), \
            brain._video_runtime_executable("decode-live-audio") as executable:
        arguments = [executable, "-nostdin", "-hide_banner", "-v", "error", "-xerror", "-max_alloc", str(budget),
            "-protocol_whitelist", "pipe", "-format_whitelist", allowed_formats, "-f", format_name]
        if format_name == "mov": arguments.extend(["-enable_drefs", "0", "-use_absolute_path", "0"])
        arguments.extend(["-i", "pipe:0", "-map", "0:a", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        if active_pipe:
            _check(brain, cancelled)
        process = subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=0 if active_pipe else -1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
        if active_pipe:
            yield from _active_encoded_pipe(brain, process, payload, receipt, cancelled)
            if used_codec is not None:
                used_codec(executable)
            return
        stopped, blocks, writer_error = threading.Event(), queue.Queue(maxsize=1), []
        def offer(piece):
            while not stopped.is_set():
                try:
                    blocks.put(piece, timeout=.05)
                    return
                except queue.Full: pass
        def writer():
            try:
                for offset in range(0, len(payload), _IO_BYTES):
                    if stopped.is_set(): break
                    process.stdin.write(memoryview(payload)[offset:offset + _IO_BYTES])
                process.stdin.close()
            except BaseException as error:
                if not stopped.is_set(): writer_error.append(error)
        def reader():
            try:
                while not stopped.is_set():
                    piece = process.stdout.read(size)
                    offer(piece)
                    if not piece: break
            except BaseException as error:
                if not stopped.is_set(): offer(error)
        threads = [threading.Thread(target=writer, name="omni-live-audio-codec-writer", daemon=True),
            threading.Thread(target=reader, name="omni-live-audio-codec-reader", daemon=True)]
        pending = bytearray()
        try:
            for thread in threads: thread.start()
            while True:
                _check(brain, cancelled)
                try: piece = blocks.get(timeout=.05)
                except queue.Empty: continue
                if isinstance(piece, BaseException):
                    raise RuntimeError("live audio codec read failed") from piece
                if piece: pending.extend(piece)
                if len(pending) >= size or not piece and pending:
                    if len(pending) % 4: raise ValueError("live audio codec returned a partial PCM sample")
                    values = _pcm_values(pending, 4, 1, floating=True)
                    actual = values.numel()
                    receipt["decodedWindows"] += 1
                    receipt["modelSamples"] += actual
                    yield F.pad(values, (0, int(brain.config.audio_samples) - actual)).reshape(1, 1, -1).to(brain.device), actual / 16000.
                    pending.clear()
                if not piece: break
            while process.poll() is None:
                _check(brain, cancelled)
                stopped.wait(.02)
            if process.returncode != 0 or writer_error or not receipt["modelSamples"]:
                raise ValueError("live audio codec did not completely traverse the capture")
            if used_codec is not None:
                used_codec(executable)
        finally:
            stopped.set()
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=2)
            for thread in threads:
                if thread.ident is not None: thread.join(2)
            if any(thread.is_alive() for thread in threads):
                raise RuntimeError("live audio codec did not retire its owned pipe readers")
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed: stream.close()


def perceive_live_audio(brain, payload, mime_type, settings, cancelled=None, *, _used_codec=None, _max_model_samples=None,
                       _active_pipe=False):
    """Return one current-brain latent after every decoded native audio window."""
    cancelled = cancelled or (lambda: False)
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("live audio needs the actual nonempty capture bytes")
    if not isinstance(mime_type, str) or not isinstance(settings, dict):
        raise ValueError("live audio metadata is invalid")
    if not brain.config.audio_enabled:
        raise ValueError("this brain's native audio region is disabled")
    mime = mime_type.strip().lower().split(";", 1)[0]
    if _active_pipe and (os.name not in ("posix", "nt") or mime in _PCM_FLOAT | _PCM_SHORT | _WAV):
        raise ValueError("Active encoded capture needs its original bounded local pipe owner")
    diagnostics = {"sourceBytes": len(payload), "sourceSha256": hashlib.sha256(payload).hexdigest(),
        "modelSampleRate": 16000, "modelSamples": 0, "decodedWindows": 0,
        "wholeInputTraversed": False, "nativeSensory": False, "transcriptUsed": False}
    modes = [(module, module.training) for module in brain.modalities.modules()]
    pager = getattr(brain, "working_attention_pager", None)
    dimensions = int(brain.config.idea_dim)
    _check(brain, cancelled)
    try:
        with brain.resource_policy.reserve_ram(dimensions * 64 + int(brain.config.vsa_dim) * 8 + _IO_BYTES * 2
                + (len(payload) if mime in _WAV else 0),
                "ordered live audio shared-space activity"):
            total, correction = torch.zeros(dimensions), torch.zeros(dimensions)
            brain.modalities.eval()
            with torch.no_grad(), native_parameter_read_only(), pager.activate(cancelled) if pager is not None else nullcontext():
                windows = (_pcm_windows(brain, payload, mime, settings, diagnostics, cancelled)
                    if mime in _PCM_FLOAT | _PCM_SHORT | _WAV else _encoded_windows(brain, payload, mime, diagnostics, cancelled,
                        used_codec=_used_codec, active_pipe=_active_pipe))
                try:
                    for index, (tensor, elapsed) in enumerate(windows):
                        _check(brain, cancelled)
                        if _max_model_samples is not None and diagnostics["modelSamples"] > _max_model_samples:
                            raise ValueError("live audio exceeded its original bounded active capture window; no partial clip was accepted")
                        with brain.resource_policy.reserve_ram(int(brain.config.audio_samples) * 128 + dimensions * 64 + _IO_BYTES * 2,
                                "live audio native perception window"):
                            from .native_sensory_feedback import perceive_native
                            embedding = perceive_native(brain, "audio", tensor)
                            if embedding.shape != (1, dimensions) or not bool(torch.isfinite(embedding).all()):
                                raise ValueError("live audio perception returned invalid same-brain activity")
                            name = "native-live-audio-window:%d" % index
                            if getattr(brain, "_mini_connected_mount", None) is not None:
                                from .mini_connected_live_visual import mini_connected_live_symbol
                                symbol = mini_connected_live_symbol(brain, name)
                            else:
                                symbol = brain.memory.space.symbol(name)
                            position = brain._idea_model_vector(symbol).detach().cpu().float().reshape(-1)
                            if position.numel() != dimensions or not bool(torch.isfinite(position).all()):
                                raise ValueError("live audio position binding has invalid same-brain dimensions")
                            # Idea-space binding uses the original brain's own VSA
                            # projection, not a parallel modality-specific model.
                            bound = (embedding.detach().cpu().float().reshape(-1) * torch.where(position >= 0, 1., -1.)).roll(index + 1)
                            increment = bound * float(elapsed) - correction
                            updated = total + increment
                            correction = (updated - total) - increment
                            total = updated
                finally: windows.close()
                _check(brain, cancelled)
                if not diagnostics["modelSamples"] or not bool(torch.isfinite(total).all()) or float(total.norm()) <= 1e-8:
                    raise ValueError("live audio produced no fully traversed native activity")
                result = F.normalize(total.reshape(1, -1), dim=-1).to(brain.device)
            diagnostics.update(wholeInputTraversed=True, nativeSensory=True,
                temporalBinding="same-brain-position-and-duration", rawSourceRetained=False)
            return result, diagnostics
    finally:
        for module, mode in modes: module.training = mode
