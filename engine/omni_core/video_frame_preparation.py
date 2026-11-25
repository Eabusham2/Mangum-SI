"""Bounded pure Pillow video preprocessing, before unchanged learning order.

Pillow's stateful frame seek/compositing and RGB conversion stay on the caller.
Only independent owned RGB resize/float32 copies enter two CPU workers. No
model, tokenizer, learner, Torch operation, RNG or codec setting is invoked.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
import concurrent.futures.thread as _video_executor_module
import concurrent.futures._base as _video_futures_base
import os
import sys
import threading
import time
import types

from .text_spool import check_parser_cancellation
from .acceleration import acceleration_enabled
from . import execution_instrumentation as _video_instrumentation


_MIN_SOURCE_PIXELS = 512 * 512
_MIN_FRAME_PREPARATION_NS = 500000
_WORKER_METADATA_BYTES = 2 * 1024 * 1024
_VIDEO_GET_FRAME = sys._getframe
_VIDEO_CALLBACKS_CLEAR = _video_instrumentation.python_callbacks_clear
_VIDEO_CODE_TREE = _video_instrumentation.callback_code_tree
_VIDEO_CALLBACK_BINDINGS = tuple((name, value, value.__code__) for name, value in
    vars(_video_instrumentation).items()
    if type(value) is types.FunctionType and value.__module__ == _video_instrumentation.__name__)


def _video_python_callbacks_clear(opened=None):
    frame = None
    try:
        if (_VIDEO_CODE_ROOTS is None or sys._getframe is not _VIDEO_GET_FRAME
                or type(_VIDEO_GET_FRAME) is not types.BuiltinFunctionType or _VIDEO_GET_FRAME.__self__ is not sys
                or any(getattr(_video_instrumentation, name, None) is not function
                    or function.__code__ is not code for name, function, code in _VIDEO_CALLBACK_BINDINGS)
                or any(globals().get(name) is not function or function.__code__ is not code
                    for name, function, code in _VIDEO_FUNCTION_BINDINGS)
                or any(vars(cls).get(name) is not member or function.__code__ is not code
                    for cls, name, member, function, code in _VIDEO_PIL_BINDINGS)
                or any(vars(owner).get(name) is not function or function.__code__ is not code
                    for owner, name, function, code in _VIDEO_EXTERNAL_BINDINGS)):
            return False
        callers = []
        frame = _VIDEO_GET_FRAME(1)
        for _ in range(32):
            if frame is None: break
            callers.append(frame.f_code)
            frame = frame.f_back
        if frame is not None: return False
        if opened is not None:
            # Source codec seek/load remain on this caller. Their actual
            # LOCAL event masks still matter to the window's scheduling.
            for cls in type(opened).__mro__:
                for name in ("seek", "_seek", "load"):
                    function = vars(cls).get(name)
                    if type(function) is types.FunctionType:
                        callers.append(function.__code__)
        codes = _VIDEO_CODE_TREE((*_VIDEO_CODE_ROOTS, *callers))
        return codes is not None and _VIDEO_CALLBACKS_CLEAR(codes, include_future_threads=True)
    except InterruptedError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    finally:
        del frame


def _capture_pillow_methods():
    try:
        from PIL import Image
        record = []
        for name in ("convert", "resize"):
            function = getattr(Image.Image, name)
            if type(function) is not types.FunctionType: return None
            code = function.__code__
            filename = code.co_filename.replace("\\", "/")
            source = (filename.endswith(("/PIL/Image.py", "/PIL/Image.pyc"))
                or filename in {"PIL/Image.py", "PIL/Image.pyc", "<frozen PIL.Image>"})
            if (function.__module__ != "PIL.Image" or function.__qualname__ != "Image." + name
                    or code.co_name != name or getattr(code, "co_qualname", function.__qualname__) != function.__qualname__
                    or not source): return None
            keywords = function.__kwdefaults__
            if keywords is not None and (type(keywords) is not dict or any(type(key) is not str for key in keywords)): return None
            record.append((name, function, code, function.__defaults__, keywords,
                () if keywords is None else tuple((key, id(value)) for key, value in sorted(keywords.items()))))
        return tuple(record)
    except (ImportError, AttributeError, TypeError):
        return None


# Code provenance is checked before capturing an early signature. A normal
# plugin wrapper or in-place __code__ hot edit cannot become "native" merely
# by retaining __module__='PIL.Image'. Relative paths support wheels/freezing.
_PILLOW_METHODS = _capture_pillow_methods()


def _native_pillow_methods():
    if _PILLOW_METHODS is None: return False
    current = _capture_pillow_methods()
    if current is None: return False
    return all(new[0] == old[0] and all(new[index] is old[index] for index in (1, 2, 3, 4))
        and new[5] == old[5] for new, old in zip(current, _PILLOW_METHODS))


def _cpu_workers():
    """Reuse the configured thread ceiling/OS affinity; never change either."""
    try:
        import torch
        from .parallel_regions import _ACTIVE
        if _ACTIVE.get(): return 1
        selected = torch.get_num_threads()
        if hasattr(os, "sched_getaffinity"):
            affinity = os.sched_getaffinity(0)
            if type(affinity) not in (set, frozenset) or any(type(cpu) is not int or cpu < 0 for cpu in affinity): return 1
            available = len(affinity)
        else:
            available = os.cpu_count()
        if type(selected) is not int or type(available) is not int or min(selected, available) < 1: return 1
        return min(2, selected, available)
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError):
        return 1  # Unknown limits do not imply another admitted worker.


def _eligible(opened, side, count, policy):
    if type(side) is not int or side < 1 or type(count) is not int or count < 2 or not callable(getattr(policy, "reserve_ram", None)):
        return False
    # Do not query n_frames/is_animated: some plugins seek the entire source
    # to answer, changing when late source corruption would reach the caller.
    names = {"PIL.GifImagePlugin": "GifImageFile", "PIL.PngImagePlugin": "PngImageFile", "PIL.WebPImagePlugin": "WebPImageFile"}
    image_type = type(opened)
    name = names.get(image_type.__module__)
    plugin = sys.modules.get(image_type.__module__)
    # Only the already-loaded source codec is relevant. A GIF must not import
    # or require a separately optional WebP decoder just to choose serial work.
    if name is None or plugin is None or getattr(plugin, name, None) is not image_type:
        return False
    width, height = opened.size
    if (type(width) is not int or type(height) is not int or width < 1 or height < 1
            or width * height < _MIN_SOURCE_PIXELS): return False
    from PIL import Image
    if not _native_pillow_methods() or not _video_python_callbacks_clear(opened): return False
    if (type(opened).convert is not Image.Image.convert or type(opened).resize is not Image.Image.resize
            or any(name in vars(opened) for name in ("convert", "resize"))):
        return False
    return True


def _reserve(policy, amount):
    from .offload import NeuralStateResourcePause
    from .shared_resource_ledger import SharedQuotaPause
    try: lease = policy.reserve_ram(amount, "optional parallel video frame preprocessing")
    except (NeuralStateResourcePause, SharedQuotaPause, MemoryError):
        return None  # The unchanged serial path did not need this extra cohort.
    if not callable(getattr(lease, "release", None)) or not callable(getattr(lease, "mark_allocated", None)):
        release = getattr(lease, "release", None)
        if callable(release): release()
        elif callable(getattr(lease, "__exit__", None)): lease.__exit__(None, None, None)
        return None  # Custom/unsupported resource lifetime keeps serial work.
    return lease


def _resize_rgb(snapshot, side):
    import numpy as np
    # Exactly the original Pillow default resize and NumPy float32-copy law.
    resized = snapshot.resize((side, side))
    try: return np.asarray(resized, dtype="float32").copy()
    finally: resized.close()


def _normalize_frame(frame, side):
    import numpy as np
    resized = frame.convert("RGB").resize((side, side))
    return np.asarray(resized, dtype="float32").copy()


def _wait(future):
    while True:
        check_parser_cancellation()
        try: return future.result(timeout=.025)
        except TimeoutError:
            if future.done(): raise  # A worker's actual timeout is its error.


def _parallel_resize(snapshots, side):
    pool, futures, output = None, [], []
    try:
        if not _video_python_callbacks_clear():
            return [_resize_rgb(frame, side) for frame in snapshots]
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="omni-video-frame")
        if not _video_python_callbacks_clear():
            pool.shutdown(wait=True, cancel_futures=True); pool = None
            return [_resize_rgb(frame, side) for frame in snapshots]
        try:
            for frame in snapshots: futures.append(pool.submit(_resize_rgb, frame, side))
        except RuntimeError as error:
            if "can't start new thread" not in str(error) and "cannot start new thread" not in str(error): raise
            for future in futures: future.cancel()
            pool.shutdown(wait=True, cancel_futures=True); pool = None
            futures.clear()
            return [_resize_rgb(frame, side) for frame in snapshots]
        for future in futures: output.append(_wait(future))
        return output
    except BaseException:
        output.clear()
        for future in futures: future.cancel()
        raise
    finally:
        # No frame/lease can retire while even a cancelled queue entry or a
        # running C resize retains its pixels. Join the actual executor too.
        if pool is not None: pool.shutdown(wait=True, cancel_futures=True)
        futures.clear()


def pillow_video_windows(opened, *, side, frames_per_window, normalize=None, policy=None, geometry=None):
    """Yield the original complete/tail windows with no next-window read-ahead.

    The first window and small/custom sources use the literal caller's serial
    normalizer. Only measured nontrivial work opts into a RAM-admitted cohort.
    Every worker joins before a window can reach the caller/learner.
    """
    from PIL import ImageSequence
    canonical = normalize is None
    may_accelerate = canonical and acceleration_enabled()
    eligible = may_accelerate and _eligible(opened, side, frames_per_window, policy)
    expected_size = tuple(opened.size) if eligible else None
    iterator = iter(ImageSequence.Iterator(opened))
    preferred, first, ended = False, True, False
    while not ended:
        if geometry is not None:
            current_side, current_count = geometry()
            if (current_side, current_count) != (side, frames_per_window):
                side, frames_per_window = current_side, current_count
                preferred, first = False, True
                eligible = may_accelerate and _eligible(opened, side, frames_per_window, policy)
                expected_size = tuple(opened.size) if eligible else None
        normalizer = (lambda frame: _normalize_frame(frame, side)) if canonical else normalize
        parallel = (preferred and _cpu_workers() >= 2 and _native_pillow_methods()
            and _video_python_callbacks_clear(opened))
        lease = None
        if parallel:
            width, height = expected_size
            # Pillow's RGB core uses four-byte pixels, not the three-byte
            # serialized RGB format. Cover the horizontal resample plane,
            # coefficient/bounds tables and both NumPy float32 copies too.
            frame_bound = width * height * 4 + side * height * 4 + side * side * 64
            frame_bound += (width + height + side) * 64
            amount = frames_per_window * frame_bound + _WORKER_METADATA_BYTES
            lease = _reserve(policy, amount)
            if lease is None: parallel = False
        if not parallel:
            window = []
            started = time.perf_counter_ns() if eligible and first else None
            for _ in range(frames_per_window):
                try: frame = next(iterator)
                except StopIteration:
                    ended = True; break
                window.append(normalizer(frame))
            if not window: return
            if started is not None:
                preferred = not ended and len(window) == frames_per_window and (
                    time.perf_counter_ns() - started >= len(window) * _MIN_FRAME_PREPARATION_NS)
            first = False
            yield window
            continue
        snapshots, window, current = [], [], None
        allocated = False
        try:
            for _ in range(frames_per_window):
                check_parser_cancellation()
                try: frame = next(iterator)
                except StopIteration:
                    ended = True; break
                if type(frame) is not type(opened) or tuple(frame.size) != expected_size:
                    current, parallel, preferred = frame, False, False
                    break
                # Convert on the sequential decoder's owner, before it seeks
                # again. Pillow RGB conversion creates independent pixels.
                snapshot = frame.convert("RGB")
                from PIL import Image
                if type(snapshot) is not Image.Image or snapshot.mode != "RGB" or tuple(snapshot.size) != expected_size:
                    if snapshot is not frame:
                        close = getattr(snapshot, "close", None)
                        if callable(close): close()
                    current, parallel, preferred = frame, False, False
                    break
                snapshots.append(snapshot)
                allocated = True
            if snapshots:
                # Limits may be lowered while the decoder builds the owned
                # snapshots. Recheck before starting any new executor.
                window = (_parallel_resize(snapshots, side) if parallel and len(snapshots) >= 2
                    and _cpu_workers() >= 2 and _native_pillow_methods()
                    and _video_python_callbacks_clear(opened)
                    else [_resize_rgb(frame, side) for frame in snapshots])
            if current is not None:
                # A variable/custom frame is still current on the decoder.
                # Finish the frozen prefix, then resume the literal serial
                # normalizer without seeking it or changing its position.
                for frame in snapshots: frame.close()
                snapshots.clear()
                window.append(normalizer(current))
                while len(window) < frames_per_window:
                    try: frame = next(iterator)
                    except StopIteration:
                        ended = True; break
                    window.append(normalizer(frame))
            if not window: return
        except BaseException:
            window.clear()
            raise
        finally:
            for frame in snapshots: frame.close()
            snapshots.clear()
            # Mapping the completed NumPy results into the existing consumer
            # is an actual allocation, not a promise which simply vanished.
            # A genuinely newer RSS sample absorbs the remaining residency.
            try:
                if allocated: lease.mark_allocated()
            finally: lease.release()
        yield window


_VIDEO_FUNCTION_BINDINGS = tuple((name, value, value.__code__) for name, value in tuple(globals().items())
    if type(value) is types.FunctionType and value.__module__ == __name__)
try:
    from PIL import Image as _callback_image, ImageSequence as _callback_sequence
    _video_pil_bindings = []
    for _cls, _names in ((_callback_image.Image,
            ("__init__", "convert", "resize", "load", "_new", "copy", "close", "tobytes", "__array_interface__")),
            (_callback_sequence.Iterator, ("__init__", "__iter__", "__next__"))):
        for _name in _names:
            _member = vars(_cls).get(_name)
            _function = _member.fget if type(_member) is property else _member
            if type(_function) is not types.FunctionType:
                raise TypeError("unknown Pillow callback code")
            _video_pil_bindings.append((_cls, _name, _member, _function, _function.__code__))
    _VIDEO_PIL_BINDINGS = tuple(_video_pil_bindings)
    _video_external_bindings = []
    for _owner, _names in ((_callback_image, ("_getencoder",)),
            (threading.Thread, ("__init__", "start", "run")),
            (_video_executor_module, ("_worker",)),
            (_video_executor_module._WorkItem, ("run",)),
            (_video_executor_module.ThreadPoolExecutor, ("__init__", "submit", "_adjust_thread_count", "shutdown"))):
        for _name in _names:
            _function = vars(_owner).get(_name)
            if type(_function) is not types.FunctionType:
                raise TypeError("unknown video worker callback wrapper")
            _video_external_bindings.append((_owner, _name, _function, _function.__code__))
    for _owner in (threading.Thread, threading.Event, threading.Condition, _video_futures_base.Future,
            _video_futures_base._AcquireFutures, _video_futures_base._Waiter,
            _video_futures_base._FirstCompletedWaiter):
        for _name, _function in vars(_owner).items():
            if type(_function) is types.FunctionType:
                _video_external_bindings.append((_owner, _name, _function, _function.__code__))
    for _name in ("wait", "_create_and_install_waiters"):
        _function = vars(_video_futures_base).get(_name)
        if type(_function) is not types.FunctionType:
            raise TypeError("unknown future completion callback wrapper")
        _video_external_bindings.append((_video_futures_base, _name, _function, _function.__code__))
    _VIDEO_EXTERNAL_BINDINGS = tuple(_video_external_bindings)
    _VIDEO_CODE_ROOTS = _VIDEO_CODE_TREE(tuple(code for _name, _function, code in _VIDEO_FUNCTION_BINDINGS)
        + tuple(code for _cls, _name, _member, _function, code in _VIDEO_PIL_BINDINGS)
        + tuple(code for _owner, _name, _function, code in _VIDEO_EXTERNAL_BINDINGS)
        + (check_parser_cancellation.__code__,)
        + tuple(code for _name, _function, code in _VIDEO_CALLBACK_BINDINGS))
    del _callback_image, _callback_sequence, _video_pil_bindings, _video_external_bindings, _owner, _cls, _names, _name, _member, _function
except (ImportError, AttributeError, TypeError):
    _VIDEO_PIL_BINDINGS, _VIDEO_EXTERNAL_BINDINGS, _VIDEO_CODE_ROOTS = (), (), None
