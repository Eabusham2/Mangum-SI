"""Batch only independent sealed i8 head dots; keep each original epilogue.

Every activation is quantized in its original [1, 1, width] shape.  The normal
head forward subsequently runs again on that same shape and consumes a fresh
copy of its corresponding integer tile.  Parallel contacts, floating scales,
biases, output conversion and per-row module entry remain the original code.
No proposal token or sampler result is used as a numerical correction.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import threading


_FIELD = "_owned_staged_readout_projection"


def _keep_readout_error(primary, cleanup, owner):
    try:
        primary.readout_retirement_owner = owner
        primary.readout_cleanup_error = cleanup
    except BaseException:
        # The normal history retirement queue still owns a refused RAM loan.
        pass


class PreparedStandardReadouts:
    def __init__(self, rows, *, _qkv=False):
        import torch
        from . import model
        from .packed_native_kernel import packed_forward_i8, is_original_standard_operator
        from .staged_readout import DeferredReadout
        from .standard_regional_tensor_read import _binding
        row_type = DeferredReadout
        if _qkv:
            from .staged_qkv_batch import _SiblingFrontend
            row_type = _SiblingFrontend
        if type(rows) not in (list, tuple) or len(rows) < 2 or any(type(row) is not row_type for row in rows):
            raise ValueError("prepared native readout needs actual deferred target rows")
        decoder = rows[0].capture.request.decoder
        self.rows = tuple(rows)
        self.device = rows[0].capture.request.window.device
        self.owner = decoder.blocks[0].attention.qkv if _qkv else decoder.language_head
        self.function, self.qkv_calls = packed_forward_i8, 0
        self._qkv = _qkv
        self.thread, self.index, self.closed = threading.get_ident(), None, False
        self.promise, self.quantized, self.tiles = None, None, []
        self.residency = ExitStack()
        self.source, self.active, self._closing = None, False, False
        head = self.owner
        if (model.packed_forward_i8 is not self.function or not is_original_standard_operator(self.function)
                or type(head) is not model.PackedAdaptiveBitLinear or _FIELD in vars(head)
                or head.training or torch.is_grad_enabled()):
            raise ValueError("prepared native readout requires its sealed original i8 head")
        runtime = rows[0].capture.activity.runtime
        for row in rows:
            with row.capture.request.invocation.activate():
                row.require_current()
            if (row.capture.request.decoder is not decoder or row.capture.activity.runtime is not runtime
                    or row.capture.request.window.device != self.device):
                raise ValueError("prepared native readout rows belong to different original brains")
        width, outputs, count = int(head.in_features), int(head.out_features), len(rows)
        # Prepaid actual retained dots + i8 input assembly + bounded per-row
        # quantizer/float temporaries.  Existing forward still admits its own
        # output/epilogue exactly as before.
        size = count * outputs * 8 + count * width * 2 + width * 32 + 8192
        from .staged_readout import admit_staged_device, retained_readout_promise
        # Same bounded I32 coefficient/product tiles as the resident CUDA
        # layer. Per-row floating-point epilogues stay on the original home.
        admit_staged_device(decoder, self.device, size + (1048576 if self.device.type == "cuda" else 0))
        self.promise = retained_readout_promise(runtime, size, "Standard staged integer readout batch")
        pager = getattr(head, "_native_core_pager", None)
        try:
            if pager is not None: self.residency.enter_context(pager.use(head, self.device))
            # The actual packed pager pin remains held until close. Per-row
            # original head calls may nest their usual scope but cannot
            # silently unload/rematerialize this prepared source in between.
            packed, states = head.packed_forward_weight(), head._connection_state
            self.source = (_binding(packed), None if states is None else _binding(states))
            inputs = []
            for row in rows:
                with row.capture.request.invocation.activate():
                    value = row.require_current()
                    quantized, scale = model._quantize_activation_int8(value)
                    self.promise.bind(quantized)
                    inputs.append(quantized.reshape(1, width).contiguous())
                    del quantized, scale
            self.quantized = torch.cat(inputs, dim=0)
            self.promise.bind(self.quantized)
            del inputs
            for start in range(0, outputs, model.PACKED_TERNARY_OUTPUT_BLOCK):
                end = min(outputs, start + model.PACKED_TERNARY_OUTPUT_BLOCK)
                signs, strengths = packed[start:end], None if states is None else states[start:end]
                tile = None
                if _qkv and self.device.type == "cpu":
                    from .fitted_standard_projection import _ACTIVE, replay_fitted_projection
                    from .operation_auto_registry import PRIVATE_OPERATION
                    if _ACTIVE.get() is not None:
                        private = PRIVATE_OPERATION.set(True)
                        try:
                            tile = replay_fitted_projection(self.function, self.quantized, signs, strengths,
                                width, end - start, head)
                        finally: PRIVATE_OPERATION.reset(private)
                if self.device.type == "cuda":
                    from .cooperative_projection import _cuda_i8
                    stopped = rows[0].capture.stopped
                    tile = _cuda_i8(self.quantized, signs, strengths, width, end - start,
                        cancelled=stopped if stopped is not None else (lambda: False))
                if tile is None:
                    tile = self.function(self.quantized, signs, strengths, width, end - start, validate_reserved=False)
                self.promise.bind(tile)
                self.tiles.append(tile)
                del tile
            if self.source != (_binding(packed), None if states is None else _binding(states)):
                raise ValueError("prepared native readout weights changed during integer batch")
        except BaseException as operation_error:
            try:
                self.close()
            except BaseException as cleanup:
                _keep_readout_error(operation_error, cleanup, self)
            raise

    @contextmanager
    def activate(self, index):
        head = self.owner
        if (self.closed or self.active or threading.get_ident() != self.thread or _FIELD in vars(head)
                or type(index) is not int or not 0 <= index < len(self.rows)):
            raise ValueError("prepared native readout cannot change its row/call owner")
        row = self.rows[index]
        row.require_current()
        self.index, self.active = index, True
        setattr(head, _FIELD, self)
        try:
            # The original head decorator nests its usual read scope. Our
            # genuine outer pin still owns the prepared cold/hot source.
            yield
            if not self._qkv or row.capture.request.error is None:
                row.capture.require_current()
        finally:
            if vars(head).get(_FIELD) is self: delattr(head, _FIELD)
            self.index, self.active = None, False

    def project(self, function, activity, signs, states, width, rows, owner, transpose):
        import torch
        from . import model
        from .standard_regional_tensor_read import _binding
        from .generation_invocation import current_generation_invocation
        if (self.closed or not self.active or threading.get_ident() != self.thread
                or owner is not self.owner or transpose or function is not self.function
                or model.packed_forward_i8 is not self.function
                or current_generation_invocation() is not self.rows[self.index].capture.request.invocation):
            return None
        packed, current_states = owner.packed_forward_weight(), owner._connection_state
        if self.source != (_binding(packed), None if current_states is None else _binding(current_states)):
            raise ValueError("prepared native readout source changed before its actual head")
        if (type(activity) is not torch.Tensor or activity.dtype != torch.int8 or activity.device != self.device
                or tuple(activity.shape) != (1, int(width)) or not activity.is_contiguous()
                or not torch.equal(activity, self.quantized[self.index:self.index + 1])):
            raise ValueError("prepared native readout quantizer differs from its original-shaped row")
        stride = packed.stride(0)
        offset = signs.storage_offset() - packed.storage_offset()
        if stride <= 0 or offset < 0 or offset % stride:
            raise ValueError("prepared native readout lost its original packed row offset")
        start = offset // stride
        if (start % model.PACKED_TERNARY_OUTPUT_BLOCK or start + rows > owner.out_features
                or width != owner.in_features or tuple(signs.shape) != (rows, packed.shape[1])
                or _binding(signs)[1:] != _binding(packed[start:start + rows])[1:]
                or (states is None) != (current_states is None)
                or states is not None and _binding(states)[1:] != _binding(current_states[start:start + rows])[1:]):
            raise ValueError("prepared native readout tile lost its exact packed source")
        # The ordinary parallel-contact loop mutates its raw integer output.
        # A fresh clone prevents it from ever altering another prepared row.
        if self._qkv:
            self.qkv_calls += 1
        return self.tiles[start // model.PACKED_TERNARY_OUTPUT_BLOCK][self.index:self.index + 1].clone()

    def close(self):
        if self.closed: return
        if self.active or self._closing:
            raise RuntimeError("prepared native readout must leave its head before retirement")
        self._closing = True
        first = None
        try:
            self.quantized, self.tiles = None, []
            try:
                self.residency.close()
            except BaseException as error:
                first = error
            # The real pager may raise from cooling after it leaves the
            # original pin. Retire the independent history promise anyway.
            try:
                if self.promise is not None:
                    self.promise.close()
                    self.promise = None
            except BaseException as cleanup:
                if first is None: raise
                _keep_readout_error(first, cleanup, self)
            if first is not None: raise first
            self.closed = True
        finally:
            self._closing = False

    def __del__(self):
        try: self.close()
        except BaseException: pass


def prepared_readout_projection(function, activity, signs, states, width, rows, owner, *, transpose=False):
    prepared = vars(owner).get(_FIELD)
    if type(prepared) is not PreparedStandardReadouts: return None
    return prepared.project(function, activity, signs, states, width, rows, owner, transpose)


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
