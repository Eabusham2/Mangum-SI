"""Stateless, exact-integer coprocessors for graph-only integrated NPUs.

The canonical brain and its parameter bytes stay in their existing owners.
Only small runtime-input digit tiles reach a vendor graph.  No model export,
floating weight shadow, independent memory pool, or CPU execution provider is
substituted.  A registered package is not qualification: an actual NPU-only
session must pass the integer contract before it can be selected.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
import re
import sys
import threading
import time

import numpy as np


TILE = 8
COMPILATION_RAM_BYTES = 64 * 1024 * 1024
PROJECTION_SCRATCH_BYTES = 256 * 1024
_EXECUTION = re.compile(r"graphnpu:(intel|amd|qualcomm):([0-9]+)\Z")
_LOCK = threading.RLock()
_RUNTIMES = {}
_RECEIPT_KEY = object()


class GraphNpuUnavailable(RuntimeError):
    pass


def is_graph_npu_device(value):
    return isinstance(value, str) and _EXECUTION.fullmatch(value) is not None


def _cancel(cancelled):
    if cancelled():
        raise InterruptedError("integrated NPU work cancelled")


def _reservation(policy, amount, purpose):
    reserve = getattr(policy, "reserve_ram", None)
    if not callable(reserve):
        raise GraphNpuUnavailable("integrated NPU compilation needs the current RCC RAM admission")
    return reserve(int(amount), purpose)


def _installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


@dataclass(frozen=True)
class GraphNpuReceipt:
    execution_device: str
    runtime: str
    runtime_version: str
    provider: str
    exact_integer_digits: bool
    elapsed_ns: int | None
    operations: tuple
    _key: object


class _OpenVinoSession:
    provider = "NPU"
    runtime = "openvino"

    def __init__(self, device, module=None):
        ov = module or importlib.import_module("openvino")
        self.version = str(getattr(ov, "__version__", "unknown"))
        self.core = ov.Core()
        if device not in self.core.available_devices:
            raise GraphNpuUnavailable("the selected Intel NPU is no longer available")
        self.device = device
        self.identity = str(self.core.get_property(device, "FULL_DEVICE_NAME"))
        ops = ov.opset13
        left = ops.parameter([TILE, TILE], np.float16, name="left")
        right = ops.parameter([TILE, TILE], np.float16, name="right")
        product = ops.matmul(left, right, False, False)
        # Both operands are runtime parameters, never embedded learned weights.
        model = ov.Model([product], [left, right], "omni_integer_digit_tile")
        # Like TensorFold's opt-in counter recorder, don't collect unused
        # device timings. Device identity uses EXECUTION_DEVICES, and Auto
        # still measures the complete call from its caller's own clock.
        self.compiled = self.core.compile_model(model, device, {"PERF_COUNT": False})
        self.request = self.compiled.create_infer_request()
        self._prove_device()

    def _prove_device(self):
        devices = self.compiled.get_property("EXECUTION_DEVICES")
        if not isinstance(devices, (tuple, list)) or not devices or any(
                not isinstance(item, str) or not re.fullmatch(r"NPU(?:\.[0-9]+)?", item) for item in devices):
            raise GraphNpuUnavailable("Intel graph compilation did not bind exclusively to the NPU")

    def run(self, left, right):
        self._prove_device()
        if (self.device not in self.core.available_devices
                or str(self.core.get_property(self.device, "FULL_DEVICE_NAME")) != self.identity):
            raise GraphNpuUnavailable("the selected Intel NPU disappeared")
        self.request.infer([left.astype(np.float16), right.astype(np.float16)])
        self._prove_device()
        return np.array(self.request.get_output_tensor(0).data, copy=True)

    def close(self):
        self.request = self.compiled = self.core = None


class _OrtSession:
    """Vendor EP only, with fallback disabled before session construction."""
    def __init__(self, vendor, *, module=None, onnx_module=None):
        ort = module or importlib.import_module("onnxruntime")
        onnx = onnx_module or importlib.import_module("onnx")
        self.ort = ort
        self.runtime = "vitisai" if vendor == "amd" else "qnn"
        self.provider = "VitisAIExecutionProvider" if vendor == "amd" else "QNNExecutionProvider"
        self.version = str(getattr(ort, "__version__", "unknown"))
        if self.provider not in ort.get_available_providers():
            raise GraphNpuUnavailable("the selected integrated NPU execution provider is not installed")
        helper, tensor = onnx.helper, onnx.TensorProto
        if vendor == "qualcomm":
            # QNN HTP needs a quantized graph. Scales are exactly one; zero
            # offsets merely encode [-2, 3] digits, so this is not lossy model
            # quantization. A dot product has magnitude <= 72.
            shape = [TILE, TILE]
            inputs = [helper.make_tensor_value_info(name, tensor.UINT8, shape) for name in ("left", "right")]
            outputs = [helper.make_tensor_value_info("output", tensor.UINT16, shape)]
            constants = [helper.make_tensor("scale", tensor.FLOAT, [], [1.0]),
                helper.make_tensor("zero", tensor.UINT8, [], [2]),
                helper.make_tensor("output_zero", tensor.UINT16, [], [128])]
            nodes = [helper.make_node("DequantizeLinear", [name, "scale", "zero"], [name + "_f"]) for name in ("left", "right")]
            nodes += [helper.make_node("MatMul", ["left_f", "right_f"], ["product"]),
                helper.make_node("QuantizeLinear", ["product", "scale", "output_zero"], ["output"], domain="com.microsoft")]
            options = {"backend_path": "QnnHtp.dll"} if __import__("os").name == "nt" else {"backend_path": "libQnnHtp.so"}
        else:
            shape = [TILE, TILE]
            inputs = [helper.make_tensor_value_info(name, tensor.FLOAT, shape) for name in ("left", "right")]
            outputs = [helper.make_tensor_value_info("output", tensor.FLOAT, shape)]
            constants = []
            nodes = [helper.make_node("MatMul", ["left", "right"], ["output"])]
            options = {}
        graph = helper.make_graph(nodes, "omni_integer_digit_tile", inputs, outputs, initializer=constants)
        imports = [helper.make_opsetid("", 19)]
        if vendor == "qualcomm":
            # QNN's documented Microsoft-domain QuantizeLinear extends the
            # older standard ONNX Q/DQ schema with exact UINT16 outputs.
            imports.append(helper.make_opsetid("com.microsoft", 1))
        model = helper.make_model(graph, opset_imports=imports)
        model.ir_version = 9
        session_options = ort.SessionOptions()
        session_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.session = ort.InferenceSession(model.SerializeToString(), sess_options=session_options,
            providers=[self.provider], provider_options=[options])
        # Disable the Python wrapper's runtime EP-failure recovery as well as
        # the graph partitioner's CPU fallback.
        self.session.disable_fallback()
        self._prove_provider()

    def _prove_provider(self):
        providers = self.session.get_providers()
        # ORT lists CPU as a registered provider on some versions even when
        # partition fallback is disabled. It cannot be an explicit first EP.
        if (self.provider not in self.ort.get_available_providers() or not providers or providers[0] != self.provider or any(
                provider not in {self.provider, "CPUExecutionProvider"} for provider in providers)):
            raise GraphNpuUnavailable("the graph session lost its exact integrated NPU provider")

    def run(self, left, right):
        self._prove_provider()
        if self.runtime == "qnn":
            inputs = {"left": (left + 2).astype(np.uint8), "right": (right + 2).astype(np.uint8)}
            output = self.session.run(["output"], inputs)[0]
            if output.dtype != np.uint16:
                raise GraphNpuUnavailable("QNN returned a different integer output encoding")
            return output.astype(np.int32) - 128
        return self.session.run(["output"], {"left": left.astype(np.float32), "right": right.astype(np.float32)})[0]

    def close(self):
        self.session = None


class GraphNpuRuntime:
    """One stateless, fixed-shape vendor session and its exact probe receipt."""
    def __init__(self, execution_device, session, lease, *, policy=None):
        if not is_graph_npu_device(execution_device):
            raise ValueError("invalid integrated NPU execution identity")
        self.execution_device, self.session, self.lease = execution_device, session, lease
        self._policy = policy
        self.receipt = None
        self.lock = threading.RLock()
        self.closed, self.closing = False, False

    def digit_tile(self, left, right, *, cancelled=lambda: False):
        _cancel(cancelled)
        if (left.shape != (TILE, TILE) or right.shape != (TILE, TILE)
                or left.dtype.kind not in "iu" or right.dtype.kind not in "iu"
                or np.any(left < -2) or np.any(left > 3) or np.any(right < -2) or np.any(right > 3)):
            raise ValueError("NPU digit operands need exact bounded base-four tiles")
        with self.lock:
            if self.closed or self.closing or self.session is None:
                raise GraphNpuUnavailable("the integrated NPU session is closed or retiring")
            # Keep the actual request and its returned host buffer protected
            # until we own a copy. A concurrent close cannot retire either.
            result = np.array(self.session.run(left, right), copy=True)
            if self.closed or self.closing or self.session is None:
                raise GraphNpuUnavailable("the integrated NPU session retired during inference")
        _cancel(cancelled)
        if (result.shape != (TILE, TILE) or result.dtype.kind not in "iuf"
                or not np.isfinite(result).all() or np.any(result < -72) or np.any(result > 72)
                or not np.array_equal(result, np.rint(result))):
            raise GraphNpuUnavailable("the integrated NPU changed an exact integer digit result")
        return result.astype(np.int64)

    def qualify(self, *, cancelled=lambda: False, measure_elapsed=False):
        with self.lock:
            if self.closed or self.closing or self.session is None:
                raise GraphNpuUnavailable("the integrated NPU cannot qualify a closed or retiring session")
            self.receipt = None
            left = ((np.arange(TILE * TILE).reshape(TILE, TILE) * 7) % 6 - 2).astype(np.int8)
            right = ((np.arange(TILE * TILE).reshape(TILE, TILE) * 11 + 1) % 6 - 2).astype(np.int8)
            # Like TensorFold's optional counter recorder, don't sample a
            # clock for diagnostics that weren't requested. Route selection
            # separately times the complete operation, including transfers.
            start = time.perf_counter_ns() if measure_elapsed else None
            for a, b in ((left, right), (np.full_like(left, 3), np.full_like(right, 3)),
                    (np.full_like(left, -2), np.full_like(right, 3)), (right, left)):
                if not np.array_equal(self.digit_tile(a, b, cancelled=cancelled), a.astype(np.int64) @ b.astype(np.int64)):
                    raise GraphNpuUnavailable("the integrated NPU did not preserve exact integer arithmetic")
            elapsed = None if start is None else time.perf_counter_ns() - start
            if self.closed or self.closing or self.session is None:
                raise GraphNpuUnavailable("the integrated NPU retired before qualification completed")
            self.receipt = GraphNpuReceipt(self.execution_device, self.session.runtime,
                self.session.version, self.session.provider, True, elapsed,
                ("standard16-i8-forward",), _RECEIPT_KEY)
            return self.receipt

    def require(self):
        with self.lock:
            if self.closed or self.closing or self.session is None or self.receipt is None or self.receipt._key is not _RECEIPT_KEY:
                raise GraphNpuUnavailable("the integrated NPU has no current exact numeric qualification")
            return self.receipt

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closing = True
            self.receipt = None
            if self.session is not None:
                self.session.close()
                self.session = None
            if self.lease is not None:
                self.lease.release()
                self.lease = None
            self.closed, self.closing = True, False


def _observed_devices():
    """Installed runtime observations only; never compile during plain discovery."""
    devices = []
    try:
        if _installed("openvino"):
            ov = importlib.import_module("openvino")
            core = ov.Core()
            names = [name for name in core.available_devices if re.fullmatch(r"NPU(?:\.[0-9]+)?", name)]
            if any("." in name for name in names):
                names = [name for name in names if "." in name]
            for name in names:
                index = int(name.split(".")[1]) if "." in name else 0
                devices.append(("graphnpu:intel:%d" % index, "openvino", name,
                    str(core.get_property(name, "FULL_DEVICE_NAME"))))
    except (ImportError, RuntimeError, OSError, ValueError, AttributeError):
        pass
    try:
        if _installed("onnxruntime"):
            ort = importlib.import_module("onnxruntime")
            providers = ort.get_available_providers()
            for vendor, runtime, provider, label in (("amd", "vitisai", "VitisAIExecutionProvider", "AMD Ryzen AI NPU"),
                    ("qualcomm", "qnn", "QNNExecutionProvider", "Qualcomm Hexagon NPU")):
                if provider in providers:
                    devices.append(("graphnpu:%s:0" % vendor, runtime, None, label))
    except (ImportError, RuntimeError, OSError, ValueError, AttributeError):
        pass
    return devices


def get_graph_npu_runtime(execution_device, *, policy=None, qualify=False, cancelled=lambda: False):
    if not is_graph_npu_device(execution_device):
        raise ValueError("invalid integrated NPU execution identity")
    _cancel(cancelled)
    with _LOCK:
        key = (id(policy), execution_device)
        existing = _RUNTIMES.get(key)
        if existing is not None and not existing.closed:
            if existing._policy is not policy:
                raise GraphNpuUnavailable("the integrated NPU session lost its exact RCC owner")
            existing.require()
            return existing
        if not qualify:
            raise GraphNpuUnavailable("the integrated NPU has not been qualified in this worker")
        lease = _reservation(policy, COMPILATION_RAM_BYTES, "integrated NPU stateless graph compilation")
        runtime = session = None
        try:
            observed = next((item for item in _observed_devices() if item[0] == execution_device), None)
            if observed is None:
                raise GraphNpuUnavailable("the selected integrated NPU runtime is not available")
            vendor = _EXECUTION.fullmatch(execution_device)[1]
            session = _OpenVinoSession(observed[2]) if vendor == "intel" else _OrtSession(vendor)
            runtime = GraphNpuRuntime(execution_device, session, lease, policy=policy)
            runtime.qualify(cancelled=cancelled)
            _RUNTIMES[key] = runtime
            return runtime
        except BaseException:
            if runtime is None:
                runtime = GraphNpuRuntime(execution_device, session, lease, policy=policy)
            try:
                runtime.close()
            except BaseException:
                # A failed release ACK must keep the exact session/lease and
                # original policy reachable for targeted cleanup/retry.
                _RUNTIMES[key] = runtime
                raise
            raise


def discover_graph_npus(*, measure=False, policy=None, cancelled=lambda: False):
    rows = []
    try:
        needs_import = any(_installed(name) and name not in sys.modules for name in ("openvino", "onnxruntime"))
        if needs_import:
            # Optional compiler imports can initialize sizeable host state.
            # No new admission is charged to ordinary CPU installations with
            # neither SDK, and an unowned read cannot import a vendor runtime.
            with _reservation(policy, COMPILATION_RAM_BYTES, "integrated NPU runtime discovery"):
                observed = _observed_devices()
        else:
            observed = _observed_devices()
    except (ImportError, RuntimeError, OSError, ValueError, AttributeError):
        return rows
    for identity, runtime_name, _device, label in observed:
        _cancel(cancelled)
        capability, reason = None, "Integrated NPU awaits an admitted exact-arithmetic probe."
        try:
            runtime = get_graph_npu_runtime(identity, policy=policy, qualify=measure, cancelled=cancelled)
            capability = runtime.require()
        except InterruptedError:
            raise
        except (GraphNpuUnavailable, ImportError, RuntimeError, OSError, ValueError, AttributeError) as error:
            reason = "Integrated NPU exact projection is unavailable (%s)." % type(error).__name__
        rows.append({"id": identity, "label": label, "kind": "npu", "backend": "npu",
            "executionDevice": identity, "memoryGroupId": "ram:system", "unifiedMemory": True,
            "totalBytes": None, "availableBytes": None, "allocatedBytes": None, "reservedBytes": None,
            "tensorStorageSupported": False, "allocatorLimitSupported": False,
            "projectionOnly": True, "projectionRuntime": runtime_name,
            "nativeComputeSupported": capability is not None,
            "nativeComputeArchitectures": ["standard16"] if capability is not None else [],
            **({"unavailableReason": reason} if capability is None else {})})
    return rows


def close_graph_npu_runtimes(policy=None):
    with _LOCK:
        for key, runtime in list(_RUNTIMES.items()):
            if policy is not None and runtime._policy is not policy:
                continue
            runtime.close()
            _RUNTIMES.pop(key, None)


def project_i8(runtime, activity, coefficient_tile, *, width, rows, cancelled=lambda: False):
    """Exact I8×bounded-I8→I64, decoded only as current <=8×8 digit tiles.

    coefficient_tile(row_start,row_count,column_start,column_count) supplies
    signed integer coefficients.  It is deliberately not a persistent weight
    matrix. Existing sign/strength and activation quantization are unchanged.
    """
    runtime.require()
    if (not isinstance(activity, np.ndarray) or activity.dtype != np.int8 or activity.ndim != 2
            or type(width) is not int or type(rows) is not int or min(width, rows) < 0
            or activity.shape[1] != width or width > ((1 << 63) - 1) // (128 * 26)):
        raise ValueError("invalid exact integrated NPU projection geometry")
    output = np.zeros((activity.shape[0], rows), dtype=np.int64)
    for sample in range(0, activity.shape[0], TILE):
        samples = min(TILE, activity.shape[0] - sample)
        for row_start in range(0, rows, TILE):
            row_count = min(TILE, rows - row_start)
            target = output[sample:sample + samples, row_start:row_start + row_count]
            for column in range(0, width, TILE):
                _cancel(cancelled)
                columns = min(TILE, width - column)
                coefficients = np.asarray(coefficient_tile(row_start, row_count, column, columns))
                if (coefficients.shape != (row_count, columns) or coefficients.dtype.kind not in "iu"
                        or np.any(coefficients < -26) or np.any(coefficients > 26)):
                    raise ValueError("invalid bounded integrated NPU coefficient tile")
                a = np.zeros((TILE, TILE), dtype=np.int16)
                b = np.zeros((TILE, TILE), dtype=np.int16)
                a[:samples, :columns] = activity[sample:sample + samples, column:column + columns]
                b[:columns, :row_count] = coefficients.T
                # Signed base-four digits: the highest 2-bit digit carries
                # two's-complement sign, with all other digits nonnegative.
                for left_digit in range(4):
                    left = ((a >> (left_digit * 2)) & 3).astype(np.int8)
                    if left_digit == 3:
                        left[left >= 2] -= 4
                    if not np.any(left):
                        continue
                    for right_digit in range(4):
                        right = ((b >> (right_digit * 2)) & 3).astype(np.int8)
                        if right_digit == 3:
                            right[right >= 2] -= 4
                        if not np.any(right):
                            continue
                        digits = runtime.digit_tile(left, right, cancelled=cancelled)
                        target += digits[:samples, :row_count] * (1 << (2 * (left_digit + right_digit)))
    _cancel(cancelled)
    return output

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

