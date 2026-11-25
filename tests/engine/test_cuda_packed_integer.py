"""Host arithmetic/source/owned-dispatch contracts, NOT CUDA/HIP hardware proof.

The shared device decoder/geometry header is compiled with the host C++ compiler.
A CPU harness checks the four 32-lane subgroup sums. Inert CUDA identities
exercise the real Python CABI wrapper using CPU pointers. No GPU/compiler SDK,
brain, model, provider, neural learning or saved instance is created or loaded.
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
from contextlib import nullcontext
import weakref

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_packed_device_integer_component"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
M = importlib.import_module(PACKAGE + ".cuda_packed_integer")
C = importlib.import_module(PACKAGE + ".cooperative_projection")
K = importlib.import_module(PACKAGE + ".basic_kernel_bindings")
R = importlib.import_module(PACKAGE + ".native_device_residency")
builder_spec = importlib.util.spec_from_file_location("owned_device_integer_builder", ROOT / "scripts/build-packed-device-kernels.py")
B = importlib.util.module_from_spec(builder_spec); builder_spec.loader.exec_module(B)


HOST_HARNESS = r"""
#include HEADER
extern "C" int host_error_tile(const int8_t*,const uint8_t*,const uint8_t*,
    int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t*,int32_t*,void*) { return 3; }
extern "C" int host_tile(const int8_t* input,const uint8_t* signs,const uint8_t* states,
    int64_t samples,int64_t width,int64_t rows,int64_t s0,int64_t r0,int64_t c0,
    int64_t sn,int64_t rn,int64_t cn,int64_t* output,int32_t* error,void*) {
    using namespace omni_packed_device;
    if(!geometry(samples,width,rows,s0,r0,c0,sn,rn,cn)) return 1;
    if(!input||!signs||!output||!error) return 2;
    for(int64_t sample=s0;sample<s0+sn;++sample) for(int64_t row=r0;row<r0+rn;++row) {
        int32_t partial[threads]={};
        for(int lane=0;lane<threads;++lane) for(int64_t offset=lane;offset<cn;offset+=threads) {
            int weight=standard_weight(signs,states,width,row,c0+offset);
            if(weight==32) *error|=1;
            else partial[lane]+=int32_t(input[sample*width+c0+offset])*weight;
        }
        for(int delta=subgroup_threads/2;delta;delta/=2)
            for(int lane=0;lane<threads;++lane)
                if((lane&delta)==0) partial[lane]+=partial[lane^delta];
        int64_t tile_sum=0;
        for(int group=0;group<subgroups;++group) tile_sum+=partial[group*subgroup_threads];
        int64_t at=sample*rows+row;
        output[at]=c0==0?tile_sum:output[at]+tile_sum;
    }
    return 0;
}
struct HostGraph {
    const int8_t* input; const uint8_t* signs; const uint8_t* states;
    int64_t samples, width, rows; int64_t* output; int32_t* status; void* stream;
    omni_packed_device::SmallDecodeBank* bank = nullptr;
};
extern "C" int omni_packed_cuda_graph_create(const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output, int32_t* status, void* stream, void** owner) {
    if (!omni_packed_device::graph_tiles(samples, width, rows)) return 1;
    *owner = new HostGraph{input, signs, states, samples, width, rows, output, status, stream};
    return 0;
}
extern "C" int omni_packed_cuda_small_graph_create(const int8_t* input, const uint8_t* signs, const uint8_t* states,
    int64_t samples, int64_t width, int64_t rows, int64_t* output, omni_packed_device::SmallDecodeBank* bank,
    void* stream, void** owner) {
    if (!omni_packed_device::small_graph_tiles(samples, width, rows)) return 1;
    for (int64_t sample = 0; sample < samples; ++sample) {
        bank->input[sample] = reinterpret_cast<uint64_t>(input + sample * width);
        bank->output[sample] = reinterpret_cast<uint64_t>(output + sample * rows);
    }
    *owner = new HostGraph{input, signs, states, samples, width, rows, output, &bank->status, stream, bank};
    return 0;
}
extern "C" int omni_packed_cuda_graph_replay(void* owner, void* stream) {
    using namespace omni_packed_device;
    auto& g = *static_cast<HostGraph*>(owner);
    int64_t row, column;
    if (g.bank) {
        if (stream != g.stream || g.bank->ordinal >= small_graph_tiles(g.samples, g.width, g.rows)) return 2;
        graph_offsets(g.bank->ordinal++, g.width, row, column);
        for (int64_t sample = 0; sample < g.samples; ++sample)
            if (host_tile(reinterpret_cast<const int8_t*>(g.bank->input[sample]), g.signs, g.states,
                    1, g.width, g.rows, 0, row, column, 1, row_tile, column_tile,
                    reinterpret_cast<int64_t*>(g.bank->output[sample]), g.status, stream)) return 3;
        return g.bank->status ? 5 : 0;
    }
    if (stream != g.stream || g.status[1] >= graph_tiles(g.samples, g.width, g.rows)) return 2;
    graph_offsets(g.status[1]++, g.width, row, column);
    for (int64_t sample = 0; sample < g.samples; sample += sample_tile)
        if (host_tile(g.input, g.signs, g.states, g.samples, g.width, g.rows, sample, row, column,
                sample_tile, row_tile, column_tile, g.output, g.status, stream)) return 3;
    return 0;
}
extern "C" int omni_packed_cuda_graph_destroy(void* owner) { delete static_cast<HostGraph*>(owner); return 0; }
"""


def fixture(rows=67, width=263, samples=11):
    randomizer = random.Random(519)
    codes = [[randomizer.randrange(3) for _ in range(width)] for _ in range(rows)]
    signs = torch.full((rows, (width + 3) // 4), 0x55, dtype=torch.uint8)
    for row in range(rows):
        for column in range(width):
            shift = column % 4 * 2
            signs[row, column // 4] = (int(signs[row, column // 4]) & (255 ^ (3 << shift))) | (codes[row][column] << shift)
    states = torch.tensor([[randomizer.randrange(256) for _ in range(width)] for _ in range(rows)], dtype=torch.uint8)
    activity = torch.tensor([[randomizer.randrange(-128, 128) for _ in range(width)] for _ in range(samples)], dtype=torch.int8)
    weights = (torch.tensor(codes, dtype=torch.int64) - 1) * ((states.to(torch.int64) & 15) + 1)
    return activity, signs, states, activity.to(torch.int64) @ weights.T


class InertDeviceTensor:
    device = torch.device("cuda:0")
    def __init__(self, value): self.value = value
    @property
    def dtype(self): return self.value.dtype
    @property
    def shape(self): return self.value.shape
    @property
    def ndim(self): return self.value.ndim
    def is_contiguous(self): return self.value.is_contiguous()
    def data_ptr(self): return self.value.data_ptr()
    def item(self): return self.value.item()
    def __getitem__(self, item): return InertDeviceTensor(self.value[item])
    def view(self, dtype): return InertDeviceTensor(self.value.view(dtype))


class InertModuleScope:
    """Only the arithmetic harness patches the factory to accept this double."""
    def require(self): pass
    def loaded(self, _kernel): pass
    def launched_on_current_stream(self): pass
    def library_loading(self): pass


class DeviceIntegerArithmeticCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if compiler is None or sys.platform == "win32":
            raise unittest.SkipTest("host arithmetic harness needs a POSIX C++17 compiler")
        cls.directory = tempfile.TemporaryDirectory(prefix="omni-device-integer-host-")
        cls.addClassCleanup(cls.directory.cleanup)
        source = Path(cls.directory.name) / "host.cpp"
        header = ROOT / "engine/omni_core/kernels/packed_device_integer.h"
        source.write_text(HOST_HARNESS.replace("HEADER", json.dumps(str(header))))
        binary = source.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
        subprocess.run([compiler, "-O3", "-std=c++17", "-fPIC", "-shared", str(source), "-o", str(binary)],
            check=True, capture_output=True, timeout=30)
        cls.host = ctypes.CDLL(str(binary))
        cls.tile = cls.host.host_tile
        cls.tile.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 9 + [ctypes.c_void_p] * 3
        cls.tile.restype = ctypes.c_int
        cls.error_tile = cls.host.host_error_tile
        cls.error_tile.argtypes = list(cls.tile.argtypes)
        cls.error_tile.restype = ctypes.c_int

    def kernel(self, error=False):
        return M._Kernel(self.host, K.capture_basic_kernel_bindings(self.host,
            ("host_error_tile",) if error else ("host_tile",)))

    def traced_runtime(self, function=None, refs=None):
        def zeros(shape, *, dtype, device):
            self.assertEqual(str(device), "cuda:0")
            result = InertDeviceTensor(torch.zeros(shape, dtype=dtype))
            if refs is not None: refs.append(weakref.ref(result))
            return result
        return types.SimpleNamespace(int8=torch.int8, int32=torch.int32, int64=torch.int64,
            version=types.SimpleNamespace(cuda="host-fixture-not-real-sdk", hip=None), zeros=zeros,
            cuda=types.SimpleNamespace(device=lambda _device: nullcontext(),
                current_stream=lambda _device: types.SimpleNamespace(cuda_stream=0)))

    def execute(self, a, s, t, *, error=False, cancelled=lambda: False):
        with patch.object(M, "torch", self.traced_runtime()), patch.object(M, "_library", return_value=self.kernel(error)), \
                patch.object(R, "require_native_module_scope", side_effect=lambda scope: scope):
            return M.maybe_cuda_packed_i8(InertDeviceTensor(a), InertDeviceTensor(s),
                None if t is None else InertDeviceTensor(t), a.shape[1], s.shape[0], cancelled=cancelled, module_owner=InertModuleScope())

    def test_shared_header_reduction_matches_exact_integer_reference_at_all_tile_edges(self):
        for rows, width, samples in ((1, 1, 1), (3, 9, 2), (67, 263, 11), (8, 256, 8), (7, 257, 9)):
            a, s, t, expected = fixture(rows, width, samples)
            actual = self.execute(a, s, t).value
            self.assertTrue(torch.equal(actual, expected), (rows, width, samples))
            actual_unit = self.execute(a, s, None).value
            unit = C._cuda_i8(a, s, None, width, rows)
            self.assertTrue(torch.equal(actual_unit, unit))

    def test_reserved_codes_fail_before_a_result_is_published(self):
        a, s, t, _ = fixture(3, 257, 2)
        s[-1, -1] = (s[-1, -1] & 252) | 3
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.execute(a, s, t)

    def test_fixed_tile_geometry_rejects_bad_bounds_without_reading_pointers(self):
        cases = ((-1, 9, 3, 0, 0, 0, 1, 1, 1), (1, -1, 3, 0, 0, 0, 1, 1, 1),
            (1, 9, -1, 0, 0, 0, 1, 1, 1), (1, 9, 3, 0, 0, 0, 9, 1, 1),
            (1, 9, 3, 0, 0, 0, 1, 65, 1), (1, 9, 3, 0, 0, 0, 1, 1, 257),
            (1, 9, 3, 1, 0, 0, 1, 1, 1), (1, 9, 3, 0, 3, 0, 1, 1, 1),
            (1, 9, 3, 0, 0, 9, 1, 1, 1), (1, (2**63 - 1) // 2048 + 1, 3, 0, 0, 0, 1, 1, 1),
            (1, 1, 2**60, 0, 0, 0, 1, 1, 1))
        for args in cases:
            self.assertEqual(self.tile(None, None, None, *args, None, None, None), 1, args)
        self.assertEqual(self.tile(None, None, None, 1, 9, 3, 0, 0, 0, 1, 1, 1, None, None, None), 2)

    def test_cross_tile_accumulation_stays_exact_beyond_signed32(self):
        width = 1_100_001
        a = torch.full((1, width), -128, dtype=torch.int8)
        signs = torch.full((1, (width + 3) // 4), 0xAA, dtype=torch.uint8)
        signs[0, -1] = 0x56
        states = torch.full((1, width), 255, dtype=torch.uint8)
        actual = self.execute(a, signs, states).value
        self.assertEqual(actual.item(), -128 * 16 * width)

    def test_cancel_and_launch_error_do_not_return_partial_results(self):
        a, s, t, _ = fixture(3, 9, 2)
        with patch.object(M, "_bound_tile", side_effect=AssertionError("Stop must precede any native invocation")):
            with self.assertRaises(InterruptedError):
                self.execute(a, s, t, cancelled=lambda: True)
        with self.assertRaisesRegex(RuntimeError, "status 3"):
            self.execute(a, s, t, error=True)

    def test_error_retirement_clears_actual_native_wrapper_frame_tensors(self):
        a, s, t, _ = fixture(3, 9, 2)
        references = []
        runner = C._GpuRunner(None, {"executionDevice": "cuda:0"})
        runner._window = Mock(return_value=types.SimpleNamespace(touched=False))
        retired = []
        def retire():
            retired.append(True)
            self.assertEqual(len(references), 2)
            self.assertTrue(all(reference() is None for reference in references))
        runner._retire = retire
        with patch.object(M, "torch", self.traced_runtime(refs=references)), patch.object(M, "_library",
                return_value=self.kernel(True)), patch.object(R, "require_native_module_scope", side_effect=lambda scope: scope):
            with self.assertRaisesRegex(RuntimeError, "status 3"):
                runner.run_owned(2 * 1024 * 1024, lambda _window: M.maybe_cuda_packed_i8(
                    InertDeviceTensor(a), InertDeviceTensor(s), InertDeviceTensor(t), 9, 3,
                    cancelled=lambda: False, module_owner=InertModuleScope()))
        self.assertEqual(retired, [True])

    def test_strided_valid_input_retains_existing_same_device_path(self):
        a, s, t, _ = fixture(3, 9, 2)
        strided = torch.zeros((2, 18), dtype=torch.int8)[:, ::2]
        strided.copy_(a)
        self.assertFalse(strided.is_contiguous())
        self.assertIsNone(self.execute(strided, s, t))

    def test_cancel_callback_cannot_replace_a_verified_native_target_or_prototype(self):
        a, s, t, _ = fixture(3, 9, 2)
        for mutation in ("target", "prototype", "errcheck"):
            kernel = self.kernel()
            original = self.host.host_tile
            arguments = list(original.argtypes)
            def mutate():
                if mutation == "target": self.host.host_tile = Mock(side_effect=AssertionError("substituted target ran"))
                elif mutation == "prototype": original.argtypes = arguments[:-1]
                else: original.errcheck = lambda result, _function, _arguments: result
                return False
            try:
                with patch.object(M, "torch", self.traced_runtime()), patch.object(M, "_library", return_value=kernel):
                    with patch.object(R, "require_native_module_scope", side_effect=lambda scope: scope):
                        with self.assertRaisesRegex(RuntimeError, "target/prototype changed"):
                            M.maybe_cuda_packed_i8(InertDeviceTensor(a), InertDeviceTensor(s), InertDeviceTensor(t),
                                9, 3, cancelled=mutate, module_owner=InertModuleScope())
            finally:
                self.host.host_tile = original
                original.argtypes = arguments
                if mutation == "errcheck": del original.errcheck

    def test_production_cuda_seam_uses_native_result_and_cpu_never_probes_optional_binary(self):
        a, s, t, expected = fixture(3, 9, 2)
        with patch.object(M, "_library", side_effect=AssertionError("CPU path must not load a GPU artifact")):
            self.assertIsNone(M.maybe_cuda_packed_i8(a, s, t, 9, 3, cancelled=lambda: False))
        with patch.object(M, "maybe_cuda_packed_i8", return_value=expected) as native:
            self.assertIs(C._cuda_i8(a, s, t, 9, 3, native_scope=object()), expected)
        native.assert_called_once()

    def test_graph_replays_fixed_tiles_and_keeps_storage_through_the_window_fence(self):
        from collections import Counter
        # Two row groups and two column groups; inspect data across both seams.
        a, s, t, expected = fixture(128, 512, 64)
        create, replay, destroy = (getattr(self.host, name) for name in M._GRAPH_SYMBOLS)
        create.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_void_p] * 4
        replay.argtypes, destroy.argtypes = [ctypes.c_void_p] * 2, [ctypes.c_void_p]
        create.restype = replay.restype = destroy.restype = ctypes.c_int
        kernel = self.kernel()._replace(sample_tile=32,
            graph_bindings=K.capture_basic_kernel_bindings(self.host, M._GRAPH_SYMBOLS))
        for stop_after in (None, 1):
            lease, calls = Mock(), Counter()
            scope = InertModuleScope()
            scope.observer = types.SimpleNamespace(policy=types.SimpleNamespace(reserve_ram=Mock(return_value=lease)),
                await_after=Mock())
            scope.post_operation_ns = 0
            scope.begin_independent_driver_work = lambda: setattr(scope, "independent_driver_work", True)

            def stopped():
                calls["stop"] += 1
                return stop_after is not None and calls["stop"] > stop_after

            with (patch.object(M, "torch", self.traced_runtime()), patch.object(M, "_library", return_value=kernel),
                    patch.object(R, "require_native_module_scope", side_effect=lambda value: value),
                    patch.object(M, "_bound_tile", side_effect=AssertionError("confirmed graph must replay native tile"))):
                run = lambda: M.maybe_cuda_packed_i8(InertDeviceTensor(a), InertDeviceTensor(s), InertDeviceTensor(t),
                    a.shape[1], s.shape[0], cancelled=stopped, module_owner=scope, allow_graph=True)
                try:
                    if stop_after is None:
                        self.assertTrue(torch.equal(run().value, expected))
                    else:
                        with self.assertRaises(InterruptedError): run()
                    graph = scope.cuda_graph
                    self.assertTrue(scope.cuda_graph_replayed)
                    self.assertTrue(graph.handle.value)
                    self.assertEqual(graph.retained[-1][1].item(), 4 if stop_after is None else 1)
                    self.assertEqual(calls["stop"], 5 if stop_after is None else 2)
                    lease.release.assert_not_called()
                finally:
                    # Model the real owner's successful fence, then use its
                    # actual post-synchronization retirement method.
                    R._NativeModuleScope.prepare_retirement(scope)
                lease.release.assert_called_once()
                self.assertIsNone(scope.cuda_graph)

    def test_empty_batches_keep_ordinary_validation_instead_of_native_noop_success(self):
        a, s, t, _ = fixture(3, 9, 2)
        with patch.object(M, "_library", side_effect=AssertionError("empty path does not load a native binary")):
            self.assertIsNone(M.maybe_cuda_packed_i8(InertDeviceTensor(a[:0]), InertDeviceTensor(s),
                InertDeviceTensor(t), 9, 3, cancelled=lambda: False))


    def test_small_graph_bank_binds_lane_addresses_and_fences_original_status(self):
        a, s, t, expected = fixture(128, 512, 32)
        bad = s.clone()
        bad[0, 0] = (int(bad[0, 0]) & 252) | 3
        create, replay, destroy = (getattr(self.host, name) for name in M._SMALL_GRAPH_SYMBOLS)
        create.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_void_p] * 4
        replay.argtypes, destroy.argtypes = [ctypes.c_void_p] * 2, [ctypes.c_void_p]
        create.restype = replay.restype = destroy.restype = ctypes.c_int
        kernel = self.kernel()._replace(sample_tile=32,
            small_graph_bindings=K.capture_basic_kernel_bindings(self.host, M._SMALL_GRAPH_SYMBOLS))
        for samples, stop, corrupt in ((1, False, False), (32, False, False), (1, True, False), (1, False, True)):
            lease = Mock()
            scope = InertModuleScope()
            scope.observer = types.SimpleNamespace(policy=types.SimpleNamespace(reserve_ram=Mock(return_value=lease)),
                await_after=Mock())
            scope.post_operation_ns = 0
            scope.begin_independent_driver_work = lambda: setattr(scope, "independent_driver_work", True)
            stopped = Mock(side_effect=[False, True]) if stop else lambda: False
            with (patch.object(M, "torch", self.traced_runtime()), patch.object(M, "_library", return_value=kernel),
                    patch.object(R, "require_native_module_scope", side_effect=lambda value: value),
                    patch.object(M, "_bound_tile", side_effect=AssertionError("small graph must own its actual lane table")),
                    patch.object(InertDeviceTensor, "item", side_effect=AssertionError("status belongs to the fenced replay"))):
                try:
                    run = lambda: M.maybe_cuda_packed_i8(InertDeviceTensor(a[:samples]), InertDeviceTensor(bad if corrupt else s),
                        InertDeviceTensor(t), 512, 128, cancelled=stopped, module_owner=scope, allow_graph=True)
                    if stop:
                        with self.assertRaises(InterruptedError): run()
                    elif corrupt:
                        with self.assertRaisesRegex(ValueError, "reserved"): run()
                    else:
                        self.assertTrue(torch.equal(run().value, expected[:samples]))
                    graph = scope.cuda_graph
                    incoming, _, _, output, bank = graph.retained
                    self.assertTrue(graph.small and graph.handle.value and scope.cuda_graph_replayed)
                    self.assertEqual(bank.value.view(torch.int32)[1].item(), 1 if stop or corrupt else 4)
                    self.assertEqual(bank.value[1 + samples - 1].item(), incoming.data_ptr() + (samples - 1) * 512)
                    self.assertEqual(bank.value[1 + 32 + samples - 1].item(), output.data_ptr() + (samples - 1) * 128 * 8)
                    lease.release.assert_not_called()
                finally:
                    R._NativeModuleScope.prepare_retirement(scope)
                lease.release.assert_called_once()
                self.assertIsNone(scope.cuda_graph)


class DeviceIntegerPackagingCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-device-integer-custody-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "kernels").mkdir(); (self.root / "native").mkdir()
        for name in B.SOURCES:
            shutil.copy2(ROOT / "engine/omni_core/kernels" / name, self.root / "kernels" / name)
        self.file = self.root / "native" / M._name("cuda")
        self.file.write_bytes(b"owned unavailable runtime fixture, never executable")
        self.manifest = {"format": "omni-packed-device-integer", "version": 1, "abi": 1,
            "backend": "cuda", "platform": sys.platform, "architecture": M.platform.machine().lower(),
            "operations": ["standard16-i8-to-i64"],
            "file": self.file.name, "sourceSha256": M.source_identity(self.root / "kernels"),
            "sha256": hashlib.sha256(self.file.read_bytes()).hexdigest()}
        self.pointer = self.root / "native/cuda-integer-manifest.json"
        M._library.cache_clear(); self.addCleanup(M._library.cache_clear)
        M._UNAVAILABLE_BACKENDS.clear(); self.addCleanup(M._UNAVAILABLE_BACKENDS.clear)

    def load(self, changes=None):
        self.pointer.write_text(json.dumps({**self.manifest, **(changes or {})}))
        with patch.object(M, "__file__", str(self.root / "cuda_packed_integer.py")):
            token = M._LOADING_SCOPE.set(InertModuleScope())
            try:
                with patch.object(R, "require_native_module_scope", side_effect=lambda value: value):
                    return M._library("cuda")
            finally:
                M._LOADING_SCOPE.reset(token)

    def test_loader_rejects_wrong_backend_source_or_binary_before_dynamic_loading(self):
        for change in ({"abi": True}, {"backend": "hip"}, {"file": "../elsewhere.so"},
                {"operations": ["basic3", "ultra26"]},
                {"sourceSha256": "0" * 64}, {"sha256": "0" * 64}):
            M._library.cache_clear()
            with patch.object(M.ctypes, "CDLL", side_effect=AssertionError("unverified library must not load")):
                with self.assertRaises(RuntimeError): self.load(change)

    def test_absent_vendor_runtime_is_unavailable_not_native_success(self):
        with patch.object(M.ctypes, "CDLL", side_effect=OSError("missing vendor runtime")) as load:
            self.assertIsNone(self.load())
            load.assert_called_once()

    def test_missing_artifact_never_compiles_downloads_or_initializes_a_device(self):
        with tempfile.TemporaryDirectory() as empty, patch.object(M, "__file__", str(Path(empty) / "cuda_packed_integer.py")), \
                patch.object(M.ctypes, "CDLL", side_effect=AssertionError("missing artifact cannot load")):
            self.assertIsNone(M._library("cuda"))
        self.assertEqual(M.source_identity(self.root / "kernels"), B.source_identity(self.root / "kernels"))

    def test_runtime_hashing_streams_binary_and_bounds_manifest_without_read_bytes(self):
        self.file.write_bytes(b"x" * (2 * 1024 * 1024))
        self.manifest["sha256"] = hashlib.sha256(b"x" * (2 * 1024 * 1024)).hexdigest()
        with patch.object(Path, "read_bytes", side_effect=AssertionError("runtime may not materialize a fatbinary")), \
                patch.object(M.ctypes, "CDLL", side_effect=OSError("fixture runtime unavailable")):
            self.assertIsNone(self.load())
        M._library.cache_clear()
        self.pointer.write_text(" " * (M._MANIFEST_BYTES + 1))
        with patch.object(M, "__file__", str(self.root / "cuda_packed_integer.py")), \
                patch.object(M.ctypes, "CDLL", side_effect=AssertionError("oversize manifest cannot load")):
            with self.assertRaisesRegex(RuntimeError, "metadata envelope"): M._library("cuda")

    def test_builders_are_wired_into_packaging_but_missing_compiler_cannot_create_a_fake_binary(self):
        with patch.object(B, "compiler_for", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "real ahead-of-time vendor compiler"):
                B.build("cuda", self.root / "output")
        self.assertFalse((self.root / "output").exists())
        for name in ("build-engine-posix.sh", "build-engine.ps1"):
            self.assertIn("build-packed-device-kernels.py", (ROOT / "scripts" / name).read_text())


if __name__ == "__main__": unittest.main()
