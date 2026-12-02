"""Real pinned Standard B1 Metal projection; no full decoder or brain."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import torch

from omni_core import jsonl_span_runtime as D, model as M, native_core_paging as P, offload as O
from omni_core.shared_resource_ledger import SharedResourceLedger


@contextmanager
def owned(width, rows, *, contacts=False, bias=True):
    with TemporaryDirectory(prefix="standard-b1-metal-launches-") as path:
        root = Path(path)
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        settings = {"version": 1, "allocations": [{"deviceId": "ram:system", "enabled": True,
            "mode": "auto", "percent": 100, "autoIncrease": False}], "allowStorageSpill": False,
            "autoIncreaseStorage": False, "storageDirectories": []}
        policy = O.ResourcePolicy(root, disk_reserve_bytes=0, shared_resource_owner_id="mps-b1-owned",
            shared_ledger=ledger, shared_storage_pool_bytes=8 * O.MIB, execution_device="mps",
            device_resource_settings=settings)
        pager = P.NativeCorePager(root / "weights", cpu_hot_bytes=8 * O.MIB, accelerator_hot_bytes=8 * O.MIB,
                                 resource_policy=policy, chunk_bytes=65536)
        rng = torch.Generator().manual_seed(9982)
        with M.native_packed_initialization(rng), pager.construction():
            layer = M.PackedAdaptiveBitLinear(width, rows, bias=bias)
        pager.bind_names((("decode-probe", layer),))
        layer.eval()
        if contacts:
            layer.add_parallel_connection_(1, width - 1, sign=1, strength=11)
            layer.add_parallel_connection_(rows - 1, 0, sign=-1, strength=6)
        inputs = torch.randn((1, 1, width), generator=rng).to("mps")
        try:
            yield layer, inputs
        finally:
            pager.close()
            with ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


def bits(tensor):
    return tensor.detach().cpu().contiguous().numpy().tobytes()


def exercise_short_prefill_library_audits():
    from omni_core import packed_native_kernel as K
    assert D.initialize_at_worker_startup() and M._metal_decode_profile()
    library_id = id(K._metal_library())
    seen, enabled, limit = [], [False], [None]
    stop = InterruptedError("original short-prefill row-block library lookup Stop")

    def audit(event, args):
        if enabled[0] and event == "builtins.id" and args[0] == library_id:
            seen.append(args[0])
            if len(seen) == limit[0]:
                raise stop

    sys.addaudithook(audit)
    with torch.no_grad(), owned(256, 768, bias=False) as (layer, original):
        x = torch.cat((original, -original), dim=1)
        # Warm both owners before counting their literal lookup effects.
        layer(x)
        expected = None
        for group in (False, True):
            geometry = M._METAL_SHORT_PREFILL_GEOMETRIES if group else frozenset()
            with patch.object(M, "_METAL_SHORT_PREFILL_GEOMETRIES", geometry):
                seen.clear(); limit[0] = None; enabled[0] = True
                try:
                    output = bits(layer(x))
                finally:
                    enabled[0] = False
                assert len(seen) == 24, (group, len(seen))
                if expected is None:
                    expected = output
                assert output == expected
                seen.clear(); limit[0] = 15; enabled[0] = True
                try:
                    layer(x)
                except InterruptedError as error:
                    assert error is stop and len(seen) == 15
                else:
                    raise AssertionError("grouping skipped the original library Stop")
                finally:
                    enabled[0] = False
                    stop.__traceback__ = stop.__context__ = None
        assert layer._native_core_pager._owners[layer].pins == 0


def exercise_b1_library_audits():
    from omni_core import packed_native_kernel as K
    assert D.initialize_at_worker_startup() and M._metal_decode_profile()
    with torch.no_grad(), owned(672, 4032, bias=False) as (layer, x):
        expected = bits(layer(x))
        library_id = id(K._metal_library())
        active, limit, seen = False, None, 0
        stop = InterruptedError("original B1 Metal row-block library audit Stop")

        def audit(event, args):
            nonlocal seen
            if active and event == "builtins.id" and args == (library_id,):
                seen += 1
                if seen == limit:
                    raise stop

        sys.addaudithook(audit)
        pager = layer._native_core_pager
        for limit in (1, 2, 15, 126, None):
            try:
                seen, active = 0, True
                actual = layer(x)
            except InterruptedError as caught:
                assert caught is stop and seen == limit
            else:
                assert limit is None and seen == 126 and bits(actual) == expected
            finally:
                active = False
                stop.__traceback__ = stop.__context__ = None
            assert pager._owners[layer].pins == 0
            with pager.shared_resource_policy.shared_ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


def exercise_sparse_decode_library_audits():
    from omni_core import packed_native_kernel as K
    assert D.initialize_at_worker_startup() and M._metal_decode_profile()
    with torch.no_grad(), owned(672, 2016, bias=False) as (layer, x):
        for column, row in enumerate((128, 160, 640, 1664), start=32):
            layer.add_parallel_connection_(row, column, sign=-1, strength=7)
        expected = bits(layer(x))
        library_id = id(K._metal_library())
        trace, active, limit, seen = [], False, 0, 0
        stop = InterruptedError("original sparse decode Metal library audit Stop")

        def audit(event, args):
            nonlocal seen
            if active and event == "builtins.id" and args == (library_id,):
                trace.append("library")
                seen += 1
                if seen == limit:
                    raise stop

        sys.addaudithook(audit)
        pager = layer._native_core_pager
        policy = pager.shared_resource_policy
        reserve = policy.reserve_ram

        def observe(amount, purpose="native RAM allocation", **kwargs):
            if active and purpose == "ordered contact page cursors":
                trace.append("contact")
            return reserve(amount, purpose, **kwargs)

        def run(group, threshold):
            nonlocal active, limit, seen
            trace.clear()
            limit, seen = threshold, 0
            error, output = None, None
            geometries = M._METAL_SPARSE_DECODE_GEOMETRIES if group else frozenset()
            with patch.object(M, "_METAL_SPARSE_DECODE_GEOMETRIES", geometries), \
                    patch.object(policy, "reserve_ram", observe):
                try:
                    active = True
                    output = layer(x)
                except InterruptedError as caught:
                    assert caught is stop
                    error = caught
                finally:
                    active = False
                    stop.__traceback__ = stop.__context__ = None
            assert pager._owners[layer].pins == 0
            with policy.shared_ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0
            return tuple(trace), error, None if output is None else bits(output)

        completed, error, output = run(False, 0)
        assert error is None and output == expected and completed.count("contact") == 3
        assert completed.count("library") == 64
        assert run(True, 0) == (completed, None, expected)
        aborted, error, output = run(False, 15)
        assert error is stop and output is None and aborted.count("contact") == 1
        assert run(True, 15) == (aborted, stop, None)


def exercise_live_contact_edits_at_library_audits():
    """A later row must see a real native edit made at its original boundary."""
    from omni_core import packed_native_kernel as K
    assert D.initialize_at_worker_startup() and M._metal_decode_profile()
    library_id = id(K._metal_library())
    active, seen, event_at, layer = False, 0, None, None
    added = []

    def edit(owner):
        return owner.add_parallel_connection_(256, 0, sign=1, strength=16)

    def audit(event, arguments):
        nonlocal active, seen
        if active and event == "builtins.id" and arguments == (library_id,):
            seen += 1
            if seen == event_at:
                active = False
                try:
                    added.append(edit(layer))
                finally:
                    active = True

    def initialize(owner, initial):
        if initial == "sparse":
            owner.add_parallel_connection_(640, 7, sign=-1, strength=3)
        elif initial == "bias":
            owner.add_parallel_connection_(0, 7, sign=-1, strength=3, bias=True)

    sys.addaudithook(audit)
    for samples, initial, event_at, rows in ((1, "dense", 1, 2016), (1, "sparse", 9, 2016), (1, "bias", 1, 2016),
            (2, "dense", 9, 2016), (4, "dense", 9, 2016), (7, "dense", 9, 2016), (1, "dense", 9, 4032)):
        layout = {"bias": initial == "bias"}
        with torch.no_grad(), owned(672, rows, **layout) as (reference, template):
            initialize(reference, initial)
            values = template.new_ones((1, samples, 672))
            before = bits(reference(values))
            key = reference.add_parallel_connection_(256, 0, sign=1, strength=16)
            expected = bits(reference(values))
            assert expected != before
        with torch.no_grad(), owned(672, rows, **layout) as (layer, template):
            initialize(layer, initial)
            values = template.new_ones((1, samples, 672))
            assert bits(layer(values)) == before
            added.clear()
            active, seen = True, 0
            try:
                actual = layer(values)
            finally:
                active = False
            assert seen == 2 * ((rows + 63) // 64) and added == [key], (samples, initial, seen, added)
            assert bits(actual) == expected, (samples, initial, actual[0, 0, 256].item())
            pager = layer._native_core_pager
            assert pager._owners[layer].pins == 0
            with pager.shared_resource_policy.shared_ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0

    # The first four real row blocks have already run by event nine. A
    # normal in-place strength replacement at that event must affect only
    # later blocks, not be hoisted over the earlier native projections.
    def set_strengths(owner):
        owner.set_connection_strengths_(torch.full_like(owner._connection_state, 16))
        return "strengths"

    event_at, edit = 9, set_strengths
    with torch.no_grad(), owned(672, 2016, bias=False) as (old, source):
        values = source.new_ones((1, 2, 672))
        before = old(values)
        set_strengths(old)
        after = old(values)
        assert bits(before[..., :256]) != bits(after[..., :256])
        expected = bits(torch.cat((before[..., :256], after[..., 256:]), dim=-1))
    with torch.no_grad(), owned(672, 2016, bias=False) as (layer, source):
        values = source.new_ones((1, 2, 672))
        layer(values)
        added.clear()
        active, seen = True, 0
        try:
            actual = layer(values)
        finally:
            active = False
        assert seen == 64 and added == ["strengths"], (seen, added)
        assert bits(actual) == expected
        pager = layer._native_core_pager
        assert pager._owners[layer].pins == 0
        with pager.shared_resource_policy.shared_ledger._transaction() as db:
            assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


def exercise_late_shape_factory_registration():
    from omni_core import packed_native_kernel as native
    assert D.initialize_at_worker_startup() and M._metal_decode_profile()
    library_id = id(native._metal_library())
    override, seen, active = None, 0, False
    stop = InterruptedError("replacement on the next original packed row")

    def refuse(*_args, **_kwargs): raise stop

    def audit(event, args):
        nonlocal override, seen
        if not active or event != "builtins.id" or args != (library_id,):
            return
        seen += 1
        if seen == 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                override = torch.library.Library("aten", "IMPL", "MPS")
                override.impl("lift_fresh", refuse)

    sys.addaudithook(audit)
    with torch.no_grad(), owned(672, 4032, bias=False) as (layer, inputs):
        expected = bits(layer(inputs))
        try:
            active = True
            layer(inputs)
        except InterruptedError as error:
            assert error is stop and seen == 2
        else:
            raise AssertionError("inline shape bypassed a late factory registration")
        finally:
            active = False
            stop.__traceback__ = stop.__context__ = None
            if override is not None: override._destroy()
        assert layer._native_core_pager._owners[layer].pins == 0
        assert bits(layer(inputs)) == expected


@contextmanager
def owned_feed_forward(width):
    with TemporaryDirectory(prefix="standard-b1-metal-ffn-") as path:
        root = Path(path)
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        settings = {"version": 1, "allocations": [{"deviceId": "ram:system", "enabled": True,
            "mode": "auto", "percent": 100, "autoIncrease": False}], "allowStorageSpill": False,
            "autoIncreaseStorage": False, "storageDirectories": []}
        policy = O.ResourcePolicy(root, disk_reserve_bytes=0, shared_resource_owner_id="mps-b1-ffn-owned",
            shared_ledger=ledger, shared_storage_pool_bytes=16 * O.MIB, execution_device="mps",
            device_resource_settings=settings)
        pager = P.NativeCorePager(root / "weights", cpu_hot_bytes=24 * O.MIB,
            accelerator_hot_bytes=24 * O.MIB, resource_policy=policy, chunk_bytes=65536)
        try:
            rng = torch.Generator().manual_seed(7381)
            with M.native_packed_initialization(rng), pager.construction():
                component = M.SwiGLU(width, width * 3)
            pager.bind_names((("decoder.blocks.0.feed_forward.up", component.up),
                              ("decoder.blocks.0.feed_forward.down", component.down)))
            component.eval()
            yield component, torch.randn((1, 1, width), generator=rng).to("mps"), pager, ledger
        finally:
            pager.close()
            with ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


class StandardMpsCoalescedDecodeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (torch.backends.mps.is_available() and M._metal_decode_profile()
                and D.initialize_at_worker_startup() and M._metal_decode_dispatch_is_stock()):
            raise unittest.SkipTest("qualified Standard M1 Metal owner profile unavailable")

    def test_exclusive_metal_worker_candidate_is_selected_before_an_observer_or_peer_attaches(self):
        root = Path(__file__).resolve().parents[2]
        program = '''
import gc
from threading import Event, Thread
import signal
import sys
from unittest.mock import patch
import torch
from omni_core import jsonl_span_runtime as D, model as M, packed_native_kernel as K
from omni_core.acceleration import acceleration_scope
from tests.engine.test_standard_mps_decode_coalesced import bits, owned
try:
    from omni_core.standard_metal_decode_boundary import initialize_at_worker_startup
except ImportError:
    initialize_at_worker_startup = lambda: False

D.initialize_at_worker_startup()
initialize_at_worker_startup()
gc.disable()
with torch.no_grad(), owned(672, 2016, bias=False) as (layer, inputs):
    with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
        expected = bits(layer(inputs))
    model_before = tuple(bits(value) for value in layer.state_dict().values())
    rng_before = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
    selected, original = [], M._try_single_launch_metal_decode
    def observe(*args):
        result = original(*args)
        if result is not None: selected.append(tuple(result.shape))
        return result
    with patch.object(M, "_try_single_launch_metal_decode", observe):
        assert bits(layer(inputs)) == expected
        assert selected == [(1, 2016)], selected
        selected.clear()
        gc.enable()
        try:
            assert bits(layer(inputs)) == expected
            assert selected == [], selected
        finally: gc.disable()
        with acceleration_scope(False):
            assert bits(layer(inputs)) == expected
        assert selected == [], selected
        prior = signal.signal(signal.SIGUSR1, lambda *_: None)
        try:
            assert bits(layer(inputs)) == expected
            assert selected == [], selected
        finally: signal.signal(signal.SIGUSR1, prior)
        start, finish = Event(), Event()
        def hold():
            start.set()
            finish.wait(5)
        peer = Thread(target=hold)
        peer.start()
        try:
            assert start.wait(2)
            assert bits(layer(inputs)) == expected
            assert selected == [], selected
        finally:
            finish.set()
            peer.join(timeout=2)
        library_id, seen = id(K._metal_library()), []
        stop = InterruptedError("live row-level Metal audit Stop")
        def audit(event, args):
            if event == "builtins.id" and args == (library_id,):
                seen.append(True)
                if len(seen) == 15: raise stop
        sys.addaudithook(audit)
        try: layer(inputs)
        except InterruptedError as error: assert error is stop and len(seen) == 15
        else: raise AssertionError("grouping skipped the original late audit Stop")
    assert selected == []
    assert tuple(bits(value) for value in layer.state_dict().values()) == model_before
    assert (bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())) == rng_before
    assert layer._native_core_pager._owners[layer].pins == 0
'''
        result = subprocess.run([sys.executable, "-B", "-c", program], cwd=root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_live_stdio_control_thread_is_not_an_exclusive_interpreter(self):
        root = Path(__file__).resolve().parents[2]
        program = '''
import gc, os, threading
from worker_transport import ProtocolLineReader, serve_worker_stdio
from omni_core.standard_metal_decode_boundary import initialize_at_worker_startup, single_launch_allowed

gc.disable()
assert initialize_at_worker_startup() and single_launch_allowed()
observed = []
class IdleOwner:
    running = True
    def dispatch(self, request):
        observed.append((request["method"], single_launch_allowed()))
        self.running = False

read, write = os.pipe()
try:
    os.write(write, b'{"jsonrpc":"2.0","id":"probe","method":"fixture","params":{}}\\n')
    serve_worker_stdio(IdleOwner(), ProtocolLineReader(read), lambda *_: None, lambda: None, ValueError)
finally:
    os.close(write)
    for thread in threading.enumerate():
        if thread.name == "omni-stdio-control": thread.join(timeout=2)
    os.close(read)
assert observed == [("fixture", False)], observed
assert single_launch_allowed()
'''
        result = subprocess.run([sys.executable, "-B", "-c", program], cwd=root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_desktop_qkv_uses_guarded_inline_descriptors_without_removing_stock_rows(self):
        root = Path(__file__).resolve().parents[2]
        program = '''
import gc, os, threading
from unittest.mock import patch
import torch
from worker_transport import ProtocolLineReader, serve_worker_stdio
from omni_core import jsonl_span_runtime as D, model as M, packed_native_kernel as K
from omni_core.acceleration import acceleration_scope
from omni_core.standard_metal_decode_boundary import initialize_at_worker_startup, single_launch_allowed
from tests.engine.test_standard_mps_decode_coalesced import bits, owned

assert D.initialize_at_worker_startup() and initialize_at_worker_startup() and gc.isenabled()
with torch.no_grad(), owned(672, 2016, bias=False) as (layer, inputs):
    with patch.object(K, "_MPS_INLINE_SHAPE_OWNERS", frozenset()):
        expected = bits(layer(inputs))
    before = tuple(bits(value) for value in layer.state_dict().values())
    rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
    selected, results = [], []
    original = K._inline_metal_shape
    def witness(*args):
        kernel = original(*args)
        selected.append((args[-1], kernel is not None))
        return kernel
    class ReaderFixture:
        running = True
        def dispatch(self, request):
            assert request["method"] == "fixture"
            assert gc.isenabled() and not single_launch_allowed()
            policy = layer._native_core_pager.shared_resource_policy
            with policy.active_operation("fixture"), patch.object(K, "_inline_metal_shape", witness):
                gc.collect()
                result = bits(layer(inputs))
                results.append((result, tuple(selected)))
                selected.clear()
                with acceleration_scope(False):
                    results.append((bits(layer(inputs)), tuple(selected)))
                ceiling = gc.get_threshold()
                try:
                    gc.set_threshold(1, ceiling[1], ceiling[2])
                    result = bits(layer(inputs))
                    results.append((result, tuple(selected)))
                finally: gc.set_threshold(*ceiling)
            self.running = False
    read, write = os.pipe()
    try:
        os.write(write, b'{"jsonrpc":"2.0","id":"probe","method":"fixture","params":{}}\\n')
        serve_worker_stdio(ReaderFixture(), ProtocolLineReader(read), lambda *_: None, lambda: None, RuntimeError)
    finally:
        os.close(write)
        for thread in threading.enumerate():
            if thread.name == "omni-stdio-control": thread.join(timeout=2)
        os.close(read)
    assert [output for output, _ in results] == [expected] * 3
    on, off, pressured = (selections for _, selections in results)
    assert [rows for rows, _ in on] == [64] * 31 + [32], on
    assert any(chosen for _, chosen in on), on
    assert off == () and pressured and not any(chosen for _, chosen in pressured), (off, pressured)
    assert tuple(bits(value) for value in layer.state_dict().values()) == before
    assert (bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())) == rng
    assert layer._native_core_pager._owners[layer].pins == 0
'''
        result = subprocess.run([sys.executable, "-B", "-c", program], cwd=root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_audit_registration_refuses_launch_without_delivering_a_probe_event(self):
        root = Path(__file__).resolve().parents[2]
        program = '''
import ctypes, gc, os
from omni_core.standard_metal_decode_boundary import initialize_at_worker_startup, single_launch_allowed

gc.disable()
assert initialize_at_worker_startup() and single_launch_allowed()
seen = []
callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)
@callback_type
def hook(event, args, data):
    seen.append(event)
    return 0
add = ctypes.pythonapi["PySys_AddAuditHook"]
add.argtypes, add.restype = (callback_type, ctypes.c_void_p), ctypes.c_int
assert add(hook, None) == 0
assert not single_launch_allowed()
assert seen == [], seen
os._exit(0)  # The C trampoline must not outlive the Python module.
'''
        result = subprocess.run([sys.executable, "-B", "-c", program], cwd=root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @torch.no_grad()
    def test_simdquad_native_dot_remains_exact_for_already_owned_buffers(self):
        from omni_core import packed_native_kernel as K
        original = K._metal_simdquad_kernel
        for width, rows, select, bias in ((672, 4032, True, False), (1024, 6144, False, False),
                                          (672, 4032, False, True), (768, 2304, False, False)):
            with self.subTest(width=width, rows=rows, bias=bias), owned(width, rows, bias=bias) as (layer, x):
                chosen = []

                def witness(*args):
                    kernel = original(*args)
                    chosen.append(None if kernel is None else kernel.thread_execution_width)
                    return kernel

                layer(x)
                steady = tuple(bits(value) for value in layer.state_dict().values())
                rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
                activity, _scale = M._quantize_activation_int8(x)
                activity = activity.reshape(1, width)
                args = (activity, layer._packed_forward_weight, layer._connection_state, width, rows)
                expected = bits(K.packed_forward_i8(*args, validate_reserved=False))
                with patch.object(K, "_metal_simdquad_kernel", witness):
                    self.assertEqual(bits(K.packed_forward_i8(*args, validate_reserved=False,
                        _grouped_decode=not bias)), expected)
                self.assertEqual(chosen, [32] if select else [])
                self.assertEqual(tuple(bits(value) for value in layer.state_dict().values()), steady)
                self.assertEqual((bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())), rng)
                self.assertEqual(layer._native_core_pager._owners[layer].pins, 0)

    @torch.no_grad()
    def test_simdquad_uses_stock_dispatch_with_replaced_selector_or_unaligned_storage(self):
        from omni_core import metal_packed_i8_matrix as matrix, packed_native_kernel as K
        with owned(672, 4032, bias=False) as (layer, x):
            selector = matrix.maybe_dispatch_matrix_i8
            original = K._metal_simdquad_kernel
            calls, chosen = [], []

            def observe(*args, **kwargs):
                calls.append(args[5])
                return selector(*args, **kwargs)

            def witness(*args):
                result = original(*args)
                chosen.append(result)
                return result

            layer(x)
            activity, _scale = M._quantize_activation_int8(x)
            args = (activity.reshape(1, 672), layer._packed_forward_weight, layer._connection_state, 672, 4032)
            expected = bits(K.packed_forward_i8(*args, validate_reserved=False))
            with patch.object(matrix, "maybe_dispatch_matrix_i8", observe), \
                    patch.object(K, "_metal_simdquad_kernel", witness):
                self.assertEqual(bits(K.packed_forward_i8(*args, validate_reserved=False, _grouped_decode=True)), expected)
            self.assertEqual(calls, [4032])
            self.assertEqual(chosen, [None])
            chosen.clear()
            with patch.dict(K._METAL_SIMDQUAD_VARIANTS, {(672, 4032): "packed_decode_missing_optional_kernel"}), \
                    patch.object(K, "_metal_simdquad_kernel", witness):
                self.assertEqual(bits(K.packed_forward_i8(*args, validate_reserved=False, _grouped_decode=True)), expected)
            self.assertEqual(chosen, [None])
        activity = torch.full((673,), 7, dtype=torch.int8, device="mps")[1:].reshape(1, 672)
        signs = torch.zeros((4032, 168), dtype=torch.uint8, device="mps")
        states = torch.full((4032, 672), 15, dtype=torch.uint8, device="mps")
        expected = bits(K.packed_forward_i8(activity, signs, states, 672, 4032, validate_reserved=False))
        chosen.clear()
        with patch.object(K, "_metal_simdquad_kernel", witness):
            actual = K.packed_forward_i8(activity, signs, states, 672, 4032, validate_reserved=False, _grouped_decode=True)
        self.assertEqual(bits(actual), expected)
        self.assertEqual(chosen, [None])

    def test_b1_preserves_original_late_library_stop(self):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_standard_mps_decode_coalesced import exercise_b1_library_audits; "
            "exercise_b1_library_audits()"], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_live_contact_edit_follows_original_mps_row_boundary(self):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_standard_mps_decode_coalesced import exercise_live_contact_edits_at_library_audits; "
            "exercise_live_contact_edits_at_library_audits()"], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_inline_shape_declines_late_mps_factory_registration(self):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_standard_mps_decode_coalesced import exercise_late_shape_factory_registration; "
            "exercise_late_shape_factory_registration()"], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @torch.no_grad()
    def test_fixed_vocabulary_head_keeps_five_row_tail_and_rng(self):
        for width in (512, 672, 768, 1024, 2048, 4096):
            with self.subTest(width=width), owned(width, 261, bias=False) as (layer, inputs):
                with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
                    literal = bits(layer(inputs))
                weights = tuple(bits(value) for value in (layer._packed_forward_weight, layer._connection_state))
                cpu_rng, mps_rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
                original, returned = M._try_single_launch_metal_decode, []

                def count(*args):
                    raw = original(*args)
                    returned.append(None if raw is None else (tuple(raw.shape), raw.dtype))
                    return raw

                with patch.object(M, "_try_single_launch_metal_decode", count):
                    self.assertEqual(bits(layer(inputs)), literal)
                self.assertEqual(returned, [])
                self.assertEqual(weights, tuple(bits(value) for value in (layer._packed_forward_weight, layer._connection_state)))
                self.assertEqual((cpu_rng, mps_rng), (bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())))

    @torch.no_grad()
    def test_cached_qkv_keeps_exact_split_rotary_and_rng_on_literal_rows(self):
        for width in (256, 384, 512, 672, 768, 1024):
            with self.subTest(width=width), owned(width, width * 3, bias=False) as (layer, inputs):
                # Use the original cached caller and RoPE without constructing a decoder.
                attention = object.__new__(M.CausalSelfAttention)
                torch.nn.Module.__init__(attention)
                attention.n_heads, attention.head_dim = 8, width // 8
                attention.qkv = layer
                attention.rotary = M.RotaryEmbedding(width // 8, 128)
                attention.eval()
                with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
                    expected = tuple(bits(tensor) for tensor in attention._project(inputs, 17))
                tensors = (inputs, layer._packed_forward_weight, layer._connection_state, layer._packed_forward_scale)
                before = tuple(bits(tensor) for tensor in tensors)
                rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
                calls, original = [], M._try_single_launch_metal_decode

                def count(*args):
                    result = original(*args)
                    calls.append(None if result is None else (tuple(result.shape), result.dtype))
                    return result

                with patch.object(M, "_try_single_launch_metal_decode", count):
                    self.assertEqual(tuple(bits(tensor) for tensor in attention._project(inputs, 17)), expected)
                self.assertEqual(calls, [])
                self.assertEqual(before, tuple(bits(tensor) for tensor in tensors))
                self.assertEqual(rng, (bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())))
                self.assertEqual(layer._native_core_pager._owners[layer].pins, 0)

    @torch.no_grad()
    def test_original_qkv_output_observer_stop_releases_owner_pin(self):
        with owned(672, 2016, bias=False) as (layer, inputs):
            pager = layer._native_core_pager
            stop = InterruptedError("original Metal QKV output observer Stop")
            with patch.object(pager, "observe_output", side_effect=stop) as observer, \
                    self.assertRaises(InterruptedError) as caught:
                layer(inputs)
            self.assertIs(caught.exception, stop)
            observer.assert_called_once()
            self.assertEqual(pager._owners[layer].pins, 0)
            with pager.shared_resource_policy.shared_ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_short_prefill_keeps_original_rows_at_all_lengths(self):
        with owned(672, 2016, bias=False) as (layer, single):
            original = M._try_single_launch_metal_decode
            for samples in (2, 3, 4, 7, 8):
                with self.subTest(samples=samples):
                    x = single * torch.arange(1, samples + 1, device="mps").reshape(1, samples, 1)
                    hits = []

                    def witness(*args):
                        result = original(*args)
                        hits.append(None if result is None else tuple(result.shape))
                        return result

                    with patch.object(M, "_METAL_SHORT_PREFILL_GEOMETRIES", frozenset()):
                        literal = bits(layer(x))
                    cpu, mps = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
                    with patch.object(M, "_try_single_launch_metal_decode", witness):
                        self.assertEqual(bits(layer(x)), literal)
                    self.assertEqual(hits, [])
                    self.assertEqual((bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())), (cpu, mps))

    def test_short_prefill_preserves_real_library_audit_stop(self):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_standard_mps_decode_coalesced import exercise_short_prefill_library_audits; "
            "exercise_short_prefill_library_audits()"], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sparse_decode_preserves_library_audit_and_contact_admission_order(self):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_standard_mps_decode_coalesced import exercise_sparse_decode_library_audits; "
            "exercise_sparse_decode_library_audits()"], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @torch.no_grad()
    def test_sparse_decode_keeps_literal_weight_and_bias(self):
        for columns, rows, contacts, bias, grouped in (
                (672, 2016, (63, 64, 640, 661, 1664, 2015), False,
                 [(128, 640), (704, 1664), (1728, 1984)]),
                (512, 3072, (1, 32, 512, 960, 2400, 3071), True,
                 [(64, 512), (576, 960), (1024, 2368), (2432, 3008)]),
                (672, 2016, tuple(range(0, 2016, 64)), False, [])):
            with self.subTest(columns=columns, dense=not grouped), owned(columns, rows, bias=bias) as (layer, x):
                for i, row in enumerate(contacts):
                    layer.add_parallel_connection_(row, columns - 1 - i, sign=i % 3 - 1, strength=1 + i % 16)
                if bias:
                    layer.add_parallel_connection_(0, rows - 1, sign=-1, strength=8, bias=True)
                with patch.object(M, "_METAL_SPARSE_DECODE_GEOMETRIES", frozenset()):
                    expected = bits(layer(x))
                def state():
                    return tuple((key, bits(value)) for key, value in sorted(layer.state_dict().items()))
                learned = state()
                rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
                hits, project = [], M._try_clean_metal_weight_run

                def witness(*args):
                    result = project(*args)
                    if result is not None:
                        hits.append((args[-1], result[0]))
                    return result

                with patch.object(M, "_try_clean_metal_weight_run", witness):
                    self.assertEqual(bits(layer(x)), expected)
                self.assertEqual(hits, [])
                self.assertEqual(state(), learned)
                self.assertEqual((bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())), rng)

    @torch.no_grad()
    def test_sparse_decode_keeps_literal_selector_boundaries_when_observed(self):
        from omni_core import metal_packed_i8_matrix as matrix
        with owned(672, 2016, bias=False) as (layer, x):
            for row in (63, 640, 1664):
                layer.add_parallel_connection_(row, 19, sign=1, strength=15)
            with patch.object(M, "_METAL_SPARSE_DECODE_GEOMETRIES", frozenset()):
                expected = bits(layer(x))
            original, calls = matrix.maybe_dispatch_matrix_i8, []

            def observed(output, activity, signs, strengths, width, rows, **kwargs):
                calls.append(rows)
                return original(output, activity, signs, strengths, width, rows, **kwargs)

            with patch.object(matrix, "maybe_dispatch_matrix_i8", observed):
                self.assertEqual(bits(layer(x)), expected)
            self.assertEqual(calls, [64] * 31 + [32])

    @torch.no_grad()
    def test_short_prefill_retains_literal_dispatch_with_replaced_matrix_selector(self):
        from omni_core import metal_packed_i8_matrix as matrix
        with owned(256, 768, bias=False) as (layer, single):
            x = torch.cat((single, -single), dim=1)
            with patch.object(M, "_METAL_SHORT_PREFILL_GEOMETRIES", frozenset()):
                literal = bits(layer(x))
            original, calls = matrix.maybe_dispatch_matrix_i8, []

            def observe(output, activity, signs, strengths, width, rows, **kwargs):
                calls.append(rows)
                return original(output, activity, signs, strengths, width, rows, **kwargs)

            with patch.object(matrix, "maybe_dispatch_matrix_i8", observe):
                self.assertEqual(bits(layer(x)), literal)
            self.assertEqual(calls, [64] * 12)

    @torch.no_grad()
    def test_original_feed_forward_keeps_both_projections_and_rounding(self):
        width = 672
        with owned_feed_forward(width) as (component, inputs, pager, ledger):
            outputs, original = [], M._try_single_launch_metal_decode

            def witness(activity, packed, states, owner, columns, rows):
                result = original(activity, packed, states, owner, columns, rows)
                outputs.append((owner, None if result is None else (tuple(result.shape), result.dtype)))
                return result

            def packed_state():
                return tuple(bits(tensor) for layer in (component.up, component.down)
                             for tensor in (layer._packed_forward_weight, layer._connection_state,
                                            layer._packed_forward_scale))

            # Long/B8 prefill keeps the previous row dispatch and matrix
            # selection; the separately qualified short lengths are tested above.
            longer = inputs.repeat(1, 8, 1)
            with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
                expected, prefill = bits(component(inputs)), bits(component(longer))
            state = packed_state()
            rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
            with patch.object(M, "_try_single_launch_metal_decode", witness):
                self.assertEqual(bits(component(inputs)), expected)
                self.assertEqual(bits(component(longer)), prefill)
            self.assertEqual(outputs, [])
            self.assertEqual(packed_state(), state)
            self.assertEqual((bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())), rng)
            self.assertEqual((pager._owners[component.up].pins, pager._owners[component.down].pins), (0, 0))

            stop, observed = InterruptedError("original feed-forward down observer Stop"), []
            update = pager.observe_output
            def refuse_down(owner, *args, **kwargs):
                observed.append(owner)
                if owner is component.down:
                    raise stop
                return update(owner, *args, **kwargs)
            with patch.object(pager, "observe_output", refuse_down), self.assertRaises(InterruptedError) as failure:
                component(inputs)
            self.assertIs(failure.exception, stop)
            self.assertEqual(observed, [component.up, component.down])
            self.assertEqual((pager._owners[component.up].pins, pager._owners[component.down].pins), (0, 0))
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_owner_bits_keep_literal_rows(self):
        with owned(4096, 256) as (layer, inputs):
            with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
                baseline = bits(layer(inputs))
            before = bits(inputs), bits(layer._packed_forward_weight), bits(layer._connection_state), bits(torch.get_rng_state())
            original, results = M._try_single_launch_metal_decode, []

            def approach(*args):
                result = original(*args)
                results.append(None if result is None else tuple(result.shape))
                return result

            with patch.object(M, "_try_single_launch_metal_decode", approach):
                self.assertEqual(bits(layer(inputs)), baseline)
            self.assertEqual(results, [])
            self.assertEqual(before, (bits(inputs), bits(layer._packed_forward_weight),
                bits(layer._connection_state), bits(torch.get_rng_state())))

    @torch.no_grad()
    def test_bias_only_and_mixed_contacts_use_literal(self):
        original = M._try_single_launch_metal_decode
        for has_weight in (False, True):
            with self.subTest(has_weight=has_weight), owned(672, 2016, bias=True, contacts=has_weight) as (layer, x):
                layer.add_parallel_connection_(0, 0, sign=1, strength=5, bias=True)
                layer.add_parallel_connection_(0, 2015, sign=-1, strength=8, bias=True)
                with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
                    expected = bits(layer(x))
                def state(): return tuple((key, bits(value)) for key, value in sorted(layer.state_dict().items()))
                learned = state()
                rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
                seen = []

                def witness(*args):
                    value = original(*args)
                    seen.append(None if value is None else (tuple(value.shape), value.dtype))
                    return value

                with patch.object(M, "_try_single_launch_metal_decode", witness):
                    self.assertEqual(bits(layer(x)), expected)
                self.assertEqual(seen, [])
                self.assertEqual(learned, state())
                self.assertEqual(rng, (bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())))

    @torch.no_grad()
    def test_bias_only_metal_decode_keeps_original_contact_admission_stop(self):
        with owned(384, 1152, bias=True) as (layer, x):
            layer.add_parallel_connection_(0, 0, sign=1, strength=5, bias=True)
            pager = layer._native_core_pager
            policy = pager.shared_resource_policy
            stop = InterruptedError("original bias contact cursor admission Stop")
            reserve, projected = policy.reserve_ram, []
            original = M._try_single_launch_metal_decode

            def count(*args):
                output = original(*args)
                projected.append(None if output is None else tuple(output.shape))
                return output

            def deny(amount, purpose="native RAM allocation", **kwargs):
                if purpose == "ordered contact page cursors":
                    raise stop
                return reserve(amount, purpose, **kwargs)

            with patch.object(M, "_try_single_launch_metal_decode", count), patch.object(policy, "reserve_ram", deny):
                with self.assertRaises(InterruptedError) as failure:
                    layer(x)
            self.assertIs(failure.exception, stop)
            self.assertEqual(projected, [])
            self.assertEqual(pager._owners[layer].pins, 0)
            with policy.shared_ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_parallel_contacts_and_profile_observer_keep_literal(self):
        for contact in (False, True):
            with owned(768, 256, contacts=contact) as (layer, inputs):
                with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
                    baseline = bits(layer(inputs))
                original, results = M._try_single_launch_metal_decode, []

                def approach(*args):
                    result = original(*args)
                    results.append(result is None)
                    return result

                with patch.object(M, "_try_single_launch_metal_decode", approach):
                    if not contact:
                        prior = sys.getprofile()
                        try:
                            sys.setprofile(lambda *_: None)
                            self.assertEqual(bits(layer(inputs)), baseline)
                        finally:
                            sys.setprofile(prior)
                    else:
                        self.assertEqual(bits(layer(inputs)), baseline)
                self.assertEqual(results, [])

    @torch.no_grad()
    def test_unmeasured_shape_and_prefill_keep_literal(self):
        for width, rows, samples in ((4096, 64, 1), (768, 256, 4), (512, 1536, 4)):
            with owned(width, rows) as (layer, inputs):
                inputs = inputs.repeat(1, samples, 1)
                with patch.object(M, "_METAL_DECODE_GEOMETRIES", frozenset()):
                    baseline = bits(layer(inputs))
                with patch.object(M, "_try_single_launch_metal_decode", side_effect=AssertionError("unexpected decode route")):
                    self.assertEqual(bits(layer(inputs)), baseline)

    @torch.no_grad()
    def test_replaced_mps_factory_preserves_original_stop(self):
        for width, rows in ((768, 261), (672, 2016), (672, 4032)):
            with self.subTest(width=width, rows=rows), owned(width, rows, bias=False) as (layer, inputs):
                bits(layer(inputs))
                stopped = InterruptedError("original shape factory stopped")
                factory_calls = []

                def refuse(*_args, **_kwargs):
                    factory_calls.append(True)
                    raise stopped

                library = torch.library.Library("aten", "IMPL", "MPS")
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="Warning only once for all operators.*", category=UserWarning)
                        library.impl("lift_fresh", refuse)
                    self.assertFalse(M._metal_decode_dispatch_is_stock())
                    with self.assertRaises(InterruptedError) as caught:
                        layer(inputs)
                    self.assertIs(caught.exception, stopped)
                    self.assertEqual(factory_calls, [True])
                finally:
                    library._destroy()

    @torch.no_grad()
    def test_inline_shape_reuses_the_original_per_row_mps_ffn_dispatch(self):
        from omni_core import packed_native_kernel as native
        for width in (256, 672, 1024):
            with self.subTest(width=width), owned_feed_forward(width) as (component, inputs, *_):
                with patch.object(native, "_MPS_INLINE_SHAPE_OWNERS", frozenset()):
                    expected = bits(component(inputs))
                selected = []
                select = native._inline_metal_shape

                def witness(*args):
                    kernel = select(*args)
                    selected.append(kernel is not None)
                    return kernel

                cpu_rng, mps_rng = bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())
                with patch.object(native, "_inline_metal_shape", witness):
                    self.assertEqual(bits(component(inputs)), expected)
                self.assertEqual(len(selected), (7 * width + 63) // 64)
                self.assertEqual(sum(selected), 7 * width // 64)
                self.assertEqual((cpu_rng, mps_rng), (bits(torch.get_rng_state()), bits(torch.mps.get_rng_state())))
