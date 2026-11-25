"""Real interpreter callbacks around tiny CPU/storage/Pillow components only."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import torch
from PIL import Image

C = importlib.import_module('tests.engine.test_bounded_tensor_cpu_copy')
V = importlib.import_module('tests.engine.test_video_frame_preparation')
S = importlib.import_module('tests.engine.test_standard_measured_projection')
P = importlib.import_module(S.PACKAGE + '.cooperative_projection')
Q = importlib.import_module(S.PACKAGE + '.measured_cooperative_search')


@contextmanager
def hooks(kind, callback):
    if kind == 'profile':
        previous = sys.getprofile()
        try: sys.setprofile(callback); yield
        finally: sys.setprofile(previous)
    elif kind == 'trace':
        previous = sys.gettrace()
        try: sys.settrace(callback); yield
        finally: sys.settrace(previous)
    elif kind == 'future-profile':
        previous = threading.getprofile()
        try: threading.setprofile(callback); yield
        finally: threading.setprofile(previous)
    else:
        previous = threading.gettrace()
        try: threading.settrace(callback); yield
        finally: threading.settrace(previous)


@contextmanager
def monitor(codes, event, callback):
    m = sys.monitoring
    slot = next((value for value in range(5, -1, -1) if m.get_tool(value) is None), None)
    if slot is None: raise unittest.SkipTest('all interpreter monitoring slots in use')
    previous_global = m.get_events(slot)
    previous_local = tuple((code, m.get_local_events(slot, code)) for code in codes)
    m.use_tool_id(slot, 'Omni primitive observer component')
    previous_callback = m.register_callback(slot, event, callback)
    try: yield m, slot
    finally:
        if m.get_tool(slot) is None: m.use_tool_id(slot, 'Omni primitive observer cleanup')
        m.set_events(slot, previous_global)
        for code, mask in previous_local: m.set_local_events(slot, code, mask)
        m.register_callback(slot, event, previous_callback)
        m.free_tool_id(slot)


def frame_for(code):
    frame = sys._getframe(1)
    try:
        while frame is not None:
            if frame.f_code is code: return frame
            frame = frame.f_back
    finally:
        del frame


class CopyObserverCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='omni-copy-observer-')
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/'input.safetensors'
        self.payload = ((torch.arange(196624, dtype=torch.int64)*37)%256).to(torch.uint8)
        C.M.atomic_save_tensors_bounded(self.path, {'x': self.payload}, chunk_bytes=65536)
        self.reader = C.M.BoundedTensorFile(self.path, chunk_bytes=65536)
        self.source_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def checked_copy(self, operation):
        target, events = torch.empty_like(self.payload), []
        rng = torch.get_rng_state()
        operation(target, lambda name, start, count: events.append((name, start, count, target._version)))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual([item[1] for item in events], [0, 65536, 131072, 196608])
        self.assertEqual([item[3] for item in events], [1, 2, 3, 4])
        self.assertEqual(self.source_hash, hashlib.sha256(self.path.read_bytes()).hexdigest())
        return target

    def test_profile_and_trace_preserve_effectful_ordinary_frombuffer_calls(self):
        codes = (C.M.BoundedTensorFile.copy_into.__wrapped__.__code__,)
        for kind in ('profile', 'trace'):
            visits = []
            def observe(frame, event, value):
                if any(frame.f_code is code for code in codes):
                    if kind == 'profile' and event == 'c_call' and value is torch.frombuffer:
                        frame.f_locals['scratch'][0] = 149
                        visits.append(frame.f_locals['start'])
                    elif kind == 'trace' and event == 'line':
                        import linecache
                        if 'source = torch.frombuffer(' in linecache.getline(frame.f_code.co_filename, frame.f_lineno):
                            frame.f_locals['scratch'][0] = 149
                            visits.append(frame.f_locals['start'])
                return observe
            with hooks(kind, observe):
                actual = self.checked_copy(lambda target, callback: self.reader.copy_into('x', target, on_chunk=callback))
            self.assertEqual(visits, [0, 65536, 131072, 196608], kind)
            expected = self.payload.clone()
            expected[::65536] = 149
            self.assertTrue(torch.equal(actual, expected), kind)

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_global_and_freed_local_call_callbacks_remain_effectful_on_the_ordinary_loop(self):
        code = C.M.BoundedTensorFile.copy_into.__wrapped__.__code__
        visits = []
        def callback(_code, _offset, function, _argument):
            if function is torch.frombuffer:
                frame = frame_for(code)
                try:
                    frame.f_locals['scratch'][0] = 151
                    visits.append(frame.f_locals['start'])
                finally: del frame
        for freed_local in (False, True):
            visits.clear()
            with monitor((code,), sys.monitoring.events.CALL, callback) as (m, slot):
                if freed_local:
                    m.set_local_events(slot, code, m.events.CALL)
                    m.free_tool_id(slot)
                    self.assertIsNone(m.get_tool(slot))
                else: m.set_events(slot, m.events.CALL)
                actual = self.checked_copy(lambda target, seen: self.reader.copy_into('x', target, on_chunk=seen))
            expected = self.payload.clone(); expected[::65536] = 151
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(visits, [0, 65536, 131072, 196608])

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_on_chunk_can_install_local_observer_without_replaying_completed_bytes(self):
        code = C.M.BoundedTensorFile.copy_into.__wrapped__.__code__
        visits, stages = [], []
        def callback(_code, _offset, function, _argument):
            if function is torch.frombuffer:
                frame = frame_for(code)
                try:
                    frame.f_locals['scratch'][0] = 153
                    visits.append(frame.f_locals['start'])
                finally: del frame
        with monitor((code,), sys.monitoring.events.CALL, callback) as (m, slot):
            def on_chunk(_name, start, _count):
                stages.append(start)
                if start == 0: m.set_local_events(slot, code, m.events.CALL)
            target = torch.empty_like(self.payload)
            self.reader.copy_into('x', target, on_chunk=on_chunk)
        expected = self.payload.clone(); expected[65536::65536] = 153
        self.assertTrue(torch.equal(target, expected))
        self.assertEqual(stages, [0, 65536, 131072, 196608])
        self.assertEqual(visits, [65536, 131072, 196608])
        self.assertEqual(target._version, 4)


class VideoObserverCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='omni-video-observer-')
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/'video.png'
        V.animation(self.path, count=12)

    def serial(self):
        with Image.open(self.path) as opened:
            return list(V.M.pillow_video_windows(opened, side=64, frames_per_window=4))

    def test_current_and_future_profile_trace_keep_all_frames_on_caller(self):
        expected = self.serial()
        for kind in ('profile', 'trace', 'future-profile', 'future-trace'):
            policy, calls = V.Policy(), []
            def callback(frame, event, _argument):
                if event == 'call' and frame.f_code is V.M._normalize_frame.__code__:
                    calls.append(threading.get_ident())
                return callback
            with hooks(kind, callback), Image.open(self.path) as opened, \
                    patch.object(V.M, '_MIN_FRAME_PREPARATION_NS', 0), \
                    patch.object(V.M, 'ThreadPoolExecutor', side_effect=AssertionError('observed video stays serial')):
                actual = list(V.M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy))
            V.VideoPreparationCases.assert_windows(self, actual, expected)
            self.assertEqual(policy.leases, [], kind)
            if not kind.startswith('future-'):
                self.assertEqual(calls, [threading.get_ident()]*12, kind)

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_freed_local_serial_normalizer_events_cannot_be_skipped_by_workers(self):
        expected, calls, code, policy = self.serial(), [], V.M._normalize_frame.__code__, V.Policy()
        with monitor((code,), sys.monitoring.events.PY_START,
                lambda *_args: calls.append(threading.get_ident())) as (m, slot):
            m.set_local_events(slot, code, m.events.PY_START)
            m.free_tool_id(slot)
            with Image.open(self.path) as opened, patch.object(V.M, '_MIN_FRAME_PREPARATION_NS', 0), \
                    patch.object(V.M, 'ThreadPoolExecutor', side_effect=AssertionError('freed LOCAL is still observed')):
                actual = list(V.M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy))
        V.VideoPreparationCases.assert_windows(self, actual, expected)
        self.assertEqual(calls, [threading.get_ident()]*12)
        self.assertEqual(policy.leases, [])

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_original_thread_and_pillow_encoder_local_wrappers_keep_serial_work(self):
        expected = self.serial()
        for code in (threading.Thread.run.__code__, V.M._video_futures_base.Future.result.__code__,
                Image._getencoder.__code__):
            policy, calls = V.Policy(), []
            with monitor((code,), sys.monitoring.events.PY_START,
                    lambda *_args: calls.append(threading.get_ident())) as (m, slot):
                m.set_local_events(slot, code, m.events.PY_START); m.free_tool_id(slot)
                with Image.open(self.path) as opened, patch.object(V.M, '_MIN_FRAME_PREPARATION_NS', 0):
                    actual = list(V.M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy))
            V.VideoPreparationCases.assert_windows(self, actual, expected)
            self.assertEqual(policy.leases, [])
            self.assertEqual(calls, [threading.get_ident()]*12
                if code is Image._getencoder.__code__ else [])

    def test_hooks_between_windows_decline_then_clear_can_resume_without_replay(self):
        expected, policy, pools = self.serial(), V.Policy(), []
        class ObservedPool(V.M.ThreadPoolExecutor):
            def __init__(pool, *args, **keywords):
                super().__init__(*args, **keywords); pools.append(pool)
        with Image.open(self.path) as opened, patch.object(V.M, '_MIN_FRAME_PREPARATION_NS', 0), \
                patch.object(V.M, 'ThreadPoolExecutor', ObservedPool):
            iterator = V.M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy)
            actual = [next(iterator)]
            with hooks('future-profile', lambda *_args: None): actual.append(next(iterator))
            self.assertEqual(pools, []); self.assertEqual(policy.leases, [])
            actual.append(next(iterator)); iterator.close()
        V.VideoPreparationCases.assert_windows(self, actual, expected)
        self.assertEqual(len(pools), 1)
        self.assertEqual(policy.live, 0)

    def test_future_hook_installed_during_admission_prevents_submission_without_replay(self):
        expected, policy = self.serial(), V.Policy()
        reserve, previous = policy.reserve_ram, threading.getprofile()
        def changed(amount, label):
            lease = reserve(amount, label)
            threading.setprofile(lambda *_args: None)
            return lease
        policy.reserve_ram = changed
        try:
            with Image.open(self.path) as opened, patch.object(V.M, '_MIN_FRAME_PREPARATION_NS', 0), \
                    patch.object(V.M, 'ThreadPoolExecutor', side_effect=AssertionError('late future hook cannot enter workers')):
                actual = list(V.M.pillow_video_windows(opened, side=64, frames_per_window=4, policy=policy))
        finally: threading.setprofile(previous)
        V.VideoPreparationCases.assert_windows(self, actual, expected)
        self.assertEqual(len(policy.leases), 1)
        self.assertEqual(policy.live, 0)


class CpuRowObserverCases(unittest.TestCase):
    def setUp(self):
        self.function = S.N.packed_forward_i8
        self.activity = ((torch.arange(16*4099).reshape(16,4099)*31%256)-128).to(torch.int8)
        self.signs = torch.full((129,1025), 0x64, dtype=torch.uint8)
        self.states = (torch.arange(129*4099).reshape(129,4099)*11%256).to(torch.uint8)
        self.args = self.activity, self.signs, self.states, 4099, 129
        self.contract = P.cpu_row_contract(self.function, *self.args)
        if self.contract is None: self.skipTest('actual sealed CPU row kernel/thread allowance unavailable')

    def controller(self):
        policy, _owner = S.policy_fixture()
        policy.device_resources.settings['allocations'] = []
        policy.device_resources.topology.return_value = {'devices': []}
        class Held(S.Lease):
            def __init__(lease): lease.closed = False
            def release(lease): lease.closed = True
            def __exit__(lease, *_): lease.release()
        policy.reserve_ram = lambda *_args: Held()
        controller = P._Controller(policy)
        controller._dispatch_binding = controller._identity(policy.device_resources)[0]
        self.addCleanup(controller.close)
        return controller

    def test_current_and_future_profile_trace_decline_new_row_workers(self):
        for kind in ('profile', 'trace', 'future-profile', 'future-trace'):
            with hooks(kind, lambda *_args: None):
                self.assertIsNone(P.cpu_row_contract(self.function, *self.args), kind)
        self.assertIsNotNone(P.cpu_row_contract(self.function, *self.args))

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_global_monitor_and_unknown_local_query_decline_worker_seams_without_raw_copy_route(self):
        with monitor((), sys.monitoring.events.CALL, lambda *_args: None) as (m, slot):
            m.set_events(slot, m.events.CALL)
            self.assertFalse(hasattr(C.M, '_ordinary_cpu_chunk_copy'))
            self.assertFalse(V.M._video_python_callbacks_clear())
            self.assertIsNone(P.cpu_row_contract(self.function, *self.args))
        with patch.object(sys.monitoring, 'get_local_events', lambda *_args: 0):
            self.assertFalse(hasattr(C.M, '_ordinary_cpu_chunk_copy'))
            self.assertFalse(V.M._video_python_callbacks_clear())
            self.assertIsNone(P.cpu_row_contract(self.function, *self.args))
        self.assertFalse(hasattr(C.M, '_ordinary_cpu_chunk_copy'))
        self.assertTrue(V.M._video_python_callbacks_clear())
        self.assertIsNotNone(P.cpu_row_contract(self.function, *self.args))

    def test_active_profile_retires_warm_pool_before_jobs_and_ordinary_runs_once(self):
        controller = self.controller()
        plan = (('cpu',0,64), ('cpu',64,129))
        expected = controller._run(plan, 'rows', self.function, *self.args, lambda: False, cpu_contract=self.contract)
        lease, executor, calls = controller._executor_lease, controller.executor, []
        def callback(frame, event, _argument):
            if event == 'call' and frame.f_code is self.function.__code__: calls.append(1)
        with hooks('profile', callback), patch.object(executor, 'submit', side_effect=AssertionError('no private jobs')):
            with self.assertRaises(Q.CandidateUnavailable):
                controller._run(plan, 'rows', self.function, *self.args, lambda: False, cpu_contract=self.contract)
            actual = self.function(*self.args, validate_reserved=False)
        self.assertEqual(calls, [1])
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(lease.closed)
        self.assertIsNone(controller.executor)
        self.assertIsNone(controller._executor_lease)

    def test_future_hook_installed_during_pool_admission_retires_before_jobs(self):
        controller, previous = self.controller(), threading.getprofile()
        reserve, created = controller.policy.reserve_ram, []
        def changed(amount, label):
            lease = reserve(amount, label); created.append(lease)
            if label == 'Standard CPU row worker stacks': threading.setprofile(lambda *_args: None)
            return lease
        controller.policy.reserve_ram = changed
        try:
            with self.assertRaises(Q.CandidateUnavailable):
                controller._run((('cpu',0,64),('cpu',64,129)), 'rows', self.function,
                    *self.args, lambda: False, cpu_contract=self.contract)
        finally: threading.setprofile(previous)
        self.assertTrue(created)
        self.assertTrue(all(lease.closed for lease in created))
        self.assertIsNone(controller.executor)
        self.assertIsNone(controller._executor_lease)

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_freed_local_nested_worker_code_declines_and_retires_existing_pool(self):
        controller = self.controller()
        plan = (('cpu',0,64), ('cpu',64,129))
        controller._run(plan, 'rows', self.function, *self.args, lambda: False, cpu_contract=self.contract)
        lease, calls = controller._executor_lease, []
        code = next(code for code in P._Controller._dispatch_owned.__code__.co_consts
                    if type(code) is types.CodeType and code.co_name == 'task')
        with monitor((code,), sys.monitoring.events.PY_START, lambda *_args: calls.append(1)) as (m, slot):
            m.set_local_events(slot, code, m.events.PY_START); m.free_tool_id(slot)
            self.assertIsNone(P.cpu_row_contract(self.function, *self.args))
            with self.assertRaises(Q.CandidateUnavailable):
                controller._run(plan, 'rows', self.function, *self.args, lambda: False, cpu_contract=self.contract)
        self.assertEqual(calls, [])
        self.assertTrue(lease.closed)
        self.assertIsNone(controller.executor)

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_original_grad_wrapper_local_events_cannot_enter_private_workers(self):
        controller = self.controller()
        plan = (('cpu',0,64),('cpu',64,129))
        expected = controller._run(plan, 'rows', self.function, *self.args, lambda: False, cpu_contract=self.contract)
        for code in (torch.set_grad_enabled.__init__.__code__, P._cpu_row_futures_base.Future.result.__code__):
            calls = []
            with monitor((code,), sys.monitoring.events.PY_START, lambda *_args: calls.append(1)) as (m, slot):
                m.set_local_events(slot, code, m.events.PY_START); m.free_tool_id(slot)
                self.assertIsNone(P.cpu_row_contract(self.function, *self.args))
                with self.assertRaises(Q.CandidateUnavailable):
                    controller._run(plan, 'rows', self.function, *self.args, lambda: False, cpu_contract=self.contract)
                actual = self.function(*self.args, validate_reserved=False)
            self.assertEqual(calls, [])
            self.assertTrue(torch.equal(actual, expected))
            self.assertIsNone(controller.executor)

    @unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires official PEP669')
    def test_equal_but_distinct_live_caller_code_keeps_its_local_event_mask(self):
        function, arguments = self.function, self.args
        def route(): return P.cpu_row_contract(function, *arguments)
        clone = types.FunctionType(route.__code__.replace(), route.__globals__, closure=route.__closure__)
        self.assertEqual(clone.__code__, route.__code__)
        self.assertIsNot(clone.__code__, route.__code__)
        with monitor((clone.__code__,), sys.monitoring.events.LINE, lambda *_args: None) as (m, slot):
            m.set_local_events(slot, clone.__code__, m.events.LINE)
            self.assertIsNotNone(route())
            self.assertIsNone(clone())


if __name__ == '__main__': unittest.main()
