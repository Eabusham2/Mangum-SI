"""Host evidence fixtures. No hardware, compiler, installed worker or brain."""
import ctypes
from hashlib import sha256
from pathlib import Path
import runpy
import struct
import unittest

PROBE = Path(__file__).resolve().parents[2] / "engine/windows_arm64_installed_cuda_probe.py"


class Clock:
    def __init__(self):
        self.now = 0

    def read(self):
        return self.now

    def operation(self, duration, output):
        def run():
            self.now += duration
            return output
        return run


class WindowsCudaProbeCases(unittest.TestCase):
    def test_synthetic_fixture_fits_the_installed_direct_kernel_abi_without_a_brain(self):
        from omni_core.mini_cuda_packed_runtime import _activity_allocation
        probe = runpy.run_path(str(PROBE))
        projection, rows, activity = probe["_fixture"]()
        envelope = _activity_allocation(projection, activity)
        self.assertEqual(envelope.input_elements, 16 * 768)
        self.assertEqual(envelope.output_elements, 16 * 512)
        self.assertLess(envelope.device_tensor_bytes + 7, 8 * 1024 * 1024)
        self.assertEqual(len(projection.forward(rows[0])), 512)

    def test_interleaved_pairs_require_bit_exact_measured_cuda_and_faster_median(self):
        measure = runpy.run_path(str(PROBE))["measure_exact_projection"]
        clock, values = Clock(), struct.pack("<2d", 1.5, -0.0)
        result = measure(clock.operation(4_000_000, values), clock.operation(2_000_000, values),
            cpu_bytes=bytes, cuda_bytes=bytes, clock=clock.read)
        self.assertEqual(result, {"cpuOutputSha256": sha256(values).hexdigest(), "cudaOutputSha256": sha256(values).hexdigest(),
            "cpuMedianMs": 4.0, "cudaMedianMs": 2.0, "samples": 5, "fallbackObserved": False})
        for duration, output, error in (
                (2_000_000, struct.pack("<2d", 1.5, 0.0), "bit-exact"),
                (4_000_000, values, "faster"), (5_000_000, values, "faster"),
                (2_000_000, None, "fallback")):
            with self.subTest(duration=duration, error=error), self.assertRaisesRegex(ValueError, error):
                measure(clock.operation(4_000_000, values), clock.operation(duration, output),
                    cpu_bytes=bytes, cuda_bytes=bytes, clock=clock.read)

    def test_private_gpu_window_retires_exact_owner_even_when_open_or_use_refuses(self):
        probe = runpy.run_path(str(PROBE))
        window, unretired = probe["direct_probe_window"], probe["CudaProbeRetirementUnknown"]
        for open_code, close_code in ((0, 0), (1, 0), (0, 3)):
            events = []
            def start(index, _uuid, capacity, out):
                events.append((index, capacity))
                ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p)).contents.value = 123
                return open_code
            def retire(handle):
                events.append(("close", handle.value))
                return close_code
            api = {"open_unified": start, "close": retire}
            with self.subTest(open_code=open_code, close_code=close_code):
                expected = unretired if close_code else ValueError
                with self.assertRaises(expected):
                    with window(api, 0, b"\x01" * 16, 8192) as handle:
                        self.assertEqual(handle.value, 123)
                        raise ValueError("fixture refused after entry")
                self.assertEqual(events, [(0, 8192), ("close", 123)])
