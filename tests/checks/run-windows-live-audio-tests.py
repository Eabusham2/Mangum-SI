"""Required, bounded Win32 codec/pipe check, without a brain or a microphone."""
from __future__ import annotations

import faulthandler
import os
import sys
import sysconfig
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CASE = "tests.engine.test_native_live_audio.LiveAudioCases."
TESTS = (
    CASE + "test_active_windows_and_posix_real_webm_is_whole_bounded_and_uses_only_the_leased_codec",
    CASE + "test_active_windows_retires_a_child_that_stalls_both_pipes_at_deadline",
    CASE + "test_active_windows_rejects_a_child_closing_input_before_full_clip",
)


def main():
    if sys.platform != "win32" or os.name != "nt" or sys.implementation.name != "cpython":
        print("This gate requires CPython on Windows; POSIX simulations do not count.", file=sys.stderr)
        return 1
    if len(sys.argv) != 1:
        print("This gate runs a fixed test selection and accepts no arguments.", file=sys.stderr)
        return 1
    sys.path[:0] = [str(ROOT), str(ROOT / "engine")]
    print(f"Checking real Win32 encoded audio via {sysconfig.get_platform()} CPython.", flush=True)
    # If a regression wedges a synchronous Win32 call past its deadline,
    # fail this isolated runner instead of allowing it to hang the job.
    faulthandler.dump_traceback_later(40, exit=True)
    try:
        suite = unittest.defaultTestLoader.loadTestsFromNames(TESTS)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    finally:
        faulthandler.cancel_dump_traceback_later()
    if result.testsRun != len(TESTS) or result.skipped:
        print("All Win32 encoded-audio cases must run without skips.", file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
