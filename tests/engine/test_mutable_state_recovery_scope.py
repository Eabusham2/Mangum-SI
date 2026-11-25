"""Existing Store/SQLite recovery with inert tensor records; no brain or model."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import offload


class MutableStateRecoveryScopeTests(unittest.TestCase):
    def test_stop_in_active_role_read_does_not_restart_or_republish_recovery(self):
        with tempfile.TemporaryDirectory(prefix="omni-mss-recovery-scope-") as directory:
            root = Path(directory)
            policy = offload.ResourcePolicy(root)
            store = offload.MutableStateStore(root / "state", "inert-copy", policy)
            replay = offload.DurableReplayBuffer(root / "replay.sqlite3", policy)
            target = root / "engine"
            cursor = store.stage_generation(core={"core": torch.arange(23, dtype=torch.uint8)},
                plasticity={"control": torch.arange(13, dtype=torch.int32)},
                optimizer_state={"retained": torch.tensor([8, 9])}, replay=replay, metadata={})
            store.publish(cursor)
            manifest = (store.path / "manifest.json").read_bytes()
            stop = InterruptedError("Stop while verifying the active generation's original role")
            sha256, attempts = offload._file_sha256, []

            def observe(path):
                if path.parent == store.path / "blobs":
                    attempts.append(path)
                    if len(attempts) == 1:
                        raise stop
                return sha256(path)

            try:
                with patch.object(offload, "_file_sha256", observe), \
                        patch.object(store, "publish", wraps=store.publish) as publish:
                    with self.assertRaises(InterruptedError) as caught:
                        store.recover(cursor, target, replay)
                self.assertIs(caught.exception, stop)
                self.assertEqual(len(attempts), 1)
                publish.assert_not_called()
                self.assertFalse(target.exists())
                self.assertEqual((store.path / "manifest.json").read_bytes(), manifest)
                result = store.recover(cursor, target, replay)
                self.assertTrue(torch.equal(result["optimizerState"]["retained"], torch.tensor([8, 9])))
            finally:
                stop.__traceback__ = None


if __name__ == "__main__":
    unittest.main()
