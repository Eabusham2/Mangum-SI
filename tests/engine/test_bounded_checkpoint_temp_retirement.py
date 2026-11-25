"""Real file and spill-lease retirement for the ordinary tensor writer."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import bounded_tensor_io as writer
from omni_core.shared_resource_ledger import SharedResourceLedger


class BoundedCheckpointTempCases(unittest.TestCase):
    def test_renamed_temporary_cannot_publish_the_replacement_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "backup.safetensors"
            target.write_bytes(b"prior exact checkpoint")
            original, names = tempfile.mkstemp, []
            moved = root / "moved-original"

            def create(*args, **kwargs):
                fd, name = original(*args, **kwargs)
                names.append(Path(name))
                return fd, name

            def replacement_after_actual_write(_tensor, _start, _count):
                names[0].rename(moved)
                names[0].write_bytes(b"unrelated bytes")

            with patch.object(writer.tempfile, "mkstemp", create), \
                    self.assertRaisesRegex(ValueError, "temporary no longer names its created file"):
                writer.atomic_save_tensors_bounded(target, {"sample": torch.ones(8, dtype=torch.uint8)},
                    chunk_bytes=8, on_chunk=replacement_after_actual_write)
            self.assertEqual(target.read_bytes(), b"prior exact checkpoint")
            self.assertEqual(names[0].read_bytes(), b"unrelated bytes")
            self.assertTrue(moved.is_file())

    def test_bind_or_fdopen_refusal_retires_the_real_temporary_not_the_target(self):
        for fault in ("bind", "fdopen", "replacement", "descriptor-reuse", "unlink-ack"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                target = root / "checkpoint.safetensors"
                target.write_bytes(b"previous committed target")
                ledger = SharedResourceLedger(root / "quota.sqlite")
                ledger.register_owner("writer", 1 << 20)
                lease = ledger.reserve("writer", "spill", 4096)
                attempted, retired = [], []
                stop = InterruptedError("original ordinary checkpoint setup Stop")
                lost = OSError("original temporary unlinked but acknowledgement failed")
                make, bind, wrap, remove = tempfile.mkstemp, ledger.bind_path, os.fdopen, os.unlink
                foreign_descriptor = root / "unrelated-file"
                foreign_descriptor.write_bytes(b"unrelated surviving bytes")

                def create(*args, **kwargs):
                    fd, path = make(*args, **kwargs)
                    attempted.append((fd, Path(path)))
                    return fd, path

                def bind_path(token, path):
                    bind(token, path)
                    if fault == "replacement":
                        old = root / "original-temp-renamed"
                        Path(path).rename(old)
                        Path(path).write_bytes(b"foreign temporary name")
                        retired.append(old)
                    if fault == "descriptor-reuse":
                        original, _path = attempted[0]
                        os.close(original)
                        foreign = os.open(foreign_descriptor, os.O_RDONLY)
                        if foreign != original:
                            os.dup2(foreign, original)
                            os.close(foreign)
                    if fault != "fdopen":
                        raise stop

                def fdopen(fd, *args, **kwargs):
                    if fault == "fdopen" and attempted and fd == attempted[-1][0]:
                        raise stop
                    return wrap(fd, *args, **kwargs)

                def unlink(path, *args, **kwargs):
                    remove(path, *args, **kwargs)
                    if fault == "unlink-ack" and attempted and Path(path) == attempted[-1][1]:
                        raise lost

                try:
                    with patch.object(writer.tempfile, "mkstemp", create), patch.object(ledger, "bind_path", bind_path), \
                            patch.object(writer.os, "fdopen", fdopen), patch.object(writer.os, "unlink", unlink), \
                            self.assertRaises(InterruptedError) as caught:
                        writer.atomic_save_tensors_bounded(target, {"sample": torch.tensor([1, 2], dtype=torch.uint8)},
                            chunk_bytes=8, spill_lease=lease)
                    self.assertIs(caught.exception, stop)
                    descriptor, temporary = attempted[0]
                    if fault == "descriptor-reuse":
                        self.assertEqual(os.read(descriptor, 100), b"unrelated surviving bytes")
                    else:
                        with self.assertRaises(OSError):
                            os.fstat(descriptor)
                    if fault == "unlink-ack":
                        self.assertIs(caught.exception.cleanup_error, lost)
                    self.assertEqual(target.read_bytes(), b"previous committed target")
                    if fault == "replacement":
                        self.assertEqual(temporary.read_bytes(), b"foreign temporary name")
                        self.assertEqual(retired[0].read_bytes(), b"")
                    else:
                        self.assertFalse(temporary.exists())
                finally:
                    for fd, path in attempted:
                        try: os.close(fd)
                        except OSError: pass
                        path.unlink(missing_ok=True)
                    for path in retired: path.unlink(missing_ok=True)
                    lease.release()
                self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
