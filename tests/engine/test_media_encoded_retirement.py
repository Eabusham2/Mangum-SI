"""Default encoded-file custody with the real disk ledger, no model or codec."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from omni_core.media_canvas import media_storage_lifetime
from omni_core.media_streaming_codec import EncodedMediaFile
from omni_core.offload import ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


class EncodedRetirementCases(unittest.TestCase):
    def test_close_retries_only_unacknowledged_original_lease(self):
        for lost_after_release in (False, True):
            with self.subTest(lost_after_release=lost_after_release), TemporaryDirectory() as folder:
                directory = Path(folder)
                ledger = SharedResourceLedger(directory / 'quota.sqlite')
                policy = ResourcePolicy(directory, execution_device='cpu',
                    shared_resource_owner_id='encoded-media-retirement-fixture', shared_ledger=ledger)

                @media_storage_lifetime
                def run():
                    output = EncodedMediaFile(directory, policy, 64 * 1024)
                    output.write(b'raw data-only codec payload')
                    output.finish()
                    path, lease, stream = output.path, output.lease, output.handle
                    token = lease._lease.token
                    attempts = []
                    ordinary = ledger.backing_closed
                    lost = OSError('retirement acknowledgement did not arrive')

                    def retire(current):
                        self.assertEqual(current, token)
                        attempts.append(current)
                        output.close()  # A callback cannot reenter an in-flight retirement.
                        if len(attempts) == 1 and not lost_after_release:
                            raise lost
                        ordinary(current)
                        if len(attempts) == 1:
                            raise lost

                    with patch.object(ledger, 'backing_closed', retire):
                        with self.assertRaises(OSError) as caught:
                            output.close()
                        self.assertIs(caught.exception, lost)
                        self.assertIs(output.lease, lease)
                        self.assertTrue(stream.closed)
                        self.assertFalse(path.exists())
                        with self.assertRaisesRegex(RuntimeError, 'closed'):
                            output.write(b'never reopened')
                        # If the ledger already retired the old identity, a
                        # replacement must remain untouched on the retry.
                        replacement = b'unrelated replacement'
                        if lost_after_release:
                            path.write_bytes(replacement)
                        output.close()
                        output.close()
                        if lost_after_release:
                            self.assertEqual(path.read_bytes(), replacement)
                        self.assertIsNone(output.lease)
                        self.assertEqual(attempts, [token, token])
                        with ledger._transaction() as db:
                            self.assertIsNone(db.execute('SELECT token FROM leases WHERE token=?', (token,)).fetchone())

                run()

    def test_outer_media_scope_retries_explicit_preview_close(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            ledger = SharedResourceLedger(directory / 'quota.sqlite')
            policy = ResourcePolicy(directory, execution_device='cpu',
                shared_resource_owner_id='encoded-preview-retirement-fixture', shared_ledger=ledger)
            original, attempts, holders = ledger.backing_closed, [], []
            lost = OSError('preview release acknowledgement failed')

            def retire(token):
                attempts.append(token)
                if len(attempts) == 1:
                    raise lost
                return original(token)

            @media_storage_lifetime
            def preview():
                output = EncodedMediaFile(directory, policy, 64 * 1024)
                holders.append(output)
                output.write(b'one preview')
                output.finish()
                output.close()  # The same explicit retirement as preview publication.

            with patch.object(ledger, 'backing_closed', retire), self.assertRaises(OSError) as caught:
                preview()
            self.assertIs(caught.exception, lost)
            first, second = attempts
            self.assertEqual(first, second)
            only, = holders
            self.assertIsNone(only.lease)
            self.assertFalse(only.path.exists())
            with ledger._transaction() as db:
                self.assertIsNone(db.execute('SELECT token FROM leases WHERE token=?', (first,)).fetchone())

    def test_terminal_inherited_owner_fields_keep_repeated_close_inert(self):
        class ForbiddenPath:
            def lstat(self):
                raise AssertionError('retired inherited owner started ordinary backing cleanup')

        # Actual terminal handoff clears the handle, lease and inherited
        # registration; it never edits the ordinary local phase flag.
        output = object.__new__(EncodedMediaFile)
        output._closing = output._backing_retired = False
        output.closed = True
        output.handle = output.lease = output._inherited_storage = None
        output.path = ForbiddenPath()
        output.close()
