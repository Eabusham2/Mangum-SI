"""DRAFT negative typed boundary only; no forged positive Source receipt.

The genuine receipt constructor requires an actual Worker request, Source,
cursor/permit/journal and Complete owner. Creating that Source is outside this
task. These constructor/serialized-flag refusal controls cannot qualify the
new positive idempotent ACK path or any native finalization/generation.
"""
from __future__ import annotations

import types
import unittest

from omni_core.chat_finalization_checkpoint import (
    UltraFinalizationCheckpointReceipt, acknowledge_replaced_finalization_checkpoint,
)


class Cases(unittest.TestCase):
    def test_constructor_rejects_unissued_key_before_any_source_or_model_access(self):
        with self.assertRaisesRegex(ValueError, "actual Complete publication custody"):
            UltraFinalizationCheckpointReceipt(object(), None, None, None)

    def test_committed_shaped_metadata_cannot_become_an_actual_replacement_receipt(self):
        owner = types.SimpleNamespace(_busy=True, _committed=True,
            _finalization_checkpoint_candidate={"_state": "committed", "_replacement_known": True,
                "parent": {"committed": True}, "scope": "serialized", "retentionAcknowledged": True})
        with self.assertRaisesRegex(ValueError, "foreign finalizer custody"):
            acknowledge_replaced_finalization_checkpoint(owner)


if __name__ == "__main__": unittest.main()
