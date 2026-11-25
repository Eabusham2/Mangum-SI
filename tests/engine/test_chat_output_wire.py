"""Closed ordinary-wire guards without a model or invented result owner.

Positive committed-owner transport belongs to the separate real custody
fixture. These cases deliberately have no such capability and cannot mint it.
"""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


PACKAGE = "omni_chat_wire_guard_cases"
root = types.ModuleType(PACKAGE)
root.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules.setdefault(PACKAGE, root)
wire = importlib.import_module(PACKAGE + ".chat_output_wire")


class ChatOutputWireGuards(unittest.TestCase):
    def test_unrelated_results_do_not_import_a_custodian_even_during_partial_import(self):
        name = PACKAGE + ".chat_output_custody"
        self.assertNotIn(name, sys.modules)
        with wire.chat_output_wire({"jsonrpc": "2.0", "id": "health", "result": {"ready": True}}) as allocation:
            self.assertIsNone(allocation)
        self.assertNotIn(name, sys.modules)
        # A flags-thread health ACK can arrive during a neural-thread module
        # import. It must not use partially initialized ownership definitions.
        with patch.dict(sys.modules, {name: types.ModuleType(name)}):
            with wire.chat_output_wire({"jsonrpc": "2.0", "id": "control", "result": {"status": "requested"}}) as allocation:
                self.assertIsNone(allocation)
        self.assertFalse(wire._WAITING)

    def test_serialized_delivery_markers_and_private_allocation_keys_never_issue_a_wire(self):
        for result in ({"chatDelivery": {}}, {"format": "omni-chat-result-delivery-ack", "result": {}}):
            with self.assertRaisesRegex(ValueError, "cannot issue"):
                with wire.chat_output_wire({"jsonrpc": "2.0", "id": "copied", "result": result}):
                    self.fail("a copied marker issued a result source")
        with self.assertRaisesRegex(ValueError, "private source issuer"):
            wire._ChatWireAllocation(object(), object())
        self.assertFalse(wire._WAITING)
        self.assertFalse(wire._RETIREMENTS)

    def test_foreign_control_without_a_waiting_capability_cannot_touch_a_worker(self):
        class Untouched:
            def __getattribute__(self, name):
                raise AssertionError("unissued control attempted a worker/source operation: " + name)
        with self.assertRaisesRegex(ValueError, "no actual waiting source"):
            wire.offer_chat_output_receive(Untouched(), {"requestId": "copied"})
        with self.assertRaisesRegex(ValueError, "exact waiting RPC"):
            wire.offer_chat_output_receive(Untouched(), {"requestId": 1})


if __name__ == "__main__":
    unittest.main()
