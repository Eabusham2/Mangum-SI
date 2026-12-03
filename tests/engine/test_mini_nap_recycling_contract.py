"""Constructor-free contracts for Mini's temporary-only Nap ownership."""
import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


SOURCE = Path(__file__).resolve().parents[2] / "engine/omni_core/mini_nap_recycling.py"


def _helpers():
    tree = ast.parse(SOURCE.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ("_slot", "mini_nap_available_indices")]
    capacity = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniNapCapacity")
    selected.append(ast.ClassDef(name="Capacity", bases=[], keywords=[], body=[node for node in capacity.body
        if isinstance(node, ast.FunctionDef) and node.name in ("prospective_student", "transfer_completed")], decorator_list=[]))
    namespace = {"torch": torch, "CONTROL": "_mini_nap_slot", "contextmanager": contextmanager}
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(SOURCE), "exec"), namespace)
    return namespace


class MiniNapRecyclingContract(unittest.TestCase):
    def test_only_explicit_reusable_slots_are_excluded_without_expert_execution(self):
        helpers = _helpers()
        permanent = SimpleNamespace(_buffers={})
        active = SimpleNamespace(_buffers={"_mini_nap_slot": torch.tensor([1, 0])})
        reusable = SimpleNamespace(_buffers={"_mini_nap_slot": torch.tensor([2, 3])})
        decoder = SimpleNamespace(experts=(permanent, active, reusable))
        self.assertEqual(helpers["mini_nap_available_indices"](decoder), (0, 1))
        self.assertFalse(permanent._buffers)
        self.assertEqual(reusable._buffers["_mini_nap_slot"].tolist(), [2, 3])

    def test_transfer_boundary_does_not_reactivate_a_recycled_sender(self):
        helpers = _helpers()
        expert = SimpleNamespace(_buffers={"_mini_nap_slot": torch.tensor([1, 4])})
        capacity = helpers["Capacity"]()
        capacity.masked = capacity.transferred = capacity.recycled = False
        capacity.rows = ((None, SimpleNamespace(expert=expert), False),)
        with self.assertRaises(RuntimeError):
            capacity.transfer_completed()
        with capacity.prospective_student():
            self.assertEqual(expert._buffers["_mini_nap_slot"].tolist(), [2, 4])
            self.assertFalse(capacity.transferred)
            capacity.transfer_completed()
            self.assertTrue(capacity.transferred)
            capacity.recycled = True  # Native reset is separately atomic on original Mini pagers.
        self.assertEqual(expert._buffers["_mini_nap_slot"].tolist(), [2, 4])

    def test_failed_transfer_preserves_temporary_bytes_without_granting_reset(self):
        helpers = _helpers()
        expert = SimpleNamespace(_buffers={"_mini_nap_slot": torch.tensor([1, 2])})
        capacity = helpers["Capacity"]()
        capacity.masked = capacity.transferred = capacity.recycled = False
        capacity.rows = ((None, SimpleNamespace(expert=expert), False),)
        with self.assertRaises(ValueError), capacity.prospective_student():
            raise ValueError("transfer failed")
        self.assertFalse(capacity.transferred)
        self.assertEqual(expert._buffers["_mini_nap_slot"].tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
