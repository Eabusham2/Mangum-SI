"""Construct and save one real descriptor-selected Mini, without the curriculum."""
import json
from pathlib import Path
import sys

from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.mini_native_architecture import POOLED_RUNTIME_PROFILE, validate_mini_native_architecture
from omni_core.offload import MIB


def construct_pooled_mini_fixture(storage, wire):
    storage = Path(storage).resolve()
    descriptor = validate_mini_native_architecture(wire)
    if descriptor["runtimeProfile"] != POOLED_RUNTIME_PROFILE or descriptor["hardwareTier"] != "workstation":
        raise ValueError("Fixture needs an exact pooled Workstation selection")
    shape = descriptor["shape"]
    config = OmniConfig._from_main_selected_mini({"architectureChoice": "mini", "hardwareTier": "workstation",
        "workingMemorySlots": shape["workingMemoryItems"], "contextWindowTokens": shape["maxSequenceLength"],
        "storagePoolBytes": 128 * MIB, "device": "cpu", "contextOffloadBudgetBytes": 0}, native_architecture=descriptor)
    return construct_mini_application(storage.name, storage, config)


if __name__ == "__main__":
    storage, descriptor_path = map(Path, sys.argv[1:])
    brain = construct_pooled_mini_fixture(storage, json.loads(descriptor_path.read_text(encoding="utf-8")))
    try:
        brain.save()
    finally:
        brain.close()
