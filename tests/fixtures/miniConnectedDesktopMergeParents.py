"""Save only two real disposable solo Mini parents; the desktop owns the join."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.mini_creation_origin import copy_mini_application_origin


def save_parent(directory):
    document = json.loads((directory / "brain.json").read_bytes())
    config = document["config"]
    descriptor = config["nativeArchitecture"]
    shape = descriptor["shape"]
    settings = replace(OmniConfig.micro(document["name"], liquid_steps=shape["liquidSteps"]),
        device="cpu", d_model=shape["dModel"], idea_dim=shape["dModel"], d_ff=shape["feedForward"],
        image_size=shape["imageSize"], seed=descriptor["constructorPlan"]["nonModuleLearnedMemory"]["seed"],
        storage_pool_bytes=config["storagePoolBytes"], native_architecture=descriptor,
        working_memory_mode=config["workingMemoryMode"], extended_working_memory=config["extendedWorkingMemory"])
    with TemporaryDirectory(dir=directory.parent, prefix=".solo-mini-fixture-") as build:
        storage = Path(build) / directory.name
        brain = construct_mini_application(directory.name, storage, settings)
        try:
            brain.save()
            origin = copy_mini_application_origin(brain, brain.engine_path / "origin")
            cue = f"{document['name']} preserved experience"
            brain.memory.learn(cue, source_label="disposable Mini merge fixture")
            brain.replay.append(brain.memory.vector_for_text(cue))
            brain.conversation.append("message", [{"id": f"{directory.name}-experience", "content": cue}])
            brain.save()
            assert brain.parameter_checksum() != origin["parameterChecksum"]
        finally:
            brain.close()
        (storage / "engine").rename(directory / "engine")


if __name__ == "__main__":
    parent_paths = [Path(argument).resolve(strict=True) for argument in sys.argv[1:]]
    assert len(parent_paths) == 2 and parent_paths[0] != parent_paths[1]
    for parent in parent_paths:
        save_parent(parent)
