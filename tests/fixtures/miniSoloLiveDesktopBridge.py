"""Create a disposable real format-8 Mini and train one synthetic PNG codec input."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import sys

from PIL import Image

from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from tests.engine.test_mini_descriptor_boundary import descriptor


storage = Path(sys.argv[1]).resolve()
seed = storage.parent / "synthetic-codec-seed.png"
with Image.frombytes("RGB", (8, 8), bytes((i * 37 + 99) % 256 for i in range(192))) as image:
    image.save(seed, format="PNG")
configuration = replace(OmniConfig.micro(liquid_steps=4), native_architecture=descriptor(), device="cpu",
    storage_pool_bytes=int(sys.argv[2]), best_work_enabled=False, online_learning=False)
brain = construct_mini_application(storage.name, storage, configuration)
try:
    brain.save()
    learned = brain.ingest(path=str(seed), kind="image", name="disposable visual codec seed", policy="encode",
        expected_hash=sha256(seed.read_bytes()).hexdigest())
    assert learned["source"]["modality_trained"] and brain.modality_training["image"] > 0
    brain.save()
    print(json.dumps({"nativeArchitecture": brain.config.native_architecture, "imageSteps": brain.modality_training["image"]}))
finally:
    brain.close()
