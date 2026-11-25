"""Source-owned acceptance, not a renderer/saved-metadata feature flag."""
import json
from pathlib import Path

from .standard_native_architecture import RUNTIME_PROFILE


def standard_architecture_readiness():
    value = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    fields = {"format", "version", "runtimeProfile", "publicAvailability", "requiredSharedMechanisms",
        "acceptedSharedMechanisms", "wholeLifecycleAccepted", "acceptedSourceSha256"}
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-standard-architecture-readiness"
            or type(value["version"]) is not int or value["version"] != 1 or value["runtimeProfile"] != RUNTIME_PROFILE
            or value["publicAvailability"] not in {"blocked", "available"}
            or type(value["requiredSharedMechanisms"]) is not int or value["requiredSharedMechanisms"] != 6
            or type(value["acceptedSharedMechanisms"]) is not int or not 0 <= value["acceptedSharedMechanisms"] <= 6
            or type(value["wholeLifecycleAccepted"]) is not bool
            or value["acceptedSourceSha256"] is not None and (type(value["acceptedSourceSha256"]) is not str
                or len(value["acceptedSourceSha256"]) != 64
                or any(char not in "0123456789abcdef" for char in value["acceptedSourceSha256"]))):
        raise ValueError("new Standard source acceptance declaration is invalid")
    if value["wholeLifecycleAccepted"] and (value["acceptedSharedMechanisms"] != 6 or value["acceptedSourceSha256"] is None):
        raise ValueError("Standard lifecycle acceptance lacks its recorded evidence")
    return value


def require_standard_architecture_ready():
    if standard_architecture_readiness()["publicAvailability"] != "available":
        raise ValueError("New Standard is disabled by this app's availability policy")
