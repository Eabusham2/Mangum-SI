"""Source-owned public Ultra gate, shared exactly with desktop TypeScript.

This is not a renderer setting, checkpoint claim or device capability. Pure
descriptor/resource inspection remains separate from creating a live brain.
Ordinary four-tier callers never consult this file or change their defaults.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from types import MappingProxyType

_FIELDS = {"format", "version", "hardwareTier", "publicAvailability", "requiredMechanisms", "acceptedMechanisms",
    "crossCuttingAccepted", "acceptedSourceSha256", "automaticRecommendation"}


def _load():
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError("duplicate Ultra readiness declaration field")
            result[key] = value
        return result
    try:
        path = Path(__file__).with_name("ultra_workstation_readiness.json")
        if path.is_symlink() or path.stat().st_size > 8192: raise ValueError("invalid Ultra readiness source file")
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
        if (type(value) is not dict or set(value) != _FIELDS or value["format"] != "omni-ultra-workstation-readiness"
                or type(value["version"]) is not int or value["version"] != 1 or value["hardwareTier"] != "ultra-workstation"
                or value["publicAvailability"] not in ("blocked", "available") or value["automaticRecommendation"] is not False
                or type(value["requiredMechanisms"]) is not int or value["requiredMechanisms"] != 23
                or type(value["acceptedMechanisms"]) is not int or not 0 <= value["acceptedMechanisms"] <= 23
                or type(value["crossCuttingAccepted"]) is not bool
                or value["acceptedSourceSha256"] is not None and (type(value["acceptedSourceSha256"]) is not str or re.fullmatch("[0-9a-f]{64}", value["acceptedSourceSha256"]) is None)):
            raise ValueError("Ultra readiness source declaration differs")
        if value["crossCuttingAccepted"] and (value["acceptedMechanisms"] != 23 or value["acceptedSourceSha256"] is None):
            raise ValueError("Ultra lifecycle acceptance lacks its recorded evidence")
        return MappingProxyType(value)
    except (OSError, ValueError, TypeError) as error:
        # Missing packaged data or malformed source can never silently enable
        # the fifth tier. No fallback to a conventional native16 brain exists.
        raise ValueError("Ultra Workstation readiness source is unavailable or invalid") from error


def ultra_workstation_readiness(): return _load()


def ultra_workstation_public_ready():
    return ultra_workstation_readiness()["publicAvailability"] == "available"


def require_ultra_workstation_ready():
    if not ultra_workstation_public_ready():
        raise ValueError("Ultra is disabled by this app's availability policy")
