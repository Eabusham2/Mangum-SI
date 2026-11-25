"""Immutable native-construction lineage, separate from runtime brain identity.

Duplication/import collision may allocate another runtime/RCC owner. Learned
owner namespaces, contact IDs, growth order and source evidence do not change.
"""
from __future__ import annotations

import hashlib


FORMAT = "omni-ultra-native-construction-identity"
VERSION = 1


def native_identity(construction_owner):
    if (type(construction_owner) is not str or not construction_owner or "\0" in construction_owner
            or len(construction_owner.encode()) > 1024):
        raise ValueError("native construction identity needs its original bounded owner")
    return {"format": FORMAT, "version": VERSION, "constructionOwner": construction_owner}


def validate_native_identity(value):
    if (type(value) is not dict or set(value) != {"format", "version", "constructionOwner"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION):
        raise ValueError("Ultra parent lacks its exact immutable native construction identity")
    return native_identity(value["constructionOwner"])


def native_namespace(value):
    identity = validate_native_identity(value)
    return "brain-ultra:" + hashlib.sha256(identity["constructionOwner"].encode()).hexdigest()


__all__ = ["native_identity", "validate_native_identity", "native_namespace"]
