"""Actual preserved-parent/new-link birth DATA for the one Basic7 Root.

Parsing never issues a Source. Cold verification uses original retained
Root/MSS files and replays ONLY genuinely new links with a private temporary
generator; no parent learned tensor or parent RNG is regenerated.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
import threading
import weakref

from .basic_connected_layout import validate_basic_connected_architecture,parse_owner,mapped_stream_id

FORMAT,VERSION="omni-basic-connected-birth",1
FIELDS={"format","version","sourceId","constructorSha256","connectedDescriptorSha256","learningHead",
    "rngBank","parents","torchVersion","byteOrder"}
_HASH=re.compile(r"[a-f0-9]{64}")
_ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_KEY=object()
_RECEIPTS,_ORIGINS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_RETURNED=weakref.WeakSet()
_CUSTODY=set()


def _canonical(value):return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def _digest(value):return hashlib.sha256(_canonical(value)).hexdigest()
def _sha(value):
    if type(value)is not str or not _HASH.fullmatch(value):raise ValueError("Basic7 birth has another exact raw digest")
    return value


def _head(value,source_id,owners):
    if(type(value)is not dict or set(value)!={"format","version","sourceId","sequence","rngSha256","owners"}
            or value["format"]!="omni-basic-learning-head"or type(value["version"])is not int or value["version"]!=1
            or value["sourceId"]!=source_id or type(value["sequence"])is not int or not 0<=value["sequence"]<1<<53
            or type(value["owners"])is not list or len(value["owners"])!=len(owners)):
        raise ValueError("Basic7 birth omitted its exact original owner/head frontier")
    _sha(value["rngSha256"])
    for declaration,item in zip(owners,value["owners"]):
        owner=parse_owner(declaration)
        names={"_basic_codes","_basic_scales_le"}|({"_basic_bias_codes","_basic_bias_scales_le"}if owner.layout.bias else set())
        if(type(item)is not dict or set(item)!={"name","epoch","streams"}or item["name"]!=owner.name
                or type(item["epoch"])is not int or not 0<=item["epoch"]<1<<53
                or type(item["streams"])is not dict or set(item["streams"])!=names):
            raise ValueError("Basic7 birth replaced an actual original owner epoch/stream layout")
        for digest in item["streams"].values():_sha(digest)
    return value


def parse_basic_connected_birth(value,descriptor):
    """Closed provenance DATA, not a saved/caller-JSON capability."""
    validate_basic_connected_architecture(descriptor)
    if(type(value)is not dict or set(value)!=FIELDS or value["format"]!=FORMAT
            or type(value["version"])is not int or value["version"]!=VERSION
            or type(value["sourceId"])is not str or not _ID.fullmatch(value["sourceId"])
            or value["constructorSha256"]!=_digest(descriptor)
            or value["connectedDescriptorSha256"]!=descriptor["connectedDescriptorSha256"]
            or value["byteOrder"]!="little"or type(value["torchVersion"])is not str or not value["torchVersion"]
            or type(value["parents"])is not list or len(value["parents"])!=len(descriptor["regions"])):
        raise ValueError("Basic7 birth differs from its exact immutable connected constructor")
    head=_head(value["learningHead"],value["sourceId"],descriptor["owners"])
    if head["sequence"]!=0:raise ValueError("Basic7 initial composite birth is not a later learned Root head")
    originals={}
    for index,(actual,region)in enumerate(zip(value["parents"],descriptor["regions"])):
        fields={"regionId","sourceId","metadataSha256","stateGeneration","generationManifestSha256",
            "domainSha256","birthSha256","learningHead","roles"}
        if type(actual)is not dict or set(actual)!=fields or any(actual[key]!=region[key]for key in fields-{"learningHead","roles"}):
            raise ValueError("Basic7 birth lost one exact preserved parent source/head/ancestry association")
        _head(actual["learningHead"],actual["sourceId"],region["owners"])
        roles=actual["roles"]
        if type(roles)is not dict or set(roles)!={"core","plasticity","optimizer"}:
            raise ValueError("Basic7 birth lost its original preserved MSS role closure")
        for role in roles.values():
            if(type(role)is not dict or set(role)!={"sha256","bytes"}or type(role["bytes"])is not int or not 10<=role["bytes"]<1<<53):
                raise ValueError("Basic7 birth role has another original exact FILE extent")
            _sha(role["sha256"])
        prefix="decoder.regions."+str(index)+"."
        originals.update((prefix+item["name"],item)for item in actual["learningHead"]["owners"])
    for declaration,item in zip(descriptor["owners"],head["owners"]):
        before=originals.get(item["name"])
        if declaration["sourceName"]is not None:
            if before is None or item["epoch"]!=before["epoch"]or item["streams"]!=before["streams"]:
                raise ValueError("Basic7 birth changed a preserved parent canonical pair instead of preserving it")
        elif before is not None or item["epoch"]!=0:
            raise ValueError("Basic7 genuinely new connection has another genesis epoch")
    from .basic_connected_state import rng_records
    bank=rng_records(value["rngBank"])
    expected=("root",*(item["streamId"]for item in descriptor["rngBank"]["regions"]))
    if tuple(bank)!=expected or bank["root"]["sha256"]!=head["rngSha256"]:
        raise ValueError("Basic7 birth omitted/reordered an original regional learning-RNG stream")
    for item in descriptor["rngBank"]["regions"]:
        current=bank[item["streamId"]]
        if any(current[key]!=item[key]for key in("key","bytes","sha256")):
            raise ValueError("Basic7 birth reseeded or replaced an original regional learning-RNG state")
    return value


def replay_basic_connected_genesis(descriptor):
    """Bounded replay of new owners only. Parent trits/RNG are never drawn."""
    import torch
    from .basic_ternary_codec import iter_pack_trits,iter_pack_scales
    validate_basic_connected_architecture(descriptor)
    generator=torch.Generator(device="cpu");generator.manual_seed(descriptor["shape"]["seed"])
    streams={}
    for declaration in descriptor["owners"]:
        owner=parse_owner(declaration)
        if owner.source_name is not None:continue
        values={};streams[owner.name]=values
        for bias,spec in((False,owner.layout.weights),(True,owner.layout.bias_stream)):
            if spec is None:continue
            def trits():
                level=0 if bias else owner.initial_level
                for start in range(0,spec.count,128):
                    take=min(128,spec.count-start)
                    if level is None:yield from torch.randint(-1,2,(take,),dtype=torch.int8,generator=generator).tolist()
                    else:yield from(level for _ in range(take))
            names=("_basic_bias_codes","_basic_bias_scales_le")if bias else("_basic_codes","_basic_scales_le")
            digest=hashlib.sha256()
            for block in iter_pack_trits(trits(),spec.count,chunk_bytes=65536):digest.update(block)
            values[names[0]]=digest.hexdigest();digest=hashlib.sha256()
            scale=struct.unpack("<e",struct.pack("<H",owner.scale_bits))[0]
            for block in iter_pack_scales((scale for _ in range(spec.groups)),spec.groups,chunk_bytes=65536):digest.update(block)
            values[names[1]]=digest.hexdigest()
    return streams,hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()


def verify_basic_connected_birth_genesis(value,descriptor):
    parse_basic_connected_birth(value,descriptor)
    import torch
    if value["torchVersion"]!=str(torch.__version__)or sys.byteorder!="little":
        raise ValueError("Basic7 birth replay needs its exact original CPU generator protocol")
    streams,rng=replay_basic_connected_genesis(descriptor)
    if(value["learningHead"]["rngSha256"]!=rng or any(item["streams"]!=streams[item["name"]]
            for item in value["learningHead"]["owners"]if item["name"]in streams)):
        raise ValueError("Basic7 new-connection birth fails bounded independent genesis replay")
    return value


def make_basic_connected_birth(source):
    from .basic_connected_factory import require_basic_connected_source
    require_basic_connected_source(source,source.domain)
    if source.selected_parent is not None:raise TypeError("A saved7 source cannot mint another fresh birth")
    import torch
    parents=[]
    for parent,region in zip(source.parents,source.descriptor["regions"]):
        parents.append({**{key:region[key]for key in("regionId","sourceId","metadataSha256","stateGeneration",
            "generationManifestSha256","domainSha256","birthSha256")},"learningHead":parent.record["learningHead"],
            "roles":{role:{key:parent.generation["roles"][role][key]for key in("sha256","bytes")}
                for role in("core","plasticity","optimizer")}})
    head={"format":"omni-basic-learning-head","version":1,"sourceId":source.source_id,"sequence":0,
        "rngSha256":hashlib.sha256(source._new_root_rng.numpy().tobytes()).hexdigest(),"owners":[
            {"name":item["name"],"epoch":source.expected_owner(item["name"])[0],
                "streams":{key:digest.hex()for key,digest in source.expected_owner(item["name"])[1]}}
            for item in source.descriptor["owners"]]}
    from .basic_connected_rng import basic_connected_rng_bank
    value={"format":FORMAT,"version":VERSION,"sourceId":source.source_id,"constructorSha256":_digest(source.descriptor),
        "connectedDescriptorSha256":source.descriptor["connectedDescriptorSha256"],"learningHead":head,
        "rngBank":basic_connected_rng_bank(source.domain).record(),"parents":parents,
        "torchVersion":str(torch.__version__),"byteOrder":sys.byteorder}
    return verify_basic_connected_birth_genesis(value,source.descriptor)


class _Birth:
    def __init__(self,key,source,record,identity):
        if key is not _KEY:raise TypeError("Basic7 birth receipt has no DATA/public issuer")
        from .basic_substrate import _Admission
        self.source,self.domain,self.record,self.identity=source,source.domain,record,identity
        self.thread=threading.get_ident();self.admission=_Admission(source.policy)
        _RECEIPTS[self.domain]=self;_CUSTODY.add(self)
        _ORIGINS[self]=(source,self.domain,record,_digest(record),identity,None if identity is None else _digest(identity),self.thread,self.admission)
        self.admission.reserve(4*len(_canonical(record))+65536,"Basic7 original birth/ancestry DATA custody")
        self.require()
        owned=json.loads(_canonical(record));projection=None if identity is None else json.loads(_canonical(identity))
        self.require()
        self.record,self.identity=owned,projection
        _ORIGINS[self]=(source,self.domain,owned,_digest(owned),projection,None if projection is None else _digest(projection),self.thread,self.admission)
    def require(self):
        original=_ORIGINS.get(self)
        from .basic_connected_factory import require_basic_connected_memory_host
        if(original is None or(self.source,self.domain,self.record)!=original[:3]or _digest(self.record)!=original[3]
                or self.identity is not original[4]or self.identity is not None and _digest(self.identity)!=original[5]
                or self.thread!=original[6]or self.thread!=threading.get_ident()or self.admission is not original[7]
                or _RECEIPTS.get(self.domain)is not self):
            raise TypeError("Basic7 birth DATA lost its actual original privately retained receipt")
        require_basic_connected_memory_host(self.source,self.domain)
        return self


def capture_basic_connected_birth(source):
    from .basic_connected_factory import require_basic_connected_source
    require_basic_connected_source(source,source.domain)
    from .basic_connected_factory import require_basic_connected_birth_capture
    require_basic_connected_birth_capture(source)
    source.require_loaded()
    if source.domain in _RECEIPTS:
        receipt=_RECEIPTS[source.domain].require()
        if receipt not in _RETURNED:raise RuntimeError("Basic7 birth retains an interrupted original metadata admission")
        return receipt.record
    if source.selected_parent is None:record=make_basic_connected_birth(source);identity=None
    else:
        record=verify_basic_connected_birth_genesis(source.selected_parent.metadata["basicBirth"],source.descriptor)
        identity=source.selected_parent.metadata.get("basicBirthIdentity")
    # Original parent dictionaries belong to read-only FD custody and may
    # retire after actual source RETURN. Keep an admitted independent DATA copy.
    receipt=object.__new__(_Birth)
    # The original Source already prepays this bounded metadata in its domain
    # auxiliary reservation; _Birth owns the explicit post-constructor lease.
    _Birth.__init__(receipt,_KEY,source,record,identity)
    _RETURNED.add(receipt)
    return receipt.record


def basic_connected_birth_metadata(brain,domain):
    from .basic_native_factory import basic_brain_binding
    actual,_plan=basic_brain_binding(domain)
    if actual is not brain:raise TypeError("Basic7 birth metadata belongs to another actual Brain")
    receipt=_connected_receipt(domain)
    if receipt is None or receipt not in _RETURNED:raise RuntimeError("Basic7 has no actual completed birth/ancestry custody")
    receipt.require();result={"basicBirth":receipt.record}
    if receipt.identity is not None:result["basicBirthIdentity"]=receipt.identity
    return result


def _connected_receipt(domain):
    receipt=_RECEIPTS.get(domain)
    if receipt is not None:return receipt
    from .basic_training_namespace import require_basic_private_namespace
    namespace=require_basic_private_namespace(domain._namespace,domain)
    receipt=_RECEIPTS.get(namespace.original)
    if receipt is None:raise RuntimeError("Basic private connected namespace lost the actual original birth receipt")
    return receipt


def basic_connected_birth_provenance_generations(brain,domain):
    from .basic_native_factory import basic_brain_binding
    if basic_brain_binding(domain)[0]is not brain:raise TypeError("Basic connected birth lineage has another actual host")
    receipt=_connected_receipt(domain).require()
    identity=receipt.identity
    if identity is None:return ()
    return tuple(sorted({entry[key]["activeGeneration"]for entry in identity["links"]for key in("sourceState","targetState")}))


def retire_basic_connected_birth(domain):
    receipt=_RECEIPTS.get(domain)
    if receipt is None:return
    receipt.require()
    if domain._phase!="closing"or not domain._busy or any(not owner._closed for owner in domain._children):
        raise RuntimeError("Basic7 birth custody retires only after actual same-domain canonical close ACKs")
    original=_ORIGINS[receipt];original[7].close()
    if receipt.admission is not original[7]:raise RuntimeError("Basic7 birth retirement refuses a foreign metadata grant")
    _RECEIPTS.pop(domain,None);_ORIGINS.pop(receipt,None);_CUSTODY.discard(receipt)


__all__=["parse_basic_connected_birth","verify_basic_connected_birth_genesis","replay_basic_connected_genesis",
    "capture_basic_connected_birth","basic_connected_birth_metadata","basic_connected_birth_provenance_generations","retire_basic_connected_birth"]
