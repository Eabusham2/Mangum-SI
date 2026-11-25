"""Original FILE custody for preserved Basic parents; no neural construction.

These readers use the destination's actual policy/admitted metadata window.
No parent Brain, domain, generator or replacement float model is built. The
connected factory must additionally bind these exact sources to its private
new-domain plan before any deferred owner can be issued.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import threading
import weakref
from types import MappingProxyType

import torch

from .basic_substrate import _Admission
from .basic_connected_layout import parse_owner, owner_record, BasicConnectedOwner, validate_basic_connected_architecture
from .basic_packed_owner import BasicSourceIntegrityError

_KEY = object()
_PARENTS, _ORIGINS, _CLOSING = weakref.WeakSet(), weakref.WeakKeyDictionary(), weakref.WeakSet()
_PRIMORDIAL = weakref.WeakKeyDictionary()
_BUFFERS = weakref.WeakKeyDictionary()
_DOCS = weakref.WeakKeyDictionary()
_ADMITTING = weakref.WeakSet()
_GRANTS,_HELD_FDS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_CLOSED=weakref.WeakSet()
_METADATA_PATHS=weakref.WeakKeyDictionary()
_CUSTODY = set()
_CHUNK = 65536
_ROLES = weakref.WeakKeyDictionary()
_PEAK_TRANSFERS=weakref.WeakKeyDictionary()
_HASH = re.compile(r"[a-f0-9]{64}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _unique(values):
    result={}
    for name,value in values:
        if name in result:raise ValueError("Basic original JSON contains duplicate fields")
        result[name]=value
    return result


class _SliceWindow:
    def __init__(self,reader,name):self.reader,self.name,self.start,self.data=reader,name,0,b""
    def read(self,start,count):
        if start<self.start or start+count>self.start+len(self.data):
            self.start=start
            self.data=bytes(self.reader.read_bytes(self.name,start,min(_CHUNK,self.reader.specs[self.name].byte_count-start)))
        return memoryview(self.data)[start-self.start:start-self.start+count]


class _HeldBasicRole:
    """Offsets and reads from the SAME original no-follow FD, never path reopen."""
    def __init__(self,key,source,role,entry,length):
        if key is not _KEY:raise TypeError("Basic connected role readers are source-private")
        from .bounded_tensor_io import TensorSpec,_DTYPES
        self.source,self.role,self.entry=source,role,entry
        _PEAK_TRANSFERS[self]=0
        handle=entry[1];handle.seek(8);encoded=handle.read(length)
        if len(encoded)!=length:raise ValueError("Basic parent header ended before its real extent")
        header=json.loads(encoded,object_pairs_hook=_unique)
        if type(header)is not dict:raise ValueError("Basic parent header is not an object")
        metadata=header.pop("__metadata__",None)
        if (type(metadata)is not dict or set(metadata)!={"format","role","brain_id"}
                or metadata["format"]!="omni-mutable-state-blob"or metadata["role"]!=role or type(metadata["brain_id"])is not str):
            raise ValueError("Basic parent role lost its typed original protocol")
        specs={};spans=[];payload=8+length
        for name,value in header.items():
            if (type(name)is not str or type(value)is not dict or set(value)!={"dtype","shape","data_offsets"}
                    or value["dtype"]not in _DTYPES or type(value["shape"])is not list
                    or any(type(n)is not int or not 0<=n<1<<53 for n in value["shape"])
                    or type(value["data_offsets"])is not list or len(value["data_offsets"])!=2
                    or any(type(n)is not int or not 0<=n<1<<53 for n in value["data_offsets"])):
                raise ValueError("Basic parent has an invalid original tensor extent")
            start,end=value["data_offsets"];dtype=_DTYPES[value["dtype"]]
            width={torch.bool:1,torch.uint8:1,torch.int8:1,torch.int16:2,torch.int32:4,torch.int64:8,
                torch.float16:2,torch.bfloat16:2,torch.float32:4,torch.float64:8}[dtype]
            if end<start or payload+end>entry[2][3]or end-start!=math.prod(value["shape"])*width:
                raise ValueError("Basic parent tensor extent disagrees with its actual FD size")
            specs[name]=TensorSpec(tuple(value["shape"]),dtype,payload+start,end-start);spans.append((start,end))
        cursor=0
        for start,end in sorted(spans):
            if start!=cursor:raise ValueError("Basic parent tensor role has overlapping/unowned bytes")
            cursor=end
        if payload+cursor!=entry[2][3]:raise ValueError("Basic parent tensor role has trailing bytes")
        self.specs=MappingProxyType(specs);self.metadata=MappingProxyType(metadata)
        _ROLES[self]=(source,role,entry,self.specs,self.metadata,tuple(self.specs.items()),tuple(sorted(metadata.items())))
        self.require()
    def require(self):
        original=_ROLES.get(self)
        if (original is None or (self.source,self.role,self.entry,self.specs,self.metadata)!=original[:5]
                or tuple(self.specs.items())!=original[5]or tuple(sorted(self.metadata.items()))!=original[6]):
            raise BasicSourceIntegrityError("Basic original role FD/specification was substituted")
        _require_buffer(self.source)
        path,handle,stamp,_sha_value=self.entry
        if _stamp(os.fstat(handle.fileno()))!=stamp or _stamp(path.stat(follow_symlinks=False))!=stamp:
            raise BasicSourceIntegrityError("Basic original role FD changed")
        return self
    def read_bytes(self,name,start,count):
        self.require();spec=self.specs[name]
        if type(start)is not int or type(count)is not int or not 0<=count<=_CHUNK or start<0 or start+count>spec.byte_count:
            raise ValueError("Basic parent read is outside its actual bounded tensor extent")
        _PEAK_TRANSFERS[self]=max(_PEAK_TRANSFERS[self],count)
        handle=self.entry[1];handle.seek(spec.offset+start);view=memoryview(self.source.buffer)[:count]
        copied=0
        while copied<count:
            actual=handle.readinto(view[copied:])
            if not actual:raise ValueError("Basic parent original tensor FD ended early")
            copied+=actual
        self.require();return view
    @property
    def peak_transfer_bytes(self):return _PEAK_TRANSFERS[self]
    @property
    def chunk_bytes(self):return _CHUNK
    @property
    def path(self):return self.entry[0]
    def byte_chunks(self,name):
        spec=self.specs[name]
        for start in range(0,spec.byte_count,_CHUNK):yield self.read_bytes(name,start,min(_CHUNK,spec.byte_count-start))
    def copy_into(self,name,value,*,on_chunk=None):
        """Original SAME-FD bytes to an actual typed contiguous destination."""
        from .basic_packed_owner import _tensor_binding
        self.require();spec=self.specs[name]
        if(type(value)is not torch.Tensor or value.device.type!="cpu"or value.dtype!=spec.dtype
                or tuple(value.shape)!=spec.shape or not value.is_contiguous()or value.requires_grad
                or on_chunk is not None and not callable(on_chunk)):
            raise TypeError("Basic original DATA copy changed its actual typed destination")
        binding=_tensor_binding(value)[:-1];alias=value.detach().reshape(-1).view(torch.uint8);offset=0
        for block in self.byte_chunks(name):
            if _tensor_binding(value)[:-1]!=binding:raise BasicSourceIntegrityError("Basic original DATA target storage changed during copy")
            with torch.no_grad():alias[offset:offset+len(block)].copy_(torch.frombuffer(block,dtype=torch.uint8))
            offset+=len(block)
            if on_chunk is not None:
                self.source.require();on_chunk();self.source.require()
        self.require()
        if offset!=spec.byte_count or _tensor_binding(value)[:-1]!=binding:
            raise BasicSourceIntegrityError("Basic original DATA copy did not preserve its actual destination extent")


def _stamp(value):
    return value.st_dev,value.st_ino,value.st_mode,value.st_size,value.st_mtime_ns,value.st_ctime_ns


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()


def _sha(value):return hashlib.sha256(value).hexdigest()


def _require_buffer(source):
    original=_BUFFERS.get(source)
    if (source not in _PARENTS or source.closed or source in _CLOSING or source.thread!=threading.get_ident()
            or original is None or source.buffer is not original or type(original)is not bytearray or len(original)!=_CHUNK):
        raise BasicSourceIntegrityError("Basic original FILE read window lost its actual admitted custody")


def _solo_owners(metadata):
    from .basic_brain_factory import build_basic_brain_restore_plan
    from .basic_brain_growth_layout import parse_basic_brain_growth
    from .basic_router_layout import parse_router_view,router_block_recipe
    from .basic_substrate import parse_basic_substrate_record
    from .config import OmniConfig
    record=metadata["basicNativeDomain"]
    plan=build_basic_brain_restore_plan(OmniConfig.from_dict(metadata["config"]),record["constructor"])
    declarations=list(plan.owner_declarations)
    declarations.extend(parse_basic_brain_growth(record.get("growth"),plan))
    for value in record["routerViews"]:
        declaration,keys=parse_router_view(value)
        for key in keys:
            recipe=router_block_recipe(declaration,key)
            from .basic_native_factory import BasicMatrixDeclaration
            declarations.append(BasicMatrixDeclaration(recipe.qualified_name,recipe.layout,recipe.shared_scale))
    declarations.extend(parse_basic_substrate_record(record["memory"]))
    expected={value.qualified_name:value for value in declarations}
    head=record["learningHead"]
    if len(expected)!=len(declarations)or len(head["owners"])!=len(expected):
        raise ValueError("Basic parent current source aliases/omits an actual canonical owner")
    result=[]
    for item in head["owners"]:
        declaration=expected.pop(item["name"],None)
        if declaration is None:raise ValueError("Basic parent head order contains another current owner")
        result.append(owner_record(BasicConnectedOwner(declaration.qualified_name,declaration.layout,
            struct.unpack("<H",struct.pack("<e",declaration.shared_scale))[0],"root",None,None)))
    return tuple(result),plan


class BasicConnectedParentSource:
    def __init__(self,key,engine,parent_id,metadata_sha,policy,*,metadata_scope=None,cancelled=None):
        if key is not _KEY:raise TypeError("Basic connected parent FILE source has no caller-issued constructor")
        from .offload import ResourcePolicy
        if type(policy)is not ResourcePolicy:raise TypeError("Basic parent reads need the actual destination ResourcePolicy")
        if (type(parent_id)is not str or not _ID.fullmatch(parent_id)or type(metadata_sha)is not str or not _HASH.fullmatch(metadata_sha)
                or metadata_scope is not None and not callable(metadata_scope)or cancelled is not None and not callable(cancelled)):
            raise ValueError("Basic original parent needs its exact reviewed identity and Root raw digest")
        self.engine=Path(engine).resolve();self.parent_id=parent_id;self.policy=policy
        self.thread,self.closed,self.busy=threading.get_ident(),False,False
        self.handles,self.admissions,self.readers=[],[],{}
        self.metadata=self.generation=self.record=self.owners=None
        self.metadata_tree={}
        self.rng_streams=None
        self.tensor_digests={}
        self.metadata_scope,self.cancelled=metadata_scope,cancelled
        self.buffer=None
        _PARENTS.add(self);_CUSTODY.add(self)
        _PRIMORDIAL[self]=(self.engine,parent_id,policy,self.thread,metadata_scope,cancelled,
            self.handles,self.admissions,self.readers,self.tensor_digests,self.metadata_tree)
        _DOCS[self]=[]
        _METADATA_PATHS[self]={():""}
        _GRANTS[self]=();_HELD_FDS[self]=()
        self._admit(4*_CHUNK,"Basic original parent FD read/cache windows")
        self.buffer=bytearray(_CHUNK)
        _BUFFERS[self]=self.buffer
        loaded=self._json("brain.json",expected=metadata_sha)
        config=loaded.get("config",{});descriptor=config.get("native_architecture",{})
        version=descriptor.get("formatVersion")
        if (loaded.get("brain_id")!=parent_id or loaded.get("format")!="omni-cortex-engine"
                or version not in(6,7)or type(version)is not int or config.get("origin_kind")!="ground-up"):
            raise ValueError("Basic connected input is not its actual saved Basic parent")
        if version==6:
            from .basic_native_architecture import validate_basic_native_architecture
            validate_basic_native_architecture(descriptor)
        else:validate_basic_connected_architecture(descriptor)
        self.metadata=loaded;self.record=loaded.get("basicNativeDomain")
        self.metadata_tree[()]=loaded
        if type(self.record)is not dict or self.record.get("sourceId")!=parent_id:
            raise ValueError("Basic connected parent has another original domain identity")
        if version==7:
            from .basic_connected_state import validate_basic_connected_domain_state
            validate_basic_connected_domain_state(self.record)
            if self.record["constructor"]!=descriptor:raise ValueError("Basic7 actual current state differs from its immutable constructor")
        pointer=loaded.get("mutable_state")
        if(type(pointer)is not dict or pointer.get("format")!="omni-mutable-state"or pointer.get("formatVersion")!=1
                or pointer.get("generationManifest")!="generations/"+str(pointer.get("activeGeneration"))+"/manifest.json"
                or pointer.get("contentSha256")!=pointer.get("activeGeneration")):
            raise ValueError("Basic connected parent lost its real selected MSS pointer")
        generation=self._json("state/"+pointer["generationManifest"],expected=pointer.get("generationManifestSha256"))
        body={name:value for name,value in generation.items()if name!="contentSha256"}
        if (generation.get("brainId")!=parent_id or generation.get("contentSha256")!=pointer["activeGeneration"]
                or _sha(_canonical(body))!=pointer["activeGeneration"]
                or generation.get("metadata",{}).get("basicNativeDomain")!=self.record
                or generation.get("metadata",{}).get("basicLearning")!=self.record.get("learningHead")
                or loaded.get("basicLearning")!=self.record.get("learningHead")
                or generation.get("metadata",{}).get("basicBirth")!=loaded.get("basicBirth")):
            raise BasicSourceIntegrityError("Basic parent Root and actual MSS source/head/birth differ")
        self.generation=generation
        if version==6:self.owners,born_plan=_solo_owners(loaded)
        else:
            values=self.record.get("ownerLayouts")
            if type(values)is not list:raise ValueError("Merged Basic parent omitted its current exact owner layout frontier")
            self.owners=tuple(owner_record(parse_owner(value))for value in values)
            if tuple(value["name"]for value in self.owners)!=tuple(item["name"]for item in self.record["learningHead"]["owners"]):
                raise ValueError("Merged Basic parent current layout/head order differs")
        for role in("core","plasticity","optimizer"):
            spec=generation.get("roles",{}).get(role)
            if(type(spec)is not dict or spec.get("path")!="blobs/"+str(spec.get("sha256"))+".safetensors"
                    or type(spec.get("bytes"))is not int or spec["bytes"]<10):
                raise ValueError("Basic parent has another current MSS role descriptor")
            entry=self._open("state/"+spec["path"],spec["sha256"],spec["bytes"])
            handle=entry[1];handle.seek(0);prefix=handle.read(8)
            length=struct.unpack("<Q",prefix)[0]if len(prefix)==8 else 0
            if not 2<=length<=min(100_000_000,entry[2][3]-8):raise ValueError("Basic parent role header exceeds its real file")
            self._admit(16*length+_CHUNK,"Basic preserved-parent bounded role headers")
            self.require();self.readers[role]=_HeldBasicRole(_KEY,self,role,entry,length);self.require()
        self._validate_streams()
        self.rng_streams=self._validate_rng_streams()
        self._validate_controls()
        self._validate_identity()
        if version==6:self._validate_solo_birth(born_plan)
        self._read_metadata_tree()
        if version==7:self._validate_connected_birth()
        seal=_sha(_canonical((loaded,generation,self.owners)))
        _ORIGINS[self]=(self.engine,parent_id,policy,self.thread,self.metadata,self.record,self.generation,self.owners,
            tuple(self.handles),tuple(self.readers.items()),self.buffer,seal,self.rng_streams,tuple(sorted(self.tensor_digests.items())),
            tuple(self.metadata_tree.items()))
        self.require()
    def _admit(self,amount,purpose):
        self.require()
        admission=_Admission(self.policy)
        _GRANTS[self]+= (admission,)
        self.admissions.append(admission)
        if self in _ADMITTING:raise RuntimeError("Basic original parent admission cannot reenter")
        _ADMITTING.add(self)
        try:
            with self.metadata_scope(amount,purpose)if self.metadata_scope is not None else nullcontext():
                admission.reserve(amount,purpose)
        finally:_ADMITTING.discard(self)
        self.require()
    def _open(self,relative,expected,size=None):
        if (type(relative)is not str or not relative or relative.startswith("/")or "\\"in relative
                or any(part in("",".","..")for part in relative.split("/"))
                or expected is not None and(type(expected)is not str or not _HASH.fullmatch(expected))):
            raise ValueError("Basic parent FILE path/hash is not its exact contained original association")
        path=self.engine
        for part in relative.split("/"):
            path=path/part
            if path.is_symlink():raise ValueError("Basic original parent refuses a symbolic-link FILE association")
        fd=os.open(path,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0));handle=os.fdopen(fd,"rb",buffering=0)
        stamp=_stamp(os.fstat(handle.fileno()));entry=(path,handle,stamp,expected)
        _HELD_FDS[self]+=(entry,)
        self.handles.append(entry)
        if not stat.S_ISREG(stamp[2])or _stamp(path.stat(follow_symlinks=False))!=stamp:
            raise BasicSourceIntegrityError("Basic parent original held FD is not its current regular FILE")
        if size is not None and stamp[3]!=size:raise ValueError("Basic parent actual file differs from its original extent")
        if expected is not None and self._hash(entry)!=expected:raise BasicSourceIntegrityError("Basic parent original FD raw hash differs")
        return entry
    def _hash(self,entry):
        path,handle,before,_expected=entry
        if _stamp(os.fstat(handle.fileno()))!=before or _stamp(path.stat(follow_symlinks=False))!=before:
            raise BasicSourceIntegrityError("Basic parent lost its original FD/path identity")
        handle.seek(0);result=hashlib.sha256();remaining=before[3]
        while remaining:
            if self.cancelled is not None and self.cancelled():raise InterruptedError("Basic preserved-parent read stopped")
            take=handle.readinto(memoryview(self.buffer)[:min(len(self.buffer),remaining)])
            if not take:raise ValueError("Basic parent original FD ended early")
            result.update(memoryview(self.buffer)[:take]);remaining-=take
        if _stamp(os.fstat(handle.fileno()))!=before or _stamp(path.stat(follow_symlinks=False))!=before:
            raise BasicSourceIntegrityError("Basic parent changed during its bounded original FD hash")
        return result.hexdigest()
    def _json(self,relative,expected):
        entry=self._open(relative,expected)
        self._admit(8*entry[2][3]+_CHUNK,"Basic preserved-parent original Root/MSS JSON")
        entry[1].seek(0);raw=entry[1].read(entry[2][3]+1)
        if len(raw)!=entry[2][3]or expected is not None and _sha(raw)!=expected:
            raise BasicSourceIntegrityError("Basic parent JSON changed after its actual admission")
        self.require();value=json.loads(raw,object_pairs_hook=_unique)
        _DOCS[self].append((value,_sha(_canonical(value))))
        return value
    def _read_metadata_tree(self):
        """Retain original nested constructor geometry, NOT old weight loads.

        The current selected parent's own role FDs remain the only current
        canonical weight source. Nested original Root files supply their
        immutable configs/ancestry; no parent model is constructed or copied.
        """
        pending=[((),"",self.metadata)]
        while pending:
            ancestry,engine_relative,metadata=pending.pop()
            descriptor=metadata["config"]["native_architecture"]
            if descriptor["formatVersion"]==6:continue
            connected=metadata.get("connected_regions")
            if(type(connected)is not dict or connected.get("format")!="omni-connected-native-regions"or connected.get("formatVersion")!=1
                    or type(connected.get("regions"))is not list or len(connected["regions"])!=len(descriptor["regions"])):
                raise ValueError("Basic7 parent omitted its actual preserved nested geometry/ancestry descriptor")
            body={name:item for name,item in connected.items()if name!="sha256"}
            if _sha(_canonical(body))!=connected.get("sha256")or connected["sha256"]!=descriptor["connectedDescriptorSha256"]:
                raise BasicSourceIntegrityError("Basic7 parent changed its existing connected-region descriptor")
            for index,(declaration,region)in enumerate(zip(connected["regions"],descriptor["regions"])):
                if(type(declaration)is not dict or declaration.get("regionId")!=region["regionId"]
                        or declaration.get("parentId")!=region["sourceId"]or declaration.get("metadataSha256")!=region["metadataSha256"]):
                    raise ValueError("Basic7 original nested region has another saved parent binding")
                path=declaration.get("enginePath")
                if type(path)is not str or not path.startswith("engine/"):
                    raise ValueError("Basic7 original nested Root is not inside its retained engine closure")
                base=engine_relative.rsplit("/",1)[0]if engine_relative else""
                relative=(base+"/"if base else"")+path
                if not engine_relative:relative=path[len("engine/"):]
                saved=self._json(relative+"/brain.json",declaration["metadataSha256"])
                if(saved.get("brain_id")!=declaration["parentId"]or saved.get("config")!=declaration.get("config")
                        or type(saved.get("config"))is not dict):
                    raise ValueError("Basic7 nested original Root/config changed from its actual descriptor")
                child=ancestry+(index,)
                if child in self.metadata_tree:raise ValueError("Basic7 nested metadata path was aliased")
                if len(self.metadata_tree)>len(self.owners):raise ValueError("Basic7 metadata recursion exceeds its actual finite learned-owner closure")
                self.metadata_tree[child]=saved
                _METADATA_PATHS[self][child]=relative
                pending.append((child,relative,saved))
        self.require()
    def _validate_streams(self,*,reader=None,record=None,owners=None,collect=True):
        from .basic_ternary_codec import _group_rank,_valid_scale_bits
        from .basic_ternary_layout import group_bit_span
        from .basic_ternary_layout import BasicOwnerLayout
        reader=self.readers["core"]if reader is None else reader
        record=self.record if record is None else record;owners=self.owners if owners is None else owners
        head={item["name"]:item for item in record["learningHead"]["owners"]}
        if len(head)!=len(owners)or any(type(item.get("epoch"))is not int or not 0<=item["epoch"]<1<<53
                or set(item)!={"name","epoch","streams"}for item in record["learningHead"]["owners"]):
            raise ValueError("Basic parent head has another exact epoch/current owner schema")
        for declaration in owners:
            item=head[declaration["name"]];layout=BasicOwnerLayout(declaration["rows"],declaration["columns"],declaration["bias"])
            for key,spec in(("weights",layout.weights),("bias",layout.bias_stream)):
                if spec is None:continue
                names=("_basic_codes","_basic_scales_le")if key=="weights"else("_basic_bias_codes","_basic_bias_scales_le")
                for name,amount in zip(names,(spec.code_bytes,spec.scale_bytes)):
                    actual=reader.specs.get(declaration["name"]+"."+name)
                    if actual is None or actual.dtype!=torch.uint8 or actual.shape!=(amount,):
                        raise ValueError("Basic parent canonical role does not match its exact original declared byte layout")
                    digest=hashlib.sha256()
                    for chunk in reader.byte_chunks(declaration["name"]+"."+name):digest.update(chunk)
                    if digest.hexdigest()!=item["streams"][name]:raise BasicSourceIntegrityError("Basic parent stream differs from its actual current head")
                    if collect:self.tensor_digests[("core",declaration["name"]+"."+name)]=digest.hexdigest()
                codes=_SliceWindow(reader,declaration["name"]+"."+names[0]);scales=_SliceWindow(reader,declaration["name"]+"."+names[1])
                if spec.code_bits%8 and codes.read(spec.code_bytes-1,1)[0]>> (spec.code_bits%8):
                    raise ValueError("Basic parent canonical stream has nonzero reserved tail bits")
                for group in range(spec.groups):
                    span=group_bit_span(spec,group)
                    _group_rank(codes.read(span.byte_start,span.byte_count),span)
                    raw=scales.read(group*2,2);_valid_scale_bits(raw[0]|raw[1]<<8)
                del codes,scales
        self.require()
    def _validate_identity(self,*,metadata=None,generation=None,readers=None,prefix=""):
        from .basic_identity_transport import identity_links,_identity_generation
        metadata=self.metadata if metadata is None else metadata
        generation=self.generation if generation is None else generation
        readers=self.readers if readers is None else readers
        prefix=prefix+"/"if prefix else""
        parent_id=metadata["brain_id"]
        links=identity_links(metadata);roles={role:{parent_id}for role in("core","plasticity","optimizer")}
        for index,entry in enumerate(links):
            saved=entry["sourceRoot"]
            before=self._json(prefix+saved["path"],saved["sha256"])
            if (before.get("brain_id")!=entry["sourceId"]or before.get("mutable_state")!=entry["sourceState"]
                    or before.get("basicBirth")!=metadata["basicBirth"]or identity_links(before)!=links[:index]):
                raise ValueError("Basic parent transport has no exact original Root prefix")
            old=self._json(prefix+"state/"+entry["sourceState"]["generationManifest"],entry["sourceState"]["generationManifestSha256"])
            new=self._json(prefix+"state/"+entry["targetState"]["generationManifest"],entry["targetState"]["generationManifestSha256"])
            for value,pointer in((old,entry["sourceState"]),(new,entry["targetState"])):
                body={key:item for key,item in value.items()if key!="contentSha256"}
                if value.get("contentSha256")!=pointer["activeGeneration"]or _sha(_canonical(body))!=pointer["activeGeneration"]:
                    raise BasicSourceIntegrityError("Basic parent transport MSS content hash changed")
            if (old.get("brainId")!=entry["sourceId"]or new.get("brainId")!=entry["targetId"]
                    or _identity_generation(old,entry["targetId"])!=new or old["metadata"].get("basicNativeDomain")!=before.get("basicNativeDomain")
                    or old["metadata"].get("basicBirth")!=metadata["basicBirth"]):
                raise ValueError("Basic parent identity changed more than its exact association")
            for role in roles:
                if new["roles"][role]==generation["roles"][role]:roles[role].update((entry["sourceId"],entry["targetId"]))
        for role,reader in readers.items():
            if reader.metadata["brain_id"]not in roles[role]:raise ValueError("Basic parent role header has no verified original identity transport")
    def _validate_solo_birth(self,plan,metadata=None):
        from .basic_brain_factory import basic_brain_plan_record
        from .basic_whole_brain_catalog import basic_catalog_data_digest
        from .basic_origin import _replay
        birth=(self.metadata if metadata is None else metadata).get("basicBirth")
        fields={"format","version","sourceId","constructorSha256","learningHead","parameterChecksum","logicalParameters","torchVersion","byteOrder"}
        if (type(birth)is not dict or set(birth)!=fields or birth["format"]!="omni-basic-native-birth"or type(birth["version"])is not int
                or birth["version"]!=1 or birth["byteOrder"]!="little"
                or birth["constructorSha256"]!=basic_catalog_data_digest(basic_brain_plan_record(plan))
                or type(birth["logicalParameters"])is not int or birth["logicalParameters"]!=sum(value.layout.logical_parameters for value in plan.owner_declarations)):
            raise ValueError("Basic parent birth DATA differs from its exact original constructor")
        head=birth["learningHead"]
        if (type(head)is not dict or set(head)!={"format","version","sourceId","sequence","rngSha256","owners"}
                or head["format"]!="omni-basic-learning-head"or type(head["version"])is not int or head["version"]!=1
                or head["sourceId"]!=birth["sourceId"]or type(head["sequence"])is not int or head["sequence"]!=0
                or type(head["owners"])is not list or any(type(item)is not dict or set(item)!={"name","epoch","streams"}
                    or type(item["epoch"])is not int or item["epoch"]!=0 for item in head["owners"])):
            raise ValueError("Basic parent initial birth head is not its exact zero-epoch factory source")
        streams,rng,checksum=_replay(plan,tuple(item["name"]for item in head["owners"]))
        if head["rngSha256"]!=rng or birth["parameterChecksum"]!=checksum or any(item["streams"]!=streams[item["name"]]for item in head["owners"]):
            raise BasicSourceIntegrityError("Basic parent birth fails bounded independent factory replay (parent RNG untouched)")
        self.require()

    def _validate_connected_birth(self):
        """Original retained FILE closure plus NEW-only genesis, never a flag."""
        from .basic_connected_birth import verify_basic_connected_birth_genesis
        from .basic_connected_state import validate_basic_connected_domain_state,rng_records
        from .basic_identity_transport import identity_links
        from .basic_whole_brain_catalog import basic_catalog_data_digest
        # Deepest original records first. A nested birth cannot attest itself
        # by merely copying an ancestor's digest into a newer descriptor.
        generations={():self.generation}
        for ancestry,metadata in sorted(self.metadata_tree.items(),key=lambda item:len(item[0]),reverse=True):
            self.require();descriptor=metadata["config"]["native_architecture"]
            identity_links(metadata)
            if descriptor["formatVersion"]==6:
                _owners,plan=_solo_owners(metadata);self._validate_solo_birth(plan,metadata)
                continue
            record=validate_basic_connected_domain_state(metadata["basicNativeDomain"])
            if record["constructor"]!=descriptor:raise ValueError("Basic original connected ancestry lost its immutable constructor")
            birth=verify_basic_connected_birth_genesis(metadata["basicBirth"],descriptor)
            for index,(region,original)in enumerate(zip(descriptor["regions"],birth["parents"])):
                path=ancestry+(index,);before=self.metadata_tree[path];prefix=_METADATA_PATHS[self][path]
                pointer=before["mutable_state"]
                if(before["brain_id"]!=region["sourceId"]or basic_catalog_data_digest(before["basicNativeDomain"])!=region["domainSha256"]
                        or basic_catalog_data_digest(before["basicBirth"])!=region["birthSha256"]
                        or pointer["activeGeneration"]!=region["stateGeneration"]
                        or pointer["generationManifestSha256"]!=region["generationManifestSha256"]
                        or before["basicNativeDomain"]["learningHead"]!=original["learningHead"]):
                    raise BasicSourceIntegrityError("Basic connected birth does not bind the exact retained original Root/head/birth")
                generation=generations.get(path)
                if generation is None:
                    generation=self._json(prefix+"/state/"+pointer["generationManifest"],pointer["generationManifestSha256"])
                    body={key:value for key,value in generation.items()if key!="contentSha256"}
                    if(generation.get("brainId")!=before["brain_id"]or generation.get("contentSha256")!=pointer["activeGeneration"]
                            or _sha(_canonical(body))!=pointer["activeGeneration"]
                            or generation.get("metadata",{}).get("basicNativeDomain")!=before["basicNativeDomain"]
                            or generation.get("metadata",{}).get("basicBirth")!=before["basicBirth"]
                            or generation.get("metadata",{}).get("basicLearning")!=original["learningHead"]):
                        raise BasicSourceIntegrityError("Basic retained birth ancestry changed its original selected MSS")
                    generations[path]=generation
                roles={}
                for role in("core","plasticity","optimizer"):
                    spec=generation["roles"][role]
                    if({key:spec[key]for key in("sha256","bytes")}!=original["roles"][role]
                            or spec["path"]!="blobs/"+spec["sha256"]+".safetensors"):
                        raise ValueError("Basic retained birth changed one exact original raw MSS role")
                    entry=self._open(prefix+"/state/"+spec["path"],spec["sha256"],spec["bytes"])
                    entry[1].seek(0);raw=entry[1].read(8)
                    length=struct.unpack("<Q",raw)[0]if len(raw)==8 else 0
                    if not 2<=length<=min(100_000_000,entry[2][3]-8):raise ValueError("Basic retained birth role header exceeds its actual FILE")
                    self._admit(16*length+_CHUNK,"Basic original connected ancestry role header")
                    roles[role]=_HeldBasicRole(_KEY,self,role,entry,length)
                self._validate_identity(metadata=before,generation=generation,readers=roles,prefix=prefix)
                old_record=before["basicNativeDomain"]
                owners=old_record["ownerLayouts"]if region["formatVersion"]==7 else _solo_owners(before)[0]
                self._validate_streams(reader=roles["core"],record=old_record,owners=owners,collect=False)
                expected=({"root":{"key":"state.basic_private_rng","sha256":old_record["learningHead"]["rngSha256"]}}
                    if region["formatVersion"]==6 else rng_records(old_record["rngBank"]))
                if tuple(expected)!=tuple(item["streamId"]for item in region["rngStreams"]):
                    raise ValueError("Basic retained birth lost an original complete learning-RNG bank")
                for item in region["rngStreams"]:
                    spec=roles["plasticity"].specs[expected[item["streamId"]]["key"]]
                    if spec.dtype!=torch.uint8 or spec.shape!=(item["bytes"],):raise ValueError("Basic original birth RNG has another exact U8 extent")
                    digest=hashlib.sha256()
                    for block in roles["plasticity"].byte_chunks(expected[item["streamId"]]["key"]):digest.update(block)
                    if digest.hexdigest()!=item["sha256"]or expected[item["streamId"]]["sha256"]!=item["sha256"]:
                        raise BasicSourceIntegrityError("Basic connected birth replaced an original regional learning-RNG state")
        self.require()
    def _validate_rng_streams(self):
        reader=self.readers["plasticity"]
        version=self.metadata["config"]["native_architecture"]["formatVersion"]
        if version==6:
            values=({"streamId":"root","key":"state.basic_private_rng","sha256":self.record["learningHead"]["rngSha256"]},)
        else:
            from .basic_connected_state import rng_records
            values=tuple(rng_records(self.record["rngBank"]).values())
        result=[];seen=set()
        for value in values:
            stream,key=value["streamId"],value["key"]
            if type(stream)is not str or not _ID.fullmatch(stream)or stream in seen or key!=("state.basic_private_rng"if stream=="root"else"state.basic_connected_rng."+stream):
                raise ValueError("Basic parent private learning-RNG streams are duplicated/relabelled")
            seen.add(stream);spec=reader.specs.get(key)
            if spec is None or spec.dtype!=torch.uint8 or len(spec.shape)!=1 or not 1<=spec.byte_count<=65536:
                raise ValueError("Basic parent private RNG has another original CPU U8 extent")
            if version==7 and value["bytes"]!=spec.byte_count:raise ValueError("Basic7 RNG extent differs from its actual original FD tensor")
            digest=hashlib.sha256()
            for chunk in reader.byte_chunks(key):digest.update(chunk)
            if digest.hexdigest()!=value["sha256"]:raise BasicSourceIntegrityError("Basic parent private RNG raw bytes differ from its original head")
            self.tensor_digests[("plasticity",key)]=digest.hexdigest()
            result.append((stream,key,spec.byte_count,value["sha256"]))
        if"root"not in seen or any(value["rngStream"]not in seen for value in self.owners):
            raise ValueError("Basic parent owner lost its actual original learning-RNG stream")
        return tuple(result)
    def _validate_controls(self):
        from .basic_brain_restore import _records,_HOST
        controls=_records(self.record["controls"]);activity=_records(self.record["activity"])
        expected=set(controls)
        for value in self.owners:
            expected.update(value["name"]+"."+name for name in ("_basic_codes","_basic_scales_le"))
            if value["bias"]:expected.update(value["name"]+"."+name for name in("_basic_bias_codes","_basic_bias_scales_le"))
        if set(self.readers["core"].specs)!=expected:raise ValueError("Basic parent core includes a missing/foreign learned or nonweight field")
        for role,values in(("core",controls),("plasticity",activity)):
            reader=self.readers[role]
            for name,(dtype,shape,amount,digest)in values.items():
                spec=reader.specs.get(name)
                if spec is None or(spec.dtype,spec.shape,spec.byte_count)!=(dtype,shape,amount):
                    raise ValueError("Basic parent activity/control extent differs from the exact original record")
                actual=hashlib.sha256()
                for chunk in reader.byte_chunks(name):actual.update(chunk)
                if actual.digest()!=digest:raise BasicSourceIntegrityError("Basic parent activity/control raw bytes differ")
                self.tensor_digests[(role,name)]=actual.hexdigest()
        allowed=set(activity)|{item[1]for item in self.rng_streams}|_HOST
        if set(self.readers["plasticity"].specs)-allowed:raise ValueError("Basic parent contains foreign strength/master/global-RNG plasticity")
        for name in set(self.readers["plasticity"].specs)&_HOST-set(activity):
            actual=hashlib.sha256()
            for chunk in self.readers["plasticity"].byte_chunks(name):actual.update(chunk)
            self.tensor_digests[("plasticity",name)]=actual.hexdigest()
        from .offload import _encode_safe_tree
        if self.readers["optimizer"].specs or self.generation.get("optimizerStructure")!=_encode_safe_tree({"state":{},"param_groups":[]},{}):
            raise ValueError("Basic parent cannot preserve a floating learned optimizer/master")
    def complete_state_digest(self):
        """Exact current tensors/RNG/activity/host/pending state, not ancestry alone.

        Root storage/name associations are excluded; original tensor payload
        hashes, shapes, epochs, every RNG stream and all other saved controls
        remain. Distinct parent histories are retained by the parent alias
        manifest even when this complete neural state is identical.
        """
        self.require()
        root=json.loads(_canonical(self.metadata))
        for name in("brain_id","name","mutable_state","substrate","basicNativeDomain","basicLearning","basicBirth",
                "basicBirthIdentity","basicIdentityTransport","whole_brain_catalog","whole_brain_catalog_lineage"):
            root.pop(name,None)
        if type(root.get("config"))is dict:root["config"].pop("name",None)
        domain=json.loads(_canonical(self.record));domain["sourceId"]="<current-owner>"
        domain["learningHead"]["sourceId"]="<current-owner>"
        birth=json.loads(_canonical(self.metadata["basicBirth"]));birth["sourceId"]="<birth-owner>"
        if type(birth.get("learningHead"))is dict:birth["learningHead"]["sourceId"]="<birth-owner>"
        tensors=tuple((role,name,str(self.readers[role].specs[name].dtype),self.readers[role].specs[name].shape,sha)
            for(role,name),sha in _ORIGINS[self][13])
        return _sha(_canonical({"domain":domain,"birth":birth,"tensors":tensors,"rng":self.rng_streams,
            "replay":self.generation["replay"],"hostAndPending":root}))
    def summary(self):
        """Current FILE-bound DATA for descriptor construction, not authority."""
        self.require()
        from .basic_whole_brain_catalog import basic_catalog_data_digest
        descriptor=self.metadata["config"]["native_architecture"]
        shape=descriptor["shape"]
        complete_state_sha256=self.complete_state_digest()
        return {"regionId":"r"+complete_state_sha256[:32],"sourceId":self.parent_id,"formatVersion":descriptor["formatVersion"],
            "metadataSha256":self.handles[0][3],"stateGeneration":self.metadata["mutable_state"]["activeGeneration"],
            "generationManifestSha256":self.metadata["mutable_state"]["generationManifestSha256"],
            "domainSha256":basic_catalog_data_digest(self.record),"birthSha256":basic_catalog_data_digest(self.metadata["basicBirth"]),
            "constructorSha256":basic_catalog_data_digest(self.record["constructor"]),"completeStateSha256":complete_state_sha256,
            "rngStreams":[{"streamId":stream,"bytes":size,"sha256":sha}for stream,_key,size,sha in self.rng_streams],
            "dModel":shape["dModel"],"vsaDimensions":shape["vsaDimensions"],"owners":list(self.owners)}
    def require(self):
        if self not in _PARENTS or self.closed or self in _CLOSING or self.thread!=threading.get_ident():
            raise TypeError("Basic preserved-parent FILE source lost its actual original issuer/thread")
        original_base=_PRIMORDIAL.get(self)
        if (original_base is None or(self.engine,self.parent_id,self.policy,self.thread,self.metadata_scope,self.cancelled)!=original_base[:6]
                or any(actual is not expected for actual,expected in zip((self.handles,self.admissions,self.readers,self.tensor_digests,self.metadata_tree),original_base[6:]))):
            raise BasicSourceIntegrityError("Basic parent changed its pre-first-quota original path/policy/owner binding")
        if self in _BUFFERS:_require_buffer(self)
        if tuple(self.admissions)!=_GRANTS.get(self)or tuple(self.handles)!=_HELD_FDS.get(self):
            raise BasicSourceIntegrityError("Basic parent substituted an actual privately retained quota/FD owner")
        if any(_sha(_canonical(document))!=digest for document,digest in _DOCS[self]):
            raise BasicSourceIntegrityError("Basic earlier original decoded metadata changed in a later admission callback")
        original=_ORIGINS.get(self)
        if original is not None and ((self.engine,self.parent_id,self.policy,self.thread,self.metadata,self.record,self.generation,self.owners,
                tuple(self.handles),tuple(self.readers.items()),self.buffer)!=original[:11]
                or _sha(_canonical((self.metadata,self.generation,self.owners)))!=original[11]or self.rng_streams is not original[12]
                or tuple(sorted(self.tensor_digests.items()))!=original[13]or tuple(self.metadata_tree.items())!=original[14]):
            raise BasicSourceIntegrityError("Basic preserved-parent metadata/FD/reader binding changed")
        for path,handle,stamp,_expected in self.handles:
            if _stamp(os.fstat(handle.fileno()))!=stamp or _stamp(path.stat(follow_symlinks=False))!=stamp:
                raise BasicSourceIntegrityError("Basic preserved-parent currentness changed")
        for reader in self.readers.values():reader.require()
        return self
    def close(self):
        if self in _CLOSED:return
        if self.thread!=threading.get_ident()or self.busy or self in _ADMITTING:
            raise RuntimeError("Basic parent FILE cleanup cannot replace/reenter its original owner")
        self.busy=True;_CLOSING.add(self)
        try:
            if tuple(self.handles)!=_HELD_FDS.get(self)or tuple(self.admissions)!=_GRANTS.get(self):
                raise BasicSourceIntegrityError("Basic parent cleanup refuses foreign FD/quota mirrors")
            while _HELD_FDS[self]:
                original=_HELD_FDS[self]
                original[-1][1].close()
                if tuple(self.handles)!=original:raise BasicSourceIntegrityError("Basic parent FD retirement changed original custody")
                self.handles.pop();_HELD_FDS[self]=original[:-1]
            self.readers.clear();self.tensor_digests.clear();self.metadata_tree.clear();_DOCS[self].clear()
            self.metadata=self.record=self.generation=self.owners=self.buffer=self.rng_streams=None
            while _GRANTS[self]:
                original=_GRANTS[self];original[-1].close()
                if tuple(self.admissions)!=original:raise BasicSourceIntegrityError("Basic parent quota retirement changed original custody")
                self.admissions.pop();_GRANTS[self]=original[:-1]
            self.closed=True;_CLOSED.add(self)
            _ORIGINS.pop(self,None);_PRIMORDIAL.pop(self,None);_BUFFERS.pop(self,None);_DOCS.pop(self,None)
            _METADATA_PATHS.pop(self,None)
            _GRANTS.pop(self,None);_HELD_FDS.pop(self,None);_CUSTODY.discard(self)
        finally:self.busy=False


def open_basic_connected_parent(engine,*,parent_id,metadata_sha256,policy,metadata_scope=None,cancelled=None):
    source=object.__new__(BasicConnectedParentSource)
    try:
        BasicConnectedParentSource.__init__(source,_KEY,engine,parent_id,metadata_sha256,policy,
            metadata_scope=metadata_scope,cancelled=cancelled)
        return source
    except BaseException as error:
        error.retirement_owner=source
        if source in _PARENTS:
            try:source.close()
            except BaseException as cleanup:error.basic_connected_parent_cleanup_error=cleanup
        raise


def require_basic_connected_parent(value):
    if type(value)is not BasicConnectedParentSource or value not in _PARENTS:
        raise TypeError("Basic connected parent needs its actual privately issued FILE reader")
    return value.require()
