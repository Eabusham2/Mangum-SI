"""Original Main parent-index association for a real owned merge stage.

generationSha256 is the existing whole-host frozen seal. It is NOT a Root
JSON hash, MSS generation or neural-state digest. This reader preserves that
association and independently binds every used native FD to the SAME actual
parents.jsonl file. It deliberately does not claim to recompute Main's
DFS/locale/SQLite-snapshot whole-tree seal from SQL-ordered index rows.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
from types import MappingProxyType
from typing import NamedTuple
import weakref

from .basic_substrate import _Admission
from .basic_packed_owner import BasicSourceIntegrityError

_KEY=object()
_INDEXES,_ORIGINS=weakref.WeakSet(),weakref.WeakKeyDictionary()
_FILES=weakref.WeakKeyDictionary()
_CLOSED=weakref.WeakSet()
_GRANTS=weakref.WeakKeyDictionary()
_CUSTODY=set()
_ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_HASH=re.compile(r"[a-f0-9]{64}")
_WINDOW=65536


class BasicConnectedParentSeal(NamedTuple):
    parent_id:str
    name:str
    generation_sha256:str
    ancestry:tuple
    engine_path:str


def _stamp(value):return value.st_dev,value.st_ino,value.st_mode,value.st_size,value.st_mtime_ns,value.st_ctime_ns


def _relative(value):
    if(type(value)is not str or not value or value.startswith("/")or "\\"in value or any(part in("",".","..")for part in value.split("/"))):
        raise ValueError("Basic parent index path is outside its actual owned stage")
    return value


def _unique(values):
    result={}
    for key,value in values:
        if key in result:raise ValueError("Basic original parent index contains duplicate JSON fields")
        result[key]=value
    return result


class BasicConnectedParentIndex:
    def __init__(self,key,root,declarations,policy,*,metadata_scope=None,cancelled=None):
        if key is not _KEY:raise TypeError("Basic parent indexes have no serialized issuer")
        from .offload import ResourcePolicy
        if(type(policy)is not ResourcePolicy or type(declarations)is not tuple or len(declarations)<2
                or metadata_scope is not None and not callable(metadata_scope)or cancelled is not None and not callable(cancelled)):
            raise TypeError("Basic parent index needs the actual destination policy and finite original requests")
        requests={}
        for value in declarations:
            if(type(value)is not dict or set(value)!={"brainId","enginePath","generationSha256"}
                    or type(value["brainId"])is not str or not _ID.fullmatch(value["brainId"])or value["brainId"]in requests
                    or type(value["generationSha256"])is not str or not _HASH.fullmatch(value["generationSha256"])):
                raise ValueError("Basic parent request changed its exact staged identity/seal schema")
            requests[value["brainId"]]=(_relative(value["enginePath"]),value["generationSha256"])
        self.root,self.policy,self.thread=Path(root).resolve(),policy,threading.get_ident()
        self.path=self.root/"merge"/"parents.jsonl";self.file=None;self.admissions=[]
        self.closed,self.busy=False,False;self.buffer=None;self.seals=None;self.digest=None;self.max_line=0
        self.metadata_scope,self.cancelled=metadata_scope,cancelled
        _INDEXES.add(self);_CUSTODY.add(self)
        _GRANTS[self]=()
        if (self.root/"merge").is_symlink()or self.path.is_symlink():raise ValueError("Basic parent index refuses symbolic links")
        fd=os.open(self.path,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0))
        self.file=os.fdopen(fd,"rb",buffering=0);self.identity=_stamp(os.fstat(self.file.fileno()))
        _FILES[self]=(self.root,self.policy,self.thread,self.path,self.file,self.identity,self.metadata_scope,self.cancelled,self.admissions)
        if not stat.S_ISREG(self.identity[2]):raise ValueError("Basic parent index is not its actual regular Main file")
        self._admit(2*_WINDOW,"Basic original merge parent-index FD scan window")
        self.buffer=bytearray(_WINDOW)
        remaining=self.identity[3];digest=hashlib.sha256();current=0;maximum=0
        while remaining:
            self._check_file()
            take=self.file.readinto(memoryview(self.buffer)[:min(_WINDOW,remaining)])
            if not take:raise ValueError("Basic original parent index ended early")
            block=memoryview(self.buffer)[:take];digest.update(block);remaining-=take
            for byte in block:
                current+=1
                if byte==10:maximum=max(maximum,current);current=0
        if current:raise ValueError("Basic original Main parent index lacks its terminal record newline")
        self.digest,self.max_line=digest.hexdigest(),maximum
        self._admit(16*maximum+65536,"Basic admitted original parent-index JSON/header record")
        self.file.seek(0);header=self._line()
        if(type(header)is not dict or set(header)!={"format","formatVersion","parents"}
                or header["format"]!="omni-full-merge-parent-index"or type(header["formatVersion"])is not int or header["formatVersion"]!=1
                or type(header["parents"])is not list or len(header["parents"])!=len(requests)):
            raise ValueError("Basic parent index is not the original Main-owned complete parent set")
        seals={}
        for value in header["parents"]:
            if(type(value)is not dict or set(value)!={"brainId","name","generationSha256","ancestry"}
                    or value["brainId"]not in requests or value["brainId"]in seals or type(value["name"])is not str
                    or value["generationSha256"]!=requests[value["brainId"]][1]or type(value["ancestry"])is not list
                    or any(type(item)is not str or not _HASH.fullmatch(item)for item in value["ancestry"])
                    or len(set(value["ancestry"]))!=len(value["ancestry"])):
                raise ValueError("Basic actual parent index lost a reviewed full-generation seal/ancestry")
            seals[value["brainId"]]=BasicConnectedParentSeal(value["brainId"],value["name"],value["generationSha256"],
                tuple(value["ancestry"]),requests[value["brainId"]][0])
        self.seals=MappingProxyType(seals)
        _ORIGINS[self]=(self.root,self.policy,self.thread,self.path,self.file,self.identity,self.buffer,self.seals,tuple(self.seals.items()),
            self.digest,self.max_line,self.metadata_scope,self.cancelled,self.admissions)
        self.require()

    def _admit(self,amount,purpose):
        self._check_file();admission=_Admission(self.policy)
        _GRANTS[self]+=(admission,);self.admissions.append(admission)
        if self.busy:raise RuntimeError("Basic parent-index admission cannot reenter")
        self.busy=True
        try:
            if self.metadata_scope is None:admission.reserve(amount,purpose)
            else:
                with self.metadata_scope(amount,purpose):admission.reserve(amount,purpose)
        finally:self.busy=False
        self._check_file()

    def _check_file(self):
        original=_FILES.get(self)
        if(original is None or(self.root,self.policy,self.thread,self.path,self.file,self.identity,self.metadata_scope,self.cancelled)!=original[:8]
                or self.admissions is not original[8]or self in _CLOSED or self.thread!=threading.get_ident()or self.file is None or self.file.closed
                or _stamp(os.fstat(self.file.fileno()))!=original[5]or _stamp(self.path.stat(follow_symlinks=False))!=original[5]):
            raise BasicSourceIntegrityError("Basic original Main parent-index FD/currentness changed")

    def _line(self):
        self._check_file();raw=self.file.readline(self.max_line+1)
        if not raw:return None
        if len(raw)>self.max_line or not raw.endswith(b"\n"):raise ValueError("Basic original parent index record exceeds its admitted extent")
        return json.loads(raw,object_pairs_hook=_unique)

    def require(self):
        if self not in _INDEXES:raise TypeError("Basic parent index lacks its actual private issuer")
        self._check_file();original=_ORIGINS.get(self)
        if tuple(self.admissions)!=_GRANTS.get(self):raise BasicSourceIntegrityError("Basic parent-index actual quota custody was replaced")
        if(original is not None and((self.root,self.policy,self.thread,self.path,self.file,self.identity,self.buffer,self.seals)!=original[:8]
                or tuple(self.seals.items())!=original[8]or(self.digest,self.max_line,self.metadata_scope,self.cancelled)!=original[9:13]
                or self.admissions is not original[13])):
            raise BasicSourceIntegrityError("Basic parent index substituted its original actual FD/request/header binding")
        return self

    def metadata_sha256(self,parent_id):
        self.require()
        if parent_id not in self.seals:raise ValueError("Basic native parent is outside the actual reviewed Main set")
        self.file.seek(0);self._line();found=None
        while True:
            value=self._line()
            if value is None:break
            self._row(value)
            if value["parentId"]==parent_id and value["path"]=="engine/brain.json":
                if found is not None:raise ValueError("Basic parent index aliases its native Root")
                found=value["sha256"]
        self.require()
        if found is None:raise ValueError("Basic parent index omitted its actual native Root raw hash")
        return found

    def _row(self,value):
        if(type(value)is not dict or set(value)!={"parentId","path","sha256","bytes","mode"}
                or value["parentId"]not in self.seals or type(value["sha256"])is not str or not _HASH.fullmatch(value["sha256"])
                or type(value["bytes"])is not int or not 0<=value["bytes"]<1<<53 or type(value["mode"])is not int or not 0<=value["mode"]<=0o777):
            raise ValueError("Basic original Main parent index has another exact row schema")
        _relative(value["path"])

    def bind_parent(self,parent):
        self.require()
        from .basic_connected_source import require_basic_connected_parent
        require_basic_connected_parent(parent)
        seal=self.seals.get(parent.parent_id)
        if seal is None or parent.policy is not self.policy or parent.engine!=self.root.joinpath(*seal.engine_path.split("/")):
            raise TypeError("Basic actual native FD source belongs to another owned stage/parent seal")
        wanted={}
        for path,_handle,identity,sha in parent.handles:
            if type(sha)is not str or not _HASH.fullmatch(sha):raise ValueError("Basic native FD has no original raw source digest")
            wanted[path.relative_to(parent.engine.parent).as_posix()]=(identity[3],sha,identity[2]&0o777)
        self.file.seek(0);self._line();seen=set()
        while True:
            value=self._line()
            if value is None:break
            self._row(value)
            if value["parentId"]!=parent.parent_id or value["path"]not in wanted:continue
            name=value["path"]
            if name in seen or(value["bytes"],value["sha256"],value["mode"])!=wanted[name]:
                raise BasicSourceIntegrityError("Basic native original FD is not the exact Main staged row")
            seen.add(name)
        if seen!=set(wanted):raise ValueError("Basic parent index omitted an actually used native/ancestry FD")
        self.require();require_basic_connected_parent(parent)
        return seal

    def close(self):
        if self in _CLOSED:return
        if self.thread!=threading.get_ident()or self.busy:raise RuntimeError("Basic parent-index cleanup cannot reenter its actual owner")
        self.busy=True
        try:
            # Keep the FD current through real quota retirement; only compact
            # scalar seals remain after the decoded header has retired.
            self.seals=None;self.buffer=None;_ORIGINS.pop(self,None)
            if tuple(self.admissions)!=_GRANTS.get(self):raise BasicSourceIntegrityError("Basic parent-index cleanup refuses foreign quota mirrors")
            while _GRANTS[self]:
                original=_GRANTS[self];original[-1].close()
                if tuple(self.admissions)!=original:raise BasicSourceIntegrityError("Basic parent-index quota close changed original custody")
                self.admissions.pop();_GRANTS[self]=original[:-1];self._check_file()
            if self.file is not None:self.file.close()
            self.closed=True;_CLOSED.add(self);_FILES.pop(self,None);_GRANTS.pop(self,None);_CUSTODY.discard(self)
        finally:self.busy=False


def open_basic_connected_parent_index(root,declarations,policy,*,metadata_scope=None,cancelled=None):
    value=object.__new__(BasicConnectedParentIndex)
    try:
        BasicConnectedParentIndex.__init__(value,_KEY,root,declarations,policy,metadata_scope=metadata_scope,cancelled=cancelled)
        return value
    except BaseException as error:
        error.retirement_owner=value
        if value in _INDEXES:
            try:value.close()
            except BaseException as cleanup:error.basic_parent_index_cleanup_error=cleanup
        raise


def require_basic_connected_parent_index(value,root=None):
    if type(value)is not BasicConnectedParentIndex or value not in _INDEXES:raise TypeError("Basic parent seals need their actual original Main index FD")
    value.require()
    if root is not None and value.root!=Path(root).resolve():raise TypeError("Basic parent index belongs to another owned Root stage")
    return value
