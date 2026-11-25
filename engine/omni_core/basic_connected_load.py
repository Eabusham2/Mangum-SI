"""Exact deferred Basic destinations loaded from retained FDs/new genesis.

No BoundedTensorFile is forged and no legacy packed16/float conversion is
used. The real owner keeps this distinct, closed load actor through quota/FD
close ACKs; the ordinary owner load-retirement state machine is unchanged.
"""
from __future__ import annotations

import hashlib
import os
import threading
import weakref

import torch

from .basic_packed_owner import BasicPackedOwner,BasicSourceIntegrityError,_tensor_binding
from .basic_substrate import _Admission

_KEY=object()
_LOADS,_CLOSED,_COPIED,_BUSY=(weakref.WeakSet()for _ in range(4))
_ORIGINS=weakref.WeakKeyDictionary()
_RETURNS=weakref.WeakKeyDictionary()
_SERIAL=weakref.WeakKeyDictionary()
_GRANTS=weakref.WeakKeyDictionary()
_COPYING=weakref.WeakSet()


def _stamp(value):return value.st_dev,value.st_ino,value.st_mode,value.st_size,value.st_mtime_ns,value.st_ctime_ns


class BasicConnectedLoad:
    def __init__(self,key,source,owner):
        if key is not _KEY:raise TypeError("Basic connected loads are actual Source/owner private")
        from .basic_connected_factory import require_basic_connected_source
        require_basic_connected_source(source,source.domain)
        domain=source.domain
        previous=_SERIAL.get(source);previous=None if previous is None else previous()
        if previous is not None:
            if previous in _CLOSED and previous.owner._load_source is not previous:_SERIAL.pop(source,None)
            else:raise RuntimeError("Basic connected original raw loader cannot reenter another destination")
        if(type(owner)is not BasicPackedOwner or domain._owners.get(owner.owner_id)is not owner or owner not in domain._children
                or not owner._native_loading_checkpoint or owner._closed or owner._phase!="idle"or owner._closing_call
                or owner._load_source is not None or owner._active_source is not None or owner._active_update is not None
                or domain._phase!="deferred"or domain._rng_ready):
            raise TypeError("Basic connected load requires its actual still-unpublished registered destination")
        self.source,self.owner,self.domain,self.thread=source,owner,domain,threading.get_ident()
        self.metadata=owner._metadata();self.targets=tuple((name,value,_tensor_binding(value)[:-1])for name,value in owner._canonical())
        self.complete,self.closed,self.busy=False,False,False
        self.admission=None;self.file=None;self.path=None;self.identity=None;self.reader=None;self.prefix=""
        self.epoch,self.expected=source.expected_owner(owner.owner_id)
        parent=source.parent_owner(owner.owner_id)
        self.original=parent
        self.specs=None
        if parent is not None:
            actual,name=parent;reader=actual.readers["core"];reader.require()
            self.reader,self.prefix=reader,name+"."
            self.path,self.identity=reader.entry[0],reader.entry[2]
            fd=os.dup(reader.entry[1].fileno())
            try:self.file=os.fdopen(fd,"rb",buffering=0)
            except BaseException:os.close(fd);raise
            self.specs=tuple((key,reader.specs[self.prefix+key])for key,_amount in owner._expected())
        _LOADS.add(self)
        _SERIAL[source]=weakref.ref(self)
        _ORIGINS[self]=(source,owner,domain,self.thread,self.metadata,self.targets,self.epoch,self.expected,
            self.original,self.reader,self.prefix,self.path,self.identity,self.specs,self.file)
        # The real owner retains the actor BEFORE its first admission.
        owner._load_source,owner._phase,owner._load_verified=self,"loading",False

    def require(self):
        original=_ORIGINS.get(self)
        if(self not in _LOADS or original is None or(self.source,self.owner,self.domain,self.thread)!=original[:4]
                or self.thread!=threading.get_ident()or self.owner._load_source is not self
                or self.owner._phase not in("loading","load-closing")or self.owner._metadata()!=original[4]
                or self.targets is not original[5]or self.epoch!=original[6]or self.expected is not original[7]
                or(self.original,self.reader,self.prefix,self.path,self.identity,self.specs,self.file)!=original[8:]
                or tuple((name,value,_tensor_binding(value)[:-1])for name,value in self.owner._canonical())!=self.targets):
            raise BasicSourceIntegrityError("Basic connected load changed its actual Source/target/expected raw frontier")
        if self.path is not None:
            if _stamp(self.path.stat(follow_symlinks=False))!=self.identity:
                raise BasicSourceIntegrityError("Basic preserved original load path changed")
            if self.file is not None and not self.file.closed and _stamp(os.fstat(self.file.fileno()))!=self.identity:
                raise BasicSourceIntegrityError("Basic preserved original duplicate FD changed")
        return self

    def prepare(self):
        self.require();self.owner._require_window()
        admission=_Admission(self.owner._policy);self.admission=admission
        _GRANTS[self]=admission
        self.busy=True;_BUSY.add(self)
        try:
            self.source.require()
            admission.reserve(131072,"Basic exact original-FD/new-genesis bounded transfer")
            self.source.require()
        finally:self.busy=False;_BUSY.discard(self)
        self.require()

    def _chunks(self,key,count):
        if self.original is None:
            yield from self.source.genesis_chunks(self.owner.owner_id,key)
            return
        spec=dict(self.specs)[key]
        if spec.dtype!=torch.uint8 or spec.shape!=(count,)or spec.byte_count!=count:
            raise ValueError("Basic retained FD stream differs from the exact final destination")
        remaining=count;position=spec.offset
        while remaining:
            self.require();view=memoryview(self.owner._window)[:min(65536,remaining)]
            copied=0
            while copied<len(view):
                block=os.pread(self.file.fileno(),len(view)-copied,position+copied)
                if not block:raise ValueError("Basic preserved source FD ended before its exact canonical stream")
                view[copied:copied+len(block)]=block;copied+=len(block)
            yield view
            remaining-=len(view);position+=len(view)

    def copy(self):
        self.require()
        if self in _COPYING or self in _BUSY:raise RuntimeError("Basic connected raw transfer cannot reenter its actual copy")
        _COPYING.add(self)
        try:self._copy_original()
        finally:_COPYING.discard(self)

    def _copy_original(self):
        self.require()
        if self not in _COPYING:raise RuntimeError("Basic connected copy has no actual original execution frame")
        for key,target,_binding in self.targets:
            digest=hashlib.sha256();offset=0
            for block in self._chunks(key,target.numel()):
                self.require()
                parent=self.source.selected_parent
                callback=parent.cancelled if parent is not None else self.source.parent_index.cancelled
                if callback is not None:
                    self.busy=True;_BUSY.add(self)
                    try:
                        self.source.require();cancelled=callback();self.source.require()
                    finally:self.busy=False;_BUSY.discard(self)
                    if cancelled:raise InterruptedError("Basic connected raw transfer stopped")
                digest.update(block)
                # FD chunks already occupy this exact original owner window;
                # new-genesis chunks are copied into the same admitted window.
                if not isinstance(block,memoryview):self.owner._window[:len(block)]=block
                with torch.no_grad():target[offset:offset+len(block)].copy_(self.owner._window_tensor[:len(block)])
                offset+=len(block)
            if offset!=target.numel()or digest.digest()!=dict(self.expected)[key]:
                raise BasicSourceIntegrityError("Basic copied canonical stream differs from its privately fixed original source")
        _COPIED.add(self)
        self.owner._load_prepared=True
        self.owner.validate_bounded_state_load()
        self.verify_target();self.complete=True

    def verify_target(self):
        self.require()
        if self not in _COPIED:raise RuntimeError("Basic connected target has no actual completed transfer receipt")
        actual=self.owner._digests()
        if actual!=self.expected:raise BasicSourceIntegrityError("Basic final destination changed from its exact original FD/genesis bytes")
        return actual

    def close(self):
        if self in _CLOSED:return
        self.require()
        if self in _BUSY or self in _COPYING or self.busy:raise RuntimeError("Basic connected transfer cannot close inside its actual copy/callback")
        self.busy=True;_BUSY.add(self)
        try:
            admission=_GRANTS.get(self)
            if self.admission is not admission:raise BasicSourceIntegrityError("Basic raw transfer cleanup refuses another actual quota owner")
            if admission is not None:
                admission.close()
                if self.admission is not admission:raise BasicSourceIntegrityError("Basic raw transfer quota close changed original custody")
                self.admission=None;_GRANTS.pop(self,None)
            self.require()
            if self.file is not None:self.file.close()
            self.closed=True;_CLOSED.add(self)
        finally:self.busy=False;_BUSY.discard(self)


def require_basic_connected_load(value,owner=None):
    if type(value)is not BasicConnectedLoad or value not in _LOADS or owner is not None and value.owner is not owner:
        raise TypeError("Basic connected cleanup accepts only its actual original owner load")
    value.require()
    if value in _BUSY or value in _COPYING:raise RuntimeError("Basic connected original load is still in its actual copy/callback")
    return value


def load_basic_connected_owner(source,owner):
    with owner._claim_lock:actor=BasicConnectedLoad(_KEY,source,owner)
    try:
        actor.prepare();actor.copy()
    except BaseException as error:
        try:owner._finish_load_source()
        except BaseException as cleanup:
            cleanup.retirement_owner,cleanup.operation_error=owner,error
            raise cleanup from error
        raise
    owner._finish_load_source()
    if not owner._load_verified or owner._load_source is not None:raise BasicSourceIntegrityError("Basic genuine raw transfer did not retire its actual owner load")
    expected_epoch,expected=source.expected_owner(owner.owner_id)
    if owner._digests()!=expected:raise BasicSourceIntegrityError("Basic exact copied pair drifted before original epoch adoption")
    owner._canonical_state=expected_epoch,expected
    owner._basic_restore_owner,owner._phase=source.domain,"domain-restore"
    _RETURNS[owner]=(weakref.ref(source),owner._canonical_state)
    _SERIAL.pop(source,None)
    return owner


def require_basic_connected_loaded_owner(source,owner):
    original=_RETURNS.get(owner)
    if(original is None or original[0]()is not source or owner._canonical_state is not original[1]or not owner._load_verified):
        raise TypeError("Basic connected owner has no exact completed raw load/epoch RETURN receipt")
    return original
