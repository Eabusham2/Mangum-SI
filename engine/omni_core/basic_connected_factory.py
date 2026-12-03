"""Private actual-source preparation for the approved Basic connected graph.

Only original FILE-backed parents and the destination's real policy/pager
enter this issuer. Descriptor7 DATA alone cannot mint a domain, regional RNG,
deferred destination or a current-Root publication. Solo6 is unchanged.
"""
from __future__ import annotations

from dataclasses import replace,dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import threading
from types import MappingProxyType
from typing import NamedTuple
import weakref
from contextvars import ContextVar

import torch

from .basic_connected_layout import make_basic_connected_architecture,mapped_stream_id,parse_owner
from .basic_connected_source import require_basic_connected_parent,open_basic_connected_parent
from .basic_packed_owner import BasicSourceIntegrityError,_tensor_binding,_Fence
from .basic_substrate import _Admission

_KEY=object()
_SOURCES,_ORIGINS,_PRIMORDIAL=weakref.WeakSet(),weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_BOUND,_REGIONS,_GENESIS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_REGION_RETURNS=weakref.WeakKeyDictionary()
_PLAN_RETURNS=weakref.WeakKeyDictionary()
_RNG_SEALS,_RETIRING=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_HOSTS=weakref.WeakKeyDictionary()
_BUILD_DATA=weakref.WeakKeyDictionary()
_SELECTION=weakref.WeakKeyDictionary()
_RUNTIME_RETURNS=weakref.WeakKeyDictionary()
_GRANTS=weakref.WeakKeyDictionary()
_NODE_INPUTS,_OWNER_LAYOUTS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_ACTIVITY_LOADS,_ACTIVITY_SPECS,_ACTIVITY_RESULTS,_LOADED_RETURNS=(weakref.WeakKeyDictionary()for _ in range(4))
_CONSTRUCTOR_RETURNS=weakref.WeakKeyDictionary()
_CONTROL_RESULTS=weakref.WeakKeyDictionary()
_GROWTH_LEAVES=weakref.WeakKeyDictionary()
_LEAF_ORIGINS=weakref.WeakKeyDictionary()
_GROWTH_INPUTS=weakref.WeakKeyDictionary()
_NAP_INPUTS=weakref.WeakKeyDictionary()
_NAP_STATE_INPUTS=weakref.WeakKeyDictionary()
_SUCCESS_FAMILIES,_RETIRE_FENCES,_RETIRE_MODES=(weakref.WeakKeyDictionary()for _ in range(3))
_SUCCESS_CLOSING=ContextVar("omni_actual_basic_connected_source_return_retirement",default=None)
_FINALIZING=ContextVar("omni_actual_basic_connected_constructor_return",default=None)
_CLOSED=weakref.WeakSet()
_CUSTODY=set()
_ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_HASH=re.compile(r"[a-f0-9]{64}")


def _canonical(value):return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def _sha(value):return hashlib.sha256(value).hexdigest()


def _new_trits(count,generator,level):
    for start in range(0,count,128):
        amount=min(128,count-start)
        if level is None:yield from torch.randint(-1,2,(amount,),dtype=torch.int8,generator=generator).tolist()
        else:yield from (level for _ in range(amount))


@dataclass(frozen=True,eq=False)
class _GrowthLeaf:
    _source:object
    node:object
    _domain:object
    _brain:object
    _region:object
    _decoder:object
    prefix:str
    plan:object
    stream:str
    born_experts:int
    initial_entries:tuple
    @property
    def source(self):return self._source()
    @property
    def domain(self):return self._domain()
    @property
    def brain(self):return self._brain()
    @property
    def region(self):return self._region()
    @property
    def decoder(self):return self._decoder()


class _SuccessFamily(NamedTuple):
    root:tuple
    owners:tuple
    controls:tuple
    activity:tuple
    rng:tuple
    host:tuple


class BasicConnectedSource:
    def __init__(self,key,root,source_id,parents,settings,policy,pager,*,sizing,parent_index,_selected=None):
        if key is not _KEY:raise TypeError("Basic connected source has no JSON/public constructor")
        from .config import OmniConfig
        from .offload import ResourcePolicy
        from .native_core_paging import NativeCorePager
        from .basic_brain_factory import _config_stamp
        if(type(settings)is not OmniConfig or type(policy)is not ResourcePolicy or type(pager)is not NativeCorePager
                or pager.shared_resource_policy is not policy or type(source_id)is not str or not _ID.fullmatch(source_id)
                or type(parents)is not tuple or not parents):
            raise TypeError("Basic connected source needs actual reviewed config/policy/pager and FILE parents")
        if _selected is not None:
            require_basic_connected_parent(_selected)
            if(parents!=(_selected,)or _selected.parent_id!=source_id or _selected.engine!=Path(root).resolve()
                    or _selected.record.get("format")!="omni-basic-native-connected-domain-state"or parent_index is not None):
                raise TypeError("Basic saved7 construction requires the actual selected current Root/roles, not ancestry DATA")
        for parent in parents:
            require_basic_connected_parent(parent)
            if parent.policy is not policy or _selected is None and parent.parent_id==source_id:
                raise TypeError("Basic connected parents belong to another actual policy/source identity")
        seals={}
        if _selected is None:
            from .basic_connected_provenance import require_basic_connected_parent_index
            require_basic_connected_parent_index(parent_index,root)
            if parent_index.policy is not policy:raise TypeError("Basic original parent index belongs to another actual destination policy")
            seals={parent.parent_id:parent_index.bind_parent(parent)for parent in parents}
        self.root,self.source_id,self.policy,self.pager=Path(root).resolve(),source_id,policy,pager
        self.thread,self.domain,self.brain,self.closed,self.busy=threading.get_ident(),None,None,False,False
        self.parents=parents;self.settings=settings;self.sizing=sizing
        self.parent_index=parent_index
        self.admissions=[];self.regions=[];self.descriptor=self.config=self.plan=None
        self.connected_regions=None;self.nonweight_bytes=self.rng_bytes=0
        self.selected_parent,self.record=_selected,None if _selected is None else _selected.record
        self.activity=self.root_liquid=None
        self._generator=None;self._genesis_states={};self._genesis_head={};self._mapped_rng={}
        self._new_root_rng=None
        _SOURCES.add(self);_CUSTODY.add(self)
        _GRANTS[self]=()
        _CONTROL_RESULTS[self]={}
        _GROWTH_INPUTS[self]={}
        _NAP_INPUTS[self]=()
        _NAP_STATE_INPUTS[self]=()
        _SELECTION[self]=(self.selected_parent,self.record)  # Actual held-FD branch, NEVER a serialized loading flag.
        _PRIMORDIAL[self]=(self.root,source_id,policy,pager,self.thread,parents,settings,_config_stamp(settings),self.admissions,self.regions,
            self._genesis_states,self._genesis_head,self._mapped_rng,parent_index)
        self._admit(1048576+16384*sum(len(parent.owners)for parent in parents),"Basic actual connected source/constructor metadata")
        if _selected is not None:
            self._prepare_selected(_selected)
            self._seal_plan()
            return
        summaries=[parent.summary()for parent in parents]
        unique={};aliases=[];actual=[]
        for parent,summary in zip(parents,summaries):
            previous=unique.get(summary["completeStateSha256"])
            if previous is None:
                unique[summary["completeStateSha256"]]=summary;actual.append((parent,summary));previous=summary
            aliases.append({"parentId":parent.parent_id,"regionId":previous["regionId"],"generationSha256":seals[parent.parent_id].generation_sha256})
        if len(aliases)<2 or len({item["parentId"]for item in aliases})!=len(aliases):
            raise ValueError("Basic full merge needs distinct actual parent identities; complete duplicates remain historical aliases")
        self.parents=tuple(parent for parent,_summary in actual)
        # Original parents remain retained in the primordial all-input tuple:
        # dedup never discards distinct histories/pending DATA or FILE proof.
        self.connected_regions=self._connected_record(actual,aliases,seals)
        width=sum(summary["dModel"]for _parent,summary in actual)
        dimensions=sum(summary["vsaDimensions"]for _parent,summary in actual)
        configs=[parent.metadata["config"]for parent,_summary in actual]
        self.config=replace(settings,d_model=width,idea_dim=width,vsa_dim=dimensions,vocab_size=261,
            n_heads=1 if width%2==0 else settings.n_heads,n_layers=max(value["n_layers"]for value in configs),
            d_ff=sum(value["d_ff"]for value in configs),router_neurons=sum(value["router_neurons"]for value in configs),
            image_size=max(value["image_size"]for value in configs),audio_samples=max(value["audio_samples"]for value in configs),
            video_frames=max(value["video_frames"]for value in configs),native_architecture=None,metaplasticity=False,metaplasticity_rate=0.)
        c=self.config
        _BUILD_DATA[self]=(self.connected_regions,_sha(_canonical(self.connected_regions)),c,_config_stamp(c))
        shape={"dModel":width,"vsaDimensions":dimensions,"vocabSize":261,"regions":len(actual),"newRootLayers":c.n_layers,
            "newRootFeedForward":c.d_ff,"newRootHeads":c.n_heads,"routerNeurons":c.router_neurons,"workingMemoryItems":c.working_memory_slots,
            "maxSequenceLength":c.max_seq_len,"liquidSteps":max(1,int(c.liquid_steps)),"liquidMode":c.liquid_mode,
            "modalityChannels":c.modality_channels,"imageSize":c.image_size,"audioSamples":c.audio_samples,"videoFrames":c.video_frames,"seed":c.seed}
        new_count=len(actual)+3*len(actual)*(len(actual)-1)+(10 if c.liquid_mode=="cfc"else 12)
        self._admit(16384*new_count,"Basic prospective actual bridge/selector constructor and raw-head metadata")
        from .basic_nap_layout import current_basic_nap_layout,prefix_basic_nap_layouts
        current_nap_layouts=tuple(current_basic_nap_layout(parent.metadata,parent.record,parent.owners)for parent,_summary in actual)
        nap_memory=prefix_basic_nap_layouts(current_nap_layouts)
        from .nap_state import validate_nap_state,counts_from_layout,prefix_nap_states
        current_nap_states=tuple(validate_nap_state(parent.metadata.get("nap_state"),counts_from_layout(layout))
            for(parent,_summary),layout in zip(actual,current_nap_layouts))
        self.descriptor=make_basic_connected_architecture(connected_descriptor_sha256=self.connected_regions["sha256"],shape=shape,
            regions=[summary for _parent,summary in actual],parents=aliases,hardware_tier=c.hardware_tier,sizing=sizing,nap_memory=nap_memory)
        self._bind_nap_layout(nap_memory)
        self._bind_nap_state(prefix_nap_states(current_nap_states))
        _NODE_INPUTS[self]=tuple((parent,(),None)for parent in self.parents)
        _OWNER_LAYOUTS[self]=tuple(self.descriptor["owners"])
        self.config.native_architecture=self.descriptor
        self._generator=torch.Generator(device="cpu")
        if type(c.seed)is not int or not 0<=c.seed<1<<63:raise ValueError("Basic new bridge genesis seed must be an exact reviewed int64")
        self._generator.manual_seed(c.seed)  # ONLY genuinely new Root/bridge genesis.
        self._prepare_genesis()
        self._prepare_rng()
        self._price_nonweight()
        self._seal_plan()

    def _seal_plan(self):
        from .basic_brain_factory import _config_stamp
        _RNG_SEALS[self]=(tuple((value,_tensor_binding(value),_sha(value.numpy().tobytes()))for value in
            (self._new_root_rng,*self._genesis_states.values(),*self._mapped_rng.values())),_sha(self._generator.get_state().numpy().tobytes()))
        from .basic_connected_plan import issue_basic_connected_plan
        self.plan=issue_basic_connected_plan(self)
        _PLAN_RETURNS[self]=self.plan
        _ORIGINS[self]=(self.parents,self.config,_config_stamp(self.config),self.descriptor,_sha(_canonical(self.descriptor)),
            self.connected_regions,_sha(_canonical(self.connected_regions)),self.plan,self._generator,self._new_root_rng,
            _tensor_binding(self._new_root_rng),_sha(self._new_root_rng.numpy().tobytes()),self.nonweight_bytes,self.rng_bytes,
            tuple(self._genesis_states.items()),tuple(self._genesis_head.items()),tuple(self._mapped_rng.items()),_NAP_INPUTS[self],_NAP_STATE_INPUTS[self])
        self.require()

    def _prepare_selected(self,parent):
        """CURRENT selected files supply all current bytes, never old parents."""
        from .config import OmniConfig
        from .basic_brain_factory import _config_stamp
        from .basic_connected_layout import validate_basic_connected_architecture
        from .basic_connected_state import validate_basic_connected_domain_state,rng_records
        record=validate_basic_connected_domain_state(parent.record)
        descriptor=validate_basic_connected_architecture(record["constructor"])
        from .runtime_load_config import REVIEWED_CONFIG_FIELDS
        saved=OmniConfig.from_dict(parent.metadata["config"]);self.settings.validate()
        before,after=saved.to_dict(),self.settings.to_dict()
        if any(before.get(key)!=after.get(key)for key in set(before)|set(after)if key not in REVIEWED_CONFIG_FIELDS):
            raise ValueError("Basic saved7 settings changed learned geometry/seed/sampling/training instead of reviewed runtime resources")
        metadata=parent.metadata
        minimum=max(int((metadata.get("current_context")or{}).get("tokenCount",0)),
            len(metadata.get("recent_token_context",())),max((int(value.get("minimumContextTokens",0))
                for value in(metadata.get("connected_executions")or{}).get("entries",())
                if value.get("status")in("queued","suspended")),default=0))
        if self.settings.max_seq_len<max(8,minimum):raise ValueError("Basic runtime context is below its actual saved retained occupancy")
        self.config=self.settings
        self.descriptor=descriptor;self.config.native_architecture=descriptor
        self.connected_regions=parent.metadata["connected_regions"]
        layout=parent.metadata.get("connected_layout")
        if(type(layout)is not dict or set(layout)!={"format","formatVersion","regions"}
                or layout["format"]!="omni-connected-layout"or type(layout["formatVersion"])is not int or layout["formatVersion"]!=1
                or type(layout["regions"])is not list or len(layout["regions"])!=len(descriptor["regions"])):
            raise ValueError("Basic saved7 lost its actual current per-region layout frontier")
        inputs=[]
        for index,(region,frontier)in enumerate(zip(descriptor["regions"],layout["regions"])):
            if type(frontier)is not dict or frontier.get("regionId")!=region["regionId"]:
                raise ValueError("Basic saved7 current region layout was reordered")
            inputs.append((parent,(index,),frontier))
        _NODE_INPUTS[self]=tuple(inputs);_OWNER_LAYOUTS[self]=tuple(record["ownerLayouts"])
        from .basic_connected_growth import parse_basic_connected_growth_record
        parsed_growth=parse_basic_connected_growth_record(record.get("growth"),descriptor,record["ownerLayouts"],layout)
        _GROWTH_INPUTS[self]={value.module_path:value.entries for value in parsed_growth}
        from .basic_nap_layout import current_basic_nap_layout
        nap_layout=current_basic_nap_layout(parent.metadata,parent.record,parent.owners)
        self._bind_nap_layout(nap_layout)
        from .nap_state import validate_nap_state,counts_from_layout
        self._bind_nap_state(validate_nap_state(parent.metadata.get("nap_state"),counts_from_layout(nap_layout)))
        _BUILD_DATA[self]=(self.connected_regions,_sha(_canonical(self.connected_regions)),self.config,_config_stamp(self.config))
        self._generator=torch.Generator(device="cpu")
        for stream,item in rng_records(record["rngBank"]).items():
            raw=parent.readers["plasticity"].read_bytes(item["key"],0,item["bytes"])
            if _sha(raw)!=item["sha256"]:raise BasicSourceIntegrityError("Basic saved7 current regional RNG changed before original transfer")
            self._mapped_rng[stream]=torch.frombuffer(bytearray(raw),dtype=torch.uint8).clone()
        self._new_root_rng=self._mapped_rng["root"]
        self._generator.set_state(self._new_root_rng)  # Cold restore NEVER seeds or replays current learned state.
        self.rng_bytes=sum(value.numel()for value in self._mapped_rng.values())
        self.nonweight_bytes=sum(item["bytes"]for key in("controls","activity")for item in record[key])
        # Joined-head constructors temporarily fold CURRENT child rows before
        # the exact CURRENT root rows load. Prepay only the positive bound.
        specs=parent.readers["core"].specs
        for ancestry,metadata in parent.metadata_tree.items():
            if metadata["config"]["native_architecture"]["formatVersion"]!=7:continue
            prefix="".join("decoder.regions."+str(index)+"."for index in ancestry)
            child_count=len(metadata["config"]["native_architecture"]["regions"])
            for head,row_bytes in(("tool_route_head",32+1024*4),("action_argument_head",32+8)):
                local="decoder."+head+".route_keys";key=prefix+local
                rows=sum(specs[prefix+"decoder.regions."+str(i)+"."+local].shape[0]for i in range(child_count))
                self.nonweight_bytes+=max(0,rows-specs[key].shape[0])*row_bytes

    def constructor_inputs(self):
        self.require();return _NODE_INPUTS[self]

    def _bind_nap_layout(self,value):
        _NAP_INPUTS[self]=tuple((row["modulePath"],row["width"],tuple((level["updateInterval"],level["rank"],level["experts"])
            for level in row["levels"]))for row in (()if value is None else value["feedForwards"]))

    def _bind_nap_state(self,value):
        _NAP_STATE_INPUTS[self]=tuple((row["modulePath"],tuple((tuple(level["activeExperts"]),level["observedTokens"],
            level["lastUpdateTokens"],level["resetCount"],tuple(level.get("temporaryExperts",())))for level in row["levels"]))for row in (()if value is None else value["feedForwards"]))

    def nap_receiving_layout(self,decoder_path):
        self.require()
        return tuple((int(path.rsplit(".blocks.",1)[1].partition(".")[0]),levels)
            for path,_width,levels in _NAP_INPUTS[self]if path.rsplit(".blocks.",1)[0]==decoder_path)

    def original_parent_sources(self):
        """ALL actual held inputs, including independently preserved aliases."""
        self.require();return _PRIMORDIAL[self][5]

    def owner_layouts(self):
        if self in _CLOSED:require_basic_connected_memory_host(self,self.domain)
        else:self.require()
        return _OWNER_LAYOUTS[self]

    def _admit(self,amount,purpose):
        self.require();value=_Admission(self.policy)
        _GRANTS[self]+=(value,);self.admissions.append(value)
        if self.busy:raise RuntimeError("Basic connected source admission cannot reenter")
        self.busy=True
        try:value.reserve(amount,purpose)
        finally:self.busy=False
        self.require()

    def _connected_record(self,actual,aliases,seals):
        regions=[]
        for parent,summary in actual:
            try:relative=parent.engine.relative_to(self.root).as_posix()
            except ValueError:raise ValueError("Basic retained parent is outside the actual owned merge stage")from None
            regions.append({"regionId":summary["regionId"],"parentId":parent.parent_id,"generationSha256":seals[parent.parent_id].generation_sha256,
                "neuralSha256":summary["completeStateSha256"],"coreSha256":parent.generation["roles"]["core"]["sha256"],
                "plasticitySha256":parent.generation["roles"]["plasticity"]["sha256"],"metadataSha256":summary["metadataSha256"],
                "config":parent.metadata["config"],"enginePath":relative})
        body={"format":"omni-connected-native-regions","formatVersion":1,"regions":regions,"parents":aliases,
            "deduplication":"identical-complete-neural-state-only"}
        return {**body,"sha256":_sha(_canonical(body))}

    def _prepare_genesis(self):
        from .basic_ternary_codec import iter_pack_trits,iter_pack_scales
        for value in self.descriptor["owners"]:
            item=parse_owner(value)
            if item.source_name is not None:continue
            if item.initial_level is None:self._genesis_states[item.name]=self._generator.get_state()
            streams=[]
            for bias,spec in((False,item.layout.weights),(True,item.layout.bias_stream)):
                if spec is None:continue
                code=hashlib.sha256()
                for block in iter_pack_trits(_new_trits(spec.count,self._generator,0 if bias else item.initial_level),spec.count,chunk_bytes=65536):code.update(block)
                scale=hashlib.sha256();physical=struct.unpack("<e",struct.pack("<H",item.scale_bits))[0]
                for block in iter_pack_scales((physical for _ in range(spec.groups)),spec.groups,chunk_bytes=65536):scale.update(block)
                names=("_basic_bias_codes","_basic_bias_scales_le")if bias else("_basic_codes","_basic_scales_le")
                streams.extend(((names[0],code.digest()),(names[1],scale.digest())))
            self._genesis_head[item.name]=tuple(streams)
        self._new_root_rng=self._generator.get_state()

    def _prepare_rng(self):
        self._mapped_rng["root"]=self._new_root_rng
        for parent,region in zip(self.parents,self.descriptor["regions"]):
            for stream,key,amount,sha in parent.rng_streams:
                raw=parent.readers["plasticity"].read_bytes(key,0,amount)
                if _sha(raw)!=sha:raise BasicSourceIntegrityError("Basic retained original RNG changed before the same-domain bank transfer")
                value=torch.frombuffer(bytearray(raw),dtype=torch.uint8).clone()
                self._mapped_rng[mapped_stream_id(region["regionId"],stream)]=value
        self.rng_bytes=sum(value.numel()for value in self._mapped_rng.values())

    def _price_nonweight(self):
        from .basic_router_layout import BasicRouterDeclaration,router_activity_specs
        width={"U8":1,"F32":4,"I64":8}
        c=self.config
        router=BasicRouterDeclaration("router",c.idea_dim,c.router_neurons,c.membrane_leak,c.firing_threshold,
            c.stdp_learning_rate,c.stdp_tau_pre,c.stdp_tau_post,c.stdp_a_plus,c.stdp_a_minus)
        amount=4*c.idea_dim+sum(math.prod(shape)*width[dtype]for _name,dtype,shape in router_activity_specs(router))
        for parent in self.parents:
            amount+=sum(item["bytes"]for key in("controls","activity")for item in parent.record[key])
            external=parent.readers["plasticity"].specs.get("state.liquid")
            if external is None or external.dtype!=torch.float32 or external.shape!=(1,parent.metadata["config"]["idea_dim"]):
                raise ValueError("Basic retained external liquid state lost its exact actual tensor")
            if not any(item["key"]=="state.liquid"for item in parent.record["activity"]):amount+=external.byte_count
        # Actual joined heads allocate their OWN derived route unions/counter
        # sums. The sum of source row extents is an honest constructor upper
        # bound; it does not pretend unknown deduplication or free storage.
        tool_rows=sum(parent.readers["core"].specs["decoder.tool_route_head.route_keys"].shape[0]for parent in self.parents)
        argument_rows=sum(parent.readers["core"].specs["decoder.action_argument_head.route_keys"].shape[0]for parent in self.parents)
        amount+=tool_rows*(32+1024*4)+4096+3*8+argument_rows*(32+8)+2*8
        self.nonweight_bytes=amount

    def require(self):
        from .basic_brain_factory import _config_stamp
        original=_PRIMORDIAL.get(self)
        if(self not in _SOURCES or original is None or self.closed or self.thread!=threading.get_ident()
                or(self.root,self.source_id,self.policy,self.pager,self.thread)!=original[:5]
                or self.settings is not original[6]or _config_stamp(self.settings)!=original[7]
                or any(actual is not expected for actual,expected in zip((self.admissions,self.regions,self._genesis_states,self._genesis_head,self._mapped_rng,self.parent_index),original[8:]))):
            raise BasicSourceIntegrityError("Basic connected source lost its actual pre-first-quota identity/custody")
        if original[-1]is not None:
            from .basic_connected_provenance import require_basic_connected_parent_index
            require_basic_connected_parent_index(self.parent_index,self.root)
        elif _SELECTION.get(self,(None,))[0]is not original[5][0]:
            raise BasicSourceIntegrityError("Basic selected source lost its actual current held-FD branch")
        if tuple(self.admissions)!=_GRANTS.get(self):raise BasicSourceIntegrityError("Basic connected source changed an actual retained metadata grant")
        selection=_SELECTION.get(self)
        if selection is None or self.selected_parent is not selection[0]or self.record is not selection[1]:
            raise BasicSourceIntegrityError("Basic connected source substituted a saved-record branch without an actual selected FD issuer")
        if self in _ACTIVITY_SPECS and tuple(self.activity.items())!=_ACTIVITY_SPECS[self]:
            raise BasicSourceIntegrityError("Basic connected source changed its actual privately issued activity specifications")
        building=_BUILD_DATA.get(self)
        if building is not None and(self.connected_regions is not building[0]or _sha(_canonical(self.connected_regions))!=building[1]
                or self.config is not building[2]or _config_stamp(self.config)!=building[3]):
            raise BasicSourceIntegrityError("Basic prospective constructor geometry changed during its real metadata admission")
        for parent in original[5]:require_basic_connected_parent(parent)
        sealed=_ORIGINS.get(self)
        if sealed is not None:
            if(self.parents is not sealed[0]or self.config is not sealed[1]or _config_stamp(self.config)!=sealed[2]
                    or self.descriptor is not sealed[3]or _sha(_canonical(self.descriptor))!=sealed[4]
                    or self.connected_regions is not sealed[5]or _sha(_canonical(self.connected_regions))!=sealed[6]
                    or self.plan is not sealed[7]or _PLAN_RETURNS.get(self)is not self.plan or self._generator is not sealed[8]
                    or self._new_root_rng is not sealed[9]or _tensor_binding(self._new_root_rng)!=sealed[10]
                    or _sha(self._new_root_rng.numpy().tobytes())!=sealed[11]or(self.nonweight_bytes,self.rng_bytes)!=sealed[12:14]
                    or tuple(self._genesis_states.items())!=sealed[14]or tuple(self._genesis_head.items())!=sealed[15]
                    or tuple(self._mapped_rng.items())!=sealed[16]or _NAP_INPUTS.get(self)is not sealed[17]
                    or _NAP_STATE_INPUTS.get(self)is not sealed[18]):
                raise BasicSourceIntegrityError("Basic connected source changed an immutable original constructor/FD/RNG receipt")
        rng=_RNG_SEALS.get(self)
        if rng is not None and(any(_tensor_binding(value)!=binding or _sha(value.numpy().tobytes())!=sha for value,binding,sha in rng[0])
                or _sha(self._generator.get_state().numpy().tobytes())!=rng[1]):
            raise BasicSourceIntegrityError("Basic original regional/genesis U8 source states changed before actual bank transfer")
        if self.config is not None and self.config.native_architecture is not self.descriptor:
            raise BasicSourceIntegrityError("Basic connected root changed its actual source-selected descriptor association")
        bound=_BOUND.get(self)
        if bound is not None:
            domain,brain,plan,policy,pager=bound
            if self.domain is not domain or self.brain is not brain or self.plan is not plan or domain.policy is not policy or domain.pager is not pager:
                raise BasicSourceIntegrityError("Basic connected source substituted the actual one-domain constructor binding")
        return self

    def bind(self,domain):
        self.require()
        from .basic_native_factory import require_basic_domain,_BRAIN_PLANS
        require_basic_domain(domain)
        info=_BRAIN_PLANS.get(domain)
        if(info is None or info[0]is not self.plan or domain.policy is not self.policy or domain.pager is not self.pager
                or domain.source_id!=self.source_id or domain._restore_guard is not self or not domain._restoring):
            raise TypeError("Basic connected deferred domain lacks its actual privately returned source plan")
        brain=info[1]()
        if brain is None:raise RuntimeError("Basic connected source lost its actual constructor host")
        previous=_BOUND.get(self)
        if previous is None:
            _BOUND[self]=(domain,brain,self.plan,self.policy,self.pager)
            self.domain,self.brain=domain,brain
            _HOSTS[self]=(domain,brain,self.plan,self.policy,self.pager,self.thread,self.descriptor,_sha(_canonical(self.descriptor)),
                domain._declarations)
        elif previous!=(domain,brain,self.plan,self.policy,self.pager):raise TypeError("Basic connected source cannot issue another domain")
        return self.require()

    def bind_region_constructor(self,node,region,domain):
        self.require()
        from .basic_connected_plan import _BUILD,_Node
        from .connected_regions import NativeRegion
        backend=_BUILD.get()
        if(type(node)is not _Node or type(region)is not NativeRegion or backend is None or backend.plan is not self.plan
                or backend.domain is not domain or domain is not self.domain or region in _REGIONS):
            raise TypeError("Basic retained region has no actual unpublished original constructor")
        receipt=(self,node,domain,region)
        _REGIONS[region]=receipt;self.regions.append(region)

    def enroll_growth_leaf(self,node,region):
        self.require()
        from .basic_connected_plan import _BUILD,_build_region
        from .basic_connected_rng import basic_connected_rng_bank
        from . import model
        import inspect
        frame=inspect.currentframe();backend=_BUILD.get()
        try:
            caller=None if frame is None else frame.f_back
            if(caller is None or caller.f_code is not _build_region.__code__ or caller.f_locals.get("node")is not node
                    or caller.f_locals.get("region")is not region or backend is None or backend.domain is not self.domain
                    or backend.plan is not self.plan or _REGION_RETURNS.get(region)!=(self,node,self.domain,region)
                    or node.children or node.growth_plan is None or type(region.decoder)is not model.OmniDecoder
                    or region.decoder in _GROWTH_LEAVES):
                raise TypeError("Basic retained growth recipe enrolls only at its actual complete leaf constructor RETURN")
        finally:del frame
        nap_states=dict(_NAP_STATE_INPUTS[self])
        for ffn_index,_levels in node.nap_layout:
            path=node.prefix+"decoder.blocks."+str(ffn_index)+".feed_forward"
            saved=nap_states.get(path)
            actual_levels=region.decoder.blocks[ffn_index].feed_forward.nap_levels
            if saved is None or len(saved)!=len(actual_levels):raise BasicSourceIntegrityError("Basic retained Nap lost its exact current activation/cadence source")
            for level,(active,observed,updated,resets,temporary)in zip(actual_levels,saved):
                if any(index>=len(level.experts)for index in active):raise BasicSourceIntegrityError("Basic retained Nap active mask exceeds actual restored contacts")
                if any(index<1 or index>=len(level.experts)for index in temporary):raise BasicSourceIntegrityError("Basic retained Nap temporary ownership exceeds actual restored non-base slots")
                level.active_experts,level.observed_tokens,level.last_update_tokens,level.reset_count=active,observed,updated,resets
                level.temporary_experts=temporary
        if node.nap_layout:region.decoder.__dict__["_nap_memory_present"]=True
        bank=basic_connected_rng_bank(self.domain);stream=bank.owner_streams.get(node.prefix+"memory_bridge")
        if stream is None:raise BasicSourceIntegrityError("Basic retained growth lost its original regional RNG stream")
        entries=_GROWTH_INPUTS[self].get(node.prefix+"decoder",())
        leaf=_GrowthLeaf(weakref.ref(self),node,weakref.ref(self.domain),weakref.ref(self.brain),weakref.ref(region),
            weakref.ref(region.decoder),node.prefix,node.growth_plan,stream,node.born_experts,entries)
        _LEAF_ORIGINS[leaf]=(leaf._source,node,leaf._domain,leaf._brain,leaf._region,leaf._decoder,node.prefix,
            node.growth_plan,stream,node.born_experts,entries)
        _GROWTH_LEAVES[region.decoder]=leaf
        from .basic_connected_growth import register_basic_connected_growth_leaf
        register_basic_connected_growth_leaf(leaf)

    def initialize_region_controls(self,node,region):
        """Actual unpublished region RETURN -> exact original control DATA.

        Joined-head constructors consume these original counters/routes, not
        fresh zero controls. This is native constructor ownership under the
        domain's PREPAID auxiliary reservation, not runtime publisher bypass.
        No learned target is read, copied as float or made ready here.
        """
        self.require()
        import inspect
        from .basic_connected_plan import _BUILD,_build_region
        backend=_BUILD.get();frame=inspect.currentframe()
        try:
            caller=None if frame is None else frame.f_back
            if(caller is None or caller.f_code is not _build_region.__code__ or caller.f_locals.get("node")is not node
                    or caller.f_locals.get("region")is not region or backend is None or backend.domain is not self.domain
                    or _REGIONS.get(region)!=(self,node,self.domain,region)or region in _REGION_RETURNS):
                raise TypeError("Basic early controls require their actual original regional constructor RETURN")
        finally:del frame
        if self.selected_parent is node.source:old_prefix=node.prefix
        else:
            prefix="decoder.regions."+str(next(index for index,parent in enumerate(self.parents)if parent is node.source))+"."
            old_prefix=node.prefix[len(prefix):]
        # The selected parent's CURRENT role is the source for every nested
        # region, not its historical child's older original snapshot.
        values=[]
        for item in node.source.record["controls"]:
            key=item["key"]
            if not key.startswith(old_prefix):continue
            local=key[len(old_prefix):]
            if node.children and local.startswith("decoder.regions."):continue
            values.append((local,key,item))
        modules=dict(region.named_modules())
        expected={}
        from .basic_packed_owner import BasicPackedOwner
        for path,module in modules.items():
            if type(module)is BasicPackedOwner or path=="router"or path.startswith("router.")or path=="memory"or path.endswith(".memory")or ".memory."in path:continue
            if node.children and path.startswith("decoder.regions."):continue
            for key,value in module._buffers.items():
                if value is not None and key not in module._non_persistent_buffers_set and not(path==""and key=="liquid_state"):
                    expected[(path+"."if path else"")+key]=(module,key,value)
        if {local for local,_key,_item in values}!=set(expected):
            raise ValueError("Basic retained regional controls differ from its actual ordinary constructor fields")
        for local,key,item in values:
            module,field,old=expected[local];spec=node.source.readers["core"].specs[key]
            shape=tuple(item["shape"])
            if (str(spec.dtype)!=item["dtype"]or spec.shape!=shape or spec.byte_count!=item["bytes"]or old.dtype!=spec.dtype):
                raise ValueError("Basic retained controls changed their exact original typed field")
            value=old if tuple(old.shape)==shape else torch.empty(shape,dtype=spec.dtype,device="cpu")
            module._buffers[field]=value
            self._copy_original_tensor(node.source.readers["core"],key,value,item["sha256"])
            _CONTROL_RESULTS[self][node.prefix+local]=(module,field,value,_tensor_binding(value),bytes.fromhex(item["sha256"]))
        old_key="state.liquid"if not old_prefix else self._regional_liquid_key(node.source,node.ancestry)
        reader=node.source.readers["plasticity"];spec=reader.specs.get(old_key)
        if spec is None or spec.dtype!=torch.float32 or spec.shape!=(1,node.config.idea_dim):
            raise ValueError("Basic retained regional external liquid state lost its actual current FD")
        digest=node.source.tensor_digests.get(("plasticity",old_key))
        if digest is None:raise ValueError("Basic retained liquid state lacks its original selected raw hash")
        self._copy_original_tensor(reader,old_key,region.liquid_state,digest)
        _REGION_RETURNS[region]=self,node,self.domain,region
        from .basic_connected_rng import bind_basic_connected_region_rng
        stream=next(item["rngStream"]for item in self.owner_layouts()if item["name"]==node.prefix+"memory_bridge")
        bind_basic_connected_region_rng(self,region,stream)
        from .basic_connected_activity import bind_basic_connected_region_activity
        bind_basic_connected_region_activity(self,region)
        backend.require()

    def _regional_liquid_key(self,parent,ancestry):
        key="state.liquid"
        for depth in range(len(ancestry)-1,-1,-1):
            before=parent.metadata_tree[ancestry[:depth]]
            index=ancestry[depth];identity=before["config"]["native_architecture"]["regions"][index]["regionId"]
            from .basic_connected_state import retained_activity_key
            key=retained_activity_key(index,identity,key)
        return key

    def regional_liquid_key(self,region):
        self.require()
        original=_REGION_RETURNS.get(region)
        if original is None or original[0]is not self or original[2]is not self.domain:
            raise TypeError("Basic regional activity key needs its actual original constructor RETURN")
        node=original[1];key=self._regional_liquid_key(node.source,node.ancestry)
        if self.selected_parent is node.source:return key
        index=next(i for i,parent in enumerate(self.parents)if parent is node.source)
        from .basic_connected_state import retained_activity_key
        return retained_activity_key(index,self.descriptor["regions"][index]["regionId"],key)

    def initialize_root_controls(self,roots):
        """Load CURRENT controls while the real constructor still owns them."""
        self.require()
        from .basic_connected_plan import _BUILD,_build_roots
        import inspect
        frame=inspect.currentframe();backend=_BUILD.get()
        try:
            caller=None if frame is None else frame.f_back
            if(caller is None or caller.f_code is not _build_roots.__code__ or caller.f_locals.get("roots")is not roots
                    or backend is None or backend.domain is not self.domain or backend.plan is not self.plan):
                raise TypeError("Basic current root controls require the actual original constructor frame")
        finally:del frame
        expected={}
        from .basic_packed_owner import BasicPackedOwner
        from .basic_router import BasicAssociativeSpikingRouter
        for prefix,root in roots.items():
            for path,module in root.named_modules():
                name=prefix+("."+path if path else"")
                if(type(module)is BasicPackedOwner or type(module)is BasicAssociativeSpikingRouter
                        or any(part in("population","synapses")for part in path.split("."))):continue
                for field,value in module._buffers.items():
                    if value is not None and field not in module._non_persistent_buffers_set and field!="liquid_state":
                        expected[name+"."+field]=module,field,value
        self.require_target_controls()
        records={}if self.selected_parent is None else{item["key"]:item for item in self.record["controls"]}
        if self.selected_parent is not None and set(records)!=set(expected):raise ValueError("Basic selected controls differ from the actual connected constructor fields")
        reader=None if self.selected_parent is None else self.selected_parent.readers["core"]
        for name,(module,field,current)in expected.items():
            if reader is not None:
                spec=reader.specs[name];record=records[name]
                if(spec.dtype!=current.dtype or spec.shape!=tuple(record["shape"])or str(spec.dtype)!=record["dtype"]):
                    raise ValueError("Basic selected root control changed its actual field dtype/shape")
                value=current if tuple(current.shape)==spec.shape else torch.empty(spec.shape,dtype=spec.dtype,device="cpu")
                module._buffers[field]=value
                self._copy_original_tensor(reader,name,value,record["sha256"])
                digest=bytes.fromhex(record["sha256"])
            else:value=current;digest=self.domain._children[0]._digest(current)
            _CONTROL_RESULTS[self][name]=(module,field,value,_tensor_binding(value),digest)

    def require_target_controls(self):
        self.require()
        if self.domain is None:return
        anchor=self.domain._children[0]if self.domain._children else None
        for name,(module,field,value,binding,digest)in _CONTROL_RESULTS[self].items():
            if module._buffers.get(field)is not value or _tensor_binding(value)!=binding or anchor is None or anchor._digest(value)!=digest:
                raise BasicSourceIntegrityError("Basic earlier original constructor control changed at a later real admission boundary: "+name)

    def _copy_original_tensor(self,reader,key,value,expected):
        self.require();reader.require()
        if value.device.type!="cpu"or not value.is_contiguous()or value.requires_grad:
            raise TypeError("Basic original control destination is actual contiguous CPU DATA only")
        alias=value.detach().reshape(-1).view(torch.uint8)
        spec=reader.specs[key]
        if alias.numel()!=spec.byte_count:raise ValueError("Basic original control byte extent differs")
        binding=_tensor_binding(value)[:-1];digest=hashlib.sha256();offset=0
        for block in reader.byte_chunks(key):
            digest.update(block)
            # The FD reader's existing admitted bytearray is the source;
            # this bounded view neither dequantizes nor copies a learned owner.
            source=torch.frombuffer(block,dtype=torch.uint8)
            with torch.no_grad():alias[offset:offset+len(block)].copy_(source)
            offset+=len(block)
        anchor=self.domain._children[0]
        if(offset!=alias.numel()or digest.hexdigest()!=expected or _tensor_binding(value)[:-1]!=binding
                or anchor._digest(alias).hex()!=expected):
            raise BasicSourceIntegrityError("Basic retained constructor control differs from its exact original FD")
        self.require();reader.require()

    def rng_states(self):
        self.require();return tuple(self._mapped_rng.items())

    def construct_deferred_for(self,brain):
        """Build the actual one-graph final destinations, never random parents.

        This returns STILL DEFERRED. Actual raw-role copy, controls/activity,
        current topology, original ancestry and final readback are separately
        required before any ready/publication receipt can be issued.
        """
        self.require()
        from .brain import AdaptiveBrain
        from .basic_native_factory import BasicNativeDomain
        if(type(brain)is not AdaptiveBrain or brain.brain_id!=self.source_id or brain.resource_policy is not self.policy
                or brain.core_pager is not self.pager or self.domain is not None):
            raise TypeError("Basic connected constructor must use its original actual destination Brain/policy/pager once")
        domain=BasicNativeDomain.restore_connected_domain(self.policy,self.pager,self.plan,actual_brain=brain,restore_guard=self)
        brain.__dict__["_basic_native_domain"]=domain
        try:return self._construct_retained_activity_roots(brain,domain)
        except BaseException as error:
            domain._phase="failed";error.retirement_owner=domain
            raise

    def _construct_retained_activity_roots(self,brain,domain):
        self.require()
        if domain is not self.domain or brain is not self.brain:raise TypeError("Basic original constructor continuation cannot replace its bound host/domain")
        # The complete bank was bound BEFORE the real regional constructors;
        # every actual region RETURN owns its preserved stream. Ready stays
        # false until complete selected-source readback.
        self.restore_router_blocks()
        from .basic_connected_memory import prepare_basic_connected_memories
        memories=prepare_basic_connected_memories(self,domain)
        domain._construct_connected_memory_owners(memories)
        root=next(binding.memory for binding in memories.bindings if binding.path=="memory")
        previous=brain.__dict__.get("memory")
        if previous is not None and previous is not root:raise RuntimeError("Basic connected source refuses to overwrite another memory model")
        brain.memory=root
        self.require()
        return domain

    def parent_owner(self,name):
        self.require()
        if self.selected_parent is not None:
            return(self.selected_parent,name)if any(item["name"]==name for item in self.selected_parent.owners)else None
        for index,parent in enumerate(self.parents):
            prefix=""if self.selected_parent is parent else"decoder.regions."+str(index)+"."
            if name.startswith(prefix):
                old=name[len(prefix):]
                if any(item["name"]==old for item in parent.owners):return parent,old
        return None

    def expected_owner(self,name):
        """Immutable original pair, never a post-copy target baseline."""
        self.require();parent=self.parent_owner(name)
        if parent is not None:
            source,original=parent
            item=next(value for value in source.record["learningHead"]["owners"]if value["name"]==original)
            declaration=next(value for value in source.owners if value["name"]==original)
            names=("_basic_codes","_basic_scales_le")+(("_basic_bias_codes","_basic_bias_scales_le")if declaration["bias"]else())
            return item["epoch"],tuple((key,bytes.fromhex(item["streams"][key]))for key in names)
        sealed=_ORIGINS.get(self)
        values=self._genesis_head if sealed is None else dict(sealed[15])
        if name not in values:raise ValueError("Basic connected target has no original FD or actual new-genesis role")
        return 0,values[name]

    def restore_router_blocks(self):
        self.require()
        from .basic_router_layout import parse_router_view
        actual={request.module_path:request.declaration for request in self.plan.requests if request.kind=="router"}
        parsed=[]
        for index,parent in enumerate(self.parents):
            prefix=""if self.selected_parent is parent else"decoder.regions."+str(index)+"."
            for value in parent.record["routerViews"]:
                declaration,keys=parse_router_view(value);name=prefix+declaration.module_name
                original=actual.get(name)
                if original is None or original!=declaration._replace(module_name=name):
                    raise ValueError("Basic retained router changed its actual source-fixed current declaration")
                parsed.append((original,keys))
        self.domain._construct_router_saved_blocks(self.domain._declarations,tuple(parsed))
        return tuple(parsed)

    def load_canonical_owners(self):
        """Exact originals/new links only; activity/readiness remain separate."""
        self.require()
        from .basic_connected_load import load_basic_connected_owner,require_basic_connected_loaded_owner
        domain=self.domain
        if domain is None or domain._phase!="deferred"or domain._rng_ready or domain._busy:
            raise RuntimeError("Basic connected raw transfer has no actual still-unpublished domain")
        expected=tuple(item.qualified_name for item in self.plan.owner_declarations)
        if set(expected)!=set(domain._owners):raise ValueError("Basic real graph omitted a preserved/new canonical destination")
        # Preserve insertion-frontier order from the genuine descriptor, not
        # the incidental nn.Module walk or grouped construction order.
        ordered=tuple((name,domain._owners[name])for name in expected)
        domain._owners.clear();domain._owners.update(ordered)
        for name,owner in ordered:
            self.require();load_basic_connected_owner(self,owner);require_basic_connected_loaded_owner(self,owner)
        for _name,owner in ordered:
            require_basic_connected_loaded_owner(self,owner)
            if owner._digests()!=self.expected_owner(owner.owner_id)[1]:
                raise BasicSourceIntegrityError("Basic earlier destination drifted during a later actual raw transfer")
        self.require()
        return ordered

    def _prepare_activity_specs(self):
        self.require()
        if self in _ACTIVITY_SPECS:
            if tuple(self.activity.items())!=_ACTIVITY_SPECS[self]:raise BasicSourceIntegrityError("Basic source replaced its actual activity specifications")
            return
        from .basic_connected_state import retained_activity_key
        loads={};specs={}
        for index,parent in enumerate(self.parents):
            for item in parent.record["activity"]:
                name=item["key"]if parent is self.selected_parent else retained_activity_key(index,self.descriptor["regions"][index]["regionId"],item["key"])
                if name in loads:raise ValueError("Basic current regional activity aliases another actual source")
                original=parent.readers["plasticity"].specs[item["key"]]
                loads[name]=(parent.readers["plasticity"],item["key"],item)
                specs[name]=(original.dtype,original.shape,original.byte_count,bytes.fromhex(item["sha256"]))
        from .basic_router import router_state_tensors
        anchor=self.domain._children[0]
        for name,value in router_state_tensors(self.domain).items():
            if name in specs:continue
            if self.selected_parent is not None or not name.startswith("state.basic_router_activity.router."):
                raise ValueError("Basic current source omitted an actual retained router activity field")
            specs[name]=(value.dtype,tuple(value.shape),value.numel()*value.element_size(),anchor._digest(value))
        self.activity=specs
        _ACTIVITY_LOADS[self]=tuple(loads.items());_ACTIVITY_SPECS[self]=tuple(specs.items())

    def restore_activity(self):
        """Real original FD DATA -> existing actual activity destinations."""
        self.require();domain=self.domain
        if domain is None or domain._phase!="deferred"or domain._rng_ready or domain._busy:
            raise RuntimeError("Basic activity restoration needs its actual unpublished canonical domain")
        self._prepare_activity_specs()
        from .basic_router import router_state_tensors,router_views,require_basic_router_view
        from .basic_router_activity import prepare_restored_router_activity
        from .basic_liquid import restore_cfc_activity
        from .basic_ltc import restore_ltc_activity
        from .basic_connected_memory import basic_connected_memory_collection,basic_connected_memory_tensors
        from .basic_connected_activity import basic_connected_activity_tensors
        prepare_restored_router_activity(domain,self.activity,self)
        loads=dict(_ACTIVITY_LOADS[self]);actual=router_state_tensors(domain);used=set(actual)
        for name,value in actual.items():
            entry=loads.get(name)
            if entry is not None:self._copy_original_tensor(entry[0],entry[1],value,entry[2]["sha256"])
            elif domain._children[0]._digest(value)!=self.activity[name][3]:
                raise BasicSourceIntegrityError("Basic genuinely new root activity changed before original publication")
            if value.is_floating_point():
                flat=value.reshape(-1)
                for start in range(0,flat.numel(),128):
                    if not bool(torch.isfinite(flat[start:start+128]).all()):raise ValueError("Basic original activity contains nonfinite per-neuron state")
        for view in router_views(domain):
            origin=require_basic_router_view(view);prefix="state.basic_router_activity."+origin.declaration.module_name+"."
            ends=actual[prefix+"region_ends"];previous=0
            for i in range(ends.numel()):
                boundary=int(ends[i].item())
                if not previous<boundary<=origin.declaration.neurons:raise ValueError("Basic original router region partition is not strictly ordered")
                previous=boundary
            if previous!=origin.declaration.neurons or not 0<=int(actual[prefix+"active_prefix_neurons"].item())<=previous:
                raise ValueError("Basic original router active frontier exceeds its actual population")
        for kind,prefix,restore in(("cfc","basic.cfc_activity.",restore_cfc_activity),("ltc","basic.ltc_activity.",restore_ltc_activity)):
            for request in self.plan.requests:
                if request.kind!=kind:continue
                declaration=request.declaration;name=prefix+declaration.module_name
                if name not in loads:continue
                reader,old,item=loads[name];dtype,shape,_amount,digest=self.activity[name]
                if dtype!=torch.float32 or len(shape)!=2 or shape[1]!=declaration.hidden_size:
                    raise ValueError("Basic retained recurrent state changed its actual original hidden width")
                restore(domain,((declaration,old,shape,digest),),reader,self);used.add(name)
        memories=basic_connected_memory_collection(domain)
        if memories is None:raise RuntimeError("Basic connected activity lost its actual original memory collection")
        memories.adopt_structures();used.update(basic_connected_memory_tensors(domain))
        regional=basic_connected_activity_tensors(domain)
        for name,value in regional.items():
            entry=loads.get(name)
            if entry is None or domain._children[0]._digest(value).hex()!=entry[2]["sha256"]:
                raise BasicSourceIntegrityError("Basic regional liquid state differs from its actual pre-bound original FD")
        used.update(regional)
        self.root_liquid=torch.zeros((1,self.config.idea_dim),dtype=torch.float32,device="cpu")
        root=loads.get("state.liquid")
        if self.selected_parent is not None:
            if root is None:raise ValueError("Basic selected current root omitted its actual external liquid state")
            self._copy_original_tensor(root[0],root[1],self.root_liquid,root[2]["sha256"]);used.add("state.liquid")
        if set(loads)!=used&set(loads):raise ValueError("Basic original activity contains an unowned or unconsumed field")
        from .basic_liquid import cfc_activity_records
        from .basic_ltc import ltc_activity_records
        values=dict(actual);values.update(basic_connected_memory_tensors(domain));values.update(regional)
        for prefix,records in(("basic.cfc_activity.",cfc_activity_records(domain)),("basic.ltc_activity.",ltc_activity_records(domain))):
            values.update({prefix+declaration.module_name:value for _entry,declaration,value,_binding,_sha in records})
        values["state.liquid"]=self.root_liquid
        _ACTIVITY_RESULTS[self]=tuple((name,value,_tensor_binding(value),domain._children[0]._digest(value))for name,value in values.items())
        self.require();return values

    def require_loaded(self):
        self.require()
        self.require_target_controls()
        from .basic_connected_load import require_basic_connected_loaded_owner
        domain=self.domain
        if domain is None or self not in _ACTIVITY_RESULTS:raise RuntimeError("Basic original source has no complete activity load RETURN")
        returned=_LOADED_RETURNS.get(self)
        if returned is not None:
            if(domain._learning_head is not returned[4]or domain._expected_rng is not returned[5]
                    or _tensor_binding(returned[5])!=returned[6]or _sha(returned[5].numpy().tobytes())!=returned[7]
                    or self.brain.__dict__.get("liquid_state")is not self.root_liquid):
                raise BasicSourceIntegrityError("Basic completed original load frontier changed before constructor-source retirement")
        for name,owner in domain._owners.items():
            require_basic_connected_loaded_owner(self,owner)
            epoch,streams=self.expected_owner(name)
            if owner._canonical_state[0]!=epoch or owner._digests()!=streams:
                raise BasicSourceIntegrityError("Basic original canonical destination changed before final whole-source RETURN")
        for _name,value,binding,digest in _ACTIVITY_RESULTS[self]:
            if _tensor_binding(value)!=binding or domain._children[0]._digest(value)!=digest:
                raise BasicSourceIntegrityError("Basic original restored activity changed before final whole-source RETURN")
        from .basic_connected_rng import basic_connected_rng_bank
        bank=basic_connected_rng_bank(domain)
        for (name,expected),generator in zip(self.rng_states(),bank.generators.values()):
            if not torch.equal(expected,generator.get_state()):raise BasicSourceIntegrityError("Basic current bank differs from its exact original U8 Source state")
        from .basic_brain_factory import require_basic_brain_forest
        require_basic_brain_forest(domain)
        return domain

    def complete_deferred_for(self,brain):
        """Exact canonical/control/activity/bank RETURN, still no Root Save."""
        self.require()
        if brain is not self.brain or self in _LOADED_RETURNS:raise RuntimeError("Basic original whole-source loader cannot be replaced or replayed")
        domain=self.domain
        try:return self._complete_original_domain(brain,domain)
        except BaseException as error:
            domain._phase="failed";error.retirement_owner=domain
            raise

    def _complete_original_domain(self,brain,domain):
        if domain is not self.domain or brain is not self.brain:raise TypeError("Basic final raw loader cannot replace its original constructor host/domain")
        self.load_canonical_owners();self.restore_activity();self.require_loaded()
        brain.liquid_state=self.root_liquid
        from .basic_batch_snapshot import _rng_sha
        domain._expected_rng,domain._before_rng=domain._rng_state(),domain._rng_state()
        if self.selected_parent is None:domain._learning_head=(0,None)
        else:
            sequence=self.record["learningHead"]["sequence"]
            domain._learning_head=((0,None)if sequence==0 else(sequence,
                tuple((name,owner._canonical_state)for name,owner in domain._owners.items()),_rng_sha(domain._rng_state(),domain)))
        self.pager.finish_load();self.require_loaded()
        for owner in domain._owners.values():
            if owner._phase!="domain-restore"or owner.__dict__.pop("_basic_restore_owner",None)is not domain:
                raise BasicSourceIntegrityError("Basic final owner lost its actual original unpublished load claim")
            owner._phase="idle"
        domain._rng_ready=True;domain._publish_ready()
        from .basic_router_activity import basic_router_state_view
        brain.router_state_pager=basic_router_state_view(domain,brain.router)
        _LOADED_RETURNS[self]=(domain,brain,self.plan,tuple((name,owner,owner._canonical_state)for name,owner in domain._owners.items()),
            domain._learning_head,domain._expected_rng,_tensor_binding(domain._expected_rng),_sha(domain._expected_rng.numpy().tobytes()))
        self.require_loaded()
        _RUNTIME_RETURNS[domain]=(brain,self.plan,self,_LOADED_RETURNS[self])
        return domain

    def finish_constructor(self,brain):
        """Actual enclosing constructor RETURN -> immutable birth custody."""
        self.require_loaded()
        from .basic_connected_brain import require_basic_connected_constructor_return
        finishing=require_basic_connected_constructor_return(self,brain)
        if brain is not self.brain or brain.__dict__.get("_basic_native_domain")is not self.domain:
            raise TypeError("Basic connected constructor returned another actual Brain/domain")
        if _NAP_INPUTS[self]:brain.decoder.__dict__["_nap_memory_present"]=True
        require_basic_connected_runtime(self.domain)
        previous=_CONSTRUCTOR_RETURNS.get(self)
        if previous is not None:
            if previous!=_RUNTIME_RETURNS.get(self.domain):raise BasicSourceIntegrityError("Basic constructor retirement changed its actual completed return")
            return self.domain
        from .basic_connected_birth import capture_basic_connected_birth
        token=_FINALIZING.set((self,brain,finishing));self.busy=True
        try:capture_basic_connected_birth(self)
        finally:self.busy=False;_FINALIZING.reset(token)
        self.require_loaded()
        from .basic_connected_plan import seal_basic_connected_plan
        seal_basic_connected_plan(self.plan,self)
        _CONSTRUCTOR_RETURNS[self]=_RUNTIME_RETURNS[self.domain]
        return self.domain

    def close_completed(self,brain):
        """Only original successful constructor metadata/FD retirement."""
        if self in _CLOSED:return
        original=_CONSTRUCTOR_RETURNS.get(self)
        if(original is None or original[0]is not brain or self.brain is not brain
                or _RUNTIME_RETURNS.get(self.domain)is not original or self.domain._phase!="ready"
                or self.domain._batch_snapshot is not None or self.domain._learning_step is not None or self.domain._namespace is not None):
            raise RuntimeError("Basic original Source cannot retire before its actual constructor/learning fates")
        retiring=_RETIRING.get(self)
        if retiring is not None:
            if retiring[9]is not original:raise BasicSourceIntegrityError("Basic completed Source retry lost its original retirement receipt")
            self.close()  # Cleanup-only continuation; never resurrect cleared DATA/load authority.
            return
        self.require_loaded()
        token=_SUCCESS_CLOSING.set(self)
        try:self.close()
        finally:_SUCCESS_CLOSING.reset(token)

    def _capture_success_family(self):
        domain=self.domain;returned=_LOADED_RETURNS[self]
        if any(owner._active_source is not None or owner._active_update is not None or owner._load_source is not None
                for owner in domain._owners.values()):
            raise RuntimeError("Basic Source retirement waits for actual retained child Sources/updates")
        from .basic_connected_brain import basic_connected_host_retirement_records
        host=tuple(basic_connected_host_retirement_records(self,self.brain))
        family=_SuccessFamily((domain._root,domain._owners,domain._nodes,domain._declarations,domain._generator,returned[4]),
            tuple((name,owner,owner._metadata(),state)for name,owner,state in returned[3]),
            tuple(_CONTROL_RESULTS[self].values()),_ACTIVITY_RESULTS[self],returned[5:8],host)
        _SUCCESS_FAMILIES[self]=family
        return family

    def _verify_success_family(self,family,*,deep):
        domain=self.domain
        actual=(domain._root,domain._owners,domain._nodes,domain._declarations,domain._generator,domain._learning_head)
        if(any(value is not expected for value,expected in zip(actual,family.root))
                or tuple(domain._owners.items())!=tuple((name,owner)for name,owner,_metadata,_state in family.owners)):
            raise BasicSourceIntegrityError("Basic original Source retirement changed its actual whole-domain frontier")
        for _name,owner,metadata,state in family.owners:
            if(owner._metadata()!=metadata or owner._canonical_state is not state
                    or deep and owner._digests()!=state[1]):
                raise BasicSourceIntegrityError("Basic original canonical family changed during Source retirement")
        for module,field,value,binding,digest in family.controls:
            if module._buffers.get(field)is not value or _tensor_binding(value)!=binding or domain._children[0]._digest(value)!=digest:
                raise BasicSourceIntegrityError("Basic constructor control changed during final normal Source retirement")
        from .basic_native_state import basic_saved_activity
        current=basic_saved_activity(domain);current["state.liquid"]=self.brain.liquid_state
        if set(current)!=set(name for name,_value,_binding,_digest in family.activity):
            raise BasicSourceIntegrityError("Basic actual activity inventory changed during Source retirement")
        for name,value,binding,digest in family.activity:
            if current[name]is not value or _tensor_binding(value)!=binding or domain._children[0]._digest(value)!=digest:
                raise BasicSourceIntegrityError("Basic actual activity changed during final normal Source retirement")
        rng,binding,digest=family.rng
        if(domain._expected_rng is not rng or _tensor_binding(rng)!=binding or _sha(rng.numpy().tobytes())!=digest
                or not torch.equal(domain._rng_state(),rng)):
            raise BasicSourceIntegrityError("Basic complete original RNG bank changed during Source retirement")
        for value,binding,digest in family.host:
            if _tensor_binding(value)!=binding or domain._children[0]._digest(value)!=digest:
                raise BasicSourceIntegrityError("Basic original transferred host activity changed during Source retirement")
        from .basic_connected_brain import basic_connected_host_retirement_records
        current_host=tuple(basic_connected_host_retirement_records(self,self.brain))
        if(len(current_host)!=len(family.host)or any(actual[0]is not expected[0]or actual[1:]!=expected[1:]
                for actual,expected in zip(current_host,family.host))):
            raise BasicSourceIntegrityError("Basic live transferred host destinations changed during Source retirement")
        domain._inventory()

    def _close_retirement_fence(self,fence):
        if fence is None:return
        if _RETIRE_FENCES.get(self)is not fence:raise BasicSourceIntegrityError("Basic Source retirement refuses a foreign family fence")
        mode=_RETIRE_MODES.get(self)
        if mode is None or fence.mode is not mode:raise BasicSourceIntegrityError("Basic Source retirement replaced its original family mode")
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
        stack=_get_current_dispatch_mode_stack()
        if mode in stack:
            if not stack or stack[-1]is not mode:
                raise RuntimeError("Basic Source family fence waits for its actual top child-source retirement")
            mode.__exit__(None,None,None)
        if mode in _get_current_dispatch_mode_stack():raise RuntimeError("Basic actual original family mode has no retirement ACK")
        # Original-mode absence also reconciles enter/exit RETURN loss. It
        # retires cleanup custody only, never creates a Source/compute fate.
        _RETIRE_FENCES.pop(self,None);_RETIRE_MODES.pop(self,None)

    def genesis_chunks(self,name,stream):
        """Bounded independent replay of ONLY the actual new bridge genesis."""
        self.require()
        from .basic_ternary_codec import iter_pack_trits,iter_pack_scales
        value=next((parse_owner(item)for item in self.descriptor["owners"]if item["name"]==name),None)
        if value is None or value.source_name is not None or value.initial_level is None and name not in self._genesis_states:
            raise TypeError("Basic parent owner cannot borrow new-bridge genesis")
        generator=None
        if value.initial_level is None:
            generator=torch.Generator(device="cpu");generator.set_state(self._genesis_states[name])
        for bias,spec in((False,value.layout.weights),(True,value.layout.bias_stream)):
            if spec is None:continue
            codes="_basic_bias_codes"if bias else"_basic_codes"
            scales="_basic_bias_scales_le"if bias else"_basic_scales_le"
            if stream==codes:
                yield from iter_pack_trits(_new_trits(spec.count,generator,0 if bias else value.initial_level),spec.count,chunk_bytes=65536)
                return
            # Advance the SAME new-genesis replay before its possible bias;
            # scales do not consume a generator or become per-contact state.
            for _block in iter_pack_trits(_new_trits(spec.count,generator,0 if bias else value.initial_level),spec.count,chunk_bytes=65536):pass
            if stream==scales:
                physical=struct.unpack("<e",struct.pack("<H",value.scale_bits))[0]
                yield from iter_pack_scales((physical for _ in range(spec.groups)),spec.groups,chunk_bytes=65536)
                return
        raise ValueError("Basic new bridge requested a foreign canonical stream")

    def close(self):
        if self in _CLOSED:return
        original=_RETIRING.get(self)
        if original is None:
            self.require()
            if self.busy:raise RuntimeError("Basic connected source cannot close during its actual admission")
            domain=self.domain
            completed=(_SUCCESS_CLOSING.get()is self and _CONSTRUCTOR_RETURNS.get(self)is _RUNTIME_RETURNS.get(domain)
                and domain is not None and domain._phase=="ready"and not domain._busy)
            if domain is not None and not completed and(domain._phase!="closing"or not domain._busy or domain._restore_guard is not self):
                raise RuntimeError("Basic connected source still belongs to its actual retained deferred/live domain")
            if completed:self._capture_success_family()
            original=(domain,self.root,self.source_id,self.policy,self.pager,self.thread,_PRIMORDIAL[self][5],self.admissions,self.parent_index,
                _CONSTRUCTOR_RETURNS.get(self)if completed else None)
            _RETIRING[self]=original
            # All construction-only cloned DATA retires BEFORE its actual
            # source metadata grants. The private cleanup receipt below is
            # not a constructor/compute grant and survives lost release ACK.
            _ORIGINS.pop(self,None);_RNG_SEALS.pop(self,None);_GENESIS.pop(self,None);_BUILD_DATA.pop(self,None)
            self._genesis_states.clear();self._genesis_head.clear();self._mapped_rng.clear()
            self._new_root_rng=self._generator=None
            _ACTIVITY_LOADS.pop(self,None);_ACTIVITY_SPECS.pop(self,None);_ACTIVITY_RESULTS.pop(self,None)
            _CONTROL_RESULTS.pop(self,None)
            self.activity=self.root_liquid=None
        if((self.domain,self.root,self.source_id,self.policy,self.pager,self.thread)!=original[:6]
                or self.thread!=threading.get_ident()or self.admissions is not original[7]or self.parent_index is not original[8]or self.busy):
            raise BasicSourceIntegrityError("Basic connected source retirement lost its original actual custody")
        domain=original[0]
        completed=(original[9]is not None and _CONSTRUCTOR_RETURNS.get(self)is original[9]
            and _RUNTIME_RETURNS.get(domain)is original[9]and domain._phase=="ready"and not domain._busy
            and domain._learning_step is None and domain._batch_snapshot is None and domain._namespace is None)
        if domain is not None and not completed and(domain._phase!="closing"or not domain._busy or domain._restore_guard is not self):
            raise RuntimeError("Basic connected source cleanup cannot replace its original domain retirement")
        self.busy=True
        fence=_RETIRE_FENCES.get(self)
        try:
            if fence is not None:
                from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
                mode=_RETIRE_MODES.get(self);stack=_get_current_dispatch_mode_stack()
                if mode is None or fence.mode is not mode:raise BasicSourceIntegrityError("Basic retained family mode changed its private binding")
                if mode in stack and (not stack or stack[-1]is not mode):
                    raise RuntimeError("Basic original Source retirement awaits the actual top child/family fence ACK")
                self._close_retirement_fence(fence);fence=None
            if completed:
                family=_SUCCESS_FAMILIES[self]
                self._verify_success_family(family,deep=any(parent.closed for parent in original[6]))
                if fence is None:
                    tensors=tuple(value for _name,owner,_metadata,_state in family.owners for _key,value in owner._canonical())
                    tensors+=tuple(value for _module,_field,value,_binding,_sha_value in family.controls)
                    tensors+=tuple(value for _name,value,_binding,_sha_value in family.activity)
                    tensors+=tuple(value for value,_binding,_sha_value in family.host)+(family.rng[0],)
                    fence=_Fence(tensors);_RETIRE_FENCES[self]=fence;_RETIRE_MODES[self]=fence.mode;fence.enter()
            elif fence is not None:
                self._close_retirement_fence(fence);fence=None
            for parent in reversed(original[6]):parent.close()
            if original[8]is not None:original[8].close()
            if tuple(self.admissions)!=_GRANTS.get(self):raise BasicSourceIntegrityError("Basic connected source cleanup refuses foreign metadata grants")
            while _GRANTS[self]:
                grants=_GRANTS[self];grants[-1].close()
                if tuple(self.admissions)!=grants:raise BasicSourceIntegrityError("Basic connected source quota retirement changed original custody")
                self.admissions.pop();_GRANTS[self]=grants[:-1]
            if completed:self._verify_success_family(_SUCCESS_FAMILIES[self],deep=True)
            if fence is not None:self._close_retirement_fence(fence)
            _SUCCESS_FAMILIES.pop(self,None)
            self.closed=True;_CLOSED.add(self);_RETIRING.pop(self,None);_GRANTS.pop(self,None);_CUSTODY.discard(self)
        finally:
            try:
                if fence is not None and _RETIRE_FENCES.get(self)is fence:
                    self._close_retirement_fence(fence)
            finally:self.busy=False


def require_basic_connected_source(value,domain=None,*,bind_only=False):
    if type(value)is not BasicConnectedSource or value not in _SOURCES:
        raise TypeError("Basic7 requires its actual privately issued FILE-bound constructor source")
    value.require()
    if domain is not None:
        if bind_only:return value.bind(domain)
        original=_BOUND.get(value)
        if original is None or original[0]is not domain or value.domain is not domain:
            raise TypeError("Basic7 actual source belongs to another original domain")
    return value


def require_basic_connected_birth_capture(source):
    """Only the original Source's verified constructor-return call chain."""
    require_basic_connected_source(source,source.domain)
    current=_FINALIZING.get()
    if type(current)is not tuple or len(current)!=3 or current[0]is not source or current[1]is not source.brain:
        raise TypeError("Basic connected birth needs its actual enclosing constructor RETURN")
    import inspect
    from .basic_connected_birth import capture_basic_connected_birth
    frame=inspect.currentframe()
    try:
        caller=None if frame is None else frame.f_back
        outer=None if caller is None else caller.f_back
        if(caller is None or caller.f_code is not capture_basic_connected_birth.__code__ or caller.f_locals.get("source")is not source
                or outer is None or outer.f_code is not BasicConnectedSource.finish_constructor.__code__ or outer.f_locals.get("self")is not source):
            raise TypeError("Basic connected birth cannot reenter through a quota callback or DATA caller")
    finally:del frame
    return source


def prepare_basic_connected_source(root,source_id,parents,settings,policy,pager,*,sizing,parent_index):
    """Actual opened FILE parents only; no descriptor/verified-flag shortcut."""
    value=object.__new__(BasicConnectedSource)
    try:
        BasicConnectedSource.__init__(value,_KEY,root,source_id,parents,settings,policy,pager,sizing=sizing,parent_index=parent_index)
        return value
    except BaseException as error:
        error.retirement_owner=value
        if value in _SOURCES:
            try:value.close()
            except BaseException as cleanup:error.basic_connected_source_cleanup_error=cleanup
        raise


def prepare_saved_basic_connected_source(selected,settings,policy,pager):
    """Actual CURRENT selected FILE issuer, separate from fresh bridge birth."""
    require_basic_connected_parent(selected)
    value=object.__new__(BasicConnectedSource)
    try:
        BasicConnectedSource.__init__(value,_KEY,selected.engine,selected.parent_id,(selected,),settings,policy,pager,
            sizing=selected.record["constructor"]["sizing"],parent_index=None,_selected=selected)
        return value
    except BaseException as error:
        error.retirement_owner=value
        if value in _SOURCES:
            try:value.close()
            except BaseException as cleanup:error.basic_connected_source_cleanup_error=cleanup
        raise


def require_basic_connected_region(source,region,*,constructing=False):
    require_basic_connected_source(source)
    original=_REGIONS.get(region)
    if original is None or original[0]is not source or original[2]is not source.domain or original[3]is not region:
        raise TypeError("Basic retained region has no exact source-issued actual constructor receipt")
    if constructing:
        from .basic_connected_plan import _BUILD
        backend=_BUILD.get()
        if(backend is None or backend.domain is not source.domain or backend.plan is not source.plan
                or _REGION_RETURNS.get(region)!=original):
            raise RuntimeError("Basic regional initialization lost the actual native constructor")
    return original[2]


def require_basic_connected_growth_leaf(decoder,domain=None):
    leaf=_GROWTH_LEAVES.get(decoder)
    original=_LEAF_ORIGINS.get(leaf)if type(leaf)is _GrowthLeaf else None
    if(original is None or(leaf._source,leaf.node,leaf._domain,leaf._brain,leaf._region,leaf._decoder,leaf.prefix,
            leaf.plan,leaf.stream,leaf.born_experts,leaf.initial_entries)!=original):
        raise TypeError("Basic connected growth has no immutable privately issued actual leaf binding")
    from .basic_native_factory import _OWNER_DOMAINS
    from .basic_brain_factory import require_basic_brain_plan
    from .basic_connected_rng import basic_connected_rng_bank
    actual=_OWNER_DOMAINS.get(leaf.region.memory_bridge)if domain is None else domain
    require_basic_connected_memory_host(leaf.source,actual);require_basic_brain_plan(leaf.plan)
    original=_REGION_RETURNS.get(leaf.region)
    if(original!=(leaf.source,leaf.node,leaf.domain,leaf.region)or leaf.decoder is not decoder
            or leaf.region._modules.get("decoder")is not decoder or leaf.node.prefix!=leaf.prefix
            or leaf.node.growth_plan is not leaf.plan or leaf.node.born_experts!=leaf.born_experts or leaf.node.children):
        raise BasicSourceIntegrityError("Basic retained growth replaced its original actual source/decoder recipe")
    from .basic_connected_plan import _BUILD
    backend=_BUILD.get()
    constructing=(backend is not None and backend.domain is actual and backend.plan is leaf.source.plan
        and actual is leaf.domain and actual._restore_guard is leaf.source and actual._restoring and not actual._rng_ready)
    if constructing:require_basic_connected_region(leaf.source,leaf.region,constructing=True)
    elif actual._nodes.get(leaf.prefix+"decoder")is not decoder:
        raise BasicSourceIntegrityError("Basic retained growth decoder is not its actual registered module")
    bank=basic_connected_rng_bank(actual)
    if bank is None or bank.owner_streams.get(leaf.prefix+"memory_bridge")!=leaf.stream or leaf.stream not in bank.generators:
        raise BasicSourceIntegrityError("Basic retained growth substituted its preserved regional learning-RNG stream")
    return leaf


def basic_connected_growth_leaf_context(decoder):
    from .basic_native_factory import basic_domain_for_module
    domain=basic_domain_for_module(decoder)
    if domain is None:raise TypeError("Basic retained growth requires its actual current canonical domain")
    return domain,require_basic_connected_growth_leaf(decoder,domain)


def basic_connected_growth_leaves(domain):
    return tuple(require_basic_connected_growth_leaf(decoder,domain)for decoder,leaf in tuple(_GROWTH_LEAVES.items())
        if leaf.domain is domain or leaf.domain._namespace is domain._namespace and domain._namespace is not None)


def basic_connected_appended_owner_stream(domain,owner):
    """Closed dynamic-source role; never a caller path/stream string grant."""
    from .basic_native_factory import _OWNER_DOMAINS
    if _OWNER_DOMAINS.get(owner)is not domain:raise TypeError("Basic new regional owner has another actual domain")
    from .basic_connected_memory import basic_connected_memory_owner_stream
    value=basic_connected_memory_owner_stream(domain,owner)
    if value is not None:return value
    from .basic_connected_growth import basic_connected_growth_owner_stream
    value=basic_connected_growth_owner_stream(domain,owner)
    if value is not None:return value
    from .basic_router import router_views,require_basic_router_view
    from .basic_connected_rng import basic_connected_rng_bank
    bank=basic_connected_rng_bank(domain)
    for view in router_views(domain):
        origin=require_basic_router_view(view)
        if any(actual is owner for _key,actual in origin.topology.ordered()):
            value=bank.owner_streams.get(origin.input_owner.owner_id)
            if value is None:raise BasicSourceIntegrityError("Basic appended recurrent owner lost its original regional stream")
            return value
    raise RuntimeError("Basic connected dynamic decoder owner has no actual enrolled regional growth source yet")


def require_basic_connected_memory_host(source,domain):
    """Cleanup/runtime membership ONLY, including genuine Source retirement.

    This constructor RETURN association has no FD/load/birth/compute grant.
    Actual memory readers/mutations still need their own domain/Step/Root
    participants and real quiescence; JSON and `closed` are not authority.
    """
    from .basic_native_factory import require_basic_domain,_BRAIN_PLANS
    require_basic_domain(domain)
    original=_HOSTS.get(source)
    if(type(source)is not BasicConnectedSource or source not in _SOURCES or original is None
            or _BOUND.get(source)!=original[:5]or _PLAN_RETURNS.get(source)is not original[2]
            or source.plan is not original[2]or source.descriptor is not original[6]
            or _sha(_canonical(original[6]))!=original[7]or original[5]!=threading.get_ident()):
        raise TypeError("Basic connected memory host lacks its private constructor-return receipt")
    actual=original[0]
    if domain is not actual:
        from .basic_training_namespace import BasicTrainingNamespace,_ISSUED,_BINDINGS
        namespace=domain._namespace;binding=_BINDINGS.get(namespace)if type(namespace)is BasicTrainingNamespace else None
        if(namespace not in _ISSUED or binding is None or binding[0]is not actual or namespace.original is not actual
                or namespace.private_domain is not domain or actual._namespace is not namespace):
            raise TypeError("Basic connected memory metadata has no actual issued COW namespace")
    info=_BRAIN_PLANS.get(domain)
    if(info is None or info[0]is not original[2]or info[1]()is not original[1]or domain.policy is not original[3]
            or domain._declarations is not original[8]or domain._thread!=original[5]
            or domain is actual and domain.pager is not original[4]):
        raise BasicSourceIntegrityError("Basic connected memory host substituted its actual domain/plan/policy")
    return source


def retire_basic_connected_host(source,domain):
    """Original domain metadata retirement, after real canonical/Source ACKs."""
    require_basic_connected_memory_host(source,domain)
    original=_HOSTS[source]
    if(domain is not original[0]or domain._phase!="closing"or not domain._busy or source not in _CLOSED
            or any(not owner._closed for owner in domain._children)):
        raise RuntimeError("Basic connected host receipt retires only with its actual original closed Root children")
    for region in tuple(source.regions):
        receipt=_REGIONS.get(region)
        if receipt is not None and(receipt[0]is not source or receipt[2]is not domain):
            raise RuntimeError("Basic connected host refuses foreign regional metadata cleanup")
        _REGIONS.pop(region,None);_REGION_RETURNS.pop(region,None)
        decoder=region._modules.get("decoder")
        leaf=_GROWTH_LEAVES.get(decoder)
        if leaf is not None:
            if leaf.source is not source:raise RuntimeError("Basic connected cleanup refuses a foreign growth leaf")
            _GROWTH_LEAVES.pop(decoder,None);_LEAF_ORIGINS.pop(leaf,None)
    source.regions.clear()
    _HOSTS.pop(source,None);_BOUND.pop(source,None);_PLAN_RETURNS.pop(source,None);_PRIMORDIAL.pop(source,None);_SELECTION.pop(source,None)
    _NODE_INPUTS.pop(source,None);_OWNER_LAYOUTS.pop(source,None)
    _GROWTH_INPUTS.pop(source,None)
    _RUNTIME_RETURNS.pop(domain,None)
    _LOADED_RETURNS.pop(source,None);_CONSTRUCTOR_RETURNS.pop(source,None)


def require_basic_connected_runtime(domain):
    """No DATA/ready Boolean can stand in for the final whole-source RETURN.

    The merged source's control/activity/birth/current-root publication join
    is deliberately still gated while those implementations are in flight.
    Deferred construction/raw-owner transfer alone is not that receipt.
    """
    from .basic_native_factory import basic_brain_binding
    brain,plan=basic_brain_binding(domain)
    from .basic_connected_rng import require_basic_connected_rng_quiescence
    require_basic_connected_rng_quiescence(domain)
    require_basic_connected_memory_host(plan.source,domain)
    original=_HOSTS[plan.source][0]
    receipt=_RUNTIME_RETURNS.get(original)
    if receipt is None:
        raise RuntimeError("Basic connected source still requires final activity/control/birth and current-Root publication implementation")
    if(receipt[0]is not brain or receipt[1]is not plan or receipt[2]is not plan.source
            or _LOADED_RETURNS.get(plan.source)is not receipt[3]
            or brain.__dict__.get("_basic_native_domain")is not domain
            or domain._working_pager is None or domain._working_pager is not brain.working_attention_pager):
        raise BasicSourceIntegrityError("Basic connected runtime lost its actual whole-source RETURN custody")
    domain._require_rng()
    return domain


def basic_connected_media_binding(component):
    """Actual joined/retained codec membership, never compatibility fields.

    The returned owner is the SAME canonical selector/codec projection. Its
    bank role selects the original stream even before a regional call has
    established an ambient random context. No copied descriptor grants it.
    """
    from .basic_packed_owner import BasicPackedOwner
    from .basic_native_factory import _OWNER_DOMAINS,basic_brain_binding
    from .connected_regions import _ConnectedMediaModule
    joined=type(component)is _ConnectedMediaModule
    hub=component.hub if joined else None
    owner=getattr(hub,"selector",None)if joined else getattr(component,"encoder_projection",None)
    if type(owner)is not BasicPackedOwner:return None
    domain=_OWNER_DOMAINS.get(owner)
    if domain is None:raise BasicSourceIntegrityError("Basic media lost its actual canonical owner domain")
    if domain._connected_rng_bank is None:return None
    require_basic_connected_runtime(domain)
    brain,plan=basic_brain_binding(domain)
    from .basic_connected_plan import require_basic_connected_forest
    roots=require_basic_connected_forest(domain)
    if joined and hub is roots["modalities"]:
        kind=component.modality
        if(kind not in("image","audio","video")or getattr(hub,kind,None)is not component
                or domain._nodes.get("modalities."+kind)is not component):
            raise BasicSourceIntegrityError("Basic joined codec changed its original registered role")
        return domain,brain,owner,kind,None
    for region,receipt in tuple(_REGION_RETURNS.items()):
        if receipt[0]is not plan.source:continue
        if _REGIONS.get(region)!=receipt or receipt[2]is not plan.source.domain or receipt[3]is not region:
            raise BasicSourceIntegrityError("Basic codec lost its actual regional constructor RETURN")
        for kind in("image","audio","video"):
            if getattr(region.modalities,kind,None)is component:
                if(domain._nodes.get(receipt[1].prefix+"modalities."+kind)is not component
                        or joined and hub is not region.modalities):
                    raise BasicSourceIntegrityError("Basic retained codec changed its original registered role")
                return domain,brain,owner,kind,region
    raise TypeError("Basic media codec is not an actual returned member of this connected graph")


def retry_basic_connected_source_fence(domain):
    """Original-family cleanup only, BEFORE Domain starts new child Sources."""
    from .basic_native_factory import _BRAIN_PLANS
    info=_BRAIN_PLANS.get(domain)
    source=None if info is None else info[0].source
    fence=None if source is None else _RETIRE_FENCES.get(source)
    if fence is None:return
    require_basic_connected_memory_host(source,domain)
    if(source.domain is not domain or source.busy or domain._learning_step is not None
            or domain._batch_snapshot is not None or domain._namespace is not None):
        raise RuntimeError("Basic original Source family mode still belongs to an actual live phase")
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    from .basic_packed_owner import BasicReadSource,_SOURCES as sources
    mode=_RETIRE_MODES.get(source)
    if mode is None or fence.mode is not mode:raise BasicSourceIntegrityError("Basic cleanup lost its private original Source mode")
    while True:
        stack=_get_current_dispatch_mode_stack()
        if mode not in stack or stack[-1]is mode:break
        children=[owner._active_source for owner in domain._children]
        child=next((value for value in children if type(value)is BasicReadSource and value in sources
            and value._owner in domain._children and value._operation=="cleanup"and value._thread==domain._thread
            and value._fence is not None and value._fence.mode is stack[-1]),None)
        if child is None:raise RuntimeError("Basic Source family cleanup refuses a foreign/live younger mode")
        child.close()  # NEVER owner.retry_cleanup(): no new mode above the original family.
    source._close_retirement_fence(fence)


def basic_connected_projection_entry(owner):
    """Actual Source/FD teardown cannot reenter native compute."""
    from .basic_native_factory import _OWNER_DOMAINS,_BRAIN_PLANS
    domain=_OWNER_DOMAINS.get(owner)
    if domain is None or domain._connected_rng_bank is None:return
    info=_BRAIN_PLANS.get(domain)
    if info is None:raise BasicSourceIntegrityError("Basic connected projection lost its actual private plan")
    source=info[0].source
    if source.busy or source in _RETIRING or _SUCCESS_CLOSING.get()is source:raise RuntimeError("Basic connected Source admission/retirement cannot reenter native compute")
    if source not in _CONSTRUCTOR_RETURNS:raise RuntimeError("Basic connected native compute waits for its actual enclosing constructor RETURN")
    if domain is not source.domain:
        from .basic_training_namespace import require_basic_private_namespace
        require_basic_private_namespace(domain._namespace,domain)
    require_basic_connected_runtime(domain)


def require_basic_connected_operation_entry(domain):
    """No new Root/learning request inside the unfinished actual constructor."""
    from .basic_native_factory import _BRAIN_PLANS
    if domain._connected_rng_bank is None:return
    plan=_BRAIN_PLANS[domain][0];source=plan.source
    require_basic_connected_memory_host(source,domain)
    if(source not in _CONSTRUCTOR_RETURNS or source.busy or source in _RETIRING or _SUCCESS_CLOSING.get()is source):
        raise RuntimeError("Basic connected operation waits for original constructor/admission retirement")
    from .basic_connected_brain import basic_connected_host_projection_entry
    basic_connected_host_projection_entry(next(iter(domain._owners.values())))
