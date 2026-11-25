"""Actual per-leaf Basic7 appends, under the ONE original Step/S0 fate.

The immutable connected birth descriptor is never rebased. Standalone6
recipes still build the real expert/block; only qualified paths and the
original regional learning stream differ. No second model/store/optimizer.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import re
import struct
import threading
import weakref
from typing import NamedTuple

_KEY=object()
_DOMAINS=weakref.WeakKeyDictionary()
_TARGETS=weakref.WeakKeyDictionary()
_BATCHES,_SLOW,_CLOSED=weakref.WeakSet(),weakref.WeakSet(),weakref.WeakSet()
_BATCH_ORIGINS,_VIEWS,_NAMESPACES,_SLOW_ORIGINS,_TERMINALS,_EVENT_TREES=(weakref.WeakKeyDictionary()for _ in range(6))
_BATCH_EXPECTED,_CHILD_ORIGINS,_SLOW_STATE,_EVENT_ROLES=(weakref.WeakKeyDictionary()for _ in range(4))
_CUSTODY=set()
_MAX=(1<<53)-1
_BLOCK=re.compile(r"(.+decoder)\.blocks\.(0|[1-9][0-9]*)\.attention\.qkv")
_EXPERT=re.compile(r"(.+decoder)\.expert_prototypes\.(0|[1-9][0-9]*)")


class ParsedLeafGrowth(NamedTuple):
    module_path:str
    stream_id:str
    born_layers:int
    born_experts:int
    layers:int
    experts:int
    entries:tuple
    owners:tuple


def _integer(value,minimum=0):
    if type(value)is not int or not minimum<=value<=_MAX:raise ValueError("Basic7 growth requires exact finite integer frontiers")
    return value


def _fields(value,names):
    if type(value)is not dict or set(value)!=set(names):raise ValueError("Basic7 growth has another closed DATA field set")
    return value


def _bits(value):return struct.unpack("<H",struct.pack("<e",value))[0]


def _born_leaves(descriptor):
    from .basic_connected_layout import validate_basic_connected_architecture,parse_owner
    validate_basic_connected_architecture(descriptor)
    owners={item.name:item for item in map(parse_owner,descriptor["owners"])}
    blocks={};experts={}
    for name in owners:
        match=_BLOCK.fullmatch(name)
        if match:blocks.setdefault(match[1],set()).add(int(match[2]))
        match=_EXPERT.fullmatch(name)
        if match:experts.setdefault(match[1],set()).add(int(match[2]))
    result={}
    for path,indices in blocks.items():
        if indices!=set(range(len(indices))):raise ValueError("Basic7 immutable leaf block indices are not contiguous")
        routes=experts.get(path,set())
        if routes!=set(range(len(routes))):raise ValueError("Basic7 immutable leaf expert indices are not contiguous")
        qkv=owners[path+".blocks.0.attention.qkv"];up=owners[path+".blocks.0.feed_forward.up"]
        norm=owners[path+".blocks.0.attention_norm.scale_delta.owner"]
        d=qkv.layout.columns;ff=up.layout.rows//2
        if qkv.layout.rows!=3*d or up.layout.columns!=d or up.layout.rows!=2*ff:
            raise ValueError("Basic7 immutable leaf lost its actual ordinary block geometry")
        bridge=owners[path.rsplit("decoder",1)[0]+"memory_bridge"]
        result[path]=(len(indices),len(routes),d,ff,norm.scale_bits,bridge.stream)
    if not result:raise ValueError("Basic7 growth omitted every actual preserved decoder leaf")
    return result,owners


def _entry_owners(path,entry,born):
    from .basic_connected_layout import BasicConnectedOwner
    from .basic_ternary_layout import BasicOwnerLayout
    _layers,_experts,d,ff,norm,stream=born
    result=[]
    def owner(name,rows,columns,level=None,bits=None):
        result.append(BasicConnectedOwner(name,BasicOwnerLayout(rows,columns,False),
            _bits(math.sqrt(3./(rows+columns)))if bits is None else bits,stream,None,level))
    if entry.kind=="nap-expert":
        ffn,level,_interval,rank=entry.nap_memory
        if rank>d:raise ValueError("Basic7 Nap factor rank exceeds the exact original leaf width")
        root=path+".blocks."+str(ffn)+".feed_forward.nap_levels."+str(level)
        pair=root+".experts."+str(entry.first)
        owner(pair+".a",rank,d);owner(pair+".b",d,rank,0)
        owner(root+".routes."+str(entry.first),1,d,0)
    elif entry.kind=="expert":
        root=path+".experts."+str(entry.first);hidden=max(16,ff//2)
        owner(root+".norm.scale_delta.owner",1,d,0,norm)
        owner(root+".network.up",2*hidden,d);owner(root+".network.down",d,hidden,0)
        owner(path+".expert_prototypes."+str(entry.first),1,d,bits=_bits(math.sqrt(3./(2*d))))
    else:
        for index in range(entry.first,entry.first+entry.count):
            root=path+".blocks."+str(index)
            owner(root+".attention_norm.scale_delta.owner",1,d,0,norm)
            owner(root+".attention.qkv",3*d,d);owner(root+".attention.output",d,d,0)
            owner(root+".feed_forward_norm.scale_delta.owner",1,d,0,norm)
            owner(root+".feed_forward.up",2*ff,d);owner(root+".feed_forward.down",d,ff,0)
    return tuple(result)


def parse_basic_connected_growth_record(value,descriptor,owner_layouts,connected_layout=None):
    """Closed proportional DATA only; no leaf, plan, RNG or Source is issued."""
    from .basic_connected_layout import parse_owner
    from .basic_brain_growth_layout import BasicBrainGrowthEntry,basic_growth_entry_record,parse_basic_growth_entry,basic_nap_growth_layout
    from .basic_nap_layout import nap_layout_by_leaf
    born,original=_born_leaves(descriptor)
    born_naps=nap_layout_by_leaf(descriptor.get("napMemory"))
    if type(owner_layouts)is not list:raise ValueError("Basic7 growth needs the actual explicit current owner frontier")
    current={item.name:item for item in map(parse_owner,owner_layouts)}
    if len(current)!=len(owner_layouts):raise ValueError("Basic7 growth current owners alias")
    if value is None:value={"format":"omni-basic-connected-decoder-growth","version":1,"leaves":[]}
    _fields(value,("format","version","leaves"))
    if value["format"]!="omni-basic-connected-decoder-growth"or type(value["version"])is not int or value["version"]not in(1,2) or type(value["leaves"])is not list:
        raise ValueError("Basic7 growth has another ordered leaf protocol")
    result=[];previous="";declared=set()
    for raw in value["leaves"]:
        _fields(raw,("modulePath","streamId","bornLayers","bornExperts","layers","experts","entries","owners"))
        path=raw["modulePath"]
        if type(path)is not str or path<=previous or path not in born:raise ValueError("Basic7 growth leaf names are reordered/foreign")
        base=born[path];layers=_integer(raw["layers"],base[0]);experts=_integer(raw["experts"],base[1])
        naps=sum(type(item)is dict and item.get("kind")=="nap-expert"for item in raw["entries"])if type(raw.get("entries"))is list else 0
        count=_integer(6*(layers-base[0])+4*(experts-base[1])+3*naps)
        if(raw["bornLayers"]!=base[0]or type(raw["bornLayers"])is not int or raw["bornExperts"]!=base[1]or type(raw["bornExperts"])is not int
                or raw["streamId"]!=base[5]or type(raw["entries"])is not list or not raw["entries"]or type(raw["owners"])is not list
                or len(raw["owners"])!=count or count>len(current)or len(raw["entries"])>layers-base[0]+experts-base[1]+naps):
            raise ValueError("Basic7 growth omits its proportional original leaf/owner closure")
        at_layers,at_experts=base[:2];entries=[];names=[]
        for item in raw["entries"]:
            entry=parse_basic_growth_entry(item)
            if entry.kind=="nap-expert":
                if entry.nap_memory[0]>=at_layers:raise ValueError("Basic7 Nap refers to an unconstructed FFN")
            else:
                if entry.first!=(at_experts if entry.kind=="expert"else at_layers):raise ValueError("Basic7 growth skips a leaf's original append frontier")
                if entry.kind=="expert":at_experts=_integer(at_experts+entry.count)
                else:at_layers=_integer(at_layers+entry.count)
            if at_layers>layers or at_experts>experts:raise ValueError("Basic7 growth exceeds its declared leaf frontier")
            for owner in _entry_owners(path,entry,base):
                if owner.name in original or owner.name in declared or current.get(owner.name)!=owner:
                    raise ValueError("Basic7 growth owner geometry/stream/zero-outward role differs")
                names.append(owner.name);declared.add(owner.name)
            entries.append(entry)
        basic_nap_growth_layout(entries,initial=born_naps.get(path,{}))
        if at_layers!=layers or at_experts!=experts or names!=raw["owners"]:raise ValueError("Basic7 growth does not close its exact current leaf topology")
        result.append(ParsedLeafGrowth(path,base[5],base[0],base[1],layers,experts,tuple(entries),tuple(names)));previous=path
    has_nap=any(entry.kind=="nap-expert"for item in result for entry in item.entries)
    if value["version"]!=(2 if has_nap else 1):raise ValueError("Basic7 growth version does not identify its actual entry family")
    for name in current.keys()-original.keys():
        if any(name.startswith(path+"."+branch+".")for path in born for branch in("blocks","experts","expert_prototypes"))and name not in declared:
            raise ValueError("Basic7 current decoder owner has no actual declared growth entry")
    if connected_layout is not None:
        counts={}
        def walk(layout,prefix):
            if type(layout)is not dict or layout.get("format")!="omni-connected-layout"or layout.get("formatVersion")!=1 or type(layout.get("regions"))is not list:
                raise ValueError("Basic7 growth needs the actual current connected layout")
            for index,row in enumerate(layout["regions"]):
                path=prefix+".regions."+str(index)+".decoder"
                if type(row)is not dict:raise ValueError("Basic7 growth layout has another leaf record")
                if"nested"in row:walk(row["nested"],path)
                else:counts[path]=(_integer(row.get("layers"),1),_integer(row.get("experts")))
        walk(connected_layout,"decoder");parsed={item.module_path:(item.layers,item.experts)for item in result}
        if set(counts)!=set(born)or any(counts[path]!=parsed.get(path,base[:2])for path,base in born.items()):
            raise ValueError("Basic7 saved growth differs from actual current per-leaf layout")
    return tuple(result)


def _G():
    from . import basic_brain_growth
    return basic_brain_growth


def _error(message):
    from .basic_packed_owner import BasicSourceIntegrityError
    return BasicSourceIntegrityError(message)


def register_basic_connected_growth_leaf(binding):
    from .basic_connected_factory import require_basic_connected_growth_leaf
    actual=require_basic_connected_growth_leaf(binding.decoder,binding.domain)
    if actual is not binding:raise TypeError("Basic7 growth enrollment requires the actual leaf constructor RETURN")
    domain=binding.domain
    state=_DOMAINS.setdefault(domain,{"targets":weakref.WeakKeyDictionary(),"pending":None,"views":weakref.WeakKeyDictionary()})
    if binding.decoder in state["targets"]:raise RuntimeError("Basic7 leaf growth was enrolled twice")
    forest={"domain":weakref.ref(domain),"decoder":weakref.ref(binding.decoder),"plan":weakref.ref(binding.plan),
        "binding":weakref.ref(binding),"events":(),"pending":None,"initial":tuple(binding.initial_entries),
        "containers":tuple((name,weakref.ref(getattr(binding.decoder,name)),id(getattr(binding.decoder,name)._modules))for name in("blocks","experts","expert_prototypes"))}
    state["targets"][binding.decoder]=forest;_TARGETS[binding.decoder]=weakref.ref(binding)
    return forest


def basic_connected_growth_domain(domain):return domain in _DOMAINS


def connected_growth_projection_entry(owner,step=None):
    from .basic_native_factory import _OWNER_DOMAINS
    domain=_OWNER_DOMAINS.get(owner);state=_DOMAINS.get(domain)
    if state is not None and state["pending"]is not None:
        raise RuntimeError("Basic7 projection cannot borrow an unfinished actual leaf growth constructor/fate")


def require_basic_connected_growth_target(decoder,domain=None):
    from .basic_connected_factory import basic_connected_growth_leaf_context,require_basic_connected_growth_leaf
    current,binding=basic_connected_growth_leaf_context(decoder)
    if domain is not None and current is not domain:raise TypeError("Basic7 growth leaf has another current domain")
    if require_basic_connected_growth_leaf(decoder,current)is not binding:raise TypeError("Basic7 growth lost its actual leaf issuer")
    state=_DOMAINS.get(current);forest=None if state is None else state["targets"].get(decoder)
    if(forest is None or forest["domain"]()is not current or forest["decoder"]()is not decoder
            or forest["binding"]()is not binding or forest["plan"]()is not binding.plan):
        raise TypeError("Basic7 growth lacks its original per-leaf enrollment")
    import torch
    for name,reference,identity in forest["containers"]:
        container=reference()
        if type(container)is not torch.nn.ModuleList or getattr(decoder,name)is not container or id(container._modules)!=identity:
            raise _error("Basic7 growth replaced an actual leaf module-list container")
    return current,binding,forest


def connected_growth_recipe(binding,entry):
    from .basic_brain_growth_layout import basic_growth_entry_recipe
    requests,recipes,buffers=basic_growth_entry_recipe(binding.plan,entry)
    prefix=binding.prefix;actual=tuple(recipe.declaration._replace(qualified_name=prefix+recipe.declaration.qualified_name)for recipe in recipes)
    return (tuple(request._replace(module_path=prefix+request.module_path,
        declaration=owner if request.kind=="linear"else request.declaration._replace(module_name=prefix+request.declaration.module_name))
        for request,owner in zip(requests,actual)),tuple(recipe._replace(declaration=owner)for recipe,owner in zip(recipes,actual)),
        tuple(item._replace(qualified_name=prefix+item.qualified_name)for item in buffers))


def connected_growth_scope_forest(scope):return require_basic_connected_growth_target(scope.decoder,scope.domain)[2]


def connected_growth_trial_generator(scope):
    _domain,binding,_forest=require_basic_connected_growth_target(scope.decoder,scope.domain)
    owner=scope.domain._owners.get(binding.prefix+"memory_bridge")
    from .basic_connected_rng import basic_connected_rng_bank
    bank=basic_connected_rng_bank(scope.domain)
    if owner is None or bank is None or bank.owner_streams.get(owner.owner_id)!=binding.stream:
        raise _error("Basic7 growth changed its actual original regional learning stream")
    return scope.step.require_trial_generator(owner)


def basic_connected_growth_owner_stream(domain,owner):
    role=basic_connected_growth_owner_record(domain,owner)
    return None if role is None else role[2]


def basic_connected_growth_owner_record(domain,owner):
    G=_G();state=_DOMAINS.get(domain)
    if state is None:return None
    for scope in _domain_scopes(domain):
        for source in scope.sources:
            if G.require_basic_brain_growth_source_custody(source,scope)is owner:
                return source.declaration,source.recipe.weight_initial_level,scope.connected_target.stream
    if domain._owners.get(owner.owner_id)is not owner:return None
    for event in basic_connected_growth_events(domain):
        role=_EVENT_ROLES.get(event)
        if role is None:raise _error("Basic7 growth event lost its original actual role declarations")
        recipes,stream=role
        for recipe in recipes:
            if recipe.declaration.qualified_name==owner.owner_id:
                if owner.layout is not recipe.declaration.layout:raise _error("Basic7 growth replaced its original owner layout")
                return recipe.declaration,recipe.weight_initial_level,stream
    return None


def _event_recipes(binding,event):return connected_growth_recipe(binding,_G()._require_event(event).entry)[1]


def _domain_scopes(domain):
    state=_DOMAINS.get(domain)
    if state is None:return ()
    batch=domain._batch_snapshot._growth if domain._batch_snapshot is not None else None
    return tuple(batch.appended)if type(batch)is BasicConnectedGrowthBatch else(()if state["pending"]is None else(state["pending"],))


def _connected_nodes(root,path="decoder"):
    from .connected_regions import ConnectedOmniDecoder
    if type(root)is not ConnectedOmniDecoder:return ()
    result=[]
    for index,region in enumerate(root.regions):result.extend(_connected_nodes(region.decoder,path+".regions."+str(index)+".decoder"))
    result.append((path,root));return tuple(result)


def seal_basic_connected_growth_views(domain,roots):
    from .basic_connected_plan import connected_constructor_for
    backend=connected_constructor_for(domain)
    if backend is None or backend.domain is not domain or tuple(roots)!=("decoder","memory_bridge","idea_adapter","router","liquid","modalities"):
        raise TypeError("Basic7 growth views enroll only inside the actual connected constructor")
    state=_DOMAINS.get(domain)
    if state is None or state["views"]:raise RuntimeError("Basic7 growth views lack their original leaf constructor closure")
    from .connected_regions import _BorrowedSequence
    for path,node in _connected_nodes(roots["decoder"]):
        for field in("blocks","experts","expert_prototypes"):
            view=getattr(node,field)
            if type(view)is not _BorrowedSequence or type(view.values)is not tuple:raise TypeError("Basic7 actual borrowed view has another class/storage")
            state["views"][view]=(path+"."+field,weakref.ref(node),field,id(view.values),tuple(weakref.ref(value)for value in view.values))


def basic_connected_growth_view_field(domain,module,name):
    if name!="values":return False
    state=_DOMAINS.get(domain);record=None if state is None else state["views"].get(module)
    if record is None:return False
    if record[1]()is None or getattr(record[1](),record[2])is not module or type(module.values)is not tuple:
        raise _error("Basic7 borrowed growth view changed its actual wrapper identity")
    if id(module.values)!=record[3]or module.values!=tuple(reference()for reference in record[4]):
        pending=state["pending"];capture=None if pending is None else _VIEWS.get(pending)
        plan=()if capture is None or capture[1]is None else capture[1]
        own=next((item for item in plan if item[0]()is module),None)
        before=()if capture is None else capture[0]
        old=next((item for item in before if item[0]()is module),None)
        growth=(own is not None and old is not None and record in(old[2],own[3])and(module.values is old[1]or module.values is own[2]))
        namespace=domain._namespace;ns=None if namespace is None else _NAMESPACES.get(namespace)
        restored=None if ns is None else next((item for item in ns["views"]if item[0]is module),None)
        retiring=(ns is not None and ns["private"]is domain and ns.get("retire_views")is not None and restored is not None
            and module.values is restored[1]and namespace.phase=="closing"and namespace._busy
            and any(view is module and record in(before_record,restored[2])for view,before_record in ns["retire_views"]))
        if not growth and not retiring:raise _error("Basic7 borrowed growth view changed outside its actual publication prefix")
        if growth:_G().require_basic_brain_growth(pending)
        else:
            from .basic_training_namespace import require_basic_namespace_retirement
            require_basic_namespace_retirement(namespace)
    return True


def connected_growth_scope_prepare(scope):
    require_basic_connected_growth_target(scope.decoder,scope.domain)
    state=_DOMAINS[scope.domain]
    before=[]
    for view,record in state["views"].items():
        basic_connected_growth_view_field(scope.domain,view,"values")
        before.append((weakref.ref(view),view.values,record))
    _VIEWS[scope]=(tuple(before),None)


def connected_growth_view_reservation(scope):
    before=_VIEWS.get(scope)
    if before is None:raise TypeError("Basic7 growth has no pre-quota original view capture")
    return _integer(16384+128*sum(len(values)+scope.entry.count*2 for _view,values,_record in before[0]),0)


def refresh_basic_connected_growth_views(decoder):
    from .basic_native_factory import basic_domain_for_module
    domain=basic_domain_for_module(decoder)
    if domain is None:return False
    state=_DOMAINS.get(domain)
    if state is None:return False
    G=_G();scope=G._CURRENT.get()
    if scope is None:
        # Existing grow_* callers repeat _refresh_views after the leaf returns.
        # Publication already did the complete bottom-up refresh; this call
        # validates its exact issued fields and allocates nothing.
        for view,record in state["views"].items():
            if record[1]()is decoder:basic_connected_growth_view_field(domain,view,"values")
        return True
    G.require_basic_brain_growth(scope).require_active()
    if scope.domain is not domain or scope.connected_target is None or state["pending"]is not scope or scope.phase!="installing":
        raise RuntimeError("Basic7 borrowed-view update lacks its actual append publication")
    root=scope.domain._root._modules["decoder"];before,plan=_VIEWS[scope]
    if plan is None:
        planned={};items=[]
        for path,node in _connected_nodes(root):
            for field in("blocks","experts","expert_prototypes"):
                view=getattr(node,field);record=state["views"].get(view)
                if record is None or record[:3]!=(path+"."+field,weakref.ref(node),field):raise _error("Basic7 growth replaced an original borrowed wrapper")
                basic_connected_growth_view_field(domain,view,"values")
                values=tuple(value for region in node.regions for value in planned.get(getattr(region.decoder,field),getattr(region.decoder,field)))
                after=record[:3]+(id(values),tuple(weakref.ref(value)for value in values))
                planned[view]=values;items.append((weakref.ref(view),record,values,after))
        plan=tuple(items);_VIEWS[scope]=(before,plan) # Actual custody BEFORE first view-pointer store.
    for reference,old,values,after in plan:
        view=reference()
        if view is None or state["views"].get(view)not in(old,after):raise _error("Basic7 view publication lost its original metadata mirror")
        previous=next(item[1]for item in before if item[0]()is view)
        if view.values is not previous and view.values is not values:raise _error("Basic7 view publication refuses foreign tuple storage")
        object.__setattr__(view,"values",values);state["views"][view]=after
    return True


def _restore_scope_views(scope):
    value=_VIEWS.get(scope)
    if value is None:return
    state=_DOMAINS[scope.domain]
    for reference,values,record in value[0]:
        view=reference()
        if view is None or state["views"].get(view)is None:raise _error("Basic7 OLD view cleanup lost its original wrapper")
        planned=next((item for item in value[1]or()if item[0]()is view),None)
        if view.values is not values and(planned is None or view.values is not planned[2]):raise _error("Basic7 OLD view cleanup refuses a foreign tuple")
        object.__setattr__(view,"values",values);state["views"][view]=record


def connected_growth_scope_built(scope):
    G=_G();G.require_basic_brain_growth(scope).require_active()
    if scope.connected_target is None or scope.event is None:raise TypeError("Basic7 growth has no actual completed child RETURN")
    from .basic_connected_plan import _connected_tree
    _EVENT_TREES[scope.event]=_connected_tree(scope.modules,scope.domain)
    _EVENT_ROLES[scope.event]=(scope.recipes,scope.connected_target.stream)


def connected_growth_scope_installed(scope):
    state=_DOMAINS[scope.domain];forest=connected_growth_scope_forest(scope)
    if state["pending"]is not scope or forest["pending"]is not scope:raise _error("Basic7 growth lost its original leaf pending custody")
    refresh_basic_connected_growth_views(scope.domain._root._modules["decoder"])
    scope.batch.expected=_frontier(scope.domain)
    _BATCH_EXPECTED[scope.batch]=scope.batch.expected
    scope.batch.children[scope.decoder].expected=forest["events"]


def connected_growth_scope_detached(scope):
    _restore_scope_views(scope)
    scope.batch.expected=_frontier(scope.domain)
    _BATCH_EXPECTED[scope.batch]=scope.batch.expected
    scope.batch.children[scope.decoder].expected=connected_growth_scope_forest(scope)["events"]


def connected_growth_scope_detaching(scope):
    # The real retirement actor was checked BEFORE any structural store.
    # Restore exact leaf/view metadata before fallible canonical close/RCC
    # callbacks, so activity readers never need a raw config rebaseline.
    require_basic_connected_growth_retirement(scope,scope.retirement_actor)
    if scope.entry.kind=="depth":
        if scope.config.n_layers not in(scope.before_layers,scope.entry.first+scope.entry.count):raise _error("Basic7 OLD refuses a foreign current leaf depth")
        scope.config.n_layers=scope.before_layers
    connected_growth_scope_detached(scope)


def require_basic_connected_growth_region_config(domain,region,original_stamp):
    current,binding,forest=require_basic_connected_growth_target(region.decoder,domain)
    if current is not domain or binding.region is not region:raise TypeError("Basic7 activity config has another actual region")
    from .basic_brain_factory import _config_stamp
    stamp=_config_stamp(region.config)
    if type(original_stamp)is not tuple:raise TypeError("Basic7 activity needs its original typed config stamp")
    layers=dict(binding.plan.shape)["layers"];prefixes={layers}
    experts=binding.born_experts
    for entry in forest["initial"]+tuple(_G()._require_event(event).entry for event in forest["events"]):
        if entry.kind=="nap-expert":continue
        expected=experts if entry.kind=="expert"else layers
        if entry.first!=expected:raise _error("Basic7 activity config lost an authenticated growth frontier")
        if entry.kind=="expert":experts+=entry.count
        else:layers+=entry.count;prefixes.add(layers)
    before=next((item for item in original_stamp if item[0]=="n_layers"),None)
    after=next((item for item in stamp if item[0]=="n_layers"),None)
    if before is None or after is None or before[1]is not int or before[2]not in prefixes or after[1]is not int or after[2]!=layers:
        raise _error("Basic7 activity depth changed without its authentic original/cold/growth receipt")
    if tuple(item for item in stamp if item[0]!="n_layers")!=tuple(item for item in original_stamp if item[0]!="n_layers"):
        raise _error("Basic7 growth cannot rebaseline any other original region config field")
    pending=forest["pending"]
    if pending is not None and pending.phase not in("publishing","published"):
        if pending.phase not in("retiring","retired")or pending.retirement_actor is None:
            raise RuntimeError("Basic7 activity cannot enter an unresolved partial growth install")
        require_basic_connected_growth_retirement(pending,pending.retirement_actor)
    return region.config


def connected_growth_scope_closed(scope):_VIEWS.pop(scope,None)


def basic_connected_growth_events(domain):
    state=_DOMAINS.get(domain)
    if state is None:return ()
    result=[]
    for forest in state["targets"].values():
        for event in forest["events"]:
            if event not in result:result.append(_G()._require_event(event))
        pending=forest["pending"]
        if pending is not None and pending.event is not None and pending.event not in result:result.append(_G()._require_event(pending.event))
    return tuple(result)


def basic_connected_growth_born_tree(domain,current_records):
    expected={};roots=set()
    for event in basic_connected_growth_events(domain):
        records=_EVENT_TREES.get(event)
        if records is None:raise _error("Basic7 growth event lost its actual connected-tree RETURN")
        for record in records:
            if record[0]in expected:raise _error("Basic7 growth aliases an earlier actual child path")
            expected[record[0]]=record
        roots.update(path for path,_reference in event.roots)
    # A later Nap expert/level append extends a previously issued receiving
    # container. Preserve its original return identity and add only roots
    # issued by subsequent genuine growth events before comparing the tree.
    for event in basic_connected_growth_events(domain):
        for path,reference in event.roots:
            parent,key=path.rsplit(".",1)
            if parent in expected:
                record=expected[parent]
                if not any(name==key for name,_child in record[6]):
                    expected[parent]=record[:6]+(record[6]+((key,reference),),)+record[7:]
    result=[];seen=set()
    for record in current_records:
        path=record[0]
        if path in expected:
            if record!=expected[path]:raise _error("Basic7 grown subtree changed its original returned geometry")
            seen.add(path);continue
        children=tuple((key,reference)for key,reference in record[6]if path+"."+key not in roots)
        result.append(record[:6]+(children,)+record[7:]if children!=record[6]else record)
    # A pending constructor may have returned a subtree but not yet installed
    # it. Committed events must retain every actual returned module row.
    state=_DOMAINS.get(domain)
    for forest in state["targets"].values():
        for event in forest["events"]:
            if any(record[0]not in seen for record in _EVENT_TREES[event]):raise _error("Basic7 committed growth lost an actual appended subtree")
    return tuple(result)


def basic_connected_growth_pending_owners(domain):
    G=_G();state=_DOMAINS.get(domain)
    if state is None or state["pending"]is None:return ()
    scope=state["pending"];G.require_basic_brain_growth(scope)
    return tuple((source.declaration.qualified_name,owner)for source in scope.sources
        if(owner:=G.require_basic_brain_growth_source_custody(source,scope))is not None and not owner._closed)


def basic_connected_growth_buffers(domain):
    G=_G();result=[]
    for event in basic_connected_growth_events(domain):
        live=tuple(path for path,reference in event.roots if reference()is not None and domain._nodes.get(path)is reference())
        result.extend(item for item in event.buffers if any(item.qualified_name.startswith(path+".")for path in live))
    return tuple(result)


def basic_connected_growth_record(domain):
    from .basic_brain_growth_layout import basic_growth_entry_record,basic_nap_growth_layout
    from .basic_nap_layout import nap_layout_by_leaf
    state=_DOMAINS.get(domain)
    if state is None:raise TypeError("Basic7 current growth has no genuine leaf enrollment")
    leaves=[]
    for decoder,forest in state["targets"].items():
        binding=forest["binding"]();entries=forest["initial"]+tuple(_G()._require_event(event).entry for event in forest["events"])
        born_naps=nap_layout_by_leaf(binding.brain.config.native_architecture.get("napMemory")).get(binding.prefix+"decoder",{})
        if basic_nap_growth_layout(entries,initial=born_naps)!=_G()._nap_layout(decoder):
            raise _error("Basic7 receiving contacts differ from their original birth/append topology")
        if not entries:continue
        if forest["pending"]is not None and forest["pending"].phase not in("published","retiring","retired"):
            raise RuntimeError("Basic7 growth DATA cannot publish a constructor prefix")
        names=tuple(recipe.declaration.qualified_name for entry in entries for recipe in connected_growth_recipe(binding,entry)[1])
        leaves.append({"modulePath":binding.prefix+"decoder","streamId":binding.stream,
            "bornLayers":dict(binding.plan.shape)["layers"],"bornExperts":binding.born_experts,
            "layers":len(decoder.blocks),"experts":decoder.expert_count,
            "entries":[basic_growth_entry_record(entry)for entry in entries],"owners":list(names)})
    version=2 if any(entry["kind"]=="nap-expert"for leaf in leaves for entry in leaf["entries"])else 1
    return {"format":"omni-basic-connected-decoder-growth","version":version,"leaves":sorted(leaves,key=lambda item:item["modulePath"])}


def _frontier(domain):return tuple((decoder,forest["events"])for decoder,forest in _DOMAINS[domain]["targets"].items())


class _LeafBatch:
    def __init__(self,key,binding,forest):
        if key is not _KEY:raise TypeError("Basic7 leaf participant has no public issuer")
        self.binding=weakref.ref(binding);self.forest=forest
        self.before=self.expected=forest["events"];self.appended=[]
        _CHILD_ORIGINS[self]=(self.binding,id(forest),self.before,id(self.appended))


class BasicConnectedGrowthBatch:
    def __init__(self,key,snapshot):
        if key is not _KEY:raise TypeError("Basic7 growth aggregate has no public/JSON issuer")
        from .basic_batch_snapshot import require_basic_batch_snapshot
        require_basic_batch_snapshot(snapshot,snapshot.domain)
        if snapshot._growth is not None or snapshot.domain not in _DOMAINS:raise RuntimeError("Basic7 growth cannot replace an actual Root participant")
        self.snapshot,self.domain,self.thread=snapshot,snapshot.domain,threading.get_ident()
        self.before=self.expected=_frontier(self.domain)
        self.children={decoder:_LeafBatch(_KEY,forest["binding"](),forest)for decoder,forest in _DOMAINS[self.domain]["targets"].items()}
        self.original_owners=self.current_owners=tuple(self.domain._owners.items())
        self.appended=[];self.pending=self.last=None;self.closed=False;self.phase="collecting"
        self.images=();self.byte_count=0
        _BATCHES.add(self);_CUSTODY.add(self);snapshot._growth=self
        _BATCH_ORIGINS[self]=(weakref.ref(snapshot),weakref.ref(self.domain),self.thread,id(self.children),id(self.appended),self.before,
            tuple((weakref.ref(decoder),weakref.ref(child))for decoder,child in self.children.items()))
        _BATCH_EXPECTED[self]=self.expected
    @property
    def step(self):return self.snapshot._step
    def require(self,*,verify_bytes=False):
        origin=_BATCH_ORIGINS.get(self)
        if(self not in _BATCHES or origin is None or origin[:3]!=(weakref.ref(self.snapshot),weakref.ref(self.domain),self.thread)
                or id(self.children)!=origin[3]or id(self.appended)!=origin[4]or self.before is not origin[5]
                or self.expected is not _BATCH_EXPECTED.get(self)
                or threading.get_ident()!=self.thread or self.closed or self.snapshot._growth is not self):raise _error("Basic7 growth aggregate lost its actual Step/S0 issuer")
        if tuple(self.children.items())!=tuple((decoder(),child())for decoder,child in origin[6]):raise _error("Basic7 growth replaced an original leaf participant")
        for child in self.children.values():
            saved=_CHILD_ORIGINS.get(child)
            if type(child)is not _LeafBatch or saved is None or child.binding is not saved[0]or id(child.forest)!=saved[1]or child.before is not saved[2]or id(child.appended)!=saved[3]:
                raise _error("Basic7 actual leaf growth participant changed its private origin")
        from .basic_batch_snapshot import require_basic_batch_snapshot
        require_basic_batch_snapshot(self.snapshot,self.domain)
        if _frontier(self.domain)!=self.expected:
            pending=self.pending
            if pending is None or _DOMAINS[self.domain]["pending"]is not pending:raise _error("Basic7 growth changed another leaf frontier")
            _G().require_basic_brain_growth(pending)
            for decoder,forest in _DOMAINS[self.domain]["targets"].items():
                expected=dict(self.expected)[decoder]
                allowed=(expected,)
                if decoder is pending.decoder and pending.event is not None:
                    if pending.phase in("installing","publishing"):allowed+=(expected+(pending.event,),)
                    if pending.phase in("retiring","retired"):allowed+=(tuple(event for event in expected if event is not pending.event),)
                if forest["events"]not in allowed:raise _error("Basic7 growth changed a foreign/past leaf event")
        if verify_bytes and self.pending is not None and _G()._CURRENT.get()is self.pending:self.pending.verify_family(verify_bytes=True)
        return self
    def require_cleanup_current(self,*,verify_bytes=False):
        if self.closed and self.snapshot._fate is None:raise RuntimeError("Basic7 growth cleanup lacks actual original fate")
        if threading.get_ident()!=self.thread or self.expected is not _BATCH_EXPECTED.get(self):raise _error("Basic7 growth cleanup changed its original expected frontier")
        if _frontier(self.domain)!=self.expected:
            pending=self.pending
            if pending is None or pending.phase not in("retiring","retired")or _DOMAINS[self.domain]["pending"]is not pending:
                raise _error("Basic7 growth cleanup changed a leaf topology")
            _G().require_basic_brain_growth(pending)
            for decoder,forest in _DOMAINS[self.domain]["targets"].items():
                expected=dict(self.expected)[decoder]
                if forest["events"]!=(tuple(event for event in expected if event is not pending.event)if decoder is pending.decoder else expected):
                    raise _error("Basic7 growth cleanup changed a foreign leaf frontier")
        return self
    @contextmanager
    def callback(self):
        self.require(verify_bytes=True);yield;self.require(verify_bytes=True)
    def current_inventory(self):return self.current_owners
    def image_entries(self):return ()
    def add_ram_images(self):pass
    def disk_tensors(self):return {}
    def saved_activity(self):return {}
    def note_restored_activity(self,*args):return False
    def restore_activity(self,reader):return None
    def require_original(self,step):
        if step is not self.step or step.source_token is not self.snapshot.source_token:raise TypeError("Basic7 growth borrowed another Step")
        return self.require()
    def publication_before(self,step):
        self.require_original(step)
        return self.domain._learning_head,self.domain._expected_rng,self.snapshot._rng_after,self.snapshot._rng_after_binding
    def prepare_head(self,publication,head):
        self.require_original(publication.step)
        return _G().BasicBrainGrowthBatch.prepare_head(self,publication,head)
    def acknowledge_head(self,publication,receipt):
        self.require();return _G().BasicBrainGrowthBatch.acknowledge_head(self,publication,receipt)
    def require_prefix(self,publication,receipt):
        self.require();return _G().BasicBrainGrowthBatch.require_prefix(self,publication,receipt)
    def verify_outer_head(self,head):
        self.require(verify_bytes=True)
        if self.snapshot._prefix_receipt is None:return False
        self.snapshot._require_prefix_frontier()
        return head is self.snapshot._local_head and head is self.domain._learning_head
    def is_original(self):return not self.appended and self.expected==self.before and self.last is None
    def abort_partial_appends(self,actor):
        scopes=tuple(self.appended)+(()if self.pending is None or self.pending in self.appended else(self.pending,))
        for scope in reversed(scopes):
            if scope.phase not in("published","retired"):scope.detach(actor)
    def restore_appended(self,actor):
        scopes=tuple(self.appended)+(()if self.pending is None or self.pending in self.appended else(self.pending,))
        for scope in reversed(scopes):
            if scope.phase!="retired":
                forest=self._retain_old_detach(scope,actor)
                # Invoke only the actual method captured at real Scope birth.
                # All three pending slots stay live across any close/RCC
                # exception; detached-live canonical owners remain admitted.
                method=next(method for name,method in scope.methods if name=="detach")
                bound=scope.detach
                if getattr(bound,"__self__",None)is not scope or getattr(bound,"__func__",None)is not method:
                    raise _error("Basic7 OLD detach target changed from its actual Scope birth")
                method(scope,actor)
                self._ack_old_detach(scope,actor,forest)
            elif scope not in _G()._CLOSED_SCOPES:
                require_basic_connected_growth_retirement(scope,actor);scope.retirement_actor=actor
                self._ack_old_detach(scope,actor,connected_growth_scope_forest(scope))
        self.current_owners=tuple(self.domain._owners.items())
    def _retain_old_detach(self,scope,actor):
        from .basic_batch_snapshot import _RESTORES
        G=_G();G.require_basic_brain_growth(scope)
        if(self not in _BATCHES or scope.batch is not self or scope.snapshot is not self.snapshot or scope.step is not self.step
                or actor not in _RESTORES or actor.source is not self.snapshot or self.snapshot._restoration is not actor):
            raise TypeError("Basic7 detach custody needs the SAME actual aggregate/Scope/Root OLD")
        require_basic_connected_growth_retirement(scope,actor)
        state=_DOMAINS[self.domain];forest=connected_growth_scope_forest(scope)
        if self.pending not in(None,scope)or state["pending"]not in(None,scope)or forest["pending"]not in(None,scope):
            raise RuntimeError("Basic7 OLD detach refuses another genuine pending scope")
        self.pending=state["pending"]=forest["pending"]=scope
        return forest
    def _ack_old_detach(self,scope,actor,forest):
        require_basic_connected_growth_retirement(scope,actor)
        if scope.phase!="retired":raise RuntimeError("Basic7 canonical detach has not acknowledged its actual complete suffix")
        G=_G()
        for source in scope.sources:
            if source in G._SOURCE_ORIGINS:owner=G.require_basic_brain_growth_source_custody(source,scope)
            else:
                # A real Scope.close may already have ACKed Source metadata
                # before its later control-lease release stalls. The private
                # original pre-quota bind witness survives that exact tail.
                reference=G._BOUND_OWNERS.get(source);owner=None if reference is None else reference()
                if source.owner is not owner:raise _error("Basic7 detach ACK lost its actual original closed Source owner")
            if owner is None:continue
            if(not owner._closed or any(mapping.get(owner.owner_id)is owner for mapping in
                    (self.domain._owners,self.domain._nodes,self.step.owners,self.step.controller.owners))
                    or owner in self.snapshot._pins or owner in self.snapshot._claims):
                raise RuntimeError("Basic7 pending detach still owns live canonical/pin/claim custody")
        state=_DOMAINS[self.domain]
        for current in(self.pending,state["pending"],forest["pending"]):
            if current not in(None,scope):raise _error("Basic7 detach ACK refuses foreign pending custody")
        if self.pending is scope:self.pending=None
        if state["pending"]is scope:state["pending"]=None
        if forest["pending"]is scope:forest["pending"]=None
    def finish_restore(self,actor):
        from .basic_batch_snapshot import _RESTORES
        if actor not in _RESTORES or self.snapshot._restoration is not actor:raise TypeError("Basic7 growth finish lacks actual Root OLD")
        scopes=tuple(self.appended)+(()if self.pending is None or self.pending in self.appended else(self.pending,))
        for scope in scopes:scope.close()
        self.appended.clear();self.pending=self.last=None;self.expected=self.before;_BATCH_EXPECTED[self]=self.expected
        state=_DOMAINS[self.domain];state["pending"]=None
        for child in self.children.values():child.appended.clear();child.expected=child.before;child.forest["pending"]=None
        self.phase="restored"
    def close(self):
        if self.closed:return
        if self.snapshot._fate is None:
            from .basic_packed_owner import BasicOwnerCleanupPending
            raise BasicOwnerCleanupPending(self,RuntimeError("Basic7 growth waits for original Root fate"))
        if self.snapshot._fate=="aborted"and any(scope.phase!="retired"for scope in self.appended):raise RuntimeError("Basic7 OLD still retains appended children")
        scopes=tuple(self.appended)+(()if self.pending is None or self.pending in self.appended else(self.pending,))
        for scope in scopes:scope.close()
        self.appended.clear();self.pending=self.last=None;self.closed=True
        for child in self.children.values():child.appended.clear()
        _CUSTODY.discard(self) # Weak terminal witnesses remain for parent close-ACK retries.


def require_basic_connected_growth_batch(value,snapshot=None):
    if type(value)is not BasicConnectedGrowthBatch or value not in _BATCHES or snapshot is not None and value.snapshot is not snapshot:
        raise TypeError("Basic7 growth needs its exact original aggregate, not a protocol/flag")
    return value.require()


def prepare_basic_connected_growth_batch(snapshot):
    if snapshot.domain not in _DOMAINS:return None
    return BasicConnectedGrowthBatch(_KEY,snapshot)


def append_basic_connected_growth(decoder,kind,count,prototype=None):
    domain,binding,forest=require_basic_connected_growth_target(decoder)
    if type(count)is not int or count<1:raise ValueError("Basic7 depth additions must be a positive integer")
    G=_G();G._idle_operations(decoder);G._idle_operations(binding.brain.decoder)
    domain.require_brain_coverage()
    from .basic_learning import basic_operation_scope,_current_brain_operation
    with basic_operation_scope(binding.brain)as step:
        from .basic_slow_subphase import basic_slow_subphase_mutation_entry
        basic_slow_subphase_mutation_entry(step)
        operation=_current_brain_operation(binding.brain,domain);operation.prefix()
        batch=require_basic_connected_growth_batch(step.snapshot._growth,step.snapshot)
        state=_DOMAINS[domain]
        if batch.pending is not None or state["pending"]is not None or forest["pending"]is not None:raise RuntimeError("Basic7 Root retains another real growth constructor")
        first=decoder.expert_count if kind=="expert"else len(decoder.blocks)
        if len(decoder.experts)!=len(decoder.expert_prototypes):raise _error("Basic7 leaf experts/routes diverged")
        from .basic_brain_growth_layout import BasicBrainGrowthEntry
        entry=BasicBrainGrowthEntry(kind,first,count,int(binding.brain.config.max_seq_len))
        scope=G._issue_connected_growth_scope(domain,binding,entry,batch,prototype)
        batch.pending=state["pending"]=forest["pending"]=scope
        batch.appended.append(scope);batch.children[decoder].appended.append(scope)
        token=G._CURRENT.set(scope)
        try:
            scope.build();scope.publish()
            batch.pending=state["pending"]=forest["pending"]=None
            scope.prototype=scope.prototype_input=scope.prototype_origin=None;G._PROTOTYPES.pop(scope,None)
            return first if kind=="expert"else list(range(first,first+count))
        except BaseException as error:
            step.mark_failed();error.retirement_owner=scope;raise
        finally:G._CURRENT.reset(token)


def append_basic_connected_nap_growth(decoder,feed_forward,level,*,interval,rank):
    domain,binding,forest=require_basic_connected_growth_target(decoder)
    if domain._namespace is not None:
        raise RuntimeError("Basic7 Nap named-child growth requires its isolated actual candidate, not borrowed COW children")
    G=_G();G._idle_operations(decoder);G._idle_operations(binding.brain.decoder);domain.require_brain_coverage()
    from .basic_learning import basic_operation_scope,_current_brain_operation
    from .basic_brain_growth_layout import BasicBrainGrowthEntry,basic_nap_growth_layout
    from .basic_nap_layout import nap_layout_by_leaf
    with basic_operation_scope(binding.brain)as step:
        if step._slow_subphase is not None:raise RuntimeError("Basic7 Nap growth needs its isolated candidate boundary")
        operation=_current_brain_operation(binding.brain,domain);operation.prefix()
        batch=require_basic_connected_growth_batch(step.snapshot._growth,step.snapshot);state=_DOMAINS[domain]
        if batch.pending is not None or state["pending"]is not None or forest["pending"]is not None:
            raise RuntimeError("Basic7 Root retains another actual growth constructor")
        if(type(feed_forward)is not int or not 0<=feed_forward<len(decoder.blocks)or type(level)is not int or level<0):
            raise ValueError("Basic7 Nap needs an exact existing FFN and receiving level")
        born=nap_layout_by_leaf(binding.brain.config.native_architecture.get("napMemory")).get(binding.prefix+"decoder",{})
        entries=forest["initial"]+tuple(G._require_event(event).entry for event in forest["events"])
        live=G._nap_layout(decoder)
        if basic_nap_growth_layout(entries,initial=born)!=live:raise _error("Basic7 Nap lost its actual birth/append frontier")
        prior=live.get(feed_forward,());first=0 if level>=len(prior)else prior[level][2]
        entry=BasicBrainGrowthEntry("nap-expert",first,1,int(binding.brain.config.max_seq_len),(feed_forward,level,interval,rank))
        connected_growth_recipe(binding,entry)
        scope=G._issue_connected_growth_scope(domain,binding,entry,batch,None)
        batch.pending=state["pending"]=forest["pending"]=scope
        batch.appended.append(scope);batch.children[decoder].appended.append(scope)
        token=G._CURRENT.set(scope)
        try:
            scope.build();scope.publish();batch.pending=state["pending"]=forest["pending"]=None
            decoder.__dict__["_nap_memory_present"]=True
            binding.brain.decoder.__dict__["_nap_memory_present"]=True
            expert=decoder.blocks[feed_forward].feed_forward.nap_levels[level].experts[first]
            return {"feedForward":feed_forward,"level":level,"expert":first,"rank":rank,"updateInterval":interval,
                "nativeFormat":"basic-ternary","modulePath":binding.prefix+"decoder","a":expert.a,"b":expert.b,"record":entry}
        except BaseException as error:
            step.mark_failed();error.retirement_owner=scope;raise
        finally:G._CURRENT.reset(token)


def maybe_grow_basic_connected(brain,novelty,prototype):
    if novelty>=brain.config.growth_novelty_threshold:brain.novelty_streak+=1
    else:brain.novelty_streak=max(0,brain.novelty_streak-1)
    if brain.novelty_streak<brain.config.growth_patience:return False
    from .connected_regions import ConnectedOmniDecoder
    decoder=brain.decoder;activity=prototype.detach().reshape(-1)
    while type(decoder)is ConnectedOmniDecoder:
        pieces=activity.split(decoder.widths)
        selected=max(range(len(decoder.regions)),key=lambda index:float(pieces[index].abs().mean()))
        activity=pieces[selected];decoder=decoder.regions[selected].decoder
    _domain,binding,_forest=require_basic_connected_growth_target(decoder)
    from .basic_brain_growth_layout import BasicBrainGrowthEntry
    entry=BasicBrainGrowthEntry("expert",decoder.expert_count,1,int(brain.config.max_seq_len))
    _requests,recipes,_buffers=connected_growth_recipe(binding,entry)
    estimate=sum(recipe.declaration.layout.payload_bytes+131072 for recipe in recipes)+65536+4096*len(recipes)+32*dict(binding.plan.shape)["dModel"]
    if not brain._allow_substrate_growth(_integer(estimate)):return False
    append_basic_connected_growth(decoder,"expert",1,activity)
    brain.novelty_streak=0;brain.growth_pause=None;return True


class _SlowConnectedGrowth:
    def __init__(self,key,actor,batch):
        if key is not _KEY:raise TypeError("Basic7 slow suffix has no public issuer")
        self.actor=weakref.ref(actor);self.batch=batch;self.domain=actor.domain;self.snapshot=actor.snapshot;self.step=actor.step
        self.thread=threading.get_ident();self.scopes=tuple(batch.appended);self.owners=tuple(actor.domain._owners.items())
        self.frontier=batch.expected;self.last=batch.last
        _SLOW_STATE[self]=("captured",0,None,None)
        self.containers=tuple((decoder,decoder.config,decoder.config.n_layers,
            tuple((field,getattr(decoder,field),getattr(decoder,field)._modules,tuple(getattr(decoder,field)._modules.items()))
                for field in("blocks","experts","expert_prototypes")))for decoder in batch.children)
        _SLOW.add(self);_CUSTODY.add(self)
        _SLOW_ORIGINS[self]=(self.actor,weakref.ref(batch),weakref.ref(self.domain),weakref.ref(self.snapshot),weakref.ref(self.step),self.thread,
            id(self.scopes),id(self.owners),id(self.frontier),id(self.containers))
    @property
    def phase(self):return _SLOW_STATE[self][0]
    @property
    def cursor(self):return _SLOW_STATE[self][1]
    @property
    def suffix(self):return _SLOW_STATE[self][2]
    @property
    def retiring(self):
        value=_SLOW_STATE[self][3]
        return None if value is None else value()


def _slow(actor):
    record=getattr(actor,"growth",None)
    if type(record)is not _SlowConnectedGrowth or record not in _SLOW:raise TypeError("Basic7 growth slow suffix has another actual issuer")
    origin=_SLOW_ORIGINS.get(record)
    if record in _TERMINALS:
        if _TERMINALS[record][0]()is not actor:raise _error("Basic7 growth terminal suffix changed its original actor")
        return record
    if(origin is None or record.actor is not origin[0]or record.actor()is not actor or record.batch is not origin[1]()
            or record.domain is not origin[2]()or record.snapshot is not origin[3]()or record.step is not origin[4]()
            or record.thread!=origin[5]or threading.get_ident()!=record.thread or id(record.scopes)!=origin[6]
            or id(record.owners)!=origin[7]or id(record.frontier)!=origin[8]or id(record.containers)!=origin[9]
            or record.snapshot._growth is not record.batch or actor.domain is not record.domain or actor.step is not record.step
            or tuple(record.batch.appended[:len(record.scopes)])!=record.scopes):raise _error("Basic7 slow growth changed its actual captured Root prefix")
    if tuple(record.domain._owners.items())[:len(record.owners)]!=record.owners:raise _error("Basic7 slow suffix changed an original/FAST canonical owner")
    for decoder,config,_layers,fields in record.containers:
        if decoder.config is not config:raise _error("Basic7 slow suffix replaced an original leaf config")
        for name,container,mapping,items in fields:
            if getattr(decoder,name)is not container or container._modules is not mapping or tuple(mapping.items())[:len(items)]!=items:
                raise _error("Basic7 slow suffix changed a pre-entry actual leaf child")
    return record


def _suffix(record):
    scopes=tuple(record.batch.appended[len(record.scopes):])if record.suffix is None else record.suffix
    G=_G()
    for scope in scopes:
        if record.suffix is not None and scope in G._CLOSED_SCOPES:continue
        G.require_basic_brain_growth(scope)
        if scope.batch is not record.batch or scope.step is not record.step or scope.snapshot is not record.snapshot or scope.connected_target is None:
            raise _error("Basic7 slow suffix borrowed another leaf/Step")
        captured=next((value for value in record.containers if value[0]is scope.decoder),None)
        if captured is None:raise _error("Basic7 slow suffix has an unissued actual leaf")
        earlier={scope.module_prefix+"decoder."+field+"."+key for field,_container,_mapping,items in captured[3]for key,_module in items}
        paths=(G.basic_nap_entry_roots(scope.entry,scope.module_prefix+"decoder")if scope.entry.kind=="nap-expert"else
            (scope.module_prefix+"decoder.experts."+str(scope.entry.first),scope.prototype_path)if scope.entry.kind=="expert"else
            tuple(scope.module_prefix+"decoder.blocks."+str(index)for index in range(scope.entry.first,scope.entry.first+scope.entry.count)))
        if any(path in earlier for path in paths)or any(path not in paths for path in scope.modules):raise _error("Basic7 slow suffix refuses an earlier/foreign module")
        if scope.event is not None and tuple(path for path,_reference in G._require_event(scope.event).roots)!=paths:
            raise _error("Basic7 slow suffix lost its actual child RETURN")
        if any(G.require_basic_brain_growth_source_custody(source,scope)is owner for source in scope.sources for _name,owner in record.owners):
            raise _error("Basic7 slow suffix cannot retire a captured original/FAST owner")
    return scopes


def capture_basic_connected_growth_slow(actor):
    from .basic_slow_subphase import require_basic_slow_capture
    require_basic_slow_capture(actor,actor.snapshot)
    if actor.domain not in _DOMAINS:return None
    if getattr(actor,"growth",None)is not None:raise RuntimeError("Basic7 slow growth capture was issued twice")
    batch=require_basic_connected_growth_batch(actor.snapshot._growth,actor.snapshot)
    if batch.pending is not None or _DOMAINS[actor.domain]["pending"]is not None:raise RuntimeError("Basic7 slow entry retains an unfinished constructor")
    record=_SlowConnectedGrowth(_KEY,actor,batch);actor.growth=record;return record


def require_basic_connected_growth_slow_owner(actor,owner):
    from .basic_slow_subphase import require_basic_slow_subphase,basic_slow_subphase_mutation_entry
    require_basic_slow_subphase(actor,step=actor.step,snapshot=actor.snapshot);basic_slow_subphase_mutation_entry(actor.step)
    record=_slow(actor)
    if record in _TERMINALS or record.phase!="captured"or any(value is owner for _name,value in record.owners):raise TypeError("Basic7 slow first-write cannot skip an earlier owner")
    G=_G()
    for scope in _suffix(record):
        for source in scope.sources:
            if G.require_basic_brain_growth_source_custody(source,scope)is owner:return owner
    raise TypeError("Basic7 slow first-write has no genuine actual decoder suffix birth")


def require_basic_connected_growth_retirement(scope,actor,source=None):
    G=_G();G.require_basic_brain_growth(scope)
    if source is not None:G.require_basic_brain_growth_source_custody(source,scope)
    from .basic_batch_snapshot import _RESTORES
    from .basic_slow_subphase import require_basic_slow_subphase,require_basic_slow_restore
    previous=(scope.retirement_actor,)+( ()if source is None else(source.retirement_actor,))
    if actor in _RESTORES and scope.snapshot is actor.source and actor.source._restoration is actor:
        for old in previous:
            if old in(None,actor):continue
            require_basic_slow_subphase(old,step=scope.step,snapshot=scope.snapshot);record=_slow(old)
            if record in _TERMINALS or record.phase!="rejecting"or record.retiring is not scope or scope not in _suffix(record):
                raise TypeError("Basic7 Root OLD cannot steal another slow/foreign retirement")
        return scope
    require_basic_slow_restore(actor,scope.snapshot);record=_slow(actor)
    if(record in _TERMINALS or record.phase!="rejecting"or record.retiring is not scope or scope not in _suffix(record)
            or any(old not in(None,actor)for old in previous)):raise TypeError("Basic7 growth retirement lacks the original rejected suffix")
    return scope


def _finish_slow(record,actor,outcome):
    _TERMINALS[record]=(record.actor,outcome)
    record.batch=record.domain=record.snapshot=record.step=record.last=None
    record.scopes=record.owners=record.frontier=record.containers=()
    _SLOW_STATE.pop(record,None);_SLOW_ORIGINS.pop(record,None);_CUSTODY.discard(record)


def reject_basic_connected_growth_slow(actor):
    from .basic_slow_subphase import require_basic_slow_restore
    require_basic_slow_restore(actor,actor.snapshot);record=_slow(actor)
    if record in _TERMINALS:
        if _TERMINALS[record][1]!="rejected":raise RuntimeError("Basic7 accepted growth cannot be rejected")
        return _finish_slow(record,actor,"rejected")
    if record.phase=="captured":_SLOW_STATE[record]=("rejecting",0,_suffix(record),None)
    if record.phase!="rejecting":raise RuntimeError("Basic7 growth has another unresolved local fate")
    G=_G();batch=record.batch;state=_DOMAINS[record.domain]
    while record.cursor<len(record.suffix):
        scope=record.suffix[-1-record.cursor]
        phase,cursor,suffix,_retiring=_SLOW_STATE[record];_SLOW_STATE[record]=(phase,cursor,suffix,weakref.ref(scope))
        forest=connected_growth_scope_forest(scope)
        if scope not in G._CLOSED_SCOPES:
            if batch.pending not in(None,scope)or state["pending"]not in(None,scope)or forest["pending"]not in(None,scope):raise RuntimeError("Basic7 slow cleanup refuses another pending actor")
            batch.pending=state["pending"]=forest["pending"]=scope
            if scope.phase!="retired":scope.detach(actor)
        if batch.pending is scope:batch.pending=None
        if state["pending"]is scope:state["pending"]=None
        if forest["pending"]is scope:forest["pending"]=None
        scope.close()
        if batch.appended and batch.appended[-1]is scope:batch.appended.pop()
        elif scope in batch.appended:raise _error("Basic7 slow growth suffix was reordered")
        child=batch.children[scope.decoder]
        if child.appended and child.appended[-1]is scope:child.appended.pop()
        elif scope in child.appended:raise _error("Basic7 child slow suffix was reordered")
        phase,cursor,suffix,retiring=_SLOW_STATE[record];_SLOW_STATE[record]=(phase,cursor+1,suffix,retiring)
    if tuple(batch.appended)!=record.scopes or _frontier(record.domain)!=record.frontier:raise _error("Basic7 rejected suffix changed an earlier leaf event")
    for decoder,config,layers,fields in record.containers:
        if decoder.config is not config or config.n_layers!=layers or any(tuple(mapping.items())!=items for _name,_container,mapping,items in fields):
            raise _error("Basic7 rejected slow suffix failed its exact topology readback")
    batch.expected=record.frontier;_BATCH_EXPECTED[batch]=batch.expected;batch.last=record.last;batch.current_owners=tuple(record.domain._owners.items())
    _finish_slow(record,actor,"rejected")


def accept_basic_connected_growth_slow(actor):
    from .basic_slow_subphase import require_basic_slow_accept
    require_basic_slow_accept(actor,actor.snapshot);record=_slow(actor)
    if record in _TERMINALS:
        if _TERMINALS[record][1]!="accepted":raise RuntimeError("Basic7 rejected growth cannot be accepted")
        return _finish_slow(record,actor,"accepted")
    if record.phase!="captured"or record.batch.pending is not None:raise RuntimeError("Basic7 slow acceptance retains an unresolved constructor")
    record.batch.require();_suffix(record);_finish_slow(record,actor,"accepted")


def close_basic_connected_growth_slow(actor):
    from .basic_slow_subphase import require_basic_slow_close
    require_basic_slow_close(actor);record=_slow(actor)
    if actor.fate=="root-aborted":return _finish_slow(record,actor,"root-aborted")
    if record not in _TERMINALS or _TERMINALS[record][1]!=actor.fate:raise RuntimeError("Basic7 slow growth retains its original unknown fate")
    _finish_slow(record,actor,actor.fate)


def basic_connected_growth_slow_capture(actor):return type(getattr(actor,"growth",None))is _SlowConnectedGrowth and actor.growth in _SLOW


def basic_connected_growth_namespace_originals(namespace):
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    state=_DOMAINS.get(namespace.original)
    if state is None:return ()
    if namespace in _NAMESPACES:return ()
    if state["pending"]is not None:raise RuntimeError("Basic7 namespace cannot borrow unresolved growth")
    leaves=tuple((decoder,forest,decoder.config,decoder.config.n_layers,
        tuple((field,getattr(decoder,field),getattr(decoder,field)._modules,tuple(getattr(decoder,field)._modules.items()))
            for field in("blocks","experts","expert_prototypes")))for decoder,forest in state["targets"].items())
    views=tuple((view,view.values,record)for view,record in state["views"].items())
    _NAMESPACES[namespace]={"original":weakref.ref(namespace.original),"leaves":leaves,"views":views,
        "private":None,"copies":None,"restored":False,"added":None,"retire_views":None}
    return ()


def require_basic_connected_growth_namespace(namespace):
    value=_NAMESPACES.get(namespace)
    if value is None:return
    if value["original"]()is not namespace.original:raise _error("Basic7 growth namespace changed its original domain")
    for decoder,_forest,config,_layers,fields in value["leaves"]:
        if decoder.config is not config:raise _error("Basic7 growth namespace replaced an actual leaf config")
        for _field,_container,mapping,items in fields:
            if tuple(mapping.items())!=items:raise _error("Basic7 private growth changed an original leaf beforeimage")


def prepare_basic_connected_growth_namespace(namespace,private):
    from .basic_training_namespace import require_basic_namespace_preparation,require_basic_namespace_tree
    require_basic_namespace_preparation(namespace);require_basic_namespace_tree(namespace,private)
    value=_NAMESPACES.get(namespace)
    if value is None:raise TypeError("Basic7 growth namespace lacks pre-quota original custody")
    require_basic_connected_growth_namespace(namespace)
    if value["private"]not in(None,private):raise RuntimeError("Basic7 growth namespace borrowed another private domain")
    if value["copies"]is None:value["copies"]=tuple(tuple(dict(items)for _field,_container,_mapping,items in fields)for _decoder,_forest,_config,_layers,fields in value["leaves"])
    if private not in _DOMAINS:
        targets=weakref.WeakKeyDictionary();views=weakref.WeakKeyDictionary()
        for (decoder,forest,_config,_layers,fields),copies in zip(value["leaves"],value["copies"]):
            targets[decoder]={**forest,"domain":weakref.ref(private),"events":forest["events"],"pending":None,"borrowed":forest["events"],
                "containers":tuple((field,weakref.ref(container),id(after))for(field,container,_before,_items),after in zip(fields,copies))}
        for view,values,record in value["views"]:
            if view.values is not values:raise _error("Basic7 private growth views changed before COW enrollment")
            views[view]=record
        _DOMAINS[private]={"targets":targets,"pending":None,"views":views}
    state=_DOMAINS[private];value["private"]=private
    # Complete private custody precedes every actual dictionary publication;
    # a signal-prefix close can reconcile only our original before/after maps.
    for (_decoder,_forest,_config,_layers,fields),copies in zip(value["leaves"],value["copies"]):
        for (_field,container,before,_items),after in zip(fields,copies):
            if container._modules is not before and container._modules is not after:raise _error("Basic7 COW leaf dictionary has a foreign owner")
            container._modules=after


def retire_basic_connected_growth_namespace(namespace):
    from .basic_training_namespace import require_basic_namespace_retirement
    require_basic_namespace_retirement(namespace)
    value=_NAMESPACES.get(namespace)
    if value is None:return
    private=value["private"]
    if private is None:
        require_basic_connected_growth_namespace(namespace)
        value["added"]=();value["restored"]=True;return
    if private is not namespace.private_domain or private._learning_step is not None or private._batch_snapshot is not None:
        raise RuntimeError("Basic7 growth namespace must retire its actual Step before topology")
    require_basic_connected_growth_namespace(namespace)
    state=_DOMAINS[private]
    if value["retire_views"]is None:value["retire_views"]=tuple((view,record)for view,record in state["views"].items())
    if value["added"]is None:
        value["added"]=tuple(event for decoder,original,_config,_layers,_fields in value["leaves"]
            for event in state["targets"][decoder]["events"]if event not in original["events"])
    added=value["added"] # Pre-store actual event custody survives partial restore/lost ACK.
    for (decoder,original,config,layers,fields),copies in zip(value["leaves"],value["copies"]or()):
        forest=state["targets"][decoder]
        if forest["pending"]is not None:raise RuntimeError("Basic7 private growth retains original constructor custody")
        if any(event not in original["events"]and event not in added for event in forest["events"]):raise _error("Basic7 namespace cleanup refuses a foreign growth event")
        if config.n_layers!=len(decoder.blocks):raise _error("Basic7 private depth count changed outside actual leaf growth")
        config.n_layers=layers
        for (_field,container,before,_items),after in zip(fields,copies):
            if container._modules is not before and container._modules is not after:raise _error("Basic7 namespace cleanup refuses a foreign leaf dictionary")
            container._modules=before
        forest["events"]=original["events"]
    from .basic_brain_controls import retire_basic_brain_growth_namespace_controls
    retire_basic_brain_growth_namespace_controls(namespace)
    for event in added:_G()._drop_event_buffers(event)
    for view,values,record in value["views"]:
        basic_connected_growth_view_field(private,view,"values")
        object.__setattr__(view,"values",values);state["views"][view]=record
    value["restored"]=True


def basic_connected_growth_namespace_added(namespace):
    from .basic_training_namespace import BasicTrainingNamespace,_ISSUED
    value=_NAMESPACES.get(namespace)
    if type(namespace)is not BasicTrainingNamespace or namespace not in _ISSUED or value is None or not namespace._busy or value["private"]is not namespace.private_domain:
        raise TypeError("Basic7 added controls have no actual namespace retirement issuer")
    if value["added"]is None:raise RuntimeError("Basic7 namespace has no actual captured added-event retirement suffix")
    return value["added"]


def finish_basic_connected_growth_namespace(namespace):
    from .basic_training_namespace import BasicTrainingNamespace,_ISSUED
    value=_NAMESPACES.get(namespace)
    if value is None:return
    if type(namespace)is not BasicTrainingNamespace or namespace not in _ISSUED or namespace.phase!="closed"or not value["restored"]:
        raise TypeError("Basic7 namespace metadata retires only after actual close ACK")
    for event in value["added"]:_G()._retire_event_metadata(event)
    if value["private"]is not None:_DOMAINS.pop(value["private"],None)
    _NAMESPACES.pop(namespace,None)


def retire_basic_connected_growth(domain):
    state=_DOMAINS.get(domain)
    if state is None:return
    if domain._phase!="closing"or any(not owner._closed for owner in domain._children):raise RuntimeError("Basic7 growth metadata retires only after actual canonical close ACKs")
    G=_G()
    for forest in state["targets"].values():
        for event in reversed(forest["events"]):
            if event in forest.get("borrowed",()):continue
            G._drop_event_buffers(event);G._retire_event_metadata(event)
        pending=forest["pending"]
        if pending is not None:
            if pending.event is not None:G._drop_event_buffers(pending.event);G._retire_event_metadata(pending.event)
            elif pending.admission is not None:
                import torch
                pending.prototype=pending.prototype_input=None
                if pending.prototype_storage is not None:
                    if not torch.UntypedStorage._expired(pending.prototype_storage):
                        from .basic_packed_owner import BasicOwnerCleanupPending
                        raise BasicOwnerCleanupPending(pending,RuntimeError("Basic7 failed growth activity remains aliased"))
                    torch.UntypedStorage._free_weak_ref(pending.prototype_storage);pending.prototype_storage=None
                pending.admission.close()
            for source in pending.sources:source.close()
            pending.sources.clear();pending.family=();pending.modules.clear()
            pending.prototype=pending.prototype_input=pending.prototype_origin=pending.trial_expected=None;pending.admission=None
            G._CUSTODY.discard(pending);G._SCOPE_ORIGINS.pop(pending,None);G._CURSORS.pop(pending,None)
            G._FAMILIES.pop(pending,None);G._HEADERS.pop(pending,None);G._PROTOTYPES.pop(pending,None);_VIEWS.pop(pending,None)
    _DOMAINS.pop(domain,None)
