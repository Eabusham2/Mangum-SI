"""Closed current-state DATA for merged Basic7 in the existing Root MSS.

No parser issues a model/domain/fate. Live publication is owned by the exact
connected constructor/Step; Main may use this inventory for honest census.
Solo Basic6 state and its parsers are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from .basic_connected_layout import validate_basic_connected_architecture,parse_owner

FORMAT="omni-basic-native-connected-domain-state"
VERSION=1
FIELDS={"format","version","sourceId","constructor","ownerLayouts","learningHead","memory","regionalMemories",
    "routerViews","activity","controls","rngBank"}
_SHA=re.compile(r"[a-f0-9]{64}")
_STREAM=re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_MODULE=re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")


def _fields(value,names,label):
    if type(value)is not dict or set(value)!=set(names):raise ValueError("Basic7 "+label+" has another closed DATA schema")
    return value


def _hash(value):
    if type(value)is not str or not _SHA.fullmatch(value):raise ValueError("Basic7 has an invalid current raw digest")
    return value


def _integer(value,minimum=0):
    if type(value)is not int or not minimum<=value<(1<<53):raise ValueError("Basic7 current geometry/epoch needs an exact safe integer")
    return value


def tensor_records(values):
    if type(values)is not list:raise ValueError("Basic7 tensor DATA must be an exact ordered list")
    result={};previous=""
    widths={"torch.uint8":1,"torch.float32":4,"torch.int64":8,"torch.bool":1}
    for value in values:
        _fields(value,("key","dtype","shape","bytes","sha256"),"tensor record")
        key=value["key"]
        if type(key)is not str or key<=previous or value["dtype"]not in widths or type(value["shape"])is not list:
            raise ValueError("Basic7 current tensor records are reordered/aliased/untyped")
        shape=tuple(_integer(n)for n in value["shape"])
        if _integer(value["bytes"])!=math.prod(shape)*widths[value["dtype"]]:raise ValueError("Basic7 tensor DATA disagrees with its actual byte extent")
        _hash(value["sha256"]);result[key]=value;previous=key
    return result


def rng_records(value):
    _fields(value,("format","version","streams"),"RNG bank state")
    if value["format"]!="omni-basic-connected-rng-bank-state"or type(value["version"])is not int or value["version"]!=1 or type(value["streams"])is not list:
        raise ValueError("Basic7 RNG bank has another exact state protocol")
    result={};keys=set()
    for item in value["streams"]:
        _fields(item,("streamId","key","bytes","sha256"),"RNG stream state")
        stream=item["streamId"]
        if type(stream)is not str or not _STREAM.fullmatch(stream)or stream in result:
            raise ValueError("Basic7 RNG streams are aliased or lack their actual original identity")
        key="state.basic_private_rng"if stream=="root"else"state.basic_connected_rng."+stream
        if item["key"]!=key or key in keys or not 1<=_integer(item["bytes"],1)<=65536:
            raise ValueError("Basic7 RNG stream has another CPU U8 key/extent")
        _hash(item["sha256"]);result[stream]=item;keys.add(key)
    if"root"not in result:raise ValueError("Basic7 bank omitted its actual root/new-connection stream")
    return result


def retained_activity_key(region_index,region_id,key):
    """Pure namespace projection; source payloads are never normalized.

    A nested7 key retains its ENTIRE former suffix. In particular two nested
    memories or liquid states never collapse into the new top region's own
    memory/state. Live ownership still needs the actual source constructor.
    """
    _integer(region_index)
    if type(region_id)is not str or not _STREAM.fullmatch(region_id)or type(key)is not str or not key:
        raise ValueError("Basic7 retained activity needs its actual finite source namespace")
    if key=="state.liquid":return "state.basic_connected_activity."+region_id+".liquid"
    if key=="basic.memory.structure":return "basic.connected_memory."+region_id+".structure"
    for typed in("state.basic_router_activity.","basic.cfc_activity.","basic.ltc_activity."):
        if key.startswith(typed):return typed+"decoder.regions."+str(region_index)+"."+key[len(typed):]
    for before,after in(("state.basic_connected_activity.","state.basic_connected_activity."),
            ("basic.connected_memory.","basic.connected_memory.")):
        if key.startswith(before):return after+region_id+"."+key[len(before):]
    if not _MODULE.fullmatch(key):raise ValueError("Basic7 retained activity is not an actual qualified source field")
    return "decoder.regions."+str(region_index)+"."+key


def retained_memory_records(region_index,region_id,source_state):
    """All current plain memories, including the full nested7 closure."""
    _integer(region_index)
    if type(source_state)is not dict or type(region_id)is not str or not _STREAM.fullmatch(region_id):
        raise ValueError("Basic7 retained memories require their exact current source DATA")
    prefix="decoder.regions."+str(region_index)+"."
    def mapped(descriptor,old_path,old_key):
        if type(descriptor)is not dict or type(descriptor.get("owners"))is not list:
            raise ValueError("Basic7 source memory lacks its actual owner DATA")
        copied={**descriptor,"owners":[{**owner,"name":prefix+owner["name"]}for owner in descriptor["owners"]]}
        return {"regionId":region_id,"modulePath":prefix+old_path,
            "structureKey":retained_activity_key(region_index,region_id,old_key),"descriptor":copied}
    result=[mapped(source_state["memory"],"memory","basic.memory.structure")]
    for value in source_state.get("regionalMemories",()):
        _fields(value,("regionId","modulePath","structureKey","descriptor"),"original nested memory")
        result.append(mapped(value["descriptor"],value["modulePath"],value["structureKey"]))
    return tuple(result)


def _memory_descriptor(descriptor,module_path,owners):
    """Validate the SAME v1 tile recipe with a closed qualified namespace."""
    from .basic_substrate import parse_basic_substrate_record
    if type(descriptor)is not dict or type(descriptor.get("owners"))is not list:
        raise ValueError("Basic7 plain memory omitted its exact current tile recipe")
    normalized=[]
    for item in descriptor["owners"]:
        if type(item)is not dict or type(item.get("name"))is not str or not item["name"].startswith(module_path+"."):
            raise ValueError("Basic7 memory references a tile outside its actual structural root")
        normalized.append({**item,"name":"memory"+item["name"][len(module_path):]})
    declarations=parse_basic_substrate_record({**descriptor,"owners":normalized})
    for item,declaration in zip(descriptor["owners"],declarations):
        actual=owners.get(item["name"])
        if(actual is None or actual.layout!=declaration.layout or actual.scale_bits!=15360):
            raise ValueError("Basic7 plain memory lost an exact allocated canonical tile/FP16 unit scale")


def validate_basic_connected_domain_state(value):
    if type(value)is not dict or set(value)not in(FIELDS,FIELDS|{"growth"}):
        raise ValueError("Basic7 current domain state has another closed DATA schema")
    if(value["format"]!=FORMAT or type(value["version"])is not int or value["version"]!=VERSION
            or type(value["sourceId"])is not str or not _STREAM.fullmatch(value["sourceId"])):
        raise ValueError("Basic7 current state has another actual root identity")
    constructor=validate_basic_connected_architecture(value["constructor"])
    if type(value["ownerLayouts"])is not list:raise ValueError("Basic7 lost its finite explicit current owner-layout frontier")
    owners=tuple(parse_owner(item)for item in value["ownerLayouts"])
    if len({item.name for item in owners})!=len(owners):raise ValueError("Basic7 current owners alias a canonical name")
    by_name={item.name:item for item in owners}
    for item in constructor["owners"]:
        original=parse_owner(item);actual=by_name.get(original.name)
        if actual is None or actual!=original:raise ValueError("Basic7 current topology dropped/replaced an original preserved/newbridge owner")
    head=_fields(value["learningHead"],("format","version","sourceId","sequence","rngSha256","owners"),"learning head")
    if(head["format"]!="omni-basic-learning-head"or type(head["version"])is not int or head["version"]!=1 or head["sourceId"]!=value["sourceId"]
            or type(head["owners"])is not list or len(head["owners"])!=len(owners)):
        raise ValueError("Basic7 current head lost its exact root/owner frontier")
    _integer(head["sequence"]);_hash(head["rngSha256"])
    for owner,item in zip(owners,head["owners"]):
        _fields(item,("name","epoch","streams"),"current canonical owner")
        if item["name"]!=owner.name:raise ValueError("Basic7 saved owner layout/head order differs")
        _integer(item["epoch"])
        streams=("_basic_codes","_basic_scales_le")+(("_basic_bias_codes","_basic_bias_scales_le")if owner.layout.bias else())
        _fields(item["streams"],streams,"current canonical streams")
        for digest in item["streams"].values():_hash(digest)
    bank=rng_records(value["rngBank"])
    if bank["root"]["sha256"]!=head["rngSha256"]or any(owner.stream not in bank for owner in owners):
        raise ValueError("Basic7 current owner/head lost its actual RNG-bank membership")
    regions=value["regionalMemories"]
    if type(regions)is not list or len(regions)<len(constructor["regions"]):raise ValueError("Basic7 omitted a retained plain regional memory")
    sources={source["regionId"]:(index,source)for index,source in enumerate(constructor["regions"])}
    seen=set();keys=set();top=set()
    for memory in regions:
        _fields(memory,("regionId","modulePath","structureKey","descriptor"),"regional memory state")
        if memory["regionId"]not in sources:raise ValueError("Basic7 memory lost its owning top-level retained region")
        index,source=sources[memory["regionId"]];prefix="decoder.regions."+str(index)+"."
        path,key=memory["modulePath"],memory["structureKey"]
        if(type(path)is not str or not _MODULE.fullmatch(path)or not path.startswith(prefix)or not path.endswith(".memory")or path in seen
                or type(key)is not str or not key.startswith("basic.connected_memory."+source["regionId"]+".")or not key.endswith(".structure")or key in keys):
            raise ValueError("Basic7 current memory namespace lost an original coordinate region")
        seen.add(path);keys.add(key)
        descriptor=memory["descriptor"]
        _memory_descriptor(descriptor,path,by_name)
        if path==prefix+"memory":
            if key!="basic.connected_memory."+source["regionId"]+".structure"or descriptor["dimensions"]!=source["vsaDimensions"]:
                raise ValueError("Basic7 regional root memory changed its original coordinate width/key")
            top.add(source["regionId"])
    if top!=set(sources):raise ValueError("Basic7 omitted one retained region's actual root memory")
    root=value["memory"]
    if type(root)is not dict or root.get("format")!="omni-basic-substrate"or root.get("version")!=1 or root.get("dimensions")!=constructor["shape"]["vsaDimensions"]:
        raise ValueError("Basic7 root memory is not its actual plain outside-region graph")
    _memory_descriptor(root,"memory",by_name)
    activity=tensor_records(value["activity"]);controls=tensor_records(value["controls"])
    if set(activity)&set(controls):raise ValueError("Basic7 nonlearned core/activity roles alias each other")
    if type(value["routerViews"])is not list:raise ValueError("Basic7 actual router DATA must be a finite list")
    from .basic_connected_growth import parse_basic_connected_growth_record
    parse_basic_connected_growth_record(value.get("growth"),constructor,value["ownerLayouts"])
    return value


def state_sha256(value):
    validate_basic_connected_domain_state(value)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def basic_connected_domain_state_record(domain):
    """Actual current one-domain inventory -> SAME Root/MSS DATA record."""
    from .basic_native_factory import basic_brain_binding,require_basic_domain
    from .basic_connected_plan import require_basic_connected_plan
    from .basic_connected_rng import basic_connected_rng_bank
    from .basic_connected_factory import basic_connected_appended_owner_stream
    from .basic_connected_layout import BasicConnectedOwner,owner_record
    from .basic_connected_growth import basic_connected_growth_owner_record,basic_connected_growth_record
    import struct
    from .basic_batch_snapshot import basic_learning_head_record
    from .basic_native_state import basic_saved_activity
    from .basic_connected_memory import basic_connected_memory_roots,basic_connected_memory_records
    from .basic_substrate import basic_substrate_record
    from .basic_router import router_views,require_basic_router_view
    from .basic_router_layout import router_view_record
    from .basic_packed_owner import BasicPackedOwner,_tensor_binding
    require_basic_domain(domain).require_brain_coverage()
    brain,plan=basic_brain_binding(domain);require_basic_connected_plan(plan)
    owners=domain._inventory();anchor=owners[0][1]
    original={value["name"]:value for value in plan.source.owner_layouts()}
    layouts=[]
    for name,owner in owners:
        value=original.get(name)
        if value is None:
            # Only actual enrolled plain memory/recurrent appends have this
            # unit recipe. Decoder growth must enroll its genuine role first.
            growth=basic_connected_growth_owner_record(domain,owner)
            if growth is not None:
                declaration,level,stream=growth
                if declaration.layout is not owner.layout:raise ValueError("Basic7 growth lost its genuine returned owner layout")
                bits=struct.unpack("<H",struct.pack("<e",declaration.shared_scale))[0]
                value=owner_record(BasicConnectedOwner(name,owner.layout,bits,stream,None,level))
            else:
                stream=basic_connected_appended_owner_stream(domain,owner)
                value=owner_record(BasicConnectedOwner(name,owner.layout,15360,stream,None,None))
        elif parse_owner(value).layout!=owner.layout:
            raise ValueError("Basic7 current owner changed its original exact layout")
        layouts.append(value)
    views=tuple(require_basic_router_view(view)for view in router_views(domain))
    activity=basic_saved_activity(domain);activity["state.liquid"]=brain.liquid_state
    controls=basic_connected_control_tensors(domain)
    def records(values):
        result=[]
        for key,value in sorted(values.items()):
            _tensor_binding(value)
            result.append({"key":key,"dtype":str(value.dtype),"shape":list(value.shape),
                "bytes":value.numel()*value.element_size(),"sha256":anchor._digest(value).hex()})
        return result
    result={"format":FORMAT,"version":VERSION,"sourceId":domain.source_id,"constructor":plan.descriptor,
        "ownerLayouts":layouts,"learningHead":basic_learning_head_record(domain),"memory":basic_substrate_record(domain),
        "regionalMemories":list(basic_connected_memory_records(domain)),"routerViews":[router_view_record(origin.declaration,
            tuple(key for key,_owner in origin.topology.ordered()))for origin in views],
        "activity":records(activity),"controls":records(controls),"rngBank":basic_connected_rng_bank(domain).record()}
    growth=basic_connected_growth_record(domain)
    if growth["leaves"]:result["growth"]=growth
    return validate_basic_connected_domain_state(result)


def basic_connected_control_tensors(domain):
    """Actual constructor/nonlearned field views; no projection/load grant."""
    from .basic_native_factory import require_basic_domain
    from .basic_packed_owner import BasicPackedOwner
    from .basic_router import router_views,require_basic_router_view
    from .basic_connected_memory import basic_connected_memory_roots
    require_basic_domain(domain)._inventory()
    router_paths=tuple(require_basic_router_view(view).declaration.module_name for view in router_views(domain))
    memory_paths=tuple(path for path,_memory in basic_connected_memory_roots(domain))
    result={}
    for name,module in domain._nodes.items():
        if(type(module)is BasicPackedOwner or any(name==path or name.startswith(path+".")for path in(*router_paths,*memory_paths))):continue
        for key,value in module._buffers.items():
            if value is not None and key!="liquid_state"and key not in module._non_persistent_buffers_set:
                result[(name+"."if name else"")+key]=value
    return result
