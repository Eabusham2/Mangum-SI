"""Opt-in actual tiny Complete2 file-protocol fixture, never an app brain.

The Node caller selects descriptors from real saved-owner metadata. Only
component factories, actual held complete saves and unbound private component
restore execute. Brain/decoder constructors and training remain forbidden.
"""
from pathlib import Path
import hashlib
import importlib
import json
import sys
from unittest.mock import patch

import torch
import test_ultra_connected_complete as fixture

P = fixture.P


def selected_config(descriptor, *, name):
    shape = descriptor["shape"]
    cfg = fixture.config(shape["dModel"])
    cfg.__dict__.update(name=name, native_architecture=descriptor, origin_kind="ground-up",
        d_model=shape["dModel"], idea_dim=shape["dModel"], d_ff=shape["feedForward"], n_layers=shape["layers"],
        n_heads=shape["nHeads"], vsa_dim=shape["vsaDimensions"], router_neurons=shape["routerNeurons"],
        working_memory_slots=shape["workingMemoryItems"], modality_channels=shape["modalityChannels"],
        image_size=shape["imageSize"], audio_samples=shape["audioSamples"], video_frames=shape["videoFrames"],
        vocab_size=shape["vocabSize"], liquid_mode=shape["liquidMode"])
    return cfg


def describe(brain):
    base = brain._metadata
    brain._metadata = lambda: {**base(), "runtime_card": {"origin_kind": "ground-up", "pretrained": False, "baseFrozen": False}}


def add_memory(brain, label):
    # Repeated semantic IDs deliberately exercise qualified source paging.
    memory, width = brain.memory, brain.config.vsa_dim
    for identifier, region in (("same-idea", "semantic"), ("second-idea", "visual"), ("same-assembly", "assembly")):
        memory.neurons[identifier] = {"id": identifier, "region": region, "label": label + " " + identifier, "activation": .2, "exposures": 1}
        memory.neuron_vectors[identifier] = torch.ones(width)
    memory.assemblies.append({"id": "same-assembly", "assembly_neuron_id": "same-assembly", "kind": "knowledge",
        "fingerprint": hashlib.sha256((label + ":same-assembly").encode()).hexdigest(),
        "source": "bounded-component-fixture", "source_label": label, "neuron_ids": ["same-idea", "second-idea"], "child_assembly_ids": []})
    memory.assembly_vectors.link("same-assembly")
    memory.synapses["same-contact"] = dict(id="same-contact", source_id="same-idea", target_id="second-idea", kind="associates",
        effective_weight=1, connection_strength=26, uses=2, stability=.2, eligibility=.1, plasticity=1., last_updated_at=4.)


def query(engine, brain_id, *, cortex_only=False, members_only=False):
    whole = importlib.import_module(P + ".whole_brain_inspection")
    store = importlib.import_module(P + ".ultra_state_store")
    pages, admitted = [], [0]
    def admit(size, _purpose):
        if type(size) is not int or not 0 <= size <= 128 * 1024 * 1024: raise MemoryError("bounded file fixture metadata envelope exceeded")
        admitted[0] = max(admitted[0], size)
    with patch.object(store.UltraStateStore, "load", side_effect=AssertionError("whole payload restore forbidden")), \
            patch.object(torch, "empty", side_effect=AssertionError("tensor construction forbidden")):
        for entity in () if cortex_only else ("assemblies",) if members_only else ("neurons", "synapses", "assemblies"):
            cursor = None
            while True:
                request = {"entity": "substrate", "pageSize": 1, "substrate": {"entity": entity, "zoom": 1.}}
                if cursor is not None: request["cursor"] = cursor
                page = whole.query_whole_brain(engine, brain_id, request, admit=admit)
                pages.append(page); cursor = page["nextCursor"]
                if cursor is None: break
        if members_only:
            assemblies = [record for page in pages for record in page["substrate"]["assemblies"]]
            pages = []
            for assembly in assemblies:
                cursor = None
                while True:
                    request = {"entity": "substrate", "pageSize": 1,
                        "substrate": {"entity": "assemblies", "zoom": 1., "membersOf": assembly["id"]}}
                    if cursor is not None: request["cursor"] = cursor
                    page = whole.query_whole_brain(engine, brain_id, request, admit=admit)
                    pages.append(page); cursor = page["nextCursor"]
                    if cursor is None: break
        if cortex_only:
            cursor, modules = None, []
            while True:
                request = {"entity": "cortex", "pageSize": 128, "cortex": {"entity": "modules"}}
                if cursor is not None: request["cursor"] = cursor
                page = whole.query_whole_brain(engine, brain_id, request, admit=admit)
                pages.append(page); modules.extend(page["cortex"]["records"]); cursor = page["nextCursor"]
                if cursor is None: break
            for module in modules:
                if module["sourceKind"] != "memory-vector": continue
                pages.append(whole.query_whole_brain(engine, brain_id, {"entity": "cortex", "pageSize": 2,
                    "cortex": {"entity": "elements", "moduleId": module["id"]}}, admit=admit))
    return {"pages": pages, "maxAdmittedBytes": admitted[0], "modelConstructed": False}


def main():
    mode, target = sys.argv[1], Path(sys.argv[2]).resolve()
    Brain = importlib.import_module(P + ".brain").AdaptiveBrain
    with patch.object(Brain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
            patch.object(fixture.single.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")):
        if mode in ("query", "cortex", "members"):
            print(json.dumps(query(target, sys.argv[3], cortex_only=mode == "cortex", members_only=mode == "members"))); return
        if mode == "rebind":
            sql = fixture.single.sql_fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
            try:
                sql.setUp()
                rebind = importlib.import_module(P + ".ultra_parent_rebind")
                with patch.object(fixture.single.H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("native host constructor forbidden")):
                    result = rebind.stage_rebound_complete_parent(target, Path(sys.argv[3]).resolve(), sys.argv[4],
                        policy=sql.policy, new_brain_name=sys.argv[5], stream_receipt=True)
                print(json.dumps(result)); return
            finally:
                if not sql.doCleanups(): raise AssertionError("tiny native rebind fixture cleanup failed")
        descriptor = json.loads(Path(sys.argv[4]).read_text())
        case = fixture.ConnectedCompleteCases(methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        prototype = fixture.native_source
        def actual_source(host, cfg):
            root = prototype(host, cfg)
            root.decoder.blocks.extend(fixture.single.N.DecoderBlock(cfg) for _ in range(cfg.n_layers))
            return root
        try:
            case.setUp()
            with patch.object(fixture, "native_source", actual_source):
                if mode == "source":
                    validator = importlib.import_module(P + ".ultra_native_architecture")
                    validator.validate_ultra_native_architecture(descriptor)
                    brain = case.fresh(target, sys.argv[3], selected_config(descriptor, name="Tiny source " + sys.argv[3]))
                    describe(brain); add_memory(brain, sys.argv[3])
                    result = fixture.single.C.owned_complete_state(brain).save_checkpoint()
                elif mode == "joined":
                    validator = importlib.import_module(P + ".ultra_connected_architecture")
                    validator.validate_connected_native_architecture(descriptor)
                    brain = case.shell(target, sys.argv[3], selected_config(descriptor, name=sys.argv[5]))
                    sources = []
                    with patch.object(fixture.single.C, "load_complete_brain", case.private_component_loader):
                        for parent in descriptor["connected"]["parents"]:
                            source = fixture.PP.stage_connected_parent_source(Path(sys.argv[6]) / parent["sourceBrainId"] / "engine",
                                brain.engine_path, parent["regionId"], policy=case.policy)
                            case.sources.append(source); source.restore(); sources.append(source)
                    host, root, wrapper = fixture.B.construct_connected_source_forest(brain, tuple(sources), bridge_owner_id=brain.brain_id)
                    case.attach(brain, host, root); brain._connected_regions = wrapper
                    fixture.PP.adopt_private_parent_shells(host, tuple(sources)); describe(brain)
                    brain.memory.neurons["bridge-idea"] = {"id": "bridge-idea", "label": "actual new bridge", "activation": 0., "exposures": 1}
                    brain.memory.neuron_vectors["bridge-idea"] = torch.ones(brain.config.vsa_dim)
                    result = fixture.single.C.owned_complete_state(brain).save_checkpoint()
                    merge = importlib.import_module(P + ".ultra_connected_merge")
                    merge._origin(brain, wrapper.descriptor["sha256"], result["parameterChecksum"])
                else: raise ValueError("unknown bounded native file fixture mode")
            print(json.dumps({"brainId": brain.brain_id, "receipt": result, "modelConstructed": False}))
        finally:
            if not case.doCleanups(): raise AssertionError("tiny native component fixture cleanup failed")


if __name__ == "__main__": main()
