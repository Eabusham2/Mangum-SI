"""Cold-ready, same-owner stage for a positively evaluated full Mini learner.

No live Root replacement or completed Nap/promotion claim. The prospective
Root may change its exact packed/master roles only. It is not a standalone
brain: retained/application data still belong exclusively to the saved owner.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import uuid

import torch

from .mini_connected_layout import is_mini_connected_digest


_FORMAT = "omni-mini-connected-evaluated-nap-learner-candidate"
_PHASE = "evaluated-full-private-learner"
_NAMESPACE = "mini-connected-nap-candidates"
_MANIFEST = "candidate.json"
_PROPOSED = "prospective-root.json"
_EVALUATION = "evaluation.json"
_LEARNER = "learner.json"
_FILES = "roles"
_WINDOW = 65536
_ID = re.compile(r"[a-f0-9]{32}")
_OPERATION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_KEYS = {"format", "formatVersion", "phase", "candidateId", "brainId", "operationId", "architectureSha256", "originalRootSha256",
    "prospectiveRootSha256", "originalParameterSha256", "candidateParameterSha256", "evaluationSha256",
    "captureSha256", "benchmarkSha256", "developmentSha256", "learnerSha256", "files", "ownerStreams", "promotionAuthorized"}
_EXPLICIT_FORMAT = "omni-mini-connected-native-evolution-candidate"
_EXPLICIT_PHASE = "native-learning-evaluated"
_PRACTICE_LEARNER = "omni-mini-connected-private-practice-learner"


@dataclass(frozen=True, slots=True)
class MiniConnectedNapCandidate:
    brain_id: str
    candidate_id: str
    original_root_sha256: str
    prospective_root_sha256: str
    candidate_manifest_sha256: str
    candidate_parameter_sha256: str
    directory: Path
    operation_id: str
    learner_sha256: str
    promotion_authorized: bool = False


def _wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Connected Mini evaluated learner candidate stopped before completion")


def _directory(path, device):
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400
            or info.st_dev != device or path.resolve(strict=True) != path):
        raise ValueError("Connected Mini candidate requires its actual same-owner private directory")
    return info


def _write_json(path, data, payer):
    from .persistence import atomic_write_json
    raw = _wire(data)
    with payer.reserve_spill(((len(raw) + _WINDOW - 1) // _WINDOW) * _WINDOW, "Connected Mini evaluated learner candidate metadata") as escrow:
        escrow.bind_path(path)
        atomic_write_json(path, data)
        escrow.commit(path=path)
    return hashlib.sha256(raw).hexdigest()


def _owner_streams(roots, owners):
    """Record exact on-disk stream names from the real serializer's modules."""
    actual = set(owners)
    names = {}
    for prefix, root in roots:
        for suffix, module in root.named_modules():
            if module not in actual:
                continue
            name = ".".join(part for part in (prefix, suffix) if part)
            if not name or module in names:
                raise ValueError("Connected Mini teacher stream is unnamed or aliases another native owner")
            names[module] = name
    if set(names) != actual:
        raise ValueError("Connected Mini teacher checkpoint omitted an actual native owner")
    result = []
    for owner in sorted(owners, key=lambda item: item._name):
        seal = owner._publication
        streams = []
        for (field, size), checksum in zip(owner._sizes.items(), seal.digests, strict=True):
            streams.append({"name": names[owner] + "." + field, "bytes": size, "sha256": checksum})
        result.append({"owner": owner._name, "revision": seal.revision, "streams": streams})
    return result


def _verify_streams(root, selected, records, payer, cancelled, *, format_name, plan, original_controls,
                    depth_role=None, expert_role=None, router_role=None, nap_role=()):
    """Check the prepared FP16/packed and FP32 master bytes without a Load."""
    from .bounded_tensor_io import BoundedTensorFile
    from .mini_creation_origin import _owned_file
    from .ultra_whole_brain_catalog import _owned_fd

    relative, total = selected["path"], selected["bytes"]
    path = _owned_file(root, relative)
    with _owned_fd(root, relative, total) as fd:
        original = BoundedTensorFile._source_identity(os.fstat(fd))
        prefix = os.read(fd, 8)
        amount = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 0 < amount <= min(total - 8, 100_000_000):
            raise ValueError("Connected Mini candidate tensor index exceeds its selected extent")
        with payer.reserve_ram(8 * amount + 4 * _WINDOW + len(records) * 2048, "Connected Mini candidate exact tensor stream verification"):
            reader = BoundedTensorFile(path, chunk_bytes=_WINDOW)
            metadata = reader.metadata
            if (reader._identity != original or set(metadata) != {"format", "plan", "owners", "controls"}
                    or metadata["format"] != format_name or metadata["plan"] != plan):
                raise ValueError("Connected Mini candidate tensor file has another native owner format")
            wanted, owner_seals, previous = {}, {}, ""
            for row in records:
                if (type(row) is not dict or set(row) != {"owner", "revision", "streams"}
                        or type(row["owner"]) is not str or row["owner"] <= previous
                        or type(row["revision"]) is not int or not 0 <= row["revision"] < (1 << 63)
                        or type(row["streams"]) is not list or not row["streams"]):
                    raise ValueError("Connected Mini candidate owner ledger is incomplete or reordered")
                previous = row["owner"]
                digests = []
                for stream in row["streams"]:
                    if (type(stream) is not dict or set(stream) != {"name", "bytes", "sha256"}
                            or type(stream["name"]) is not str or stream["name"] in wanted
                            or type(stream["bytes"]) is not int or stream["bytes"] < 1
                            or not is_mini_connected_digest(stream["sha256"])):
                        raise ValueError("Connected Mini candidate has a missing, foreign or duplicate master stream")
                    tensor = reader.specs.get(stream["name"])
                    if tensor is None or tensor.dtype is not torch.uint8 or tensor.shape != (stream["bytes"],):
                        raise ValueError("Connected Mini candidate factor stream has another exact geometry")
                    wanted[stream["name"]] = stream["sha256"]
                    digests.append(stream["sha256"])
                owner_seals[previous] = [row["revision"], digests]
            controls = json.loads(metadata["controls"])
            expected_controls = dict(original_controls)
            for reset in nap_role:
                name = f"forest.decoder.experts.{reset['expertIndex']}._mini_nap_slot"
                count = reset["resetCount"]
                if type(count) is not int or not 1 <= count <= (1 << 53) - 1:
                    raise ValueError("Connected Mini Nap reset count is not exact")
                if reset["newAllocation"]:
                    if name in original_controls or count != 1:
                        raise ValueError("Connected Mini Nap cannot relabel existing expert capacity")
                elif original_controls.get(name) != hashlib.sha256(struct.pack("<qq", 2, count - 1)).hexdigest():
                    raise ValueError("Connected Mini Nap can reuse only an already owned inactive slot")
                spec = reader.specs.get(name)
                if spec is None or spec.dtype is not torch.int64 or spec.shape != (2,) or spec.byte_count != 16:
                    raise ValueError("Connected Mini Nap ownership has another exact checkpoint extent")
                expected_controls[name] = hashlib.sha256(struct.pack("<qq", 2, count)).hexdigest()
            if (json.loads(metadata["owners"]) != owner_seals or type(controls) is not dict
                    or set(wanted).intersection(controls) or any(not is_mini_connected_digest(value) for value in controls.values())
                    or not set(wanted) or set(reader.specs) != set(wanted).union(controls)
                    or router_role is None and controls != expected_controls
                    or format_name == "omni-mini-connected-link-bank-1" and controls):
                raise ValueError("Connected Mini candidate did not preserve its exact native state census")
            if depth_role is not None or expert_role is not None:
                from types import SimpleNamespace
                from .mini_decoder_growth import checkpoint_mini_depth_cohorts, checkpoint_mini_expert_cohorts
                born, profile, selected_count = depth_role if depth_role is not None else expert_role
                source = SimpleNamespace(plan=born, owners=owner_seals, controls=controls, reader=reader)
                if depth_role is not None:
                    checkpoint_mini_depth_cohorts(source, profile, tensor_root="forest.", selected_depth=selected_count)
                elif len(checkpoint_mini_expert_cohorts(source, profile, tensor_root="forest.")) != selected_count:
                    raise ValueError("Connected Mini Evolution expert streams do not close over their selected birth frontier")
            if router_role is not None:
                from types import SimpleNamespace
                from .mini_router_growth import checkpoint_mini_router_populations, rank_one_router_outward_effect, router_population_birth_controls

                born, selected_populations = router_role
                if born.record_sha256 != plan:
                    raise ValueError("Connected Mini Evolution router changed its actual original host plan")
                source = SimpleNamespace(plan=born, owners=owner_seals, controls=controls, reader=reader)
                population, tiles = checkpoint_mini_router_populations(source, selected_populations)[-1]
                birth = router_population_birth_controls(population)
                if tiles or set(birth).intersection(original_controls) or controls != {**original_controls, **birth}:
                    raise ValueError("Connected Mini Evolution router append must preserve every original temporal byte and start with empty activity")
                from .mini_paged_owner import _BIAS, _WEIGHTS, _bytes_view, _stream_sizes, _verify_pair

                for operator in population.recipes:
                    layout = population.layouts[operator.qualified_name]
                    extents = _stream_sizes(layout, operator.layout.bias)
                    prefix = f"forest.{operator.qualified_name}.owner."
                    with payer.reserve_ram(3 * sum(extents.values()) + 4 * _WINDOW, "Connected Mini packed/master router consistency"):
                        data = {stream: reader.tensor(prefix + stream) for stream in extents}
                        packed = {stream: _bytes_view(value) for stream, value in data.items()}
                        _verify_pair(layout, packed)
                        if operator is population.recipes[1] and (not owner_seals[operator.qualified_name][0]
                                or not rank_one_router_outward_effect(layout, packed[_WEIGHTS],
                                    bias_nonzero=any(value != 0. for value, in struct.iter_unpack("<e", packed[_BIAS])))):
                            raise ValueError("Connected Mini Evolution router append did not learn outward native packed activity")
                        del data, packed
            for name, checksum in {**wanted, **controls}.items():
                _check(cancelled)
                tensor = reader.specs[name]
                os.lseek(fd, tensor.offset, os.SEEK_SET)
                actual, left = hashlib.sha256(), tensor.byte_count
                while left:
                    _check(cancelled)
                    chunk = os.read(fd, min(_WINDOW, left))
                    if not chunk:
                        raise ValueError("Connected Mini candidate tensor stream ended early")
                    actual.update(chunk); left -= len(chunk)
                if actual.hexdigest() != checksum:
                    raise ValueError("Connected Mini candidate tensor bytes differ from the evaluated owner")
    return owner_seals


def _original_role_metadata(engine, descriptor, root, index, payer, cancelled, format_name):
    """Read the old selected role without constructing its host."""
    from .bounded_tensor_io import BoundedTensorFile
    from .mini_connected_application import _STAGE, _regional_file
    from .ultra_whole_brain_catalog import _owned_fd

    if index is None:
        receipt = root["selectedLinkBank"]
        relative = receipt["path"]
    elif root.get("selectedRegions"):
        receipt = root["selectedRegions"][index]["core"]
        relative = receipt["path"]
    else:
        region = descriptor["regions"][index]
        receipt = region["roles"]["core"]
        relative = _STAGE + "/" + region["path"] + "/state/" + receipt["path"]
    actual, identity = _regional_file(engine, relative, payer, cancelled, with_identity=True)
    if (actual["bytes"], actual["sha256"]) != (receipt["bytes"], receipt["sha256"]):
        raise ValueError("Connected Mini candidate lost an original native model role")
    with _owned_fd(engine, relative, actual["bytes"]) as source:
        prefix = os.read(source, 8)
        size = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 0 < size <= min(actual["bytes"] - 8, 100_000_000):
            raise ValueError("Connected Mini original model role has an invalid tensor header")
        with payer.reserve_ram(8 * size + _WINDOW, "Connected Mini candidate original model role metadata"):
            reader = BoundedTensorFile(engine / relative, chunk_bytes=_WINDOW)
            meta = reader.metadata
            if (reader._identity != identity or set(meta) != {"format", "plan", "owners", "controls"}
                    or meta["format"] != format_name or not is_mini_connected_digest(meta["plan"])):
                raise ValueError("Connected Mini original role lost its typed stream identity")
            owners, controls = json.loads(meta["owners"]), json.loads(meta["controls"])
            if (type(owners) is not dict or type(controls) is not dict
                    or any(type(seal) is not list or len(seal) != 2 or type(seal[0]) is not int
                        or not 0 <= seal[0] < (1 << 63) or type(seal[1]) is not list
                        or not seal[1] or any(not is_mini_connected_digest(value) for value in seal[1]) for seal in owners.values())
                    or any(not is_mini_connected_digest(value) for value in controls.values())):
                raise ValueError("Connected Mini original owner or control checksum ledger is malformed")
            return meta["plan"], owners, controls


def _activity_sha(engine, descriptor, root, index, payer, cancelled):
    from .bounded_tensor_io import BoundedTensorFile
    from .mini_connected_application import _STAGE, _regional_file
    from .mini_decoder_checkpoint import _digest

    region = descriptor["regions"][index]
    if root.get("selectedRegions"):
        receipt = root["selectedRegions"][index]["activity"]
        relative = receipt["path"]
    else:
        receipt = region["roles"]["plasticity"]
        relative = _STAGE + "/" + region["path"] + "/state/" + receipt["path"]
    actual, identity = _regional_file(engine, relative, payer, cancelled, with_identity=True)
    if (actual["bytes"], actual["sha256"]) != (receipt["bytes"], receipt["sha256"]):
        raise ValueError("Connected Mini candidate lost original saved regional activity")
    with payer.reserve_ram(actual["bytes"] * 2 + _WINDOW, "Connected Mini candidate unchanged selected regional activity"):
        reader = BoundedTensorFile(engine / relative)
        if reader._identity != identity:
            raise ValueError("Connected Mini candidate original activity changed before reading")
        activity = reader.tensor("state.liquid")
        if activity.dtype is not torch.float32 or tuple(activity.shape) != (1, region["dModel"]) or not bool(torch.isfinite(activity).all()):
            raise ValueError("Connected Mini candidate original activity geometry differs")
        return _digest(activity)


def _files_in(root, device, wanted, *, private_practice=False):
    directories = {Path(".")}
    for path in wanted:
        directories.update(path.parents)
    seen, watched = set(), {}
    for relative in sorted(directories):
        parent = root / relative
        info = _directory(parent, device)
        watched[relative] = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
        with os.scandir(parent) as children:
            for entry in children:
                path = relative / entry.name
                if path in directories:
                    continue  # Its own directory pass checks the actual identity.
                if private_practice and path == Path("practice"):
                    # The independent practice verifier owns the nested file
                    # census. Do not let it participate in the install cohort.
                    proof = _directory(root / path, device)
                    watched[path] = (proof.st_dev, proof.st_ino, proof.st_mtime_ns, proof.st_ctime_ns)
                    continue
                if path not in wanted:
                    raise ValueError("Connected Mini candidate contains an undeclared private file")
                value = Path(entry.path).lstat()
                if (not stat.S_ISREG(value.st_mode) or value.st_nlink != 1 or value.st_dev != device
                        or getattr(value, "st_file_attributes", 0) & 0x400 or Path(entry.path).resolve(strict=True) != Path(entry.path)):
                    raise ValueError("Connected Mini candidate contains a linked or foreign private file")
                seen.add(path)
                watched[path] = (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    if seen != wanted:
        raise ValueError("Connected Mini candidate omitted an exact owned member")
    if private_practice and Path("practice") not in watched:
        raise ValueError("Connected Mini candidate omitted its independent private task files")
    return watched


def _file_receipts(proposed):
    bank = proposed["selectedLinkBank"]
    rows = [{key: bank[key] for key in ("path", "bytes", "sha256")}]
    rows.extend(entry[kind] for entry in proposed["selectedRegions"] for kind in ("core", "activity"))
    return sorted(rows, key=lambda row: row["path"])


def _count(value, floor=0):
    return type(value) is int and floor <= value <= (1 << 53) - 1


def _verify_learner_receipt(learner, manifest):
    from .mini_connected_nap_dream import ConnectedMiniNapDreamReceipt
    from .mini_connected_nap_transfer import ConnectedMiniNapTransferReceipt

    if (set(learner) != {field.name for field in fields(ConnectedMiniNapTransferReceipt)}
            or learner["promotion_authorized"] is not False
            or any(learner[key] != manifest[other] for key, other in (("brain_id", "brainId"),
                ("original_root_sha256", "originalRootSha256"), ("original_parameter_sha256", "originalParameterSha256"),
                ("adapted_parameter_sha256", "candidateParameterSha256"), ("capture_sha256", "captureSha256"),
                ("benchmark_sha256", "benchmarkSha256"), ("development_sha256", "developmentSha256")))
            or not is_mini_connected_digest(learner["frozen_teacher_sha256"])
            or learner["frozen_teacher_sha256"] == learner["original_parameter_sha256"]
            or not is_mini_connected_digest(learner["transfer_capture_sha256"])
            or not _count(learner["observations"], 1) or not _count(learner["sampled_tokens"], learner["observations"])
            or not _count(learner["recycled_derivative_journals"], 1)
            or any(type(learner[key]) not in (int, float) or not math.isfinite(learner[key])
                   for key in ("mean_imitation_reward", "mean_gradient_surrogate"))):
        raise ValueError("Connected Mini candidate did not retain its actual multi-clock learner receipt")
    recycled = learner["temporary_expert_recycling"]
    if (type(recycled) is not dict or recycled.get("completed") is not True
            or recycled.get("permanentBaseReset") is not False or recycled.get("existingActiveExpertsReset") is not False
            or recycled.get("extraRetentionGate") is not False or not recycled.get("records")
            or recycled.get("temporaryExpertsReset") != len(recycled["records"])):
        raise ValueError("Connected Mini Nap did not transfer and recycle only its owned temporary experts")
    groups, observations = learner["groups"], learner["observations"]
    if (type(groups) is not list or len(groups) not in (2, 3)
            or any(type(group) is not list or len(group) != 4 for group in groups)
            or [row[0] for row in groups] != (["fast", "slow"] if len(groups) == 2 else ["fast", "medium", "slow"])):
        raise ValueError("Connected Mini learner omitted its real native slow cadence")
    previous, integration_publications = 0, 0
    for name, period, publications, changed in groups:
        if (not _count(period, 1) or period <= previous or (previous and period % previous) or observations % period
                or (name == "fast" and period != 1) or not _count(publications, 1) or publications != observations // period
                or not _count(changed, int(name == "slow")) or changed > publications):
            raise ValueError("Connected Mini learner did not preserve actual complete transfer publications")
        previous = period
        integration_publications += publications
    dream = learner["dream"]
    if (type(dream) is not dict or set(dream) != {field.name for field in fields(ConnectedMiniNapDreamReceipt)}
            or not is_mini_connected_digest(dream["source_parameter_sha256"])
            or dream["source_parameter_sha256"] == learner["original_parameter_sha256"]
            or dream["candidate_parameter_sha256"] != learner["adapted_parameter_sha256"]
            or dream["measurement_sha256"] != learner["capture_sha256"] or dream["development_sha256"] != learner["development_sha256"]
            or not _count(dream["generated"], 1) or not _count(dream["selected"], 1) or dream["selected"] > dream["generated"]
            or not _count(dream["improved_trials"]) or dream["improved_trials"] > dream["selected"]
            or not _count(dream["generator_observations"]) or bool(dream["improved_trials"]) != bool(dream["generator_observations"])
            or not _count(dream["changed_generator_publications"]) or not _count(dream["extra_expert_draws"])
            or not _count(dream["recycled_derivative_journals"], dream["selected"])
            or learner["recycled_derivative_journals"] != integration_publications + dream["recycled_derivative_journals"]):
        raise ValueError("Connected Mini learner did not retain its actual registered Dream measurement")
    unchanged = dream["source_parameter_sha256"] == dream["candidate_parameter_sha256"]
    expected = ("no-positive-dreams" if not dream["improved_trials"] else
        "positive-dreams-no-native-change" if unchanged else "learned-positive-dreams")
    if (dream["outcome"] != expected or not dream["improved_trials"] and (not unchanged or dream["changed_generator_publications"])
            or not unchanged and not dream["changed_generator_publications"]):
        raise ValueError("Connected Mini learner Dream receipt disagrees with the prepared native bytes")


def _verify_explicit_learner(learner, manifest, original):
    from .mini_connected_evolution import KINDS, checked_retained_evolution_sources, explicit_evolution_source_sha256, latent_evolution_source_sha256

    bindings = {"brain_id": "brainId", "operation_id": "operationId", "root_sha256": "originalRootSha256",
        "architecture_sha256": "architectureSha256", "original_parameter_sha256": "originalParameterSha256",
        "candidate_parameter_sha256": "candidateParameterSha256", "source_sha256": "captureSha256",
        "benchmark_sha256": "benchmarkSha256", "development_sha256": "developmentSha256"}
    latent = learner.get("format") == "omni-mini-connected-latent-learner"
    specific = {"replay_state_sha256", "replay_floor", "replay_records", "retention_before", "retention_after"} if latent else {"text_sha256"}
    depth, experts, router = (key in learner for key in ("depth_additions", "expert_additions", "router_additions"))
    depth_additions, expert_additions, router_additions = (learner.get(key) for key in ("depth_additions", "expert_additions", "router_additions"))
    if depth:
        specific.add("depth_additions")
    if experts:
        specific.add("expert_additions")
    if router:
        specific.add("router_additions")
    if not latent and "retained_sources" in learner:
        specific.add("retained_sources")
    if (set(learner) != {"format", "version", "candidate_kind", "epochs", "optimizer_steps", "promotion_authorized", *bindings, *specific}
            or learner["format"] not in ("omni-mini-connected-explicit-learner", "omni-mini-connected-latent-learner")
            or type(learner["version"]) is not int or learner["version"] != 1
            or learner["promotion_authorized"] is not False or learner["candidate_kind"] not in KINDS
            or sum((depth, experts, router)) != int(learner["candidate_kind"] == "architecture")
            or depth and (not _count(depth_additions, 1) or manifest.get("depthAdditions") != depth_additions)
            or experts and (not _count(expert_additions, 1) or manifest.get("expertAdditions") != expert_additions)
            or router and (not _count(router_additions, 1) or manifest.get("routerAdditions") != router_additions)
            or not depth and "depthAdditions" in manifest
            or not experts and "expertAdditions" in manifest
            or not router and "routerAdditions" in manifest
            or any(learner[key] != manifest[field] for key, field in bindings.items())
            or not _count(learner["epochs"], 1) or not _count(learner["optimizer_steps"], 1)):
        raise ValueError("Connected Mini Evolution artifact needs its exact measured training program")
    if latent:
        replay = original.get("applicationState", {}).get("replay", {})
        stamp, floor, rows = (learner[key] for key in ("replay_state_sha256", "replay_floor", "replay_records"))
        before, after = learner["retention_before"], learner["retention_after"]
        if (not is_mini_connected_digest(stamp) or replay.get("sha256") != stamp or not _count(floor) or not _count(rows, 1)
                or learner["optimizer_steps"] != learner["epochs"]
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in (before, after))
                or after > before * 1.05 + 1e-6
                or latent_evolution_source_sha256(learner["candidate_kind"], learner["epochs"], stamp, floor, rows,
                    depth_additions, expert_additions, router_additions)
                    != learner["source_sha256"]):
            raise ValueError("Connected Mini Evolution artifact lost its exact retained latent source or reconstruction validation")
    elif (type(learner["text_sha256"]) is not list or not learner["text_sha256"]
            or not all(map(is_mini_connected_digest, learner["text_sha256"]))
            or len(set(learner["text_sha256"])) != len(learner["text_sha256"])
            or learner["optimizer_steps"] < learner["epochs"] * len(learner["text_sha256"])
            or explicit_evolution_source_sha256(learner["candidate_kind"], learner["epochs"], learner["text_sha256"],
                checked_retained_evolution_sources(learner["retained_sources"], learner["text_sha256"]) if "retained_sources" in learner else (),
                depth_additions, expert_additions, router_additions)
                != learner["source_sha256"]):
        raise ValueError("Connected Mini Evolution artifact cannot borrow a different explicit source or optimizer receipt")


def _checked_candidate_depth(engine, original, proposed, descriptor, additions, payer, cancelled):
    from .mini_adaptive_application import mini_born_plan
    from .mini_application_checkpoint import _read_mini_application_selection
    from .mini_connected_application import _STAGE
    from .mini_connected_depth_growth_state import FIELD, advance_mini_connected_depth_growth, mini_connected_depth_frontier
    from .mini_connected_sources import _record

    parents, configurations = tuple(row["rootSha256"] for row in descriptor["regions"]), []
    for source in descriptor["regions"]:
        _check(cancelled)
        folder = engine / _STAGE / source["path"]
        with _record(folder, "brain.json", payer) as (saved, stamp):
            if stamp != source["rootSha256"] or saved.get("brain_id") != source["sourceId"]:
                raise ValueError("Connected Mini Evolution depth change lost an original retained region")
            config, _core, _generation, _phase = _read_mini_application_selection(folder, saved)
            configurations.append(config)
    retained = tuple(config.n_layers for config in configurations)
    grouped = bool(descriptor.get("inheritedModalitySelectors"))
    old = mini_connected_depth_frontier(original.get(FIELD), parents, retained, grouped=grouped)
    expected = advance_mini_connected_depth_growth(original.get(FIELD), parents, retained, additions, grouped=grouped)
    if proposed.get(FIELD) != expected:
        raise ValueError("Connected Mini Evolution needs exactly the original deepest regional depth append")
    new = mini_connected_depth_frontier(expected, parents, retained, grouped=grouped)
    index, = (slot for slot, (before, after) in enumerate(zip(old, new, strict=True)) if before != after)
    config = configurations[index]
    return index, (mini_born_plan(config), config.native_architecture["runtimeProfile"], new[index])


def _checked_candidate_experts(engine, original, proposed, descriptor, learner, payer, cancelled):
    from .mini_adaptive_application import mini_born_plan
    from .mini_application_checkpoint import _read_mini_application_selection
    from .mini_connected_application import _STAGE
    from .mini_connected_evolution import planned_evolution_expert_growth
    from .mini_connected_expert_growth_state import FIELD, checked_mini_connected_expert_growth, empty_mini_connected_expert_growth
    from .mini_connected_sources import _record, _retained_expert_count

    parents = tuple(row["rootSha256"] for row in descriptor["regions"])
    configurations, retained = [], []
    for source in descriptor["regions"]:
        _check(cancelled)
        folder = engine / _STAGE / source["path"]
        with _record(folder, "brain.json", payer) as (saved, stamp):
            if stamp != source["rootSha256"] or saved.get("brain_id") != source["sourceId"]:
                raise ValueError("Connected Mini Evolution expert append lost an original retained region")
            config, _core, _generation, _phase = _read_mini_application_selection(folder, saved)
            configurations.append(config)
            retained.append(_retained_expert_count(saved))
    previous = (checked_mini_connected_expert_growth(original[FIELD], parent_roots=parents, retained_counts=retained)
                if FIELD in original else empty_mini_connected_expert_growth(parents, retained))
    additions = learner["expert_additions"]
    with payer.reserve_ram(65536 + 4096 * (additions + len(previous.births)), "Connected Mini Evolution cold expert frontier"):
        expected = planned_evolution_expert_growth(previous, learner["operation_id"], learner["root_sha256"], learner["source_sha256"], additions)
        if proposed.get(FIELD) != expected.to_wire():
            raise ValueError("Connected Mini Evolution needs precisely its ordered native expert births")
        return {index: (current - old, (mini_born_plan(config), config.native_architecture["runtimeProfile"], current))
                for index, (old, current, config) in enumerate(zip(previous.current_counts, expected.current_counts, configurations, strict=True))
                if current != old}


def _checked_nap_experts(engine, original, proposed, descriptor, learner, manifest, payer, cancelled):
    """Existing append ledger, with explicit private Nap ownership, not Evolution."""
    from .mini_adaptive_application import mini_born_plan
    from .mini_application_checkpoint import _read_mini_application_selection
    from .mini_connected_application import _STAGE
    from .mini_connected_expert_growth_state import (checked_mini_connected_expert_growth,
        empty_mini_connected_expert_growth, append_grouped_mini_connected_expert)
    from .mini_connected_sources import _record, _retained_expert_count
    configs, retained = [], []
    parents = tuple(source["rootSha256"] for source in descriptor["regions"])
    resets = learner["temporary_expert_recycling"]["records"]
    if type(resets) is not list or len(resets) != len(parents):
        raise ValueError("Connected Mini Nap needs each exact regional temporary expert")
    for source in descriptor["regions"]:
        folder = engine / _STAGE / source["path"]
        with _record(folder, "brain.json", payer) as (saved, stamp):
            if stamp != source["rootSha256"]:
                raise ValueError("Connected Mini Nap temporary growth lost a retained Root")
            configs.append(_read_mini_application_selection(folder, saved)[0])
            retained.append(_retained_expert_count(saved))
    old = (checked_mini_connected_expert_growth(original["expertGrowth"], parent_roots=parents, retained_counts=retained)
        if "expertGrowth" in original else empty_mini_connected_expert_growth(parents, retained))
    current = old
    for index, reset in enumerate(resets):
        ordinal, born = reset["expertIndex"], reset["newAllocation"]
        if (type(born) is not bool or not _count(ordinal) or reset.get("format") != "omni-mini-nap-reset"
                or reset.get("transferCompleted") is not True or reset.get("reusable") is not True
                or reset.get("establishedConnectionsReset") is not False):
            raise ValueError("Connected Mini Nap cannot borrow an ordinary established expert")
        if born:
            if ordinal != current.current_counts[index]:
                raise ValueError("Connected Mini Nap temporary expert skipped its source frontier")
            evidence = hashlib.sha256(("omni-mini-nap-temporary-birth-v1\0" + manifest["originalRootSha256"] + "\0" +
                manifest["operationId"] + "\0" + str(index) + "\0" + str(ordinal)).encode()).hexdigest()
            current = append_grouped_mini_connected_expert(current, index, evidence)
        elif ordinal >= old.current_counts[index]:
            raise ValueError("Connected Mini Nap reusable expert does not exist in the selected source")
    if proposed.get("expertGrowth") != current.to_wire() or learner["expert_growth"] != current.to_wire():
        raise ValueError("Connected Mini Nap changed its precise native expert-birth ledger")
    return {index: (new - before, (mini_born_plan(config), config.native_architecture["runtimeProfile"], new))
        for index, (before, new, config) in enumerate(zip(old.current_counts, current.current_counts, configs, strict=True))
        if new != before}


def _checked_candidate_router(engine, original, proposed, descriptor, additions, payer, cancelled):
    from .mini_adaptive_application import mini_born_plan
    from .mini_application_checkpoint import _read_mini_application_selection
    from .mini_connected_application import _STAGE
    from .mini_connected_sources import _record
    from .mini_router_growth import FIELD, advance_mini_connected_router_growth

    parents, plans = tuple(row["rootSha256"] for row in descriptor["regions"]), []
    for source in descriptor["regions"]:
        _check(cancelled)
        folder = engine / _STAGE / source["path"]
        with _record(folder, "brain.json", payer) as (saved, stamp):
            if stamp != source["rootSha256"] or saved.get("brain_id") != source["sourceId"]:
                raise ValueError("Connected Mini Evolution router append lost an original regional owner")
            config, _core, _generation, _phase = _read_mini_application_selection(folder, saved)
            plans.append(mini_born_plan(config))
    expected, index = advance_mini_connected_router_growth(original.get(FIELD), parents, tuple(plans), additions)
    if proposed.get(FIELD) != expected:
        raise ValueError("Connected Mini Evolution cannot replace or reorder the original native router frontier")
    return index, (plans[index], tuple(expected["regions"][index]["populations"]))


def _read_nap_candidate(engine, original, descriptor, folder, artifact_sha256, payer, cancelled, *,
                        registered_geometry, rollback=False):
    from .mini_connected_application import _REGIONAL_FILE, _validate_root, _verify_regional_overlays, _regional_file
    from .mini_connected_link_checkpoint import _FORMAT as BANK
    from .mini_connected_nap_final import _require_positive_geometry
    from .mini_connected_sources import _record
    from .mini_native_host_checkpoint import _FORMAT as HOST

    roles = folder / _FILES
    device = engine.lstat().st_dev
    _directory(folder, device)
    _directory(roles, device)
    with _record(folder, _MANIFEST, payer) as (manifest, manifest_sha), _record(folder, _PROPOSED, payer) as (proposed, proposed_sha), \
            _record(folder, _EVALUATION, payer) as (evaluation, evaluation_sha), _record(folder, _LEARNER, payer) as (learner, learner_sha):
        explicit = manifest.get("format") == _EXPLICIT_FORMAT
        practice = explicit and learner.get("format") == _PRACTICE_LEARNER
        depth_additions = manifest.get("depthAdditions") if explicit else None
        expert_additions = manifest.get("expertAdditions") if explicit else None
        router_additions = manifest.get("routerAdditions") if explicit else None
        keys = _KEYS | ({"depthAdditions"} if depth_additions is not None else set()) | (
            {"expertAdditions"} if expert_additions is not None else set()) | ({"routerAdditions"} if router_additions is not None else set())
        if practice:
            keys = keys | {"practiceManifestSha256"}
        if (set(manifest) != keys or manifest_sha != artifact_sha256 or manifest["format"] not in (_FORMAT, _EXPLICIT_FORMAT)
                or type(manifest["formatVersion"]) is not int or manifest["formatVersion"] != 1
                or manifest["phase"] != (_EXPLICIT_PHASE if explicit else _PHASE) or manifest["promotionAuthorized"] is not False
                or type(manifest["operationId"]) is not str or _OPERATION.fullmatch(manifest["operationId"]) is None
                or manifest["candidateId"] != folder.name or manifest["brainId"] != original["brain_id"]
                or manifest["architectureSha256"] != descriptor["sha256"] or manifest["prospectiveRootSha256"] != proposed_sha
                or manifest["originalParameterSha256"] == manifest["candidateParameterSha256"] or manifest["learnerSha256"] != learner_sha
                or any(not is_mini_connected_digest(manifest[key]) for key in ("originalRootSha256", "originalParameterSha256",
                    "candidateParameterSha256", "evaluationSha256", "captureSha256", "benchmarkSha256", "developmentSha256"))):
            raise ValueError("Connected Mini candidate lost its exact evaluated private custody")
        if practice:
            if (set(learner) != {"format", "version", "prepared", "training", "ownerChange"}
                    or type(learner["version"]) is not int or learner["version"] != 1
                    or depth_additions is not None or expert_additions is not None or router_additions is not None
                    or manifest["practiceManifestSha256"] != manifest["captureSha256"]
                    or type(learner["prepared"]) is not dict or learner["prepared"].get("manifestSha256") != manifest["captureSha256"]
                    or type(learner["ownerChange"]) is not dict):
                raise ValueError("Connected Mini practice cannot borrow ordinary Evolution or change architecture")
            if not rollback:
                from .autonomous_practice import require_practice_geometry_independence

                require_practice_geometry_independence(learner["prepared"], registered_geometry, payer, cancelled=cancelled)
            depth, experts, router = None, {}, None
        elif explicit:
            _verify_explicit_learner(learner, manifest, original)
            depth = _checked_candidate_depth(engine, original, proposed, descriptor, depth_additions, payer, cancelled) if depth_additions is not None else None
            experts = _checked_candidate_experts(engine, original, proposed, descriptor, learner, payer, cancelled) if expert_additions is not None else {}
            router = _checked_candidate_router(engine, original, proposed, descriptor, router_additions, payer, cancelled) if router_additions is not None else None
        else:
            _verify_learner_receipt(learner, manifest)
            depth, router = None, None
            experts = _checked_nap_experts(engine, original, proposed, descriptor, learner, manifest, payer, cancelled)
        if (evaluation_sha != manifest["evaluationSha256"] or evaluation.get("promotion_authorized") is not False
                or any(evaluation.get(field) != manifest[key] for field, key in (("root_sha256", "originalRootSha256"),
                    ("architecture_sha256", "architectureSha256"), ("capture_sha256", "captureSha256"),
                    ("benchmark_sha256", "benchmarkSha256"), ("development_sha256", "developmentSha256"),
                    ("original_parameter_sha256", "originalParameterSha256"), ("teacher_parameter_sha256", "candidateParameterSha256")))):
            raise ValueError("Connected Mini candidate lost its exact protected paired evaluation evidence")
        _require_positive_geometry(evaluation["original"], evaluation["teacher"], evaluation["statistics"])
        ignored = {"selectedLinkBank", "selectedRegions", *(("depthGrowth",) if depth is not None else ()),
                   *(("expertGrowth",) if experts or not explicit and not practice else ()), *(("routerGrowth",) if router is not None else ())}
        if ({key: value for key, value in proposed.items() if key not in ignored}
                != {key: value for key, value in original.items() if key not in ignored}
                or proposed.get("selectedRegions") is None or "connectedExecution" in original):
            raise ValueError("Connected Mini candidate cannot replace application, attention, holds or registration data")
        bank = _validate_root(proposed, original["brain_id"])
        if len(proposed["selectedRegions"]) != len(descriptor["regions"]):
            raise ValueError("Connected Mini candidate needs all original selected regional owners")
        for row in proposed["selectedRegions"]:
            if type(row) is not dict or any(type(row.get(kind)) is not dict or type(row[kind].get("path")) is not str
                    or _REGIONAL_FILE.fullmatch(row[kind]["path"]) is None for kind in ("core", "activity")):
                raise ValueError("Connected Mini candidate guessed a foreign regional file namespace")
        files = _file_receipts(proposed)
        if len({row["path"] for row in files}) != len(files) or files != manifest["files"]:
            raise ValueError("Connected Mini candidate missed an exact prepared model role")
        expected = {Path(_MANIFEST), Path(_PROPOSED), Path(_EVALUATION), Path(_LEARNER), *(Path(_FILES) / row["path"] for row in files)}
        watched = _files_in(folder, device, expected, private_practice=practice)
        _verify_regional_overlays(roles, descriptor, proposed["selectedRegions"], payer, cancelled)
        if _regional_file(roles, bank["path"], payer, cancelled) != {key: bank[key] for key in ("path", "bytes", "sha256")}:
            raise ValueError("Connected Mini candidate selected a changed link bank")
        groups = manifest["ownerStreams"]
        if type(groups) is not list or len(groups) != 1 + len(descriptor["regions"]):
            raise ValueError("Connected Mini candidate did not bind the actual evaluated owner groups")
        parameter = hashlib.sha256(b"omni-mini-connected-learned-factors-1\0")
        parameter.update(descriptor["sha256"].encode("ascii"))
        original_parameter = parameter.copy()
        order = [("links", bank, BANK), *((f"mini-region-{index}", row["core"], HOST) for index, row in enumerate(proposed["selectedRegions"]))]
        before_seals, after_seals = {}, {}
        for slot, (group, (scope, row, format_name)) in enumerate(zip(groups, order, strict=True)):
            if (type(group) is not dict or set(group) != {"scope", "path", "planSha256", "owners"}
                    or group["scope"] != scope or group["path"] != row["path"] or type(group["owners"]) is not list
                    or not is_mini_connected_digest(group["planSha256"])
                    or scope == "links" and group["planSha256"] != descriptor["sha256"]):
                raise ValueError("Connected Mini candidate distinguishes original region-specific owner streams")
            plan, previous, controls = _original_role_metadata(engine, descriptor, original, None if slot == 0 else slot - 1,
                payer, cancelled, format_name)
            if plan != group["planSha256"]:
                raise ValueError("Connected Mini candidate cannot change a retained native plan")
            depth_here = depth is not None and slot == 1 + depth[0]
            experts_here = experts.get(slot - 1)
            router_here = router is not None and slot == 1 + router[0]
            owner_additions = 6 * depth_additions if depth_here else (4 * experts_here[0] if experts_here is not None else 2 if router_here else 0)
            owners = _verify_streams(roles, row, group["owners"], payer, cancelled,
                format_name=format_name, plan=plan, original_controls=controls, depth_role=depth[1] if depth_here else None,
                expert_role=experts_here[1] if experts_here is not None else None, router_role=router[1] if router_here else None,
                nap_role=(learner["temporary_expert_recycling"]["records"][slot - 1],)
                    if not explicit and not practice and slot else ())
            if practice:
                before_seals[scope], after_seals[scope] = previous, owners
            if (owner_additions and (not previous.keys() < owners.keys() or len(owners.keys() - previous.keys()) != owner_additions)
                    or not owner_additions and owners.keys() != previous.keys() or explicit and scope == "links" and owners != previous):
                raise ValueError("Connected Mini candidate cannot add or discard native learned owners")
            if router is not None and any(owners[name] != seal for name, seal in previous.items()):
                raise ValueError("Connected Mini Evolution router append changed an original native owner")
            if explicit and learner["format"] == "omni-mini-connected-latent-learner" and scope != "links" and any(
                    owners[name] != previous[name] and name not in ("idea_adapter.0", "idea_adapter.2") for name in previous):
                raise ValueError("Connected Mini latent candidate changed a non-reconstruction regional owner")
            for name, seal in sorted(owners.items()):
                parameter.update(json.dumps([scope, name, seal[1]], separators=(",", ":")).encode("utf-8"))
            for name, seal in sorted(previous.items()):
                original_parameter.update(json.dumps([scope, name, seal[1]], separators=(",", ":")).encode("utf-8"))
        if (parameter.hexdigest() != manifest["candidateParameterSha256"]
                or original_parameter.hexdigest() != manifest["originalParameterSha256"]):
            raise ValueError("Connected Mini candidate real FP32 master/packed bytes do not bind the evaluated pair")
        for index in range(len(descriptor["regions"])):
            if _activity_sha(engine, descriptor, original, index, payer, cancelled) != _activity_sha(roles, descriptor, proposed, index, payer, cancelled):
                raise ValueError("Connected Mini candidate cannot modify the original selected liquid state")
        if practice:
            from .mini_connected_application import _STAGE
            from .mini_connected_practice_proof import (retained_practice_layouts, verify_practice_checkpoint_role,
                verify_practice_owner_change, verify_practice_task_result)

            region_index = learner["ownerChange"].get("selectedRegion")
            change = verify_practice_owner_change(region_index, before_seals, after_seals)
            if change != learner["ownerChange"] or not {"practiceOriginal", "practiceCandidate"} <= evaluation.keys():
                raise ValueError("Connected Mini practice lost its evaluated native decision update")
            region = descriptor["regions"][region_index]
            layouts = retained_practice_layouts(engine, region, payer)
            original_path = (original["selectedRegions"][region_index]["core"]["path"] if original.get("selectedRegions")
                else _STAGE + "/" + region["path"] + "/state/" + region["roles"]["core"]["path"])
            plan_sha = groups[region_index + 1]["planSha256"]
            scope = f"mini-region-{region_index}"
            verify_practice_checkpoint_role(engine / original_path, layouts, before_seals[scope], plan_sha, payer, cancelled)
            verify_practice_checkpoint_role(roles / proposed["selectedRegions"][region_index]["core"]["path"], layouts,
                after_seals[scope], plan_sha, payer, cancelled)
            _proof, attempts = verify_practice_task_result(folder, learner["prepared"], learner["training"],
                evaluation["practiceOriginal"], evaluation["practiceCandidate"], owner_change=change, selected_layouts=layouts,
                parent_parameter_sha256=manifest["originalParameterSha256"], candidate_parameter_sha256=manifest["candidateParameterSha256"],
                policy=payer, cancelled=cancelled)
            if {entry.name for entry in (folder / "practice").iterdir()} != {Path(path).name for path in attempts}:
                raise ValueError("Connected Mini practice candidate has unreviewed private attempts")
        elif "practiceOriginal" in evaluation or "practiceCandidate" in evaluation:
            raise ValueError("Connected Mini non-practice candidate cannot claim unverified task results")
        if _files_in(folder, device, expected, private_practice=practice) != watched:
            raise ValueError("Connected Mini candidate changed during its exact cold-stage verification")
        return manifest, proposed_sha


def read_mini_connected_nap_candidate(storage, brain_id, candidate_id, expected_manifest_sha256, policy, *, cancelled=None):
    """Independently verify the cold-ready stage, never install or grant it."""
    from .mini_connected_application import _STAGE, _storage, _validate_root
    from .mini_connected_layout import validate_mini_connected_architecture
    from .mini_connected_nap_evaluation import _open_nap_evidence
    from .mini_connected_sources import _MANIFEST as SOURCES, _record
    from .offload import ResourcePolicy

    if (type(policy) is not ResourcePolicy or type(candidate_id) is not str or _ID.fullmatch(candidate_id) is None
            or not is_mini_connected_digest(expected_manifest_sha256) or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini candidate reader needs exact staged identity and native payer")
    engine = _storage(storage)
    if engine.parent.name != brain_id:
        raise ValueError("Connected Mini candidate belongs to another brain")
    bucket = engine / _NAMESPACE
    _directory(bucket, engine.lstat().st_dev)
    folder = bucket / candidate_id
    with _record(engine, "brain.json", policy) as (original, root_sha), _record(engine / _STAGE, SOURCES, policy) as (source, _):
        _validate_root(original, brain_id)
        descriptor = validate_mini_connected_architecture(source)
        if descriptor["graphId"] != brain_id or descriptor["sha256"] != original["architectureSha256"]:
            raise ValueError("Connected Mini candidate needs its unchanged born owner")
        with _open_nap_evidence(storage, brain_id, policy, expected_root_sha256=root_sha, cancelled=cancelled) as registered:
            if registered is None:
                raise ValueError("Connected Mini candidate needs exact registered evaluation data")
            manifest, prospective = _read_nap_candidate(engine, original, descriptor, folder, expected_manifest_sha256,
                policy, cancelled, registered_geometry=registered.geometry)
            if (manifest["originalRootSha256"] != root_sha or manifest["benchmarkSha256"] != registered.geometry["benchmarkSha256"]
                    or manifest["developmentSha256"] != registered.development["developmentSha256"]):
                raise ValueError("Connected Mini candidate predates its current source Root or protected data")
            return MiniConnectedNapCandidate(brain_id, candidate_id, root_sha, prospective, expected_manifest_sha256,
                manifest["candidateParameterSha256"], folder, manifest["operationId"], manifest["learnerSha256"])


def stage_mini_connected_nap_candidate(learner, evaluation):
    """Materialize exact positive evaluated owner bytes without publishing them."""
    from .mini_connected_application import _BANKS_DIR, _save_regional_overlays, _validate_root
    from .mini_connected_link_checkpoint import save_mini_connected_links
    from .mini_connected_links import _BANKS, _require_link_bank_graph
    from .mini_connected_nap_final import _require_positive_evaluation
    from .mini_connected_nap_transfer import _issued_full_learner
    from .mini_native_host_checkpoint import _ISSUED

    lifetime = _issued_full_learner(learner)
    if lifetime.candidate_stage_attempted:
        raise ValueError("Connected Mini full learner has already attempted its private candidate publication")
    with learner._read():
        evaluation_sha = _require_positive_evaluation(learner, evaluation)
        descriptor = lifetime.require_parent(verify_parameters=True)
        receipt = learner.receipt
        if ((evaluation.root_sha256, evaluation.architecture_sha256, evaluation.capture_sha256,
                evaluation.original_parameter_sha256, evaluation.teacher_parameter_sha256)
                != (receipt.original_root_sha256, descriptor["sha256"], receipt.capture_sha256,
                    receipt.original_parameter_sha256, receipt.adapted_parameter_sha256)):
            raise ValueError("Connected Mini candidate does not come from the currently evaluated native owners")
        brain, mount, checkpoint, cortex = lifetime.brain, lifetime.mount, lifetime.checkpoint, lifetime.cortex
        policy, stopped = brain.resource_policy, lifetime.stopped
        original = mount.checkpoint.selected_root
        engine = mount.request.storage / "engine"
        device = engine.lstat().st_dev
        bank = _BANKS[checkpoint.links]
        with bank.pager._lock:
            links = _require_link_bank_graph(checkpoint.links, bank)
        hosts = tuple((host, host.owners()) for host in cortex._hosts)
        count = len(links) + sum(len(owners) for _, owners in hosts)
        with policy.reserve_ram(4 * _WINDOW + 8192 * count, "Connected Mini actual evaluated candidate role census"):
            _check(stopped)
            lifetime.candidate_stage_attempted = True
            bucket = engine / _NAMESPACE
            policy.require_disk(0, "Connected Mini candidate original Primary storage")
            bucket.mkdir(mode=0o700, exist_ok=True)
            _directory(bucket, device)
            identifier = uuid.uuid4().hex
            folder = bucket / identifier
            folder.mkdir(mode=0o700)
            _directory(folder, device)
            roles = folder / _FILES
            roles.mkdir(mode=0o700)
            (roles / _BANKS_DIR).mkdir(mode=0o700)
            # Same graph and same exact original application state. Neither
            # the prospective Root nor these new files are selected live.
            relative = f"{_BANKS_DIR}/{uuid.uuid4().hex}.safetensors"
            proposed_bank = {**save_mini_connected_links(checkpoint.links, roles / relative), "path": relative}
            selected = _save_regional_overlays(roles, descriptor, checkpoint.links, checkpoint.decoder, policy, stopped)
            proposed = {**original, "selectedLinkBank": proposed_bank, "selectedRegions": selected,
                "expertGrowth": receipt.expert_growth}
            _validate_root(proposed, brain.brain_id)
            groups = [{"scope": "links", "path": relative, "planSha256": descriptor["sha256"],
                "owners": _owner_streams((("", checkpoint.links),), links)}]
            for scope, selection, (host, owners) in zip(cortex.region_ids, selected, hosts, strict=True):
                groups.append({"scope": scope, "path": selection["core"]["path"],
                    "planSha256": _ISSUED[host.forest].plan_hash,
                    "owners": _owner_streams((("forest", host.forest), ("memory", host.memory.module_root)), owners)})
            lifetime.require_frozen()
            if _require_positive_evaluation(learner, evaluation) != evaluation_sha:
                raise ValueError("Connected Mini candidate lost its original evaluator receipt")
            if _write_json(folder / _EVALUATION, asdict(evaluation), policy) != evaluation_sha:
                raise ValueError("Connected Mini candidate evaluation changed before private staging")
            learner_sha = _write_json(folder / _LEARNER, asdict(receipt), policy)
            prospective = _write_json(folder / _PROPOSED, proposed, policy)
            manifest = {"format": _FORMAT, "formatVersion": 1, "phase": _PHASE,
                "candidateId": identifier, "brainId": brain.brain_id, "operationId": lifetime.operation_id,
                "architectureSha256": descriptor["sha256"], "learnerSha256": learner_sha,
                "originalRootSha256": receipt.original_root_sha256, "prospectiveRootSha256": prospective,
                "originalParameterSha256": receipt.original_parameter_sha256,
                "candidateParameterSha256": receipt.adapted_parameter_sha256, "evaluationSha256": evaluation_sha,
                "captureSha256": receipt.capture_sha256, "benchmarkSha256": evaluation.benchmark_sha256,
                "developmentSha256": evaluation.development_sha256, "files": _file_receipts(proposed),
                "ownerStreams": groups, "promotionAuthorized": False}
            _check(stopped)
            artifact_sha = _write_json(folder / _MANIFEST, manifest, policy)
            candidate = read_mini_connected_nap_candidate(mount.request.storage, brain.brain_id,
                identifier, artifact_sha, policy, cancelled=stopped)
            lifetime.require_parent(verify_parameters=True)
    lifetime.final_evaluation = None  # One accepted evaluation issues only one private candidate.
    return candidate


def stage_mini_connected_explicit_candidate(lifetime, evaluation, learner, *, depth_growth=None, expert_growth=None, router_growth=None,
                                            private_practice_folder=None):
    """Seal an evaluated non-Nap learner in the same guarded cold Root cohort."""
    from .mini_connected_application import _BANKS_DIR, _save_regional_overlays, _validate_root
    from .mini_connected_link_checkpoint import save_mini_connected_links
    from .mini_connected_links import _BANKS, _require_link_bank_graph
    from .mini_connected_nap_final import _require_positive_geometry
    from .mini_native_host_checkpoint import _ISSUED

    descriptor = lifetime.require_parent(verify_parameters=True)
    brain, mount, checkpoint, cortex = lifetime.brain, lifetime.mount, lifetime.checkpoint, lifetime.cortex
    policy, stopped = brain.resource_policy, lifetime.stopped
    practice = learner.get("format") == _PRACTICE_LEARNER
    if practice != (private_practice_folder is not None) or practice and any(
            role is not None for role in (depth_growth, expert_growth, router_growth)):
        raise ValueError("Connected Mini practice needs its own unchanged private evidence cohort")
    _require_positive_geometry(evaluation["original"], evaluation["teacher"], evaluation["statistics"])
    new_sha = learner["training"]["practice"]["finalParameterSha256"] if practice else learner["candidate_parameter_sha256"]
    if lifetime.candidate_stage_attempted or cortex.learned_checksum() != new_sha or new_sha == lifetime.before:
        raise ValueError("Connected Mini Evolution staging requires the original distinct evaluated detached owner")
    original = mount.checkpoint.selected_root
    engine = mount.request.storage / "engine"
    device = engine.lstat().st_dev
    bank = _BANKS[checkpoint.links]
    with bank.pager._lock:
        links = _require_link_bank_graph(checkpoint.links, bank)
    hosts = tuple((host, host.owners()) for host in cortex._hosts)
    count = len(links) + sum(len(owners) for _, owners in hosts)
    with policy.reserve_ram(4 * _WINDOW + 8192 * count, "Connected Mini explicit candidate role census"):
        _check(stopped)
        lifetime.candidate_stage_attempted = True
        bucket = engine / _NAMESPACE
        policy.require_disk(0, "Connected Mini explicit candidate original Primary storage")
        bucket.mkdir(mode=0o700, exist_ok=True)
        _directory(bucket, device)
        if practice:
            folder = Path(private_practice_folder)
            identifier = folder.name
            if folder.parent != bucket or _ID.fullmatch(identifier) is None:
                raise ValueError("Connected Mini practice cannot stage another owner's private tasks")
            _directory(folder, device)
            if {member.name for member in folder.iterdir()} != {"practice"}:
                raise ValueError("Connected Mini practice stage may contain only completed private task evidence")
            _directory(folder / "practice", device)
        else:
            identifier = uuid.uuid4().hex
            folder = bucket / identifier
            folder.mkdir(mode=0o700)
        _directory(folder, device)
        roles = folder / _FILES
        roles.mkdir(mode=0o700)
        (roles / _BANKS_DIR).mkdir(mode=0o700)
        relative = f"{_BANKS_DIR}/{uuid.uuid4().hex}.safetensors"
        proposed_bank = {**save_mini_connected_links(checkpoint.links, roles / relative), "path": relative}
        selected = _save_regional_overlays(roles, descriptor, checkpoint.links, checkpoint.decoder, policy, stopped)
        proposed = {**original, "selectedLinkBank": proposed_bank, "selectedRegions": selected,
                    **({"depthGrowth": depth_growth} if depth_growth is not None else {}),
                    **({"expertGrowth": expert_growth} if expert_growth is not None else {}),
                    **({"routerGrowth": router_growth} if router_growth is not None else {})}
        _validate_root(proposed, brain.brain_id)
        groups = [{"scope": "links", "path": relative, "planSha256": descriptor["sha256"],
            "owners": _owner_streams((("", checkpoint.links),), links)}]
        for scope, selection, (host, owners) in zip(cortex.region_ids, selected, hosts, strict=True):
            groups.append({"scope": scope, "path": selection["core"]["path"], "planSha256": _ISSUED[host.forest].plan_hash,
                           "owners": _owner_streams((("forest", host.forest), ("memory", host.memory.module_root)), owners)})
        lifetime.require_parent(verify_parameters=True)
        if cortex.learned_checksum() != new_sha:
            raise ValueError("Connected Mini Evaluation changed its private learned banks before staging")
        evaluation_sha = _write_json(folder / _EVALUATION, evaluation, policy)
        learner_sha = _write_json(folder / _LEARNER, learner, policy)
        prospective = _write_json(folder / _PROPOSED, proposed, policy)
        manifest = {"format": _EXPLICIT_FORMAT, "formatVersion": 1, "phase": _EXPLICIT_PHASE, "candidateId": identifier,
            "brainId": brain.brain_id, "operationId": lifetime.operation_id, "architectureSha256": descriptor["sha256"],
            "learnerSha256": learner_sha, "originalRootSha256": lifetime.root_sha256, "prospectiveRootSha256": prospective,
            "originalParameterSha256": lifetime.before, "candidateParameterSha256": new_sha, "evaluationSha256": evaluation_sha,
            "captureSha256": learner["prepared"]["manifestSha256"] if practice else learner["source_sha256"],
            "benchmarkSha256": evaluation["benchmark_sha256"],
            "developmentSha256": evaluation["development_sha256"], "files": _file_receipts(proposed),
            "ownerStreams": groups, "promotionAuthorized": False}
        if depth_growth is not None:
            manifest["depthAdditions"] = learner["depth_additions"]
        if expert_growth is not None:
            manifest["expertAdditions"] = learner["expert_additions"]
        if router_growth is not None:
            manifest["routerAdditions"] = learner["router_additions"]
        if practice:
            manifest["practiceManifestSha256"] = manifest["captureSha256"]
        if not practice:
            _verify_explicit_learner(learner, manifest, original)
        _check(stopped)
        artifact_sha = _write_json(folder / _MANIFEST, manifest, policy)
        return read_mini_connected_nap_candidate(mount.request.storage, brain.brain_id, identifier, artifact_sha, policy, cancelled=stopped)
