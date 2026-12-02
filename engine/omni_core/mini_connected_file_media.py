"""Native file-media trials and one verified still-image lesson."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from hashlib import sha256
import math
from pathlib import Path
import stat
import threading
from types import MappingProxyType

import torch
from torch.nn import functional as F

from .image_contrastive import image_assembly_identity, require_image_source, verified_image_source
from .mini_connected_file_lifecycle import RECORD_IMPORTANCE, record_lifecycle_admission, settle_file_media_lifecycle
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_learning import _mounted_graph
from .mini_dialogue_learning import _stage_gradients
from .mini_native_linear import _LEARNING, mini_training_binding
from .mini_paged_owner import mini_group_update


_TRIAL = ContextVar("mini_connected_file_media", default=None)
_FORMAT = "omni-mini-connected-file-image"
_KIND = "connected-mini-file-image-ingestion"


@contextmanager
def _file_media_trial(brain, hosts, links, seed, kind):
    from .mini_connected_links import _BANKS, _require_link_bank_graph
    from .mini_native_modalities import mini_modality_owners

    if (kind not in ("image", "audio", "video") or _TRIAL.get() is not None or _LEARNING.get() is not None
            or not torch.is_grad_enabled()):
        raise RuntimeError("Connected Mini file media needs an unnested native objective")
    families = ("image", "vision") if kind == "image" else (kind,)
    prefixes = tuple(f"modalities.{family}." for family in families)
    issued = _BANKS[links]
    hub = brain.modalities
    if (hub is not brain.decoder.modalities or hub.connected_decoder is not brain.decoder or hub.selector is not links.modality_route
            or brain.decoder.workspace_exchange is not links.workspace_exchange):
        raise RuntimeError("Connected Mini file media lost its original joined route")
    with issued.pager._lock:
        link_owners = _require_link_bank_graph(links, issued)
    modality_owners = {view.owner for view in links.modality_views()}
    groups = [(issued.pager, tuple(owner for owner in link_owners if owner in modality_owners
                                  or owner._name.startswith("decoder.workspace_exchange.")))]
    generators, learned = {}, []
    for region, host in zip(brain.decoder.regions, hosts, strict=True):
        original = host.forest.modalities
        if region.modalities is not original or not all(getattr(region.config, family + "_enabled") for family in families):
            raise ValueError("Connected Mini file media requires each original enabled codec")
        owners = tuple(owner for owner in mini_modality_owners(original)
                       if owner._name == "modalities.imagination_selector" or owner._name.startswith(prefixes))
        groups.append((host.memory.pager, owners))
        learned.append(tuple(owner for owner in owners if owner._name.startswith(prefixes)))
        private = sha256(seed + b"\0" + region.identity.region_id.encode("ascii")).digest()
        generators[getattr(original, kind)] = torch.Generator(device="cpu").manual_seed(int.from_bytes(private[:8], "little"))
    transactions = {}
    with ExitStack() as groups_owned:
        for pager, owners in groups:
            if (pager.shared_resource_policy is not brain.resource_policy or not owners
                    or any(owner in transactions for owner in owners)):
                raise RuntimeError("Connected Mini file media cannot borrow foreign factor owners")
            updates = groups_owned.enter_context(mini_group_update(pager, tuple((owner, owner.revision) for owner in owners)))
            transactions.update(zip(owners, updates, strict=True))
        with ExitStack() as scratch:
            frame = (MappingProxyType(transactions), scratch, threading.get_ident())
            learning = _LEARNING.set(frame)
            media = _TRIAL.set((frame, MappingProxyType(generators), kind))
            try:
                yield tuple(transactions.values()), tuple(learned)
            finally:
                _TRIAL.reset(media)
                _LEARNING.reset(learning)


def joined_mini_media_random(component, reference, *, integer_high=None):
    trial = _TRIAL.get()
    if trial is None:
        return NotImplemented
    frame, generators, kind = trial
    generator = generators.get(component)
    projection = component.encoder_projection
    binding = mini_training_binding(projection)
    if (generator is None or _LEARNING.get() is not frame or threading.get_ident() != frame[2] or binding is None
            or type(reference) is not torch.Tensor or reference.device.type != "cpu" or reference.dtype is not torch.float32
            or not reference.ndim or integer_high is not None and (type(integer_high) is not int or integer_high < 1)):
        raise RuntimeError(f"Connected Mini {kind} draws need the exact original codec and source-window trial")
    size = reference.numel() if integer_high is None else reference.shape[0]
    binding[1].enter_context(projection._pager.shared_resource_policy.reserve_ram(4096 + size * 8, f"Connected Mini private {kind} randomness"))
    if integer_high is None:
        return torch.randn(tuple(reference.shape), device="cpu", dtype=reference.dtype, generator=generator)
    return torch.randint(0, integer_high, (size,), device="cpu", generator=generator)


def _codec_digests(owners):
    return tuple(tuple(owner._publication.digests for owner in local) for local in owners)


@contextmanager
def _file_media_saved_activations(working, kind, *, _relay_nested=False):
    if working.scratch_budget_bytes != 0:
        with working.saved_activation_hooks():
            yield
        return

    from .working_attention_paging import current_working_attention_pager

    if current_working_attention_pager() is not working or working.compute_device.type != "cpu":
        raise RuntimeError(f"Connected Mini resident {kind} activity needs its original active CPU pager")
    budget = working.device_tile_budget_bytes
    overhead = working.status()["pageMetadataEstimatePerTensorPageBytes"]
    saved, charged = [], 0
    with ExitStack() as escrow:
        def pack(tensor):
            nonlocal charged
            working.check_cancelled()
            if tensor.device.type != "cpu" or tensor.layout is not torch.strided:
                raise ValueError(f"Connected Mini resident {kind} activity requires strided CPU tensors")
            size = tensor.numel() * tensor.element_size()
            amount = size + overhead
            if charged + amount > budget:
                working._pause(f"Connected Mini resident {kind} activity exceeds its selected CPU compute reservation",
                    requiredResidentActivationBytes=charged + amount, selectedOperationTileBytes=budget)
            # The context-page floor prices retained KV, not this bounded
            # backward graph. Keep an actual RAM hold from before each copy
            # until both its autograd use and our ownership have unwound.
            escrow.enter_context(working.resource_policy.reserve_ram(amount, f"Connected Mini resident {kind} activation"))
            snapshot = tensor.detach().clone(memory_format=torch.contiguous_format)
            slot = len(saved)
            try:
                if snapshot.untyped_storage().nbytes() != size:
                    raise RuntimeError(f"Connected Mini saved a different resident {kind} activation extent")
                saved.append(snapshot)
            finally:
                del snapshot  # A failing pack traceback may outlive this scope.
            charged += amount
            with working._state_lock:
                key = f"peakConnected{kind.title()}ResidentActivationBytes"
                working._metrics[key] = max(working._metrics.get(key, 0), charged)
            return slot

        def unpack(slot):
            working.check_cancelled()
            if type(slot) is not int or not 0 <= slot < len(saved):
                raise RuntimeError(f"Connected Mini {kind} activation outlived its original backward scope")
            return saved[slot]

        try:
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                yield (pack, unpack) if _relay_nested else None
        finally:
            # Autograd holds only slot numbers. Drop all owned storage even
            # when a failed graph itself remains reachable in a traceback.
            saved.clear()


def _image_saved_activations(working):
    return _file_media_saved_activations(working, "image")


def _learn_image_step(brain, mount, hosts, target, idea, seed, boundary):
    from .modalities import IMAGINATION_MODALITIES

    hub, working = brain.modalities, brain.working_attention_pager
    rate, clip = float(brain.config.learning_rate), float(brain.config.grad_clip)
    if not all(math.isfinite(value) and value > 0 for value in (rate, clip)):
        raise ValueError("Connected Mini image needs a finite native learning rate and clip")
    with torch.inference_mode(False), torch.enable_grad(), _file_media_trial(brain, hosts, mount.checkpoint.links, seed, "image") as (updates, owners):
        before = _codec_digests(owners)
        with working.activate(), _image_saved_activations(working):
            # The stock image-record objective: original codec loss, image
            # and vision cue alignment, and the actual imagination selector.
            image = hub.image(target, idea)
            vision = hub.vision(target)
            normalized = F.normalize(idea, dim=-1)
            embedding = F.normalize(image["embedding"] + vision, dim=-1)
            route = torch.full((1,), IMAGINATION_MODALITIES.index("image"), dtype=torch.long, device="cpu")
            loss = image["loss"] + .2 * (1 - F.cosine_similarity(image["embedding"], normalized).mean()) \
                + .2 * (1 - F.cosine_similarity(vision, normalized).mean()) \
                + .08 * F.cross_entropy(hub.imagination_logits(embedding.detach()), route)
            measured = float(loss.detach())
            if not math.isfinite(measured) or measured <= 0:
                raise RuntimeError("Connected Mini image objective produced an invalid loss")
            loss.backward()
        boundary()
        _stage_gradients(updates, rate, clip)
        boundary()
    boundary()
    if any(prior == current for prior, current in zip(before, _codec_digests(owners), strict=True)):
        raise RuntimeError("Connected Mini image did not change each original codec's learned factors")
    return measured, embedding.detach().contiguous()


@torch.no_grad()
def _learn_sensory(brain, hosts, embedding, fingerprint, source_name, boundary):
    result, admitted = [], []
    for region, host, part in zip(brain.decoder.regions, hosts, embedding.split(brain.decoder.widths, -1), strict=True):
        boundary()
        vector = region.memory_bridge.transpose_projection(part)[0]
        if not bool(torch.isfinite(vector).all()) or float(vector.norm()) <= 1e-8:
            raise ValueError("Connected Mini image produced no original regional sensory signal")
        cue = F.normalize(vector, dim=0)
        with host.memory.learning():
            window = host.memory.learn_vector(cue, fingerprint=f"{fingerprint}:window:1", kind="image",
                source="media", source_label=source_name, importance=.72)
            boundary()
            record = host.memory.learn_vector(cue, fingerprint=f"{fingerprint}:record", kind="image",
                source="media", source_label=source_name, child_ids=[window["assembly_id"]], importance=RECORD_IMPORTANCE)
            boundary()
        identity = region.identity.region_id
        effect = record_lifecycle_admission(region, record)
        admitted.append(effect)
        result.append({"regionId": identity, "windowAssemblyId": identity + "/" + str(window["assembly_id"]),
                       "wholeRecordAssemblyId": effect["assembly_id"]})
    return result, tuple(admitted)


def _response(brain, mount, trace_id, content, source_bytes, receipt, *, retry):
    regions = receipt["regions"]
    coverage = {"discoveredFiles": 1, "completedFiles": 1, "processedFiles": 1, "rejectedFiles": 0,
                "discoveredRecords": 1, "processedRecords": 1, "rejectedRecords": 0, "processedBytes": source_bytes,
                "errorCount": 0, "errors": [], "complete": True}
    media = {"unit": "images", "windowSize": 1, "windows": 1, "discoveredUnits": 1, "processedUnits": 1,
             "tailUnits": 0, "sensoryAssemblies": 2 * len(regions), "complete": True}
    modality = {"records": 1, "trainedRecords": 1, "failedRecords": 0, **media}
    return {"format": _FORMAT, "formatVersion": 1, "brainId": brain.brain_id, "committed": True,
            **({"parserAlias": receipt["parserAlias"]} if "parserAlias" in receipt else {}),
            "transactionKey": receipt["transactionKey"], "idempotentCompletion": retry, "duplicate": retry,
            "selectedRootSha256": mount.root_sha256, "modalityLoss": receipt["loss"],
            "source": {"id": trace_id, "kind": "image", "policy": "encode", "content_hash": content, "modality_trained": True,
                       "parameter_update_steps": 1, "parameter_checksum_changed": True, "coverage": coverage,
                       "media_coverage": {**modality, "byModality": {"image": modality}}},
            "coverage": coverage, "mediaCoverage": media, "regionalAssemblies": regions}


def _completed_image(brain, trace_id, content, name_sha, transaction, parser_alias=None):
    trace = brain.conversation.payload_by_id("trace", trace_id)
    if trace is None:
        return None
    receipt = trace.get("imageIngestion")
    if (trace.get("kind") != _KIND or type(receipt) is not dict or
            set(receipt) != {"transactionKey", "contentSha256", "sourceNameSha256", "loss", "regions",
                             *(("parserAlias",) if parser_alias is not None else ())}
            or receipt.get("parserAlias") != parser_alias
            or (receipt["transactionKey"], receipt["contentSha256"], receipt["sourceNameSha256"]) != (transaction, content, name_sha)
            or type(receipt["loss"]) is not float or not math.isfinite(receipt["loss"]) or receipt["loss"] <= 0
            or type(receipt["regions"]) is not list or len(receipt["regions"]) != len(brain.decoder.regions)):
        raise ValueError("Connected Mini image transaction conflicts with its original completed source")
    for region, row in zip(brain.decoder.regions, receipt["regions"], strict=True):
        if (type(row) is not dict or set(row) != {"regionId", "windowAssemblyId", "wholeRecordAssemblyId"}
                or row["regionId"] != region.identity.region_id or row["windowAssemblyId"] == row["wholeRecordAssemblyId"]):
            raise ValueError("Connected Mini image completion lost its exact regional bindings")
        for key, suffix in (("windowAssemblyId", "window:1"), ("wholeRecordAssemblyId", "record")):
            expected = row["regionId"] + "/" + image_assembly_identity(content, suffix)
            if row[key] != expected:
                raise ValueError("Connected Mini image completion lost its original source-bound regional assembly")
            with brain.memory._owned_chat_assembly(row[key]) as (owner, assembly):
                expected_children = [] if suffix == "window:1" else [image_assembly_identity(content, "window:1")]
                if (owner != row["regionId"] or assembly.get("kind") != "image" or assembly.get("source") != "media"
                        or assembly.get("child_assembly_ids") != expected_children):
                    raise ValueError("Connected Mini image completion cannot borrow another sensory record")
    return receipt


def ingest_mini_connected_image(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None,
                                _batch_publish=None, parser_alias=None):
    """Learn one still file and select one Root. Never touch the sealed parents."""
    from PIL import Image
    from .brain import _iso_now
    from .unlearning_fence import reject_source

    mount, hosts = _mounted_graph(brain)
    if (worker is not mount.request.worker or not is_mini_connected_digest(content_sha256) or not is_mini_connected_digest(transaction_key)
            or type(source_name) is not str or not 0 < len(source_name.encode("utf-8")) <= 1024
            or source_name != source_name.strip() or "\0" in source_name or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini image needs its exact owner, local source identity and transaction key")
    local = Path(path)
    if parser_alias is not None:
        from .mini_connected_file_text import checked_mini_connected_parser_alias
        parser_alias = checked_mini_connected_parser_alias(parser_alias, "image")
        if local.name != source_name:
            raise ValueError("Connected Mini image alias requires its original name")
    if not local.is_absolute() or local.resolve(strict=True) != local or not stat.S_ISREG(local.lstat().st_mode):
        raise ValueError("Connected Mini image requires its original unlinked local source file")
    trace_id = sha256((brain.brain_id + "\0" + transaction_key + "\0still-image-v1").encode()).hexdigest()
    mount.require_checkpoint_authority(worker, brain, trace_id)
    reject_source(brain, hashes=(content_sha256,), logical_ids=("trace:" + trace_id,))
    label = sha256(source_name.encode()).hexdigest()

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def safe_boundary():
        if stopped():
            raise InterruptedError("Connected Mini image learning stopped before Root publication")
        brain._check_neural_learning_boundary("connected-mini-image-source")

    source = verified_image_source(local, content_sha256, brain.resource_policy, safe_boundary)

    def boundary():
        safe_boundary()
        require_image_source(source)

    def checkpoint_cancelled():
        if stopped():
            return True
        require_image_source(source)
        reject_source(brain, hashes=(content_sha256,), logical_ids=("trace:" + trace_id,))
        return False

    prior = _completed_image(brain, trace_id, content_sha256, label, transaction_key, parser_alias)
    if prior is not None:
        boundary()
        return _response(brain, mount, trace_id, content_sha256, source["stamp"][2], prior, retry=True)

    with brain.resource_policy.reserve_ram(2 * 1024 * 1024 + 65536, "Connected Mini still image header"):
        with Image.open(local) as header:
            if getattr(header, "is_animated", False) or not 0 < header.width * header.height < (1 << 48):
                raise ValueError("Connected Mini file learning currently requires one still image")
            pixels = header.width * header.height
    side = int(brain.config.image_size)
    with brain.resource_policy.reserve_ram(65536 + 16 * pixels + 128 * side * side, "Connected Mini observed still-image pixels"):
        target = brain._decode_image(str(local))
        boundary()
        with torch.no_grad():
            idea = brain._media_idea(source_name).contiguous()
        try:
            seed = sha256((trace_id + content_sha256).encode("ascii")).digest()
            loss, embedding = _learn_image_step(brain, mount, hosts, target, idea, seed, boundary)
            regions, admitted = _learn_sensory(brain, hosts, embedding, content_sha256, source_name, boundary)
            settle_file_media_lifecycle(brain, admitted, loss, kind="image", cancelled=checkpoint_cancelled)
            receipt = {"transactionKey": transaction_key, "contentSha256": content_sha256,
                       "sourceNameSha256": label, "loss": loss, "regions": regions}
            if parser_alias is not None:
                receipt["parserAlias"] = parser_alias
            brain.conversation.append("trace", [{"id": trace_id, "kind": _KIND, "created_at": _iso_now(),
                "attention_epoch": brain._attention_epoch(), "imageIngestion": receipt}])
            boundary()
            (_batch_publish or mount.commit_checkpoint)(worker, brain, trace_id, cancelled=checkpoint_cancelled)
        except BaseException:
            mount.retiring = True  # A privately changed region is not warm retry authority.
            raise
    return _response(brain, mount, trace_id, content_sha256, source["stamp"][2], receipt, retry=False)
