"""Original media dependency DATA/custody; no later compute issuer.

Only the real selected producer can prepare this family. It retains existing
module/owner identities and compact byte seals, NOT learned-weight copies or
the all-brain beforeimage. A later current-Parent operation must independently
own execution/rollback before using any of these original dependencies.
"""
from __future__ import annotations

import hashlib
from contextlib import ExitStack, contextmanager
import sys
import threading
import weakref

from .ultra_inherited_imagination_files import canonical, digest


_KEY, _ISSUED = object(), weakref.WeakSet()
_BOUND = weakref.WeakKeyDictionary()
_FIELDS = ("in_features", "out_features", "in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation",
    "groups", "output_padding", "image_size", "samples", "frames", "channels", "latent_size", "latent_samples",
    "rows", "dimensions", "max_tokens", "heads", "head_dim", "eps", "normalized_shape", "elementwise_affine")


def _tree_seal(value):
    from .ultra_inherited_binding import _leaf
    leaf = _leaf(value)
    if leaf is not None: return ["bytes", leaf[0], leaf[1].hex()]
    if type(value) is dict: return {key: _tree_seal(value[key]) for key in sorted(value)}
    if type(value) in (list, tuple): return [_tree_seal(part) for part in value]
    if value is None or type(value) in (bool, int, float, str): return value
    raise ValueError("original media dependency has an undeclared state leaf")


def _structure(module):
    values = {name: getattr(module, name) for name in _FIELDS if type(getattr(module, name, None)) in (int, float, bool, str, tuple, list)}
    return [type(module).__module__ + "." + type(module).__name__, values,
        [(name, id(child)) for name, child in module._modules.items() if child is not None]]


def _control_sha(owner):
    from array import array
    from .ultra_torch_cortex import UltraCorticalControlOwner, CORTICAL_ROLES, CONTROL_NAMES
    if (type(owner) is not UltraCorticalControlOwner or owner._closed or type(owner.width) is not int or owner.width < 1
            or type(owner.codes) is not dict or type(owner.remainders) is not dict
            or set(owner.codes) != set(CORTICAL_ROLES) or set(owner.remainders) != set(CORTICAL_ROLES)):
        raise ValueError("original media lost its actual cortical learned-control geometry")
    checksum = hashlib.sha256(canonical([owner.owner_id, owner.width]).encode())
    for field, code in ((owner.codes, "b"), (owner.remainders, "h")):
        for role in CORTICAL_ROLES:
            if type(field[role]) is not dict or set(field[role]) != set(CONTROL_NAMES):
                raise ValueError("original media control family changed its closed learned fields")
            for name in CONTROL_NAMES:
                value = field[role][name]
                if type(value) is not array or value.typecode != code or len(value) != owner.width:
                    raise ValueError("original media control storage changed before bounded raw read")
                data = memoryview(value).cast("B")
                for offset in range(0, len(data), 65536):
                    chunk = data[offset:offset + 65536]
                    if code == "h" and sys.byteorder != "little":
                        little = array("h"); little.frombytes(chunk); little.byteswap(); checksum.update(little.tobytes())
                    else: checksum.update(chunk)
    return checksum.hexdigest()


def _dependencies(brain, modality, companion, *, max_nodes=None):
    from . import modalities as m, connected_regions as c
    from .ultra_native_regional import UltraRegionalHeads
    roots, hubs, seen = [], [], set()
    def bounded():
        if max_nodes is not None and len(roots) + len(hubs) + len(seen) > max_nodes:
            raise ValueError("current media dependency inventory exceeded its original admitted family")
    def add(module, path):
        bounded(); roots.append((path, module))
    def regional(hub, name, path):
        value = getattr(hub, "ultra_regional", None)
        if value is None: return
        if type(value) is not UltraRegionalHeads: raise ValueError("original media has another feedback authority")
        for field in (name + "_spatial", name + "_salience", "sensory_prediction", "concept_feedback"):
            add(value.heads[field], path + ".regional." + field)
    def visit(hub, name, path, *, generate):
        key = (id(hub), name, generate)
        if key in seen: return
        bounded(); seen.add(key); hubs.append((path, hub))
        if type(hub) is c.ConnectedModalityHub:
            add(hub.connected_decoder.workspace_exchange, path + ".exchange")
            if generate: add(hub.selector, path + ".selector")
            value = getattr(hub, "ultra_regional", None)
            if value is not None:
                if type(value) is not UltraRegionalHeads: raise ValueError("original connected feedback changed authority")
                for field in ("sensory_prediction", "concept_feedback"):
                    add(value.heads[field], path + ".feedback." + field)
            for index, region in enumerate(hub.connected_decoder.regions):
                visit(region.modalities, name, path + ".r" + str(index), generate=generate)
                if generate and value is not None and index + 1 < len(hub.widths):
                    visit(region.modalities, name, path + ".r" + str(index), generate=False)
            return
        if type(hub) is not m.ModalityHub: raise ValueError("original media needs its actual same-brain hub")
        if generate:
            pack = getattr(hub, name)
            expected = {"image": m.TinyImageImagination, "audio": m.TinyAudioCodec, "video": m.TinyVideoImagination}[name]
            if type(pack) is not expected: raise ValueError("original media changed its selected native generator")
            fields = {"image": ("idea_projection", "encoder_projection", "denoiser", "quantizer", "decoder"),
                "audio": ("idea_projection", "encoder_projection", "token_generator", "quantizer_a", "quantizer_b", "decoder"),
                "video": ("idea_projection", "encoder_projection", "temporal", "spatial", "liquid_gate", "decoder")}[name]
            for field in fields: add(getattr(pack, field), path + "." + name + "." + field)
            hubs.append((path + "." + name, pack)); regional(hub, name, path)
        else:
            selected = "vision" if name == "image" and hub.config.vision_enabled else name
            pack = getattr(hub, selected)
            expected = {"vision": m.TinyVisionEncoder, "image": m.TinyImageImagination,
                "audio": m.TinyAudioCodec, "video": m.TinyVideoImagination}[selected]
            if type(pack) is not expected: raise ValueError("original feedback changed its actual native encoder")
            for field in (("features", "projection") if selected == "vision" else ("encoder", "encoder_projection")):
                add(getattr(pack, field), path + ".encode." + selected + "." + field)
            regional(hub, selected, path)
    for name in (modality, *(["audio"] if companion else [])):
        visit(brain.modalities, name, "modalities", generate=True)
    return roots, hubs


def _hub_structure(hub, modality, companion):
    structural = _structure(hub)
    structural[2] = []  # Only selected packs/feedback roots are dependencies.
    config = getattr(hub, "config", None)
    if config is not None:
        fields = {"idea_dim", "modality_channels"}
        for selected in (modality, *(["audio"] if companion else [])):
            fields.update({"image_size", "vision_enabled", "image_enabled"} if selected == "image" else
                {"audio_samples", "audio_enabled"} if selected == "audio" else {"image_size", "video_frames", "video_enabled"})
        structural[1] = {name: getattr(config, name) for name in sorted(fields)}
    return structural


class OriginalInheritedMediaFamily:
    def __init__(self, key, choice):
        if key is not _KEY: raise TypeError("media family needs its actual original selected producer")
        self.choice, self.root, self.source = choice, choice.root, choice.source
        self.thread, self.phase, self.lease = threading.get_ident(), "preparing", None
        self.busy = False
        self.modules = self.owners = self.controls = self.data = None
        self.selection = None
        self.reads = []  # Exact read/close obligations retained before any paged snapshot callback.
        _ISSUED.add(self)

    def _origin(self):
        from .ultra_inherited_imagination import _CHOICE_BINDINGS, _tensor_sha
        choice = self.choice
        choice.require()
        binding = _CHOICE_BINDINGS.get(choice)
        if (binding is None or binding.action is not choice.action or choice.source is not self.source or choice.root is not self.root
                or choice.generator is not binding.generator or threading.get_ident() != self.thread):
            raise ValueError("media family lost its real original cue/private generator issuer")
        for actual, expected, checksum in ((choice.cue, binding.cue, binding.cue_sha),
                (choice.generation_cue, binding.generation_cue, binding.generation_cue_sha),
                (choice.rng_state, binding.rng_state, binding.rng_sha)):
            expected.require(actual)
            if _tensor_sha(actual, expected) != checksum: raise ValueError("media family original cue/RNG bytes changed")
        return choice

    def prepare(self):
        if self.busy or self.phase != "preparing": raise RuntimeError("original media family cannot reenter or rebase")
        self.busy = True
        try: self._prepare()
        finally: self.busy = False

    def _prepare(self):
        from .ultra_torch import UltraTorchMatrixOwner
        from .ultra_paged_connections import release_snapshot_readers
        choice = self._origin()
        args = choice.action["arguments"]
        modality = args["modality"]
        companion = bool(modality == "video" and args.get("settings", {}).get("includeAudio", True)
            and self.source.config.audio_enabled and int(self.source.modality_training.get("audio", 0)) > 0)
        roots, hubs = _dependencies(self.source, modality, companion)
        # Original Choice's already-held bounded metadata workspace covers
        # this census; full per-node records are built only AFTER admission.
        count = sum(1 for _path, root in roots for _module in root.modules())
        with choice.snapshot.protocol_admission():
            if self.lease is None:
                self.lease = self.root._ultra_native_host.resources.hooks().acquire(
                    262144 + count * 8192 + sum(len(path) * 64 for path, _root in roots),
                    "original inherited selected media family metadata/hash window")
            self._origin()
            current_roots, current_hubs = _dependencies(self.source, modality, companion)
            if [(path, id(root)) for path, root in current_roots] != [(path, id(root)) for path, root in roots]:
                raise ValueError("media dependency roots changed during original admission")
            modules, owners = {}, {}
            for path, root in roots:
                for suffix, module in root.named_modules():
                    if any(name in module.__dict__ for name in ("forward", "generate", "encode", "_condition", "_evolve")):
                        raise ValueError("media dependency has an unreviewed instance producer override")
                    if any(value is not None for value in module._parameters.values()):
                        raise ValueError("media dependency cannot hide a floating learned model")
                    modules[id(module)] = (path + ("." + suffix if suffix else ""), module, _structure(module))
                    if type(module) is UltraTorchMatrixOwner: owners[id(module)] = module
            for path, hub in hubs:
                if any(name in hub.__dict__ for name in ("generate", "_generate", "generate_scaled", "encode", "_condition", "_evolve", "eval", "train")):
                    raise ValueError("original media hub/pack has an unreviewed producer/mode override")
                modules[id(hub)] = (path, hub, _hub_structure(hub, modality, companion))
            if not owners: raise ValueError("media dependency has no actual native learned authorities")
            domain = self.root._ultra_native_host.result.domain
            seals = []
            for owner in owners.values():
                # Snapshot byte values are shared or bounded real page reads.
                # They are hashed transiently and NEVER retained as weights.
                state = {}
                self.reads.append(state)
                state["matrix"] = owner.matrix.snapshot()
                state["bias"] = None if owner.bias_matrix is None else owner.bias_matrix.snapshot()
                state["scale"] = owner.scale
                seal = digest(_tree_seal(state))
                release_snapshot_readers(state); self.reads.pop()
                seals.append([list(domain.qualified_address(owner)), seal])
            controls = tuple(value for parent in domain.domains for value in parent.lifetime.cortical_owners)
            self.modules, self.owners, self.controls = tuple(modules.values()), tuple(owners.values()), controls
            scalar = {name: getattr(self.source.config, name) for name in ("idea_dim", "modality_channels", "image_size", "audio_samples", "video_frames")}
            scalar.update(modality=modality, companionAudio=companion,
                trainingSteps={name: int(self.source.modality_training.get(name, 0)) for name in (modality, *(["audio"] if companion else []))})
            self.data = {"format": "omni-ultra-original-media-family", "version": 1,
                "sourceBrainId": self.source.brain_id, "layout": scalar, "owners": seals,
                "modules": [[path, value[0], value[1]] for path, _module, value in self.modules],
                "controls": [list(domain.qualified_address(value)) for value in controls],
                "controlSeals": [[list(domain.qualified_address(value)), _control_sha(value)] for value in controls]}
            _BOUND[self] = (self.root, self.source, self.modules, self.owners, self.controls, digest(self.data))
            self.phase = "prepared"

    def _current_membership(self, source, selection):
        """Compatibility only; the CURRENT operation supplies mutation authority."""
        from .ultra_connected_transaction import UltraConnectedSourceSnapshot
        from .ultra_inherited_binding import require_ultra_selected_participant
        bound = _BOUND.get(self)
        if (self not in _ISSUED or bound is None or self.phase != "delegated" or self.selection is not selection
                or self.root is not bound[0] or self.source is not bound[1] or self.modules is not bound[2]
                or self.owners is not bound[3] or self.controls is not bound[4] or digest(self.data) != bound[5]
                or threading.get_ident() != self.thread or type(source) is not UltraConnectedSourceSnapshot
                or source.brain is not self.root or source.closed or source.state not in ("retained", "mutating")):
            raise ValueError("original media family has no same loaded CURRENT rollback owner")
        require_ultra_selected_participant(self.root, selection)
        if selection.original_source(self.root).brain is not self.source:
            raise ValueError("original media family changed its authenticated private child")
        source._require()
        if source.state == "mutating": source.participant(self.source).require(self.source)
        modality, companion = self.data["layout"]["modality"], self.data["layout"]["companionAudio"]
        # Bound the walk by the already-admitted ORIGINAL metadata inventory.
        # A new/replaced wider graph is not an opportunity to rebaseline it.
        roots, hubs = _dependencies(self.source, modality, companion, max_nodes=8 * len(self.modules) + 32)
        observed = {}
        for path, root in roots:
            for suffix, module in root.named_modules():
                if len(observed) > len(self.modules):
                    raise ValueError("current media added a dependency outside the original family")
                if any(name in module.__dict__ for name in ("forward", "generate", "encode", "_condition", "_evolve")):
                    raise ValueError("current media replaced its original native producer")
                observed[id(module)] = (path + ("." + suffix if suffix else ""), module, _structure(module))
        for path, hub in hubs:
            if any(name in hub.__dict__ for name in ("generate", "_generate", "generate_scaled", "encode", "_condition", "_evolve", "eval", "train")):
                raise ValueError("current media replaced its original hub producer")
            observed[id(hub)] = (path, hub, _hub_structure(hub, modality, companion))
        if tuple(observed.values()) != self.modules:
            raise ValueError("current media no longer uses the exact original selected operator/control family")
        domain = self.root._ultra_native_host.result.domain
        controls = tuple(value for parent in domain.domains for value in parent.lifetime.cortical_owners)
        if controls != self.controls or [list(domain.qualified_address(value)) for value in controls] != self.data["controls"]:
            raise ValueError("current media replaced an original cortical control authority")
        if "controlSeals" not in self.data:
            raise ValueError("original media DATA has no qualified original control-byte seal")
        if {name: int(self.source.modality_training.get(name, 0)) for name in self.data["layout"]["trainingSteps"]} != self.data["layout"]["trainingSteps"]:
            raise ValueError("the original pending media family changed after its original choice")

    @contextmanager
    def _current_read(self, source):
        if source.state == "retained":
            with source.protocol_admission(): yield
            return
        # The real CURRENT slow transaction permits a nested read, not a new
        # topology/learning grant. Fence only this bounded verification window;
        # the actual media invocation owns its live cortex/activity separately.
        from . import ultra_native_neural_state as neural
        from .ultra_native_brain_host import MODULE_NAMES
        roots, _ = neural._roots(tuple(getattr(self.root, name) for name in MODULE_NAMES))
        closure = neural._inspect(roots)
        with ExitStack() as held:
            for domain in source.domains: held.enter_context(domain.execution_read(kind="deferred-original-media-verification"))
            held.enter_context(neural._locked(closure)); held.enter_context(neural._fenced(closure))
            before = neural._signature(closure)
            yield
            if neural._signature(closure) != before:
                raise ValueError("current media source changed inside its actual verification admission")

    def require_current(self, source, selection):
        """Recheck ORIGINAL packed bytes under the actual CURRENT operation.

        No historical snapshot, old activity, old RAM ceiling or serialized
        signature is installed. A mismatch pauses only this pending effect.
        """
        from .ultra_paged_connections import release_snapshot_readers
        self._current_membership(source, selection)  # BEFORE the first resource callback/read.
        if self.busy or self.reads: raise RuntimeError("original media retains an unfinished verification/read cleanup")
        self.busy = True
        try:
            with self._current_read(source):
                self._current_membership(source, selection)
                domain = self.root._ultra_native_host.result.domain
                expected = self.data["owners"]
                if len(expected) != len(self.owners): raise ValueError("original media owner inventory changed")
                for owner, (address, checksum) in zip(self.owners, expected):
                    if getattr(owner, "_closed", True) or list(domain.qualified_address(owner)) != address:
                        raise ValueError("current media lost an original registered packed owner")
                    state = {}
                    self.reads.append(state)  # Exact cleanup owner BEFORE snapshot admission.
                    state["matrix"] = owner.matrix.snapshot()
                    self._current_membership(source, selection)
                    state["bias"] = None if owner.bias_matrix is None else owner.bias_matrix.snapshot()
                    state["scale"] = owner.scale
                    if digest(_tree_seal(state)) != checksum:
                        raise ValueError("normal learning changed this original pending media family; a fresh reviewed choice is required")
                    release_snapshot_readers(state); self.reads.pop()
                if [[list(domain.qualified_address(value)), _control_sha(value)] for value in self.controls] != self.data["controlSeals"]:
                    raise ValueError("normal learning changed this original pending media control family; a fresh reviewed choice is required")
                self._current_membership(source, selection)
        except BaseException as error:
            # The caller keeps the actual current operation and this family.
            # Cleanup may retry the SAME reads; it never adopts current bytes.
            error.retirement_owner = self
            raise
        finally: self.busy = False

    def retry_current_reads(self):
        from .ultra_paged_connections import release_snapshot_readers
        if self.busy or threading.get_ident() != self.thread:
            raise RuntimeError("original media verification cleanup cannot reenter compute/admission")
        while self.reads:
            release_snapshot_readers(self.reads[0]); self.reads.pop(0)

    def close(self):
        from .ultra_paged_connections import release_snapshot_readers
        if self.phase == "retired": return
        if self.busy or threading.get_ident() != self.thread:
            raise RuntimeError("original media family cannot retire/reenter its active preparation")
        if self.phase == "delegated": raise RuntimeError("the actual selected participant, not old Choice, owns this family")
        self.phase = "retiring"
        while self.reads:
            release_snapshot_readers(self.reads[0]); self.reads.pop(0)
        self.data = self.modules = self.owners = self.controls = None
        _BOUND.pop(self, None)
        if self.lease is not None: self.lease.release(); self.lease = None
        self.choice = self.root = self.source = None
        self.phase = "retired"

    def delegate_to(self, selection, intent, publication):
        from .ultra_inherited_binding import require_ultra_selected_participant
        from .ultra_inherited_imagination_publication import require_imagination_publication
        require_imagination_publication(publication, self.root, intent)
        require_ultra_selected_participant(self.root, selection)
        if self.phase == "delegated":
            if self.selection is not selection: raise ValueError("original media family acquired another participant")
            return
        bound = _BOUND.get(self)
        if (self not in _ISSUED or self.phase != "prepared" or self.busy or self.choice is not intent.choice
                or bound is None or (self.root, self.source, self.modules, self.owners, self.controls, digest(self.data)) != bound
                or digest(intent.choice.record) != intent.record["choiceSha256"]
                or intent.choice.record.get("generationFamily") != self.data):
            raise ValueError("original media family transfer changed its actual original producer/data")
        if selection.media_family is not None and selection.media_family is not self:
            raise ValueError("selected participant already retains another original media family")
        selection.media_family = self  # Strong owner before callback-free old-view detachment.
        self.selection, self.choice, self.phase = selection, None, "delegated"

    def close_delegated(self, selection):
        if self.phase == "retired": return
        from .ultra_inherited_binding import UltraInheritedSelectedParticipant, _PARTICIPANTS
        if (type(selection) is not UltraInheritedSelectedParticipant or selection not in _PARTICIPANTS
                or self.selection is not selection or not selection.delegation._closing_participants):
            raise RuntimeError("original media family cleanup has no actual closing participant lifetime")
        self.phase = "retiring"
        self.close()
        self.selection = None


def prepare_original_media_family(choice):
    value = getattr(choice, "media_family", None)
    if value is None:
        value = OriginalInheritedMediaFamily(_KEY, choice)
        choice.media_family = value  # Strong actual custody BEFORE first read/admission.
    if type(value) is not OriginalInheritedMediaFamily or value not in _ISSUED:
        raise TypeError("original media family has no genuine selected producer")
    if value.phase == "preparing": value.prepare()
    return value


__all__ = ["OriginalInheritedMediaFamily", "prepare_original_media_family"]
