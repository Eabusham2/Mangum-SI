"""Private fresh-activity reads and canonical clears for format-9 unlearning.

The native graph is the original owner's verified saved generation, reopened
with its own pager and no controller/application stores. No chat, training,
new tool authority or generated text is written by a private read.
"""
from contextlib import contextmanager
from threading import get_ident

import torch

from .acceleration import acceleration_scope
from .architecture_migration import preserve_runtime_rng
from .generation_invocation import current_generation_invocation
from .mini_connected_application import _ATTENTION, _SOURCE_FENCE
from .mini_connected_application_state import verify_mini_connected_source_exclusions
from .mini_connected_fresh_attention import start_mini_connected_fresh_attention
from .mini_connected_layout import validate_mini_connected_architecture
from .mini_connected_learning import _mounted_graph
from .mini_connected_nap_teacher import _OriginalNapBinding, _TeacherLifetime, _all_owner_seals, _open_teacher
from .mini_connected_sources import _MANIFEST, _check, _record
from .nap_sampling import _private_read
from .unlearning_fence import marker_for
from .unlearning_ledger import assert_native_selections_applied
from .unlearning_private import require_private_mini_weight_operation
from .working_attention_paging import WorkingAttentionCancelled


def _selected(brain, method, *, selecting=False, settled=False):
    fence = require_private_mini_weight_operation(brain, method)
    mount, hosts = _mounted_graph(brain)
    worker, storage = mount.request.worker, mount.request.storage
    worker._require_connected_mini_nap_quiet(brain.brain_id)
    if (brain.brain_id.startswith("sidechat-") or current_generation_invocation() is not None
            or brain.working_attention_pager.status()["livePages"]):
        raise ValueError("Connected Mini private unlearning needs its original quiet selected graph")
    mount.request.plan.require(storage)
    policy, engine = brain.resource_policy, brain.engine_path
    with (_record(engine, "brain.json", policy) as (root, digest),
          _record(engine / "mini-connected-sources", _MANIFEST, policy) as (descriptor, _)):
        architecture = validate_mini_connected_architecture(descriptor)
        marker = root.get(_SOURCE_FENCE)
        if (digest != mount.root_sha256 or root != mount.checkpoint.selected_root or "connectedExecution" in root
                or "applicationState" not in root or root["architectureSha256"] != architecture["sha256"]
                or architecture["graphId"] != brain.brain_id or marker != brain.unlearningSourceFence):
            raise ValueError("Connected Mini private unlearning lost its exact selected Root")
        if fence["state"] == "selecting":
            if (not selecting or settled or marker is None and (fence["revision"] != 1 or fence["selected"])
                    or marker is not None and marker["revision"] + 1 != fence["revision"]):
                raise PermissionError("Connected Mini private operation needs its actual source cleanup boundary")
        elif (fence["state"] not in ("committing", "complete") or not fence["hostClean"]
                or fence["chatConsent"] == "pending" or marker != marker_for(fence)
                or settled and (fence["state"] != "complete" or not fence["nativeClean"])):
            raise PermissionError("Connected Mini private operation waits for its actually applied source exclusions")
        # A selecting fence is cumulative; any older native exclusions must
        # already appear in both exact original owners. A committing fence
        # is usable for a private read only after its marker and proof exist.
        verify_mini_connected_source_exclusions(engine, root, fence["selected"], policy=policy)
        assert_native_selections_applied(brain.conversation, fence["selected"])
        return mount, hosts, root, digest, architecture, fence


def _regional_activity_is_clear(cortex, memory):
    members = tuple(memory.iter_memories())
    regions = cortex._require()
    if tuple(name for name, _ in members) != tuple(region.identity.region_id for region in regions):
        raise RuntimeError("Connected Mini private attention lost its original regional order")
    for (_, substrate), region in zip(members, regions, strict=True):
        buffers = (region.liquid_state, region.router.population.membrane, region.router.population.spike_count,
            region.router.synapses.pre_trace, region.router.synapses.post_trace)
        if (substrate.attention_legacy_raw_active or substrate.attention_active_neuron_ids
                or substrate.attention_recalled_assembly_ids or substrate.attention_eligible_synapse_ids
                or getattr(substrate, "_last_recall_paged_state", None) is not None
                or any(bool(torch.count_nonzero(value)) for value in buffers)):
            return False
    return not memory._joint_recall_audit


def require_mini_connected_cleared_context(brain, checksum):
    """Measure its actual current live and Root-selected Fresh Attention."""
    mount = brain._mini_connected_mount
    boundary = brain.fresh_attention_boundary
    if (type(boundary) is not dict or type(boundary.get("epoch")) is not int or boundary["epoch"] < 1
            or mount.checkpoint.selected_root.get(_ATTENTION) != boundary or boundary.get("parameterChecksum") != checksum
            or brain.current_context.get("freshAttentionEpoch") != boundary["epoch"]
            or any(type(brain.current_context.get(field)) is not int or brain.current_context[field] != 0
                   for field in ("tokenCount", "recentTokenCount", "sensorySlots"))
            or brain.recent_token_context or brain.working_memory or brain.workspace_items or brain.novelty_streak
            or brain.memory_lifecycle.afterimage_items or brain.memory_lifecycle.active_focus or brain._fresh_attention_paged_clear_pending
            or brain.paged_working_memory.count() or brain.working_attention_pager.status()["livePages"]
            or bool(torch.count_nonzero(brain.liquid_state))
            or not _regional_activity_is_clear(brain._mini_connected_cortex, brain.memory)):
        raise RuntimeError("Connected Mini private recall requires its actual committed fresh attention on this learned generation")


class _PrivateWeightLifetime(_TeacherLifetime):
    def __init__(self, brain, mount, hosts, operation_id, source, stopped, stage, fence):
        super().__init__(brain, mount, hosts, operation_id, source, stopped)
        self.stage, self.fence = stage, fence

    def require_parent(self, *, verify_parameters=False, stopping=True):
        if not self.live or self.thread != get_ident():
            raise RuntimeError("Connected Mini private weight read lost its issued writer")
        if stopping:
            _check(self.stopped)
        mount, hosts, _root, digest, descriptor, fence = _selected(self.brain, "weight_program", selecting=self.stage == "investigate")
        if (mount is not self.mount or len(hosts) != len(self.hosts)
                or any(a is not b for a, b in zip(hosts, self.hosts, strict=True))
                or digest != self.root_sha256 or descriptor["sha256"] != self.architecture_sha256 or fence != self.fence
                or verify_parameters and self.brain.parameter_checksum() != self.before):
            raise RuntimeError("Connected Mini private weight read lost its original unchanged learned source")
        if self.stage == "verify":
            require_mini_connected_cleared_context(self.brain, self.before)
        return descriptor


def _reset_private_weight_activity(lifetime, checksum):
    cortex, private, brain = lifetime.cortex, lifetime.checkpoint, lifetime.brain
    if (not isinstance(lifetime, _TeacherLifetime) or type(lifetime.work_identity) is not tuple
            or not lifetime.live or lifetime.thread != get_ident() or current_generation_invocation() is not None
            or private is lifetime.mount.checkpoint or private.decoder is brain.decoder
            or private.links is lifetime.mount.checkpoint.links or private.decoder.mini_memory is brain.memory
            or any(actual is original for actual, original in zip(cortex._hosts, lifetime.hosts, strict=True))):
        raise RuntimeError("Connected Mini private attention cannot borrow the original learned actor")
    memory = private.decoder.mini_memory
    working = lifetime.readout.working_attention_pager
    if working is brain.working_attention_pager or working.status()["livePages"]:
        raise RuntimeError("Connected Mini private weight read cannot borrow prior working pages")
    with torch.no_grad():
        for (scope, substrate), region in zip(memory.iter_memories(), cortex._require(), strict=True):
            _check(lifetime.stopped)
            if scope != region.identity.region_id or substrate.attention_epoch >= (1 << 53) - 1:
                raise ValueError("Connected Mini private weight read has another regional activity owner")
            substrate.release_paged_recall_scratch()
            substrate.clear_attention_activity(substrate.attention_epoch + 1)
            region.router.reset_activity()
            region.liquid_state.zero_()
        memory._joint_recall_audit = {}
    if not _regional_activity_is_clear(cortex, memory) or cortex.learned_checksum() != checksum:
        raise RuntimeError("Connected Mini private freshness changed learned coefficients or retained previous activity")


@contextmanager
def _private_fresh_graph(lifetime, architecture):
    failure = None
    try:
        _open_teacher(lifetime, architecture, role="unlearning-read")
        _reset_private_weight_activity(lifetime, lifetime.before)
        yield lifetime.readout
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            lifetime.close()
        except BaseException as cleanup:
            if failure is not None:
                cleanup.operation_error = failure
            raise


def _decode(lifetime, readout, request, prompt):
    decoder, cortex, stopped = readout.decoder, lifetime.cortex, lifetime.stopped
    tokenizer, policy, working = readout.tokenizer, readout.resource_policy, readout.working_attention_pager
    if (request.prompt_tokens > decoder.config.max_seq_len or request.max_tokens > ((1 << 53) - 1) // 128):
        raise ValueError("Connected Mini private weight prompt or response exceeds its admitted native extent")
    with (policy.reserve_ram(65536 + (request.prompt_tokens + request.max_tokens) * 96,
              "Connected Mini private weight input and response"),
          preserve_runtime_rng(readout.device), acceleration_scope(False), _private_read(readout), working.activate(stopped)):
        tokens = [tokenizer.bos_id, tokenizer.human_id, *tokenizer.encode(prompt), tokenizer.brain_id]
        if len(tokens) != request.prompt_tokens:
            raise ValueError("Connected Mini private weight input lost its actual native token extent")
        ids = torch.tensor([tokens], dtype=torch.long, device=readout.device)
        memory = decoder.mini_memory
        cue = memory.vector_for_text(prompt)
        recalled, hits = memory.recall_vector(cue, workspace_slots=readout.config.working_memory_slots,
            record_activity=False, cancelled=stopped)
        del hits
        idea = torch.tanh(cortex.memory_bridge(cue.reshape(1, -1)))
        state = torch.cat(tuple(region.liquid_state for region in cortex._require()), -1)
        _state, controls = cortex.liquid(idea, state=state, elapsed=1.)
        routed, _metrics = cortex.router.route(idea, learn=False,
            steps=max(2, int(round(float(controls["ponder_scale"].mean())))),
            threshold_offset=float(controls["threshold_offset"].mean()))
        bias = cortex.idea_adapter(.65 * routed + .35 * torch.tanh(cortex.memory_bridge(recalled.reshape(1, -1))))
        _check(stopped)
        generated, _ = decoder.generate(ids, memory_bias=bias, max_new_tokens=request.max_tokens,
            temperature=0., top_k=decoder.config.top_k, noise=0., seed=int(request.input_sha256[:16], 16) & 0x7FFFFFFF,
            printable_only=True, cancelled=stopped, use_cache=True)
        _check(stopped)
        if (decoder.last_generation_stop_reason not in ("learned-boundary", "token-budget")
                or type(generated) is not torch.Tensor or generated.dtype != torch.long or generated.ndim != 2
                or generated.shape[0] != 1 or not len(tokens) <= generated.shape[1] <= len(tokens) + request.max_tokens
                or not torch.equal(generated[:, :len(tokens)], ids)):
            raise RuntimeError("Connected Mini private decoder did not return its exact bounded native result")
        return tokenizer.decode(generated[0, len(tokens):].tolist())


def sample_mini_connected_private_weights(brain, request, stage, *, cancelled):
    if (stage not in ("investigate", "verify") or request.brain_id != brain.brain_id or request.turn_id
            or len(request.messages) != 1 or request.messages[0][0] != "user" or request.media or request.stop_sequences
            or request.temperature != 0.):
        raise ValueError("Connected Mini private weight read accepts only its explicit native text task")
    mount, hosts, _root, digest, descriptor, fence = _selected(brain, "weight_program", selecting=stage == "investigate")
    before = brain.parameter_checksum()
    original_seals = _all_owner_seals(mount.checkpoint, brain._mini_connected_cortex)
    lifetime = _PrivateWeightLifetime(brain, mount, hosts, request.request_id,
        _OriginalNapBinding(digest, before, descriptor["sha256"]), cancelled, stage, fence)
    try:
        with _private_fresh_graph(lifetime, lifetime.require_parent(verify_parameters=True)) as readout:
            private_seals = _all_owner_seals(lifetime.checkpoint, lifetime.cortex)
            output = _decode(lifetime, readout, request, request.messages[0][1])
            if (lifetime.cortex.learned_checksum() != before or _all_owner_seals(lifetime.checkpoint, lifetime.cortex) != private_seals
                    or readout.working_attention_pager.status()["livePages"]):
                raise RuntimeError("Connected Mini private weight read changed learned owners or did not release its working pages")
            lifetime.require_parent(verify_parameters=True)
    except WorkingAttentionCancelled as error:
        if cancelled() and getattr(error, "retirement_owner", None) is None:
            raise InterruptedError("Connected Mini private weight read stopped at an owned working boundary") from error
        raise
    observed, _, _, after_root, _, after_fence = _selected(brain, "weight_program", selecting=stage == "investigate")
    if (observed is not mount or after_root != digest or after_fence != fence or brain.parameter_checksum() != before
            or _all_owner_seals(mount.checkpoint, brain._mini_connected_cortex) != original_seals):
        raise RuntimeError("Connected Mini private weight read changed its original loaded owner")
    _check(cancelled)
    return output


def clear_mini_connected_private_weight_context(brain, request_id, *, cancelled):
    mount, _, _root, digest, _, fence = _selected(brain, "weight_clear_context", settled=True)
    before = brain.parameter_checksum()
    _check(cancelled)
    result = start_mini_connected_fresh_attention(mount.request.worker, brain, request_id, digest, cancelled)
    observed, _, root, after_digest, _, after_fence = _selected(brain, "weight_clear_context", settled=True)
    if (observed is not mount or after_fence != fence or root.get(_ATTENTION) != result.get("boundary")
            or after_digest != result.get("connectedMiniSelectedRootSha256")):
        raise RuntimeError("Connected Mini private attention could not verify its actual selected cleared Root")
    require_mini_connected_cleared_context(brain, before)
    return result
