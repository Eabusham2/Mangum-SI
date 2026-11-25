#!/usr/bin/env python3
"""OmniCortex JSON-RPC 2.0 stdio worker.

Stdout is protocol-only.  Diagnostics and tracebacks go to stderr so Electron
can safely parse one JSON response/notification per line.
"""

import base64
import binascii
import copy
import hashlib
import importlib.util
import json
import os
import re
import platform
import signal
import shutil
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, CancelledError as FutureCancelledError
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple


WORKER_DIR = Path(__file__).resolve().parent
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

# The packaged executable hosts the small stdlib-only OS adapter without
# importing/allocating the neural runtime. It has its own two-phase protocol.
if __name__ == "__main__" and sys.argv[1:] == ["--process-memory-helper"]:
    from process_memory_helper import main as process_memory_main
    raise SystemExit(process_memory_main())

if __name__ == "__main__" and sys.argv[1:] == ["--managed-memory-inventory"]:
    from managed_memory_inventory import main as managed_inventory_main
    raise SystemExit(managed_inventory_main())

_PERSISTENT_CACHE_BOOTSTRAP = None
if __name__ == "__main__":
    from cache_auth_bootstrap import capture_owned_cache_auth_bootstrap
    _PERSISTENT_CACHE_BOOTSTRAP = capture_owned_cache_auth_bootstrap()

from accelerator_bootstrap import configure_accelerator_backend
_ACCELERATOR_BOOTSTRAP = configure_accelerator_backend()

import torch
# Install before importing omni_core (whose package initializer imports the
# neural classes). This records only the first actual public shader compile;
# it performs no shader/device work and changes no math/environment setting.
if __name__ == "__main__" and str(os.environ.get("OMNI_WORKER_ROLE", "neural")).strip().lower() == "neural":
    _metal_mode_path = WORKER_DIR / "omni_core" / "metal_compile_mode.py"
    if _metal_mode_path.is_file():
        _metal_mode_spec = importlib.util.spec_from_file_location("_omni_owned_metal_compile_bootstrap", _metal_mode_path)
        _metal_mode_module = importlib.util.module_from_spec(_metal_mode_spec)
        sys.modules[_metal_mode_spec.name] = _metal_mode_module
        _metal_mode_spec.loader.exec_module(_metal_mode_module)
        _metal_mode_module.install_owned_metal_compile_recorder(torch, worker_role="neural")
from omni_core.ultra_app_activity import native_activity_call, native_activity_scope
from worker_transport import ProtocolLineReader, serve_worker_stdio
from worker_lifecycle import WorkerLifecycle
from worker_mcp_sampling import WorkerMcpSampling, MCP_SAMPLING_CONTROLS
from worker_app_observation import WorkerAppObservation
from worker_live_sensory import WorkerLiveSensory, LiveSensoryIntegrationFailed
from worker_exact_memory_context import WorkerExactMemoryContext
from live_context_telemetry import LiveContextTelemetry
from exact_memory_context_queue import EXACT_MEMORY_CONTROLS
from live_sensory_queue import LIVE_SENSORY_CONTROL, capture_permission_hash
from worker_sparse_transfer import WorkerSparseTransfer, SPARSE_READ_METHODS
from worker_device_reporting import start_worker_device_reporting
from spontaneous_output import SpontaneousOutputLeases

from omni_core import AdaptiveBrain, OmniConfig, __version__
from omni_core.acceleration import acceleration_enabled, acceleration_scope
from omni_core.brain import ChatGenerationCancelled, is_allocator_oom_error
from omni_core.brain_lease import BrainLeaseBusy, BrainOwnerLease
from omni_core.modalities import ModalityGenerationCancelled, ModalityHub
from omni_core.media_planning import MediaResourcePause, inline_media_data_url
from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.evolution import NeuralEvolutionManager
from omni_core.offload import (
    NeuralStateResourcePause,
    copy_mutable_state_snapshot,
)
from omni_core.persistence import (
    EventLog,
    atomic_write_json,
    copy_substrate_snapshot,
    read_json,
)
from omni_core.substrate_inspection import query_persisted_substrate
from omni_core.text_spool import DatasetResourcePause, require_parser_resources
from omni_core.isolated_module_snapshot import IsolatedModuleSnapshot
from omni_core.slow_state_snapshot import admit_snapshot_metadata
from omni_core.whole_path_scheduler import owned_request_path
from omni_core.outer_learning_pipeline import learning_pipeline, learning_phase
from omni_core.trusted_backend_extensions import (
    bind_trusted_backend_brain,
    run_trusted_backend_request,
)
from video_runtime import (
    VideoRuntimeConfigurationCancelled,
)
from codec_gateway import CodecOwner, CodecRuntimeGateway, CodecRuntimeCancelled


PROTOCOL_VERSION = 1
INLINE_GENERATION_TTL_SECONDS = 5 * 60
PREVIEW_CACHE_DIRECTORY = ".preview-cache"
BACKGROUND_IDLE_RETRY_SECONDS = 15 * 60
BACKGROUND_IDLE_MAX_SUBSTRATE_ENTITIES = 50_000
BACKGROUND_IDLE_MAX_SUBSTRATE_SHARDS = 128
BACKGROUND_IDLE_MAX_DENSE_CHECKPOINT_BYTES = 64 * 1024 * 1024
BACKGROUND_IDLE_MAX_METADATA_BYTES = 16 * 1024 * 1024
_STDOUT_LOCK = threading.Lock()

# ``AdaptiveBrain.create`` is idempotent: when a checkpoint already exists it
# loads that persisted config instead of applying the supplied config.  The
# public Build boundary must therefore authenticate both sides of that handoff
# or an old/custom snake-case checkpoint could replace the versioned profile.
_BUILD_CONFIG_IDENTITY_FIELDS = (
    "seed",
    "vocab_size",
    "max_seq_len",
    "d_model",
    "n_heads",
    "n_layers",
    "d_ff",
    "dropout",
    "idea_dim",
    "vsa_dim",
    "router_neurons",
    "hardware_tier",
    "origin_kind",
    "ternary_weights",
    "spiking_dynamics",
    "stdp_plasticity",
    "liquid_dynamics",
    "liquid_mode",
    "liquid_steps",
    "vector_symbolic_memory",
    "working_memory_slots",
    "image_size",
    "audio_samples",
    "video_frames",
    "modality_channels",
    "vision_enabled",
    "image_enabled",
    "audio_enabled",
    "video_enabled",
)


def _preview_extension(mime_type: str) -> str:
    return {
        "image/png": ".png",
        "image/apng": ".apng",
        "audio/wav": ".wav",
        "video/mp4": ".mp4",
    }.get(str(mime_type).lower(), ".media")


def _write_content_addressed_preview(
    directory: Path,
    mime_type: str,
    payload: bytes,
) -> Tuple[str, Path]:
    """Synchronously persist one immutable preview before publishing it.

    The synchronous write is intentional transport backpressure: the decoder
    cannot enqueue another revision while this one is being committed. The
    renderer receives only a main-process lease URL, never this filesystem
    path or the potentially large JSON/base64 payload.
    """

    from omni_core.media_streaming_codec import EncodedMediaFile
    if isinstance(payload, EncodedMediaFile):
        directory.mkdir(parents=True, exist_ok=True)
        artifact = directory / (payload.sha256 + _preview_extension(mime_type))
        payload.copy_to(artifact)
        return payload.sha256, artifact.resolve()
    digest = hashlib.sha256(payload).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / (digest + _preview_extension(mime_type))
    if artifact.is_file():
        if artifact.stat().st_size != len(payload):
            raise RuntimeError("content-addressed preview collision")
        return digest, artifact.resolve()
    temporary = directory / (".%s.%s.tmp" % (digest, uuid.uuid4().hex))
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(artifact))
    finally:
        temporary.unlink(missing_ok=True)
    return digest, artifact.resolve()


def _preview_status(details: Dict[str, Any]) -> str:
    stage = str(details.get("stage", ""))
    completed = max(0, int(details.get("completedUnits", 0)))
    total = max(completed, int(details.get("totalUnits", 0)))
    if stage == "diffusion-vq-decode":
        return "Diffusion/VQ decoder revision %d/%d" % (completed, total)
    if stage == "codec-waveform":
        samples = max(0, int(details.get("sampleCount", 0)))
        total_samples = max(samples, int(details.get("totalSamples", 0)))
        return "Neural codec waveform %d/%d samples" % (
            samples,
            total_samples,
        )
    if stage == "temporal-frame-timeline":
        frames = max(0, int(details.get("frameCount", 0)))
        total_frames = max(frames, int(details.get("totalFrames", 0)))
        return "Temporal decoder timeline %d/%d frames" % (
            frames,
            total_frames,
        )
    return "Decoding the current neural latent"


class RpcFault(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = data


class DeferredEventLog:
    """Collect background events for main-thread SQLite commit.

    sqlite3 connections are thread-affine by default. Inline imagination uses
    an isolated neural snapshot and records its audit payload here; the worker
    that owns the real brain commits the event only when the corresponding
    typed tool job claims the generated artifact.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._events: List[Tuple[str, Dict[str, Any], Optional[str]]] = []

    def append(
        self,
        kind: str,
        payload: Dict[str, Any],
        job_id: Optional[str] = None,
    ) -> str:
        with self._lock:
            self._events.append(
                (str(kind), copy.deepcopy(payload), str(job_id) if job_id else None)
            )
        return uuid.uuid4().hex

    def take(self) -> List[Tuple[str, Dict[str, Any], Optional[str]]]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
        return events


class IsolatedModalityDecoder(ModalityHub):
    """Private decoder copies for one output and an optional linked medium."""

    def __init__(
        self,
        modality: str,
        module: torch.nn.Module,
        companion_modules: Optional[Dict[str, torch.nn.Module]] = None,
    ):
        # Deliberately skip ModalityHub.__init__: inline generation must copy
        # only the selected trained decoder (and optional audio companion),
        # while inheriting its parameter-free scaled composition routines.
        torch.nn.Module.__init__(self)
        self.modality = modality
        selected_modules = {modality: module, **(companion_modules or {})}
        self._available_modalities = frozenset(selected_modules)
        for name, selected in selected_modules.items():
            setattr(self, name, selected)
            selected.eval()

    @torch.no_grad()
    def generate(
        self,
        modality: str,
        idea: torch.Tensor,
        seed: int = 0,
        preview_callback: Optional[Callable[[float, torch.Tensor], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        maximum_previews: Optional[int] = None,
    ) -> torch.Tensor:
        if modality not in self._available_modalities:
            raise ValueError("isolated modality snapshot does not match request")
        module = getattr(self, modality)
        generator = torch.Generator(device=idea.device)
        generator.manual_seed(int(seed))
        return module.generate(
            idea,
            generator,
            preview_callback=preview_callback,
            cancel_check=cancel_check,
            maximum_previews=maximum_previews,
        )


@dataclass
class ChatSteeringState:
    brain_id: str
    stream_id: str
    requested: threading.Event = field(default_factory=threading.Event)
    successor_id: str = ""
    request_id: str = ""
    claimed: bool = False
    observation_inbox: Optional[Any] = None
    imagination_actions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    approved_imagination: List[str] = field(default_factory=list)
    generation_open: bool = True
    imagination_grant: str = "off"
    suspension_requested: threading.Event = field(default_factory=threading.Event)
    suspension_freezing: bool = False
    minimum_context_tokens: int = 0
    self_wait_requested: threading.Event = field(default_factory=threading.Event)
    self_wait_id: str = ""
    published_action_ids: set = field(default_factory=set)
    best_work_episode: Optional[Any] = None
    best_work_effect_handoff: Optional[str] = None


@dataclass
class InlineGeneration:
    brain_id: str
    action_id: str
    stream_id: str
    signature: str
    staging_root: Path
    events: DeferredEventLog
    created_at: float = field(default_factory=time.monotonic)
    first_preview: threading.Event = field(default_factory=threading.Event)
    preview_emit_lock: threading.Lock = field(default_factory=threading.Lock)
    future: Optional[Future] = None
    job_id: str = ""
    preview_revision: int = 0
    latest_preview: Optional[Dict[str, Any]] = None
    cancelled: bool = False
    finished: threading.Event = field(default_factory=threading.Event)
    cancellation_notified: bool = False
    publication_started: bool = False
    execution_device: str = "unknown"
    authoritative_accelerator_isolated: bool = False
    snapshot_state: Optional[Any] = None
    snapshot_started: bool = False
    authorized_execution_id: str = ""
    host_waiting: bool = False


@dataclass
class LiveObservationSessionState:
    session_id: str
    brain_id: str
    modalities: Tuple[str, ...]
    permission: Dict[str, Any]
    retention: str
    tool_schemas: List[Dict[str, Any]]
    capabilities: Dict[str, bool]
    created_at: str
    max_packet_bytes: int
    max_in_flight: int = 1
    capture_revision: int = 0
    episode_assembly_id: str = ""
    retired: threading.Event = field(default_factory=threading.Event)
    packets_accepted: int = 0
    bytes_accepted: int = 0
    last_sequence: int = -1
    last_timestamp_ms: float = -1.0


class Worker(WorkerLifecycle, WorkerMcpSampling, WorkerAppObservation, WorkerSparseTransfer, WorkerLiveSensory, WorkerExactMemoryContext):
    def __init__(self):
        self.worker_role = str(
            os.environ.get("OMNI_WORKER_ROLE", "neural")
        ).strip().lower()
        if self.worker_role not in {"neural", "inspection"}:
            raise RuntimeError("OMNI_WORKER_ROLE must be neural or inspection")
        self._mps_unaccountable_native_submitters = False
        self.brains: Dict[str, AdaptiveBrain] = {}
        from omni_core.persistent_cache_auth import register_cache_auth_worker
        register_cache_auth_worker(self, _PERSISTENT_CACHE_BOOTSTRAP)
        self._brain_leases: Dict[str, BrainOwnerLease] = {}
        self._brain_lease_guard = threading.RLock()
        self._ever_loaded_brains: set[str] = set()
        self.cancelled_jobs = set()
        self._cooperative_cancel = threading.Event()
        self._active_request_lock = threading.Lock()
        self._active_request: Optional[Tuple[str, str]] = None
        self._artifact_request_owner: Optional[CodecOwner] = None
        self._codec_gateway = CodecRuntimeGateway(self._notify_codec_runtime)
        self._steering_lock = threading.RLock()
        self._chat_steering: Dict[Tuple[str, str], ChatSteeringState] = {}
        self.initialize_native_mcp_sampling()
        self.running = True
        self._inline_lock = threading.RLock()
        self._inline_generations: Dict[Tuple[str, str], InlineGeneration] = {}
        self._native_imagination_jobs = {}
        self._native_imagination_retired = {}
        self._native_imagination_discard_targets = {}
        self._native_imagination_ack_reads = {}
        self._inline_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="omni-inline-imagination",
        )
        self._inline_executor_closed = False
        self._observation_lock = threading.RLock()
        self._observation_sessions: Dict[str, LiveObservationSessionState] = {}
        self.initialize_live_sensory()
        self.initialize_exact_memory_context()
        self._spontaneous_output_leases = SpontaneousOutputLeases()
        self.methods: Dict[str, Callable[[Dict[str, Any], Optional[str]], Any]] = {
            "health": self.health,
            "hardware_projection_profile": self.hardware_projection_profile,
            "hardware_topology": self.hardware_topology,
            "regional_execution_prepare": self.regional_execution_prepare,
            "regional_execution_status": self.regional_execution_status,
            "regional_execution_activate": self.regional_execution_activate,
            "regional_execution_deactivate": self.regional_execution_deactivate,
            "decoder_execution_capture_next": self.decoder_execution_capture_next,
            "decoder_execution_prepare": self.decoder_execution_prepare,
            "decoder_execution_calibrate": self.decoder_execution_calibrate,
            "decoder_execution_apply": self.decoder_execution_apply,
            "decoder_execution_status": self.decoder_execution_status,
            "decoder_execution_stop": self.decoder_execution_stop,
            "decoder_execution_release_stopped": self.decoder_execution_release_stopped,
            "cached_decoder_execution_prepare": self.cached_decoder_execution_prepare,
            "cached_decoder_execution_arm": self.cached_decoder_execution_arm,
            "cached_decoder_execution_status": self.cached_decoder_execution_status,
            "cached_decoder_execution_stop": self.cached_decoder_execution_stop,
            "native_operation_auto_prepare": self.native_operation_auto_prepare,
            "native_operation_auto_arm": self.native_operation_auto_arm,
            "native_operation_auto_status": self.native_operation_auto_status,
            "native_operation_auto_plans": self.native_operation_auto_plans,
            "native_operation_auto_stop": self.native_operation_auto_stop,
            "native_operation_auto_release_stopped": self.native_operation_auto_release_stopped,
            "configure_video_runtime": self.configure_video_runtime,
            "create": self.create,
            "load": self.load,
            "reload": self.reload,
            "unload": self.unload,
            "instance_status": self.instance_status,
            "inherited_execution_presentation": self.inherited_execution_presentation,
            "suspend_instance": self.suspend_instance,
            "resume_chat": self.resume_chat,
            "resume_inherited_chat": self.resume_inherited_chat,
            "stop_inherited_chat": self.stop_inherited_chat,
            "stop_suspended_chat": self.stop_suspended_chat,
            "restore_snapshot": self.restore_snapshot,
            "update_config": self.update_config,
            "preview_overlay": self.preview_overlay,
            "merge_overlay": self.merge_overlay,
            "side_chat_turn": self.side_chat_turn,
            "side_chat_seal": self.side_chat_seal,
            "full_merge_assemble": self.full_merge_assemble,
            "full_merge_verify": self.full_merge_verify,
            "full_merge_activate_ingestion": self.full_merge_activate_ingestion,
            "stage_ultra_complete_rebind": self.stage_ultra_complete_rebind,
            "list": self.list_brains,
            "state": self.state,
            "export_state": self.state,
            "query_substrate": self.query_substrate,
            **{name: getattr(self, name) for name in SPARSE_READ_METHODS},
            "sparse_substrate_apply": self.sparse_substrate_apply,
            "query_concept_id_view": self.query_concept_id_view,
            "query_cortex": self.query_cortex,
            "query_whole_brain": self.query_whole_brain,
            "cortex_activity": self.cortex_activity,
            "router_activity": self.router_activity,
            "workspace": self.workspace,
            "fresh_attention": self.fresh_attention,
            "feedback": self.feedback,
            "idle_cycle": self.idle_cycle,
            "steer_idle_speech": self.steer_idle_speech,
            "idle_speech_handoff_status": self.idle_speech_handoff_status,
            "idle_speech_saved_presentation": self.idle_speech_saved_presentation,
            "idle_speech_result_delivery": self.idle_speech_result_delivery,
            "idle_speech_result_receipt": self.idle_speech_result_receipt,
            "chat_result_delivery": self.chat_result_delivery,
            "chat_result_delivery_receipt": self.chat_result_delivery_receipt,
            "chat_output_resume": self.chat_output_resume,
            "chat_output_ram_source": self.chat_output_ram_source,
            "chat_output_review_ram": self.chat_output_review_ram,
            "best_work_checkpoint_ram_source": self.best_work_checkpoint_ram_source,
            "best_work_checkpoint_review_ram": self.best_work_checkpoint_review_ram,
            "chat": self.chat,
            "mcp_sample": self.mcp_sample,
            "app_observation_frontier": self.app_observation_frontier,
            "admit_app_observation": self.admit_app_observation,
            "consolidate_chat_learning": self.consolidate_chat_learning,
            "learn_tool_route_outcome": self.learn_tool_route_outcome,
            "learn_capability_pack": self.learn_capability_pack,
            "teach_fact": self.teach_fact,
            "weight_inspect": self.weight_inspect,
            "weight_program": self.weight_program,
            "weight_clear_context": self.weight_clear_context,
            "weight_unlearning_count_tokens": self.weight_unlearning_count_tokens,
            "weight_unlearning_sources": self.weight_unlearning_sources,
            "weight_unlearning_prepare_sources": self.weight_unlearning_prepare_sources,
            "weight_unlearning_apply": self.weight_unlearning_apply,
            "weight_unlearning_begin": self.weight_unlearning_begin,
            "rebind_learning_source": self.rebind_learning_source,
            "learn_action_result": self.learn_action_result,
            "chat_receipt": self.chat_receipt,
            "conversation_page": self.conversation_page,
            "train": self.train,
            "ingest": self.ingest,
            "modality_capabilities": self.modality_capabilities,
            "generate_modality": self.generate_modality,
            "continue_inherited_imagination": self.continue_inherited_imagination,
            "prepare_inherited_imagination_discard": self.prepare_inherited_imagination_discard,
            "discard_inherited_imagination_data": self.discard_inherited_imagination_data,
            "acknowledge_inherited_imagination": self.acknowledge_inherited_imagination,
            "authorize_spontaneous_output": self.authorize_spontaneous_output,
            "discard_spontaneous_output": self.discard_spontaneous_output,
            "generate_neural_speech": self.generate_neural_speech,
            "start_observation": self.start_observation,
            "observe_packet": self.observe_packet,
            "stop_observation": self.stop_observation,
            "cancel_observation": self.cancel_observation,
            "resolve_observation_control": self.resolve_observation_control,
            "evolution.propose": self.evolution_propose,
            "evolution.evaluate": self.evolution_evaluate,
            "evolution.list": self.evolution_list,
            "evolution.promote": self.evolution_promote,
            "evolution.reject": self.evolution_reject,
            "evolution.rollback": self.evolution_rollback,
            # Aliases for transports that reserve dotted method names.
            "evolution_propose": self.evolution_propose,
            "evolution_evaluate": self.evolution_evaluate,
            "evolution_list": self.evolution_list,
            "evolution_promote": self.evolution_promote,
            "evolution_reject": self.evolution_reject,
            "evolution_rollback": self.evolution_rollback,
            "export_ternary": self.export_ternary,
            "checkpoint": self.checkpoint,
            "snapshot": self.snapshot,
            "trace": self.trace,
            "events": self.events,
            "cancel": self.cancel,
            "shutdown": self.shutdown,
        }
        if self.worker_role == "inspection":
            self.methods = {
                "health": self.health,
                "query_substrate": self.query_substrate,
                **{name: getattr(self, name) for name in SPARSE_READ_METHODS},
                "query_concept_id_view": self.query_concept_id_view,
                "query_cortex": self.query_cortex,
                "query_whole_brain": self.query_whole_brain,
                "cancel": self.cancel,
                "shutdown": self.shutdown,
            }
        # Starts before any Load, including read-only inspection workers.
        # Reporting never creates a device grant or treats this role as zero.
        self._device_reporter = start_worker_device_reporting(torch_module=torch)

    def _stop_device_reporting(self):
        reporter = getattr(self, "_device_reporter", None)
        if reporter is not None:
            reporter.close()

    @staticmethod
    def _default_root() -> Path:
        configured = os.environ.get("OMNI_HOME")
        if configured:
            return Path(configured).expanduser().resolve()
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local).resolve() / "OmniAGI" / "brains"
        return Path.home() / ".omni-agi" / "brains"

    @staticmethod
    def _send(message: Dict[str, Any]) -> None:
        # A notification has no result object that could own a chat/idle
        # body. Leave every result-bearing message on the custody paths,
        # including a malformed notification containing a result marker.
        if type(message) is not dict or "method" not in message or "result" in message:
            from omni_core.chat_output_wire import chat_output_wire, is_chat_output_pending
            try:
                with chat_output_wire(message) as wire:
                    if wire is not None:
                        wire.write(sys.stdout, _STDOUT_LOCK)
                        return
            except BaseException as error:
                if not is_chat_output_pending(error):
                    raise
                raise RpcFault(-32021, str(error), error.data) from error
            from omni_core.idle_output_custody import idle_output_wire, IdleOutputDeliveryPending
            try:
                with idle_output_wire(message) as wire:
                    if wire is not None:
                        wire.write(sys.stdout, _STDOUT_LOCK)
                        return
            except IdleOutputDeliveryPending as error:
                raise RpcFault(-32021, str(error), error.data) from error
        serialized = json.dumps(
            message,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        payload = (serialized + "\n").encode("utf-8")
        # Chat tokens and background media previews can be emitted by separate
        # threads. Keep each protocol line atomic so Electron never receives
        # interleaved JSON fragments.  A PyInstaller console-less Windows
        # process can expose a cp1252 TextIOWrapper even though its pipe is the
        # UTF-8 JSON-RPC transport.  Write protocol bytes directly whenever the
        # stream exposes its binary buffer; text-only test/embedding streams
        # retain the exact same UTF-8 string semantics through the fallback.
        with _STDOUT_LOCK:
            binary = getattr(sys.stdout, "buffer", None)
            if binary is not None:
                binary.write(payload)
                binary.flush()
            else:
                sys.stdout.write(payload.decode("utf-8"))
                sys.stdout.flush()

    def notify(
        self,
        event_type: str,
        brain_id: str = "",
        job_id: str = "",
        stream_id: str = "",
        sequence: Optional[int] = None,
        action_id: str = "",
        progress: Optional[float] = None,
        message: str = "",
        data: Any = None,
    ) -> None:
        params: Dict[str, Any] = {"type": event_type}
        if brain_id:
            params["brainId"] = brain_id
        if job_id:
            params["jobId"] = job_id
        if stream_id:
            params["streamId"] = stream_id
        if sequence is not None:
            params["sequence"] = max(0, int(sequence))
        if action_id:
            params["actionId"] = action_id
        if progress is not None:
            params["progress"] = max(0.0, min(float(progress), 1.0))
        if message:
            params["message"] = message
        if data is not None:
            params["data"] = data
        self._send({"jsonrpc": "2.0", "method": "event", "params": params})

    def _notify_codec_runtime(self, event_type, owner, data):
        self.notify(event_type, brain_id=owner.brain_id, job_id=owner.job_id,
            stream_id=owner.stream_id, action_id=owner.action_id, data=data)

    def request_cooperative_cancel(self) -> bool:
        with self._active_request_lock:
            active = self._active_request
        if active is None or active[0] not in {
            "load",
            "chat",
            "resume_chat",
            "resume_inherited_chat",
            "consolidate_chat_learning",
            "learn_action_result",
            "admit_app_observation",
            "learn_tool_route_outcome",
            "learn_capability_pack",
            "teach_fact",
            "weight_inspect",
            "weight_program",
            "weight_clear_context",
            "weight_unlearning_count_tokens",
            "weight_unlearning_sources",
            "weight_unlearning_prepare_sources",
            "weight_unlearning_apply",
            "weight_unlearning_begin",
            "rebind_learning_source",
            "configure_video_runtime",
            "generate_neural_speech",
            "generate_modality",
            "idle_cycle",
            "steer_idle_speech",
            "full_merge_assemble",
            "full_merge_verify",
            "full_merge_activate_ingestion",
            "train", "ingest", "checkpoint", "snapshot",
            "evolution.propose", "evolution_propose", "evolution.evaluate", "evolution_evaluate",
            "evolution.promote", "evolution_promote", "evolution.rollback", "evolution_rollback",
        }:
            return False
        self._cooperative_cancel.set()
        return True

    def _request_cancel_check(self, request_id: Optional[str]) -> Callable[[], bool]:
        identifier = str(request_id or "")
        def check() -> bool:
            with self._active_request_lock:
                active = self._active_request
                return bool(active is not None and active[1] == identifier and self._cooperative_cancel.is_set())
        return check

    def _outer_learning_scope(self, brain, params, request_id, operation):
        """Use only the existing loaded owner and this actual job's Stop flag."""
        request_cancelled = self._request_cancel_check(request_id)
        job_id = str(params.get("jobId") or "")
        def cancelled():
            return request_cancelled() or bool(job_id and job_id in self.cancelled_jobs)
        def stopped():
            return RpcFault(-32800, "learning stopped at a safe boundary",
                {"cancelled": True, "safeBoundary": True})
        if cancelled():
            raise stopped()
        return learning_pipeline(brain, operation, cancelled=cancelled, cancel_error=stopped)

    def _acknowledge_inline_cancellation(self, record: InlineGeneration) -> None:
        with self._inline_lock:
            if not record.cancelled or not record.finished.is_set() or record.cancellation_notified:
                return
            self._remove_inline_root(record)
            if record.staging_root.exists():
                return
            record.cancellation_notified = True
        self.notify("inline-imagination-cancelled", brain_id=record.brain_id,
                    stream_id=record.stream_id, action_id=record.action_id,
                    data={"acknowledged": True, "cleanupCompleted": True})

    def dispatch_control(self, request: Any) -> Dict[str, Any]:
        if self.worker_role != "neural" or not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or \
                request.get("method") not in {"cancel_inline_generation", "steer_chat", "steer_best_work", "steer_agent_best_work", "chat_self_wait", "idle_speech_steer", "idle_speech_presentation", "idle_speech_handoff_status", "idle_output_receive_control", "chat_output_receive_control", "suspend_chat", "instance_status", "inherited_execution_presentation", "resolve_codec_runtime", "cancel_artifact_request", "observe_chat_action", "authorize_inline_imagination", "inline_generation_status", "claim_inherited_imagination", "read_inherited_imagination_result", "copy_inherited_imagination_artifact", "router_activity_control", "decoder_execution_status", "decoder_execution_stop", "cached_decoder_execution_status", "cached_decoder_execution_stop", "native_operation_auto_status", "native_operation_auto_plans", "native_operation_auto_stop", "cancel_weight_inspection", LIVE_SENSORY_CONTROL, *MCP_SAMPLING_CONTROLS, *EXACT_MEMORY_CONTROLS} or \
                not isinstance(request.get("id"), (str, int)) or not isinstance(request.get("params"), dict):
            raise RpcFault(-32600, "invalid flags-only worker control request")
        params = request["params"]
        if request["method"] == "cancel_weight_inspection":
            try: result = self.cancel_weight_inspection_control(params)
            except ValueError as error: raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "chat_output_receive_control":
            from omni_core.chat_output_wire import offer_chat_output_receive
            try: result = offer_chat_output_receive(self, params)
            except ValueError as error: raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "idle_output_receive_control":
            from omni_core.idle_output_custody import offer_idle_output_receive
            try: result = offer_idle_output_receive(self, params)
            except ValueError as error: raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "idle_speech_presentation":
            from omni_core.idle_steering import request_idle_presentation, IdleSpeechOwnerUnavailable
            try: result = request_idle_presentation(self, params)
            except IdleSpeechOwnerUnavailable as error: raise RpcFault(-32021, str(error), error.data) from error
            except ValueError as error: raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "idle_speech_handoff_status":
            result = self.idle_speech_handoff_status(params, request["id"])
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "idle_speech_steer":
            from omni_core.idle_steering import offer_idle_steer, IdleSpeechOwnerUnavailable
            try: result = offer_idle_steer(self, params)
            except IdleSpeechOwnerUnavailable as error:
                raise RpcFault(-32021, str(error), error.data) from error
            except ValueError as error: raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] in EXACT_MEMORY_CONTROLS:
            try:
                return self.exact_memory_context_control(request)
            except (ValueError, UnicodeError) as error:
                raise RpcFault(-32602, str(error)) from error
        if request["method"] == LIVE_SENSORY_CONTROL:
            try:
                return self.live_sensory_control(request)
            except (ValueError, UnicodeError) as error:
                raise RpcFault(-32602, str(error)) from error
        if request["method"] in {"decoder_execution_status", "decoder_execution_stop", "cached_decoder_execution_status", "cached_decoder_execution_stop", "native_operation_auto_status", "native_operation_auto_plans", "native_operation_auto_stop"}:
            result = getattr(self, request["method"])(params, request["id"])
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "router_activity_control":
            result = self.router_activity_control(params)
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] in MCP_SAMPLING_CONTROLS:
            try:
                result = self.native_mcp_sampling_control(request["method"], params, request)
            except (ValueError, UnicodeError) as error:
                raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] in {"suspend_chat", "instance_status", "inherited_execution_presentation"}:
            try:
                result = self.request_chat_suspension(params) if request["method"] == "suspend_chat" else \
                    self.inherited_execution_presentation(params) if request["method"] == "inherited_execution_presentation" else self.instance_status(params)
            except ValueError as error:
                raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "inline_generation_status":
            brain_id = self._brain_id(params)
            action_id = self._valid_inline_action_id(params.get("neuralActionId"))
            if not action_id: raise RpcFault(-32602, "invalid inline status ownership")
            from omni_core.ultra_inherited_imagination_job import native_imagination_status
            native = native_imagination_status(self, brain_id, action_id)
            if native is not None:
                return {"jsonrpc": "2.0", "id": request["id"], "result": native}
            with self._inline_lock:
                record = self._inline_generations.get((brain_id, action_id))
                if record is None: result = {"exists": False}
                else:
                    if record.signature != self._inline_signature(params): raise RpcFault(-32602, "inline status changed the owned artifact request")
                    record.host_waiting = True
                    result = {"exists": True, "brainId": brain_id, "neuralActionId": action_id,
                        "streamId": record.stream_id, "started": record.snapshot_started,
                        "ready": bool(record.future is not None and record.future.done()), "cancelled": record.cancelled}
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] in {"claim_inherited_imagination", "read_inherited_imagination_result", "copy_inherited_imagination_artifact"}:
            from omni_core.ultra_inherited_imagination_job import claim_native_imagination, read_native_imagination_result, copy_native_imagination_artifact
            try: result = (claim_native_imagination(self, params) if request["method"] == "claim_inherited_imagination"
                else copy_native_imagination_artifact(self, params) if request["method"] == "copy_inherited_imagination_artifact"
                else read_native_imagination_result(self, params))
            except NeuralStateResourcePause as error:
                raise RpcFault(-32020, str(error), {"resourcePause": error.status}) from error
            except (ValueError, TypeError) as error: raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "authorize_inline_imagination":
            result = self._authorize_inline_imagination(params)
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "chat_self_wait":
            brain_id = self._brain_id(params)
            turn_id, wait_id = params.get("turnId"), params.get("waitId")
            if (set(params) != {"brainId", "turnId", "waitId"}
                    or any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value)
                        for value in (turn_id, wait_id))):
                raise RpcFault(-32602, "invalid quiet self-wait ownership")
            requested, settling = False, False
            with self._steering_lock:
                session = self._chat_steering.get((brain_id, turn_id))
                if (session is not None and session.claimed
                        and not session.requested.is_set() and not self._cooperative_cancel.is_set()
                        and not session.suspension_requested.is_set() and not session.suspension_freezing):
                    if not session.generation_open:
                        # The same live writer already ended generation and
                        # is committing normally. A late wait does not invent
                        # a native self-wait proof or turn successful EOS into
                        # an error, but is not a newly accepted quiet request.
                        settling = True
                    elif not session.self_wait_id or session.self_wait_id == wait_id:
                        session.self_wait_id = wait_id
                        session.self_wait_requested.set()
                        if session.observation_inbox is not None:
                            session.observation_inbox.wake()
                        requested = True
            return {"jsonrpc": "2.0", "id": request["id"], "result": {
                "requested": requested, "brainId": brain_id, "turnId": turn_id, "waitId": wait_id,
                **({"settling": True} if settling else {})}}
        if request["method"] == "observe_chat_action":
            brain_id = self._brain_id(params)
            stream_id = params.get("streamId")
            from omni_core.unlearning_fence import read_source_fence
            source_fence = read_source_fence(brain_id)
            if source_fence is not None and (source_fence["state"] != "complete" or any(
                    row.get("turnId") == stream_id for row in source_fence["selected"] if "turnId" in row)):
                raise RpcFault(-32602, "the original tool-observation turn is excluded by source cleanup")
            with self._steering_lock:
                session = self._chat_steering.get((brain_id, stream_id))
                if "settledWithoutResult" in params:
                    if set(params) != {"brainId", "streamId", "settledWithoutResult"}:
                        raise RpcFault(-32602, "terminal action control cannot carry observation data")
                    action_id = params["settledWithoutResult"]
                    try:
                        settled = bool(session is not None and session.observation_inbox is not None
                            and not session.requested.is_set() and not self._cooperative_cancel.is_set()
                            and getattr(session, "best_work_effect_handoff", None) != action_id
                            and not session.suspension_freezing and session.observation_inbox.settle_without_result(action_id))
                    except ValueError as error:
                        raise RpcFault(-32602, str(error)) from error
                    return {"jsonrpc": "2.0", "id": request["id"], "result": {"settled": settled}}
                observation = params.get("observation")
                handoff = getattr(session, "best_work_effect_handoff", None)
                if session is not None and (session.suspension_freezing or handoff is not None
                        and isinstance(observation, dict) and observation.get("neuralActionId") == handoff):
                    return {"jsonrpc": "2.0", "id": request["id"], "result": {"brainId": brain_id, "turnId": stream_id,
                        "observationId": observation.get("observationId") if isinstance(observation, dict) else "",
                        "accepted": False, "reason": "supported-turn-suspending"}}
                if session is None or session.observation_inbox is None or session.requested.is_set() or self._cooperative_cancel.is_set():
                    raise RpcFault(-32602, "tool observation does not own an open live chat")
                from stdio_request_admission import retain_request_allocation
                allocation = retain_request_allocation(request)
                try:
                    result = session.observation_inbox.offer(observation, allocation)
                    if not result.get("accepted") or result.get("duplicate"):
                        if allocation is not None: allocation.release()
                except (ValueError, UnicodeError) as error:
                    if allocation is not None: allocation.release()
                    raise RpcFault(-32602, str(error)) from error
                except BaseException:
                    if allocation is not None: allocation.release()
                    raise
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        if request["method"] == "cancel_artifact_request":
            with self._active_request_lock:
                owner = getattr(self, "_artifact_request_owner", None)
                if owner is None or params != owner.fields() or self._active_request is None or \
                        self._active_request[1] != owner.request_id or self._active_request[0] not in {"generate_modality", "generate_neural_speech"}:
                    raise RpcFault(-32602, "artifact cancel does not own the active neural request")
                self._cooperative_cancel.set()
            return {"jsonrpc": "2.0", "id": request["id"], "result": {"requested": True, "requestId": owner.request_id}}
        if request["method"] == "resolve_codec_runtime":
            try:
                result = self._codec_gateway.resolve(params)
            except ValueError as error:
                raise RpcFault(-32602, str(error)) from error
            return {"jsonrpc": "2.0", "id": request["id"], "result": result}
        brain_id = self._brain_id(params)
        stream_id = params.get("streamId")
        if request["method"] in {"steer_best_work", "steer_agent_best_work"}:
            from omni_core.chat_branch_steering import checked_branch_steer
            from stdio_request_admission import retain_request_allocation
            agent_broadcast = request["method"] == "steer_agent_best_work"
            try:
                if agent_broadcast and set(params) != {"brainId", "streamId", "text"}:
                    raise ValueError("An agent message can only address all branches of the live owner.")
                episode_id, branch, text = checked_branch_steer({**params, "episodeId": "active"} if agent_broadcast else params)
            except (ValueError, UnicodeError) as error:
                raise RpcFault(-32602, str(error)) from error
            with self._steering_lock:
                owner = self._chat_steering.get((brain_id, stream_id))
                episode = owner.best_work_episode if owner is not None else None
                accepted = bool(episode is not None and (agent_broadcast or episode.episode_id == episode_id) and owner.claimed
                    and owner.generation_open and not owner.requested.is_set() and not self._cooperative_cancel.is_set()
                    and not owner.self_wait_requested.is_set() and not owner.suspension_requested.is_set()
                    and not owner.suspension_freezing and episode.offer(branch, text, lambda: retain_request_allocation(request)))
            return {"jsonrpc": "2.0", "id": request["id"], "result": {"accepted": accepted,
                "brainId": brain_id, "turnId": stream_id, **({} if agent_broadcast else {"episodeId": episode_id}),
                **({"branchIndex": branch} if branch is not None else {})}}
        if request["method"] == "steer_chat":
            successor_id = params.get("successorTurnId")
            if not isinstance(stream_id, str) or not isinstance(successor_id, str) or \
                    not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", stream_id) or \
                    not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", successor_id) or successor_id == stream_id:
                raise RpcFault(-32602, "invalid warm steering ownership")
            with self._steering_lock:
                session = self._chat_steering.get((brain_id, stream_id))
                if session is None:
                    raise RpcFault(-32602, "warm steering does not own the requested live chat")
                session.successor_id = successor_id
                session.requested.set()
            return {"jsonrpc": "2.0", "id": request["id"], "result": {
                "requested": True, "warm": True, "successorTurnId": successor_id}}
        action_id = self._valid_inline_action_id(params.get("neuralActionId"))
        if not action_id or not isinstance(stream_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", stream_id):
            raise RpcFault(-32602, "invalid inline artifact ownership")
        from omni_core.ultra_inherited_imagination_job import cancel_native_imagination
        try: native = cancel_native_imagination(self, params)
        except NeuralStateResourcePause as error:
            raise RpcFault(-32020, str(error), {"resourcePause": error.status}) from error
        except (ValueError, TypeError) as error: raise RpcFault(-32602, str(error)) from error
        if native is not None:
            return {"jsonrpc": "2.0", "id": request["id"], "result": native}
        with self._inline_lock:
            record = self._inline_generations.get((brain_id, action_id))
            if record is None or record.stream_id != stream_id:
                raise RpcFault(-32602, "inline artifact is not owned by the requested chat turn")
            if record.publication_started:
                raise RpcFault(-32602, "artifact publication has already started; no inline cancellation was admitted")
            record.cancelled = True
            record.first_preview.set()
            if record.future is None and not record.snapshot_started:
                record.finished.set()
            if record.future is not None and record.future.cancel():
                record.finished.set()
        self._acknowledge_inline_cancellation(record)
        return {"jsonrpc": "2.0", "id": request["id"], "result": {
            "requested": True, "acknowledged": record.cancellation_notified}}

    def _authorize_inline_imagination(self, params: Dict[str, Any]) -> Dict[str, Any]:
        from omni_core.ultra_inherited_imagination_job import authorize_native_imagination
        try: native = authorize_native_imagination(self, params)
        except NeuralStateResourcePause as error:
            raise RpcFault(-32020, str(error), {"resourcePause": error.status}) from error
        except (ValueError, RuntimeError) as error: raise RpcFault(-32602, str(error)) from error
        if native is not None: return native
        brain_id = self._brain_id(params); stream_id = params.get("streamId")
        action_id = self._valid_inline_action_id(params.get("neuralActionId"))
        execution_id, raw = params.get("executionId"), params.get("argumentsJson")
        if not action_id or not isinstance(stream_id, str) or not isinstance(execution_id, str) or not re.fullmatch(r"[a-f0-9-]{36}", execution_id, re.I) or not isinstance(raw, str):
            raise RpcFault(-32602, "invalid approved imagination ownership")
        with self._steering_lock:
            session = self._chat_steering.get((brain_id, stream_id))
            if session is None or not session.generation_open or session.requested.is_set() or self._cooperative_cancel.is_set(): return {"accepted": False, "reason": "turn-output-closed"}
            action = session.imagination_actions.get(action_id)
            if action is None: raise RpcFault(-32602, "approved imagination was not emitted by this native turn")
            if session.imagination_grant in {"auto", "full"}: return {"accepted": False, "reason": "already-owned-auto-inline"}
            if session.imagination_grant != "ask": raise RpcFault(-32602, "this native turn has no Ask imagination capability")
            brain = self.brains.get(brain_id)
            if brain is None: raise RpcFault(-32602, "approved imagination has no warm brain owner")
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            if digest != params.get("argumentSha256"): raise RpcFault(-32602, "approved imagination argument checksum changed")
            args = json.loads(raw)
            if not isinstance(args, dict) or args.get("neuralActionId") != action_id or args.get("chatTurnId") != stream_id or self._inline_signature(args) != self._inline_signature(action["arguments"]):
                raise RpcFault(-32602, "approved imagination changed its exact native operands")
            directory = brain.engine_path / "operational-tool-intents"
            expected = directory / (execution_id + ".json")
            if Path(str(params.get("intentPath", ""))).absolute() != expected.absolute() or brain.engine_path.is_symlink() or directory.is_symlink() or expected.is_symlink() or not expected.is_file():
                raise RpcFault(-32602, "approved imagination has no exact owned authorization intent")
            with brain.resource_policy.reserve_ram(expected.stat().st_size * 12, "approved inline authorization receipt"):
                receipt = read_json(expected)
            if receipt.get("format") != "omni-authorized-tool-intent" or receipt.get("formatVersion") != 1 or receipt.get("state") != "authorized-before-side-effects" or \
                    receipt.get("id") != execution_id or receipt.get("brainId") != brain_id or receipt.get("requestId") != params.get("requestId") or \
                    receipt.get("toolId") != "modality.imagine" or receipt.get("action") != "generate" or \
                    receipt.get("argumentSha256") != digest or receipt.get("chatTurnId") != stream_id or receipt.get("neuralActionId") != action_id or \
                    receipt.get("permission") not in {"ask", "auto", "full"}:
                raise RpcFault(-32602, "approved imagination authorization intent does not match")
            with self._inline_lock:
                record = self._inline_generations.get((brain_id, action_id))
                if record is None: raise RpcFault(-32602, "approved imagination reservation is unavailable")
                if record.cancelled: raise RpcFault(-32800, "this exact artifact was cancelled")
                if record.authorized_execution_id and record.authorized_execution_id != execution_id:
                    raise RpcFault(-32602, "this artifact already has another execution owner")
                record.authorized_execution_id = execution_id
                if not record.snapshot_started and action_id not in session.approved_imagination: session.approved_imagination.append(action_id)
            return {"accepted": True, "started": record.snapshot_started, "brainId": brain_id, "streamId": stream_id, "neuralActionId": action_id}

    def reserve_chat_steering(self, request: Dict[str, Any]) -> None:
        if self.worker_role != "neural" or request.get("method") not in {"chat", "resume_chat", "resume_inherited_chat"}:
            return
        params = request.get("params")
        if request.get("jsonrpc") != "2.0" or not isinstance(params, dict):
            raise RpcFault(-32600, "invalid chat control reservation")
        brain_id = self._brain_id(params)
        request_id = str(request.get("id", ""))
        stream_id = str(params.get("streamId", "")).strip() or request_id
        if not request_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", stream_id):
            raise RpcFault(-32602, "invalid chat steering reservation")
        key = (brain_id, stream_id)
        with self._steering_lock:
            if key in self._chat_steering:
                raise RpcFault(-32602, "chat steering ownership is already reserved")
            self._chat_steering[key] = ChatSteeringState(brain_id, stream_id, request_id=request_id)

    @staticmethod
    def _inline_request(value: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        modality = str(value.get("modality", "")).strip().lower()
        if modality not in {"image", "audio", "video"}:
            return None
        prompt = value.get("prompt", "")
        if prompt is None:
            prompt = ""
        if not isinstance(prompt, str):
            return None
        prompt = prompt[:1_000_000]
        raw_concepts = value.get("conceptIds", [])
        if raw_concepts is None:
            raw_concepts = []
        if not isinstance(raw_concepts, (list, tuple)) or not all(
            isinstance(item, str) for item in raw_concepts
        ):
            return None
        raw_settings = value.get("settings", {})
        if raw_settings is None:
            raw_settings = {}
        if not isinstance(raw_settings, dict):
            return None
        concept_view = value.get("conceptIdView")
        if concept_view is not None:
            from omni_core.concept_id_views import validate_descriptor
            try:
                concept_view = validate_descriptor(concept_view, brain_id=str(concept_view.get("brainId", "")),
                                                   turn_id=value.get("sourceTurnId", ""))
            except (ValueError, TypeError, AttributeError):
                return None
        raw_settings = copy.deepcopy(raw_settings)
        raw_settings.setdefault("outputMode", "auto")
        input_path = value.get("inputPath", "")
        if input_path is None:
            input_path = ""
        if not isinstance(input_path, str):
            return None
        seed = value.get("seed")
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or abs(seed) > 9_007_199_254_740_991
        ):
            return None
        return {
            "modality": modality,
            "prompt": prompt,
            "conceptIds": list(raw_concepts),
            **({"conceptIdView": concept_view, "sourceTurnId": concept_view["turnId"]} if concept_view is not None else {}),
            "inputPath": input_path,
            "settings": raw_settings,
            "seed": seed,
        }

    @classmethod
    def _inline_signature(cls, value: Dict[str, Any]) -> str:
        normalized = cls._inline_request(value)
        if normalized is None:
            return ""
        try:
            return json.dumps(
                normalized,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            return ""

    @staticmethod
    def _valid_inline_action_id(value: Any) -> str:
        action_id = str(value or "").strip().lower()
        if len(action_id) != 32:
            return ""
        if any(character not in "0123456789abcdef" for character in action_id):
            return ""
        return action_id

    @staticmethod
    def _clear_inline_staging(engine_path: Path) -> None:
        staging = Path(engine_path) / ".inline-imagination"
        if staging.is_symlink() or staging.is_file():
            staging.unlink(missing_ok=True)
        elif staging.is_dir():
            shutil.rmtree(staging)

    @staticmethod
    def _clear_preview_cache(engine_path: Path) -> None:
        cache = Path(engine_path) / PREVIEW_CACHE_DIRECTORY
        if cache.is_symlink() or cache.is_file():
            cache.unlink(missing_ok=True)
        elif cache.is_dir():
            shutil.rmtree(cache)

    @staticmethod
    def _remove_inline_root(record: InlineGeneration) -> None:
        if record.snapshot_state is not None:
            record.snapshot_state.close()
            record.snapshot_state = None
        root = record.staging_root
        try:
            if root.is_symlink() or root.is_file():
                root.unlink(missing_ok=True)
            elif root.is_dir():
                shutil.rmtree(root)
            if root.parent.name == ".inline-imagination":
                root.parent.rmdir()
        except OSError:
            # This is a disposable, app-owned staging cache. A later worker
            # start retries exact-directory cleanup before loading the brain.
            pass

    def _cleanup_expired_inline_generations(self) -> None:
        cutoff = time.monotonic() - INLINE_GENERATION_TTL_SECONDS
        expired: List[InlineGeneration] = []
        with self._inline_lock:
            for key, record in list(self._inline_generations.items()):
                if record.created_at > cutoff:
                    continue
                # A live selected-region job has no arbitrary wall-time
                # expiry. Age only retires an unused, settled cache record.
                if record.authorized_execution_id or record.host_waiting or record.snapshot_started and not record.finished.is_set():
                    continue
                record.cancelled = True
                if record.future is not None:
                    record.future.cancel()
                expired.append(record)
                self._inline_generations.pop(key, None)
        for record in expired:
            if record.future is None or record.future.done():
                self._remove_inline_root(record)

    def _shutdown_inline_generations(self) -> None:
        if self._inline_executor_closed:
            return
        with self._inline_lock:
            records = list(self._inline_generations.values())
            for record in records:
                record.cancelled = True
                if record.future is not None:
                    record.future.cancel()
        self._inline_executor.shutdown(wait=True, cancel_futures=True)
        self._inline_executor_closed = True
        for record in records:
            self._remove_inline_root(record)
        with self._inline_lock:
            self._inline_generations.clear()

    def _discard_inline_generations(self, brain_id: str) -> None:
        if any(owner == brain_id for owner, _action in self._native_imagination_jobs):
            raise NeuralStateResourcePause("native imagination retains its exact source/artifact delivery owner",
                {"paused": True, "recoverable": True, "nativeImaginationPending": True})
        for key, retired in tuple(self._native_imagination_retired.items()):
            if key[0] == brain_id:
                retired.close(); self._native_imagination_retired.pop(key)
        records: List[InlineGeneration] = []
        with self._inline_lock:
            for key, record in list(self._inline_generations.items()):
                if record.brain_id != brain_id:
                    continue
                record.cancelled = True
                if record.future is not None:
                    record.future.cancel()
                records.append(record)
                self._inline_generations.pop(key, None)
        for record in records:
            if record.future is not None:
                try:
                    record.future.result()
                except Exception:
                    pass
            self._remove_inline_root(record)

    def _start_inline_generation(
        self,
        brain: AdaptiveBrain,
        action_id: str,
        stream_id: str,
        action: Dict[str, Any],
        emit_preview: Callable[[InlineGeneration, Dict[str, Any]], None],
        emit_started: Optional[Callable[[InlineGeneration], None]] = None,
        *, authority_brain=None, authority_action=None,
    ) -> Optional[InlineGeneration]:
        if self._inline_executor_closed:
            return None
        action_id = self._valid_inline_action_id(action_id)
        arguments = action.get("arguments")
        if (
            not action_id
            or action.get("kind") != "imagine"
            or action.get("toolId") != "modality.imagine"
            or action.get("action") != "generate"
            or not isinstance(arguments, dict)
        ):
            return None
        authority_brain = authority_brain or brain
        request = self._inline_request(arguments)
        signature = self._inline_signature((authority_action or action).get("arguments"))
        if request is None or not signature:
            return None
        key = (authority_brain.brain_id, action_id)
        with self._inline_lock:
            existing = self._inline_generations.get(key)
            if existing is not None and (existing.snapshot_started or existing.cancelled):
                return existing

        # Capture the idea and a private copy of the modality parameters on the
        # chat thread. PyTorch's MPSGraph/cache lifetime is not safe across the
        # authoritative chat thread and an inline decoder thread, even when
        # the modules are distinct Python objects. Move every tensor the
        # background decoder can reach to CPU before submitting its future.
        # CUDA and CPU also use isolated CPU state: no original-device
        # allocation may happen before the shared resource admission.
        staging_root = (
            authority_brain.engine_path / ".inline-imagination" / action_id
        ).resolve()
        staging_parent = (authority_brain.engine_path / ".inline-imagination").resolve()
        record = existing or InlineGeneration(brain_id=authority_brain.brain_id, action_id=action_id,
                                  stream_id=stream_id, signature=signature,
                                  staging_root=staging_root, events=DeferredEventLog())
        gateway = getattr(self, "_codec_gateway", None)
        parent_owner = gateway.current_owner() if gateway is not None else None
        codec_owner = CodecOwner(parent_owner.request_id, authority_brain.brain_id, "", stream_id, action_id) if parent_owner else None
        with self._inline_lock:
            self._inline_generations[key] = record
            record.snapshot_started = True
        def finish() -> None:
            record.finished.set()
            self._acknowledge_inline_cancellation(record)
            if codec_owner:
                self.notify("inline-imagination-finished", brain_id=record.brain_id,
                    stream_id=stream_id, action_id=action_id, data={"requestId": codec_owner.request_id})
        try:
            if emit_started is not None:
                emit_started(record)
            staging_root.relative_to(staging_parent)
            staging_root.mkdir(parents=True, exist_ok=False)
            with torch.no_grad():
                if record.cancelled:
                    raise ModalityGenerationCancelled("inline imagination was cancelled")
                source_device = torch.device(brain.device)
                isolate_mps = source_device.type != "cpu"
                inline_device = torch.device("cpu")
                snapshot_policy = copy.copy(brain.resource_policy)
                snapshot_policy.include_accelerator_memory = False
                state_minimum = int(brain.liquid_state.numel() * brain.liquid_state.element_size() * 2) + int(brain.config.vsa_dim) * 16 + 131072
                status = snapshot_policy.status(estimated_ram_bytes=state_minimum)
                if status.get("memoryPressure"):
                    raise NeuralStateResourcePause("inline idea and liquid state require an admitted CPU minimum", {**status,
                        "recoverable": True, "paused": True, "minimumResidentBytes": state_minimum,
                        "stage": "inline-neural-cue-snapshot", "neuralWorkerRestartRequired": False})
                concept_ids = request["conceptIds"]
                if request.get("conceptIdView") is not None:
                    from omni_core.concept_id_views import IdView
                    concept_ids = IdView(brain.engine_path, request["conceptIdView"], brain_id=brain.brain_id,
                                         turn_id=request["sourceTurnId"])
                idea = native_activity_call(brain, brain._modality_idea,
                    request["prompt"], concept_ids
                ).detach().to(inline_device).clone()
                idea_evidence = native_activity_call(brain, brain._modality_idea_evidence,
                    request["prompt"], concept_ids
                )

                selected_names = [request["modality"]]
                if request["modality"] == "video" and self._trained_modality_capabilities(brain)["audioGeneration"]:
                    selected_names.append("audio")
                record.snapshot_state = IsolatedModuleSnapshot(
                    {name: getattr(brain.modalities, name) for name in selected_names},
                    directory=staging_root / "decoder-state", policy=snapshot_policy,
                    cancelled=lambda: record.cancelled)
                modality_snapshot = IsolatedModalityDecoder(
                    request["modality"],
                    record.snapshot_state.roots[request["modality"]],
                    companion_modules={name: record.snapshot_state.roots[name] for name in selected_names[1:]},
                )
                admit_snapshot_metadata(snapshot_policy, {
                    "config": brain.config, "counters": brain.counters,
                    "modality_training": brain.modality_training,
                    "installed_modality_packs": brain.installed_modality_packs,
                    "idea_evidence": idea_evidence,
                }, "inline snapshot control metadata")
                deferred_events = DeferredEventLog()
                snapshot = copy.copy(brain)
                snapshot.brain_id = authority_brain.brain_id
                snapshot.config = copy.deepcopy(brain.config)
                snapshot.modalities = modality_snapshot
                snapshot.events = deferred_events
                snapshot.engine_path = staging_root
                snapshot.counters = dict(brain.counters)
                snapshot.modality_training = dict(brain.modality_training)
                snapshot.installed_modality_packs = copy.deepcopy(brain.installed_modality_packs)
                snapshot.device = inline_device
                snapshot.device_backend = "cpu"
                snapshot.liquid_state = brain.liquid_state.detach().to(inline_device).clone()
                snapshot.resource_policy = snapshot_policy
                snapshot._modality_idea = lambda _prompt="", _concept_ids=None: idea.detach().clone()
                snapshot._modality_idea_evidence = lambda _prompt="", _concept_ids=None: copy.deepcopy(idea_evidence)
                record.events = deferred_events
                record.execution_device = str(inline_device)
                record.authoritative_accelerator_isolated = isolate_mps
        except Exception as error:
            self._remove_inline_root(record)
            if record.cancelled:
                finish()
                return record
            record.future = Future()
            record.future.set_exception(error)
            finish()
            return record # typed failed/paused artifact, never silently drop or regenerate it

        def preview(
            generation_progress: float,
            mime_type: str,
            payload: bytes,
            details: Dict[str, Any],
        ) -> None:
            digest, artifact_path = _write_content_addressed_preview(
                record.staging_root / "previews",
                mime_type,
                payload,
            )
            bounded_progress = 0.2 + 0.75 * max(
                0.0, min(float(generation_progress), 1.0)
            )
            status_label = _preview_status(details)
            preview_value: Dict[str, Any] = {
                **copy.deepcopy(details),
                "schemaVersion": 1,
                "producer": "same-brain-decoder",
                "payloadSha256": digest,
                "artifactPath": str(artifact_path),
                "progress": bounded_progress,
                "statusLabel": status_label,
                "mimeType": str(mime_type),
                "executionDevice": record.execution_device,
                "authoritativeAcceleratorIsolated": (
                    record.authoritative_accelerator_isolated
                ),
            }
            embedded_media = inline_media_data_url(mime_type, payload)
            if embedded_media is not None:
                preview_value["dataUrl"] = embedded_media
            # Serialize job binding/replay with new revisions. This preserves
            # monotonic previews when the queued tool request claims a decode
            # at the exact moment a new frame/sample is emitted.
            with record.preview_emit_lock:
                with self._inline_lock:
                    if record.cancelled:
                        return
                    revision = record.preview_revision
                    record.preview_revision += 1
                    preview_value["revision"] = revision
                    record.latest_preview = copy.deepcopy(preview_value)
                emit_preview(record, preview_value)
                record.first_preview.set()

        use_acceleration = acceleration_enabled()

        def generate() -> Dict[str, Any]:
            try:
                with acceleration_scope(use_acceleration), (gateway.scope(codec_owner, lambda: record.cancelled) if codec_owner else nullcontext()):
                    result = snapshot.generate_modality(
                        modality=request["modality"],
                        prompt=request["prompt"],
                        concept_ids=request["conceptIds"],
                        input_path=request["inputPath"],
                        settings=request["settings"],
                        seed=request["seed"],
                        preview_callback=preview,
                        cancel_check=lambda: record.cancelled,
                    )
                with self._inline_lock:
                    cancelled = record.cancelled
                if cancelled:
                    self._remove_inline_root(record)
                    raise RuntimeError("inline imagination was cancelled")
                result["inlineExecutionDevice"] = record.execution_device
                result["authoritativeAcceleratorIsolated"] = (
                    record.authoritative_accelerator_isolated
                )
                return result
            except Exception:
                self._remove_inline_root(record)
                raise
            finally:
                if record.snapshot_state is not None:
                    record.snapshot_state.close()
                    record.snapshot_state = None
                finish()

        with self._inline_lock:
            if record.cancelled:
                self._remove_inline_root(record)
                finish()
                return record
        try:
            with self._inline_lock:
                record.future = self._inline_executor.submit(generate)
        except Exception as error:
            self._remove_inline_root(record)
            record.future = Future()
            record.future.set_exception(error)
            finish()
            return record
        return record

    def _claim_inline_generation(
        self,
        brain: AdaptiveBrain,
        params: Dict[str, Any],
        job_id: str,
    ) -> Optional[Dict[str, Any]]:
        action_id = self._valid_inline_action_id(params.get("neuralActionId"))
        signature = self._inline_signature(params)
        if not action_id or not signature:
            return None
        key = (brain.brain_id, action_id)
        with self._inline_lock:
            record = self._inline_generations.get(key)
        if record is None:
            return None
        with record.preview_emit_lock:
            with self._inline_lock:
                if record.signature != signature:
                    raise RpcFault(-32602, "owned inline artifact operands changed; it must not be regenerated")
                if record.cancelled:
                    raise RpcFault(-32800, "this inline artifact was cancelled; it must not be regenerated")
                record.job_id = job_id
                latest_preview = copy.deepcopy(record.latest_preview)
                future = record.future
            if latest_preview is not None:
                self.notify(
                    "modality-preview",
                    brain_id=brain.brain_id,
                    job_id=job_id,
                    action_id=action_id,
                    sequence=int(latest_preview.get("revision", 0)),
                    progress=float(latest_preview.get("progress", 0.0)),
                    message=str(latest_preview.get("statusLabel", "")),
                    data={"preview": latest_preview},
                )
        if future is None:
            raise RpcFault(-32602, "owned Ask artifact has not reached its authorized snapshot boundary")
        if not future.done():
            raise RpcFault(-32020, "owned inline artifact is still an independent job; neural dispatch never waits for its decoder", {"artifactPending": True})

        try:
            try:
                result = dict(future.result())
            except FutureCancelledError as error:
                raise ModalityGenerationCancelled("owned inline artifact was cancelled before decoder execution") from error
            with self._inline_lock:
                if record.cancelled:
                    raise RpcFault(-32800, "this inline artifact was cancelled")
                # Cancellation and artifact promotion have one atomic ownership
                # boundary. A control never deletes files during publication.
                record.publication_started = True
            if job_id and job_id in self.cancelled_jobs:
                raise RpcFault(-32800, "job was cancelled")
            raw_path = result.get("path")
            if not isinstance(raw_path, str) or not raw_path:
                raise RuntimeError("inline imagination produced no artifact path")
            source = Path(raw_path).resolve()
            artifact_root = (record.staging_root / "artifacts").resolve()
            try:
                source.relative_to(artifact_root)
            except ValueError as error:
                raise RuntimeError(
                    "inline imagination artifact escaped its staging area"
                ) from error
            if not source.is_file():
                raise RuntimeError("inline imagination artifact is missing")
            destination_root = (brain.engine_path / "artifacts").resolve()
            destination_root.mkdir(parents=True, exist_ok=True)
            destination = destination_root / source.name
            while destination.exists():
                destination = destination_root / (
                    uuid.uuid4().hex + source.suffix.lower()
                )
            os.replace(str(source), str(destination))
            result["path"] = str(destination)
            result["neuralActionId"] = action_id
            result["generatedDuringChat"] = True

            for kind, payload, deferred_job_id in record.events.take():
                committed = dict(payload)
                if committed.get("outputPath") == raw_path:
                    committed["outputPath"] = str(destination)
                committed["neuralActionId"] = action_id
                committed["generatedDuringChat"] = True
                brain.events.append(
                    kind,
                    committed,
                    job_id=job_id or deferred_job_id,
                )
            return result
        finally:
            with self._inline_lock:
                self._inline_generations.pop(key, None)
            self._remove_inline_root(record)

    @staticmethod
    def _brain_id(params: Dict[str, Any], required: bool = True) -> str:
        value = params.get("brainId") or params.get("brain_id")
        if value is None and required:
            raise RpcFault(-32602, "params.brainId is required")
        return str(value or "")

    def _storage(self, params: Dict[str, Any], brain_id: str) -> Path:
        raw = params.get("storagePath") or params.get("storage_path")
        if raw:
            return Path(str(raw)).expanduser().resolve()
        return self._default_root() / brain_id

    def stage_ultra_complete_rebind(self, params: Dict[str, Any], job_id: Optional[str] = None):
        """Bounded immutable native staging; never get/create/load a brain."""
        if (not {"source_engine", "destination_engine", "new_brain_id"} <= set(params)
                or set(params) - {"source_engine", "destination_engine", "new_brain_id", "new_brain_name",
                    "omit_agent_checkpoint_id", "omit_agent_turn_id", "omit_agent_action_id", "omit_agent_inherited_execution_id"}
                or any(type(params[key]) is not str or not params[key] or "\0" in params[key] for key in params)
                or sum(key in params for key in ("omit_agent_checkpoint_id", "omit_agent_turn_id", "omit_agent_action_id")) not in {0, 3}
                or "omit_agent_inherited_execution_id" in params and "omit_agent_checkpoint_id" not in params):
            raise RpcFault(-32602, "native identity staging needs exact source/destination/runtime identity")
        from omni_core.ultra_parent_rebind import stage_rebound_complete_parent
        from omni_core.ultra_complete_state import validate_parent
        from omni_core.ultra_state_store import _safe_ancestors, _regular, _json
        from omni_core.offload import ResourcePolicy
        source = _safe_ancestors(Path(params["source_engine"]).absolute())
        destination = Path(params["destination_engine"]).absolute()
        _safe_ancestors(destination.parent)
        path = source / "brain.json"
        info = path.lstat(); _regular(info)
        with self.reserve_stdio_memory(info.st_size * 40 + 65536, "native identity source metadata"):
            metadata = _json(path.read_bytes(), 128)
            validate_parent(metadata)
            config = metadata["config"]
            policy = ResourcePolicy(destination.parent,
                ram_reserve_bytes=config.get("ram_reserve_bytes", 0), disk_reserve_bytes=config.get("disk_reserve_bytes", 0),
                system_ram_share_percent=config.get("system_ram_share_percent", 0),
                storage_bytes_per_second=config.get("storage_bytes_per_second", 0), hardware_tier="ultra-workstation",
                include_accelerator_memory=False, shared_resource_owner_id=params["new_brain_id"],
                shared_storage_pool_bytes=config.get("storage_pool_bytes", 0),
                device_resource_settings=config.get("device_resource_settings"))
        try:
            return stage_rebound_complete_parent(source, destination, params["new_brain_id"], policy=policy,
                new_brain_name=params.get("new_brain_name"), stream_receipt=True,
                agent_fork=(params["omit_agent_checkpoint_id"], params["omit_agent_turn_id"], params["omit_agent_action_id"],
                            *((params["omit_agent_inherited_execution_id"],) if "omit_agent_inherited_execution_id" in params else ()))
                    if "omit_agent_checkpoint_id" in params else None)
        except BaseException as error:
            if getattr(error, "retirement_owner", None) is not None:
                raise RpcFault(-32020, "native identity stage retains retryable resource ownership",
                    {"nativeStageRetirementPending": True,
                     "stagePath": getattr(error, "ultra_failed_stage_path", str(destination)),
                     "sourceUnaffected": True}) from error
            raise

    def _owner_lease(
        self, brain_id: str, storage: Path
    ) -> Tuple[BrainOwnerLease, bool]:
        if self.worker_role != "neural":
            raise RpcFault(-32601, "inspection workers cannot own neural state")
        with self._brain_lease_guard:
            current = self._brain_leases.get(brain_id)
            if current is not None:
                if current.storage_path != storage.resolve():
                    raise RpcFault(-32602, "brainId is already leased at another storagePath")
                current.assert_exclusive()
                return current, False
            try:
                lease = BrainOwnerLease(storage).acquire()
            except BrainLeaseBusy as error:
                raise RpcFault(-32009, str(error)) from error
            self._brain_leases[brain_id] = lease
            return lease, True

    def _release_owner_lease(self, brain_id: str) -> None:
        with self._brain_lease_guard:
            lease = self._brain_leases.pop(brain_id, None)
        if lease is not None:
            lease.release()

    def _release_all_owner_leases(self) -> None:
        with self._brain_lease_guard:
            brain_ids = list(self._brain_leases)
        for brain_id in brain_ids:
            self._release_owner_lease(brain_id)

    def _prune_verified_abandoned_live_caches(
        self, brain_id: str, brain: AdaptiveBrain, lease: BrainOwnerLease
    ) -> None:
        """Clean only exact owned derived paths after verified reconstruction.

        This is called only for this worker's first load of the brain, before
        publishing the new object in ``self.brains``. The exclusive lease
        excludes other neural workers; the local checks exclude old objects
        and inline jobs. A missing proof leaves cache bytes untouched.
        """

        rebuilt = getattr(brain, "_verified_paged_rebuild", None)
        if rebuilt is None:
            return
        from omni_core.live_paging_migration import (
            prune_abandoned_live_paging_cache,
        )

        cache_parent = brain.engine_path / "state" / "live-substrate-cache"
        if not cache_parent.is_dir() or cache_parent.is_symlink():
            return
        def candidate_paths():
            yield cache_parent
            for child in cache_parent.iterdir():
                if (
                    child.is_dir() and not child.is_symlink()
                    and len(child.name) == 32
                    and all(character in "0123456789abcdef" for character in child.name)
                ):
                    yield child
        outcomes: List[Dict[str, Any]] = []
        for candidate in candidate_paths():
            for target in ("staging", "live"):
                def no_consumers(path: Path, owned_child: Path = candidate) -> bool:
                    try:
                        lease.assert_exclusive()
                    except (OSError, RuntimeError):
                        return False
                    if (
                        self.brains.get(brain_id) is not None
                        or brain_id in self._ever_loaded_brains
                        or path.parent.resolve() != owned_child.resolve()
                    ):
                        return False
                    with self._inline_lock:
                        if any(
                            item.brain_id == brain_id
                            for item in self._inline_generations.values()
                        ):
                            return False
                    current_cache = getattr(
                        brain, "_live_paging_cache_directory", None
                    )
                    if current_cache is not None and path.is_relative_to(
                        Path(current_cache).resolve()
                    ):
                        return False
                    return True

                try:
                    result = prune_abandoned_live_paging_cache(
                        candidate,
                        brain.engine_path,
                        verified_rebuild=rebuilt,
                        target=target,
                        no_consumers=no_consumers,
                    )
                    if result.get("removed"):
                        outcomes.append({"target": target, "removed": True})
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    # A derived cache is never recovery authority. A failed
                    # exact proof must not block loading the verified brain or
                    # become permission to delete an unrecognized directory.
                    outcomes.append({
                        "target": target, "removed": False,
                        "reason": type(error).__name__,
                    })
        brain._derived_cache_prune_outcomes = outcomes

    def _get(self, params: Dict[str, Any], *, allow_load: bool = False, runtime_config=None) -> AdaptiveBrain:
        brain_id = self._brain_id(params)
        storage = self._storage(params, brain_id)
        existing = self.brains.get(brain_id)
        if existing is not None:
            from omni_core.ultra_inherited_imagination_deferred import require_no_unsettled_deferred_operation
            require_no_unsettled_deferred_operation(existing)
            if existing.storage_path != storage:
                raise RpcFault(
                    -32602,
                    "brainId is already loaded from a different storagePath",
                )
            if getattr(existing, "_native_execution_restore_required", False):
                raise RpcFault(-32020, "Native placement restore requires explicit Unload; the worker was not restarted", {"reloadRequired": True})
            if getattr(existing, "_connected_recovery_required", False):
                # Failed cross-region admissions cannot leave a warm object
                # available to another action. This path is never entered for
                # ordinary Stop/Steer after an accepted input committed.
                self._discard_inline_generations(brain_id)
                self.brains.pop(brain_id, None)
                existing.close()
            else:
                self._owner_lease(brain_id, storage)
                return bind_trusted_backend_brain(self, existing)
        if not allow_load:
            raise RpcFault(-32004, "Explicit Load is required before neural work; no brain was implicitly loaded")
        # A hard process interruption can leave only disposable inline media
        # staging behind. It is never an authoritative brain artifact and is
        # removed before the persistent checkpoint is opened again.
        # Runtime requests are deliberately load-only.  The desktop repository
        # document becomes visible before neural initialization has
        # finished verification/materialization, so idle cognition (or any
        # other eager runtime caller) can legitimately arrive in that window.
        # Treating its public config as permission to create used to let that
        # request win the race and persist a blank/default cortex before the
        # authoritative builder request arrived.  Only the explicit ``create``
        # RPC below may initialize neural state.
        if not (storage / "engine" / "brain.json").is_file():
            raise RpcFault(
                -32004,
                "brain is not initialized; an explicit create request must "
                "complete before load or runtime operations",
            )
        lease, newly_acquired = self._owner_lease(brain_id, storage)
        try:
            self._clear_inline_staging(storage / "engine")
            self._clear_preview_cache(storage / "engine")
            brain = AdaptiveBrain.load(storage, expected_brain_id=brain_id,
                **({"runtime_config": runtime_config} if runtime_config is not None else {}))
            if newly_acquired and brain_id not in self._ever_loaded_brains:
                self._prune_verified_abandoned_live_caches(
                    brain_id, brain, lease
                )
            lease.assert_exclusive()
        except BaseException:
            if "brain" in locals():
                try:
                    brain.close()
                except Exception:
                    pass
            if newly_acquired:
                self._release_owner_lease(brain_id)
            raise
        self.brains[brain_id] = brain
        self._ever_loaded_brains.add(brain_id)
        return bind_trusted_backend_brain(self, brain)

    def _builder_config(
        self, params: Dict[str, Any], raw_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        merged = dict(raw_config)
        if params.get("hardwareTier"):
            merged["hardwareTier"] = str(params["hardwareTier"])
        if params.get("origin"):
            merged["origin_kind"] = str(params["origin"])
        modalities = params.get("modalities")
        if isinstance(modalities, list):
            selected = {str(value) for value in modalities}
            merged["vision_enabled"] = "vision" in selected
            merged["image_enabled"] = "image" in selected
            merged["audio_enabled"] = "audio" in selected
            merged["video_enabled"] = "video" in selected
        tier = str(merged.get("hardwareTier", "personal"))
        if "device" not in merged and tier in {"gpu", "workstation"}:
            # Hardware discovery is not proof of a direct packed kernel.
            # CUDA/DirectML explicit requests retain the admitted CPU-tile
            # fallback, but Auto must not pay transfers for every projection
            # and label generic Torch availability native acceleration.
            merged["device"] = "mps" if (
                self._mps_available() and callable(getattr(getattr(torch, "mps", None), "compile_shader", None))
            ) else "cpu"
        return merged

    @staticmethod
    def _build_config_identity(config: OmniConfig) -> Dict[str, Any]:
        return {
            field_name: getattr(config, field_name)
            for field_name in _BUILD_CONFIG_IDENTITY_FIELDS
        }

    @classmethod
    def _build_config_mismatches(
        cls,
        actual: OmniConfig,
        expected: OmniConfig,
    ) -> List[str]:
        actual_identity = cls._build_config_identity(actual)
        expected_identity = cls._build_config_identity(expected)
        return [
            field_name
            for field_name in _BUILD_CONFIG_IDENTITY_FIELDS
            if actual_identity[field_name] != expected_identity[field_name]
        ]

    @classmethod
    def _preflight_existing_build_config(
        cls,
        storage: Path,
        expected: OmniConfig,
    ) -> None:
        """Reject a valid but non-matching checkpoint before create finalizes it.

        Corrupt/incomplete metadata is left to ``AdaptiveBrain.load`` so its
        existing recovery and validation remain authoritative.  This bounded
        read exists only to keep a valid custom profile from reaching the
        idempotent finalize path.
        """

        metadata_path = storage / "engine" / "brain.json"
        if not metadata_path.is_file():
            return
        try:
            metadata_bytes = int(metadata_path.stat().st_size)
        except OSError:
            return
        if metadata_bytes > BACKGROUND_IDLE_MAX_METADATA_BYTES:
            raise RpcFault(
                -32602,
                "existing brain metadata exceeds the bounded Build preflight",
            )
        try:
            payload = metadata_path.read_bytes()
        except OSError:
            return
        if len(payload) > BACKGROUND_IDLE_MAX_METADATA_BYTES:
            raise RpcFault(
                -32602,
                "existing brain metadata exceeds the bounded Build preflight",
            )
        try:
            metadata = json.loads(payload.decode("utf-8"))
            raw_config = (
                metadata.get("config") if isinstance(metadata, dict) else None
            )
            if not isinstance(raw_config, dict):
                return
            actual = OmniConfig.from_dict(raw_config)
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            return
        mismatches = cls._build_config_mismatches(actual, expected)
        if mismatches:
            raise RpcFault(
                -32602,
                "existing brain architecture does not match the requested "
                "versioned hardwareTier profile: %s" % ", ".join(mismatches),
            )

    @staticmethod
    def _mps_available() -> bool:
        backend = getattr(getattr(torch, "backends", None), "mps", None)
        if backend is None:
            return False
        try:
            return bool(backend.is_built() and backend.is_available())
        except (AttributeError, RuntimeError):
            return False

    @staticmethod
    def _directml_available() -> bool:
        try:
            import torch_directml

            torch_directml.device()
            return True
        except (ImportError, RuntimeError):
            return False

    def health(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del params, request_id
        if self.worker_role == "inspection":
            return {
                "ready": True,
                "worker": "python-inspection",
                "engineVersion": __version__,
                "protocolVersion": PROTOCOL_VERSION,
                "detail": "Read-only persisted substrate inspection worker is ready.",
                "pythonVersion": platform.python_version(),
                "platform": platform.platform(),
                "operatingSystem": sys.platform,
                "capabilities": {
                    "persistedSubstrateInspection": True,
                    "neuralMutation": False,
                },
                "loadedBrains": 0,
            }
        cuda = torch.cuda.is_available()
        mps = self._mps_available()
        from omni_core.packed_native_kernel import native_packed_kernel_available
        kernel_error = None
        try:
            packed_cpu = native_packed_kernel_available()
        except (OSError, RuntimeError, ValueError) as error:
            packed_cpu = False
            kernel_error = str(error)
        return {
            "ready": packed_cpu,
            "worker": "python",
            "engineVersion": __version__,
            "protocolVersion": PROTOCOL_VERSION,
            "detail": ("Python OmniCortex neural worker is ready." if packed_cpu else
                "The native packed CPU kernel is unavailable. Rebuild the worker package or run scripts/build-native-kernels.py for a source checkout."),
            "pythonVersion": platform.python_version(),
            "torchVersion": torch.__version__,
            "platform": platform.platform(),
            "operatingSystem": sys.platform,
            "capabilities": {
                "cpu": True,
                "nativePackedKernels": {
                    "cpu": packed_cpu,
                    "metal": bool(mps and hasattr(torch.mps, "compile_shader")),
                    "cuda": False,
                    "expandedWeightMatrix": False,
                    "error": kernel_error,
                },
                "cuda": cuda,
                "cudaDevices": torch.cuda.device_count() if cuda else 0,
                "mps": mps,
                "directml": self._directml_available(),
                "distributed": bool(torch.distributed.is_available()),
                "safetensors": True,
                "sqliteEventLog": True,
                "modalities": ["vision", "image", "audio", "video"],
            },
            "loadedBrains": len(self.brains),
        }

    def hardware_topology(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        if self.worker_role != "neural":
            raise RpcFault(-32601, "Device topology uses the neural runtime's actual backends")
        if set(params) - {"measure", "probeBudgetBytes", "storageDirectories", "probeDeviceIds"}:
            raise RpcFault(-32602, "Device topology accepts hardware fields only")
        measure = params.get("measure", False)
        budget = params.get("probeBudgetBytes", 0)
        paths = params.get("storageDirectories", [])
        if type(measure) is not bool or type(budget) is not int or budget < 0 or not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            raise RpcFault(-32602, "Invalid bounded device topology request")
        if measure and any(record.future is not None and not record.future.done() for record in getattr(self, "_inline_generations", {}).values()):
            raise RpcFault(-32010, "Device measurement waits for active inline generation to finish")
        from omni_core.device_topology import collect_device_topology
        from omni_core.offload import ResourcePolicy
        policy = ResourcePolicy(self._default_root(), include_accelerator_memory=False)
        try:
            return collect_device_topology(policy=policy, storage_paths=paths, measure=measure,
                probe_budget_bytes=budget, cancelled=self._cooperative_cancel.is_set,
                probe_device_ids=params.get("probeDeviceIds"))
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"hardwareMeasurementCancelled": True}) from error
        except (ValueError, OSError) as error:
            raise RpcFault(-32602, str(error)) from error

    def hardware_projection_profile(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        """Explicit, main-owned hardware measurement; never loads a brain."""
        del request_id
        if self.worker_role != "neural":
            raise RpcFault(-32601, "Projection profiling is not an inspection operation")
        if set(params) - {"device", "ramBudgetBytes", "hardwareTier"}:
            raise RpcFault(-32602, "Projection profiling accepts hardware fields only")
        device = params.get("device", "cpu")
        budget = params.get("ramBudgetBytes")
        tier = params.get("hardwareTier", "personal")
        if not isinstance(device, str) or re.fullmatch(r"cpu|mps|directml|cuda(?::[0-9]+)?", device) is None:
            raise RpcFault(-32602, "Projection profiling device is invalid")
        if type(budget) is not int or not 1 <= budget <= (1 << 53) - 1:
            raise RpcFault(-32602, "Projection profiling requires a measured positive RAM envelope")
        if not isinstance(tier, str) or tier not in {"micro", "personal", "gpu", "workstation"}:
            raise RpcFault(-32602, "Projection profiling tier is invalid")
        with getattr(self, "_inline_lock", nullcontext()):
            if any(record.future is not None and not record.future.done()
                   for record in getattr(self, "_inline_generations", {}).values()):
                return {"available": False, "reason": "hardware-measurement-deferred-active-inline-job"}
        from omni_core.native_compute_profile import profile_native_projection_compute
        from omni_core.offload import ResourcePolicy
        policy = ResourcePolicy(self._default_root(), hardware_tier=tier)

        def reserve(byte_count: int, actual_device: str) -> None:
            status = policy.status(estimated_ram_bytes=byte_count)
            free = status.get("acceleratorFreeMemoryBytes")
            accelerator_reserve = max(256 * 1024 * 1024, int(status.get("acceleratorTotalMemoryBytes") or 0) // 10)
            if (status["memoryPressure"] or int(status.get("projectedProcessMemoryBytes") or 0) > budget
                or actual_device != "cpu" and isinstance(free, int) and free < byte_count + accelerator_reserve):
                raise NeuralStateResourcePause("Hardware projection measurement waits for its admitted memory envelope", status)
        try:
            return profile_native_projection_compute(
                device=device, reserve=reserve, cancelled=self._cooperative_cancel.is_set,
            )
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"hardwareMeasurementCancelled": True, "safeBoundary": True}) from error
        except NeuralStateResourcePause as error:
            return {"available": False, "reason": "hardware-measurement-memory-admission", "status": error.status}

    def _regional_loaded_owner(self, params, extra):
        if self.worker_role != "neural":
            raise RpcFault(-32601, "Regional execution requires the already-loaded neural owner")
        if set(params) - ({"brainId", "storagePath"} | set(extra)):
            raise RpcFault(-32602, "Regional execution accepts reviewed hardware fields only")
        return self._get(params)  # Default allow_load=False; never starts a brain.

    def regional_execution_prepare(self, params, request_id):
        del request_id
        brain = self._regional_loaded_owner(params, {"start", "count", "topology"})
        return brain.regional_execution_prepare(start=params.get("start", 0), count=params.get("count", 64), topology=params.get("topology"))

    def regional_execution_status(self, params, request_id):
        del request_id
        return self._regional_loaded_owner(params, set()).regional_execution_status()

    def regional_execution_activate(self, params, request_id):
        del request_id
        return self._regional_loaded_owner(params, {"reviewed"}).regional_execution_activate(params.get("reviewed"))

    def regional_execution_deactivate(self, params, request_id):
        del request_id
        return self._regional_loaded_owner(params, {"epoch"}).regional_execution_deactivate(epoch=params.get("epoch"))

    def _decoder_loaded_owner(self, params, extra):
        brain = self._regional_loaded_owner(params, extra)
        with getattr(self, "_inline_lock", nullcontext()):
            if any(record.brain_id == brain.brain_id and record.future is not None and not record.future.done()
                   for record in getattr(self, "_inline_generations", {}).values()):
                raise RpcFault(-32020, "Decoder calibration awaits the independent inline job; no job was stopped or restarted")
        return brain

    def decoder_execution_capture_next(self, params, request_id):
        del request_id
        brain = self._decoder_loaded_owner(params, {"acknowledgeCudaCpuTileFallback"})
        return brain.decoder_execution_capture_next(acknowledge_cuda=params.get("acknowledgeCudaCpuTileFallback", False))

    def decoder_execution_prepare(self, params, request_id):
        del request_id
        return self._decoder_loaded_owner(params, {"topology"}).decoder_execution_prepare(topology=params.get("topology"))

    def decoder_execution_calibrate(self, params, request_id):
        del request_id
        brain = self._decoder_loaded_owner(params, {"operationId", "reviewed", "samplesPerCandidate"})
        try:
            return brain.decoder_execution_calibrate(operation_id=params.get("operationId"), reviewed=params.get("reviewed"),
                samples_per_candidate=params.get("samplesPerCandidate", 3))
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"decoderExecutionCancelled": True, "supplyingChatCancelled": False,
                "operationId": params.get("operationId"), "safeBoundary": True}) from error

    def decoder_execution_apply(self, params, request_id):
        del request_id
        return self._decoder_loaded_owner(params, {"proposalId", "proposalSha256"}).decoder_execution_apply(
            proposal_id=params.get("proposalId"), proposal_sha256=params.get("proposalSha256"))

    def _decoder_control_owner(self, params, extra):
        # Flags-only lane: no _get, Torch, policy/fence inspection, owner Load,
        # mutation, generic cancellation, or supervisor replacement.
        if self.worker_role != "neural" or set(params) - ({"brainId", "storagePath"} | set(extra)):
            raise RpcFault(-32602, "invalid decoder metadata control fields")
        brain_id = self._brain_id(params)
        brain = self.brains.get(brain_id)
        if brain is None or brain.storage_path != self._storage(params, brain_id):
            raise RpcFault(-32004, "decoder metadata requires its exact already-loaded owner")
        return brain

    def decoder_execution_status(self, params, request_id=None):
        del request_id
        return self._decoder_control_owner(params, set()).decoder_execution_status()

    def decoder_execution_stop(self, params, request_id=None):
        del request_id
        return self._decoder_control_owner(params, {"operationId"}).decoder_execution_stop(operation_id=params.get("operationId"))

    def decoder_execution_release_stopped(self, params, request_id=None):
        del request_id
        # Normal serialized method (NOT transport's flags-only allowlist).
        return self._decoder_control_owner(params, {"operationId"}).decoder_execution_release_stopped(operation_id=params.get("operationId"))

    def cached_decoder_execution_prepare(self, params, request_id):
        del request_id
        return self._decoder_loaded_owner(params, {"topology", "acknowledgeCudaCpuTileFallback"}).cached_decoder_execution_prepare(
            topology=params.get("topology"), acknowledge_cuda=params.get("acknowledgeCudaCpuTileFallback", False))

    def cached_decoder_execution_arm(self, params, request_id):
        del request_id
        return self._decoder_loaded_owner(params, {"operationId", "reviewed", "samplesPerCandidate"}).cached_decoder_execution_arm(
            operation_id=params.get("operationId"), reviewed=params.get("reviewed"), samples=params.get("samplesPerCandidate", 3))

    def cached_decoder_execution_status(self, params, request_id=None):
        del request_id
        return self._decoder_control_owner(params, set()).cached_decoder_execution_status()

    def cached_decoder_execution_stop(self, params, request_id=None):
        del request_id
        return self._decoder_control_owner(params, {"operationId"}).cached_decoder_execution_stop(operation_id=params.get("operationId"))

    def native_operation_auto_prepare(self, params, request_id):
        del request_id
        brain = self._decoder_loaded_owner(params, {"topology", "acknowledgeCudaCpuTileFallback"})
        brain._native_operation_auto_cancel_flags = getattr(self, "_cooperative_cancel", None)
        brain._native_operation_auto_codec_gateway = getattr(self, "_codec_gateway", None)
        return brain.native_operation_auto_prepare(
            topology=params.get("topology"), acknowledge_cuda=params.get("acknowledgeCudaCpuTileFallback", False))

    def native_operation_auto_arm(self, params, request_id):
        del request_id
        brain = self._decoder_loaded_owner(params, {"operationId", "reviewed", "samplesPerCandidate"})
        brain._native_operation_auto_cancel_flags = getattr(self, "_cooperative_cancel", None)
        brain._native_operation_auto_codec_gateway = getattr(self, "_codec_gateway", None)
        result = brain.native_operation_auto_arm(
            operation_id=params.get("operationId"), reviewed=params.get("reviewed"), samples=params.get("samplesPerCandidate", 3))
        import weakref
        controller = getattr(brain, "_native_operation_auto", None)
        if controller is not None:
            previous = tuple(reference for reference in getattr(self, "_private_media_controllers", ())
                if reference() is not None and reference() is not controller)
            self._private_media_controllers = (*previous, weakref.ref(controller))
        return result

    def retire_private_native_work(self):
        # Reader lane: immutable weak-reference tuple and flags only. The
        # serial lane owns all tensor, directory and resource-lease cleanup.
        for reference in getattr(self, "_private_media_controllers", ()):
            controller = reference()
            if controller is not None: controller.retire_private_media("new-normal-worker-request")

    def step_private_native_work(self):
        # The real RPC response has already been sent. Never overlap private
        # comparisons with inline generation or a new normal neural request.
        controllers = tuple(reference for reference in getattr(self, "_private_media_controllers", ()) if reference() is not None)
        self._private_media_controllers = controllers
        with getattr(self, "_inline_lock", nullcontext()):
            active_inline = any(not record.finished.is_set() for record in getattr(self, "_inline_generations", {}).values())
        for reference in controllers:
            controller = reference()
            if controller is None: continue
            if active_inline:
                controller.retire_private_media("live-inline-generation-has-priority")
                controller.release_private_media()
                continue
            try:
                if controller.step_private_media(): return True
            except Exception as error:
                # An idle comparison has no RPC to fail and must never kill
                # the loaded worker. The exact-restore-required owner remains
                # paused for explicit Unload instead of an automatic reload.
                controller.retire_private_media("private-owner-restore-or-comparison-failed")
                controller.release_private_media()
                sys.stderr.write("private native media comparison paused: %s\n" % type(error).__name__)
                sys.stderr.flush()
        return False

    def native_operation_auto_status(self, params, request_id=None):
        del request_id
        return self._decoder_control_owner(params, set()).native_operation_auto_status()

    def native_operation_auto_plans(self, params, request_id=None):
        del request_id
        return self._decoder_control_owner(params, {"after", "limit"}).native_operation_auto_plans(after=params.get("after"), limit=params.get("limit", 32))

    def native_operation_auto_stop(self, params, request_id=None):
        del request_id
        return self._decoder_control_owner(params, {"operationId"}).native_operation_auto_stop(operation_id=params.get("operationId"))

    def native_operation_auto_release_stopped(self, params, request_id=None):
        del request_id
        # Resource/tensor-scope cleanup remains serial, never flags-only.
        return self._decoder_control_owner(params, {"operationId"}).native_operation_auto_release_stopped(operation_id=params.get("operationId"))

    def _stdio_resource_policy(self):
        """Read-only trusted global quota; never load/mutate a brain to parse RPC."""
        policy = getattr(self, "_protocol_resource_policy", None)
        if policy is None:
            from omni_core.offload import ResourcePolicy
            policy = self._protocol_resource_policy = ResourcePolicy(
                self._default_root(), system_ram_share_percent=100,
                include_accelerator_memory=False,
                shared_resource_owner_id="stdio:%d" % os.getpid(),
            )
        return policy

    def reserve_stdio_memory(self, byte_count: int, operation: str):
        return self._stdio_resource_policy().reserve_ram(byte_count, operation)

    def stdio_memory_headroom(self):
        status = self._stdio_resource_policy().status()
        if not status.get("ramAdmissionVerified"):
            return 0
        if status.get("separateOwnerMemoryAccounting"):
            return max(0, min(
                int(status.get("ownerRamHeadroomBytes") or 0),
                int(status.get("globalRamHeadroomBytes") or 0),
                int(status.get("availableMemoryBytes") or 0) - int(status.get("ramReserveBytes") or 0),
            ))
        return max(0, min(
            int(status["systemRamBudgetBytes"]) - int(status.get("admissionResidentMemoryBytes") or 0)
            - int((status.get("sharedQuota") or {}).get("ramEscrowBytes", 0)),
            int(status.get("availableMemoryBytes") or 0) - int(status.get("ramReserveBytes") or 0),
        ))

    def configure_video_runtime(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        if self.worker_role != "neural":
            raise RpcFault(-32601, "Video runtime selection is not an inspection operation")
        try:
            gateway = getattr(self, "_codec_gateway", None)
            if gateway is None:
                gateway = self._codec_gateway = CodecRuntimeGateway(self._notify_codec_runtime)
            return gateway.configure(params, cancelled=self._cooperative_cancel.is_set)
        except (VideoRuntimeConfigurationCancelled, CodecRuntimeCancelled) as error:
            raise RpcFault(-32800, str(error)) from error
        except (ValueError, OSError) as error:
            raise RpcFault(-32602, str(error)) from error

    @staticmethod
    def _native_builder_metadata(params: Dict[str, Any], raw_config: Dict[str, Any]) -> Dict[str, Any]:
        if "nativeArchitecture" in raw_config:
            from omni_core.native_architecture import validate_native_architecture
            trusted = params.get("nativeArchitecture")
            try:
                if trusted is None:
                    raise ValueError("embedded native architecture needs the trusted top-level descriptor")
                if isinstance(trusted, dict) and trusted.get("formatVersion") == 3:
                    from omni_core.ultra_native_architecture import validate_ultra_native_architecture
                    validate = validate_ultra_native_architecture
                else: validate = validate_native_architecture
                top = validate(trusted)
                embedded = validate(raw_config["nativeArchitecture"])
                if top != embedded:
                    raise ValueError("embedded and trusted native architecture descriptors differ")
            except (ValueError, TypeError, KeyError) as error:
                raise RpcFault(-32602, str(error)) from error
            raw_config = dict(raw_config)
            del raw_config["nativeArchitecture"]
        return raw_config

    def create(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        brain_id = self._brain_id(params, required=False) or uuid.uuid4().hex
        storage = self._storage(params, brain_id)
        raw_config = params.get("config") or {}
        if not isinstance(raw_config, dict):
            raise RpcFault(-32602, "params.config must be an object")
        raw_config = self._native_builder_metadata(params, raw_config)
        # A new Build selects one versioned architecture through hardwareTier.
        # Snake-case tensor-shape fields belong only to persisted checkpoints
        # and explicit research constructors.  Reject them here instead of
        # silently accepting a caller-authored model behind the Studio UI.
        private_architecture_fields = {
            "vocab_size",
            "max_seq_len",
            "d_model",
            "n_heads",
            "n_layers",
            "d_ff",
            "dropout",
            "idea_dim",
            "vsa_dim",
            "router_neurons",
            "hardware_tier",
        }
        supplied_private_fields = sorted(
            private_architecture_fields.intersection(raw_config)
        )
        if supplied_private_fields:
            raise RpcFault(
                -32602,
                "new brain architecture is resolved from the versioned "
                "hardwareTier profile; private fields are not accepted: %s"
                % ", ".join(supplied_private_fields),
            )
        declared_tiers = [
            str(value)
            for value in (
                params.get("hardwareTier"),
                raw_config.get("hardwareTier"),
            )
            if value is not None
        ]
        if any(
            value not in {"micro", "personal", "gpu", "workstation", "ultra-workstation"}
            for value in declared_tiers
        ):
            raise RpcFault(-32602, "new brain hardwareTier is invalid")
        if len(set(declared_tiers)) > 1:
            raise RpcFault(
                -32602,
                "new brain hardwareTier declarations do not match",
            )
        declared_modalities = params.get("modalities")
        if declared_modalities is not None and (
            not isinstance(declared_modalities, list)
            or any(
                not isinstance(value, str)
                or value not in {"vision", "image", "audio", "video"}
                for value in declared_modalities
            )
        ):
            raise RpcFault(-32602, "new brain modalities are invalid")
        # Validate the caller's declared origin before from_external applies
        # its safe new-build defaults.
        declared_origins = [
            value
            for value in (
                params.get("origin"),
                raw_config.get("origin"),
                raw_config.get("origin_kind"),
            )
            if value is not None
        ]
        if any(str(value) != "ground-up" for value in declared_origins):
            raise RpcFault(
                -32602,
                "Build requires the locally initialized OmniCortex configuration",
            )
        if any(
            key in container
            for container in (params, raw_config)
            for key in ("foundationModelId", "foundation_model_id")
        ):
            raise RpcFault(
                -32602,
                "Build does not accept a foundation model",
            )
        config = OmniConfig.from_external(
            self._builder_config(params, raw_config),
            native_architecture=params.get("nativeArchitecture"),
        )
        if config.origin_kind != "ground-up":
            raise RpcFault(
                -32602,
                "Build requires a locally initialized OmniCortex native core",
            )
        self._preflight_existing_build_config(storage, config)
        _lease, newly_acquired = self._owner_lease(brain_id, storage)
        stream_id = str(params.get("streamId", "")).strip()
        build_sequence = 0

        def build_progress(
            phase: str,
            value: float,
            message: str,
            metrics: Dict[str, Any],
        ) -> None:
            nonlocal build_sequence
            payload_metrics = dict(metrics)
            initial_checksum = getattr(build_progress, "initial_checksum", "")
            current_checksum = str(payload_metrics.pop("parameterChecksum", ""))
            if not initial_checksum and current_checksum:
                setattr(build_progress, "initial_checksum", current_checksum)
                initial_checksum = current_checksum
            payload_metrics["parameterChecksumChanged"] = bool(
                initial_checksum
                and current_checksum
                and current_checksum != initial_checksum
            )
            self.notify(
                "build-progress",
                brain_id=brain_id,
                stream_id=stream_id,
                sequence=build_sequence,
                progress=value,
                message=message,
                data={"phase": phase, "metrics": payload_metrics},
            )
            build_sequence += 1

        try:
            self._discard_inline_generations(brain_id)
            self._clear_inline_staging(storage / "engine")
            brain = AdaptiveBrain.create(
                brain_id,
                storage,
                config,
                progress=build_progress if stream_id else None,
                # Only the public worker Build boundary runs the production local
                # curriculum. Low-level test/research construction remains fast.
                initialize_ground_up=True,
            )
        except BaseException:
            if newly_acquired:
                self._release_owner_lease(brain_id)
            raise
        mismatches = self._build_config_mismatches(brain.config, config)
        if mismatches:
            try:
                brain.close()
            except Exception:
                # The identity violation remains the authoritative failure;
                # cleanup cannot make the loaded checkpoint acceptable.
                pass
            if self.brains.get(brain_id) is brain:
                self.brains.pop(brain_id, None)
            if newly_acquired:
                self._release_owner_lease(brain_id)
            raise RpcFault(
                -32602,
                "created brain architecture does not match the requested "
                "versioned hardwareTier profile: %s" % ", ".join(mismatches),
            )
        self.brains[brain_id] = brain
        self._ever_loaded_brains.add(brain_id)
        bind_trusted_backend_brain(self, brain)
        self.notify(
            "brain-created",
            brain_id=brain_id,
            progress=1.0,
            message="OmniCortex native core initialized and locally trained.",
        )
        return brain.summary()

    def _require_pending_idle_output_settled(self, params: Dict[str, Any]) -> None:
        """Refuse before source/lease/policy effects, preserving the target."""
        from omni_core.idle_output_custody import require_no_pending_idle_output, IdleOutputDeliveryPending
        from omni_core.chat_output_custody import (require_no_pending_chat_output,
            ChatOutputMaterializationPending, ChatOutputSourcePending, ChatOutputDeliveryPending, ChatOutputCheckpointPending)
        from omni_core.chat_saved_origin_refusal import require_no_pending_saved_origin_refusal
        from omni_core.best_work_cleanup import BestWorkCleanupPending, retry_best_work_retirements
        loaded = self.brains.get(self._brain_id(params))
        if loaded is not None:
            from omni_core.ultra_inherited_imagination_observation import (
                InheritedArtifactLearningPending, require_inherited_artifact_learning_entry)
            try:
                require_inherited_artifact_learning_entry(self, loaded, params)
                require_no_pending_idle_output(loaded)
                require_no_pending_chat_output(loaded)
                require_no_pending_saved_origin_refusal(loaded)
                from omni_core.standard_action_selection import retry_standard_action_cleanup
                from omni_core.standard_action_outcome import retry_standard_observed_outcome_cleanup
                retry_standard_action_cleanup(loaded)
                # Settle only the actual earlier observed-association owner.
                # UNKNOWN keeps this same brain held; no learner is replayed.
                retry_standard_observed_outcome_cleanup(loaded)
                retry_best_work_retirements(loaded)
            except (IdleOutputDeliveryPending, ChatOutputMaterializationPending, ChatOutputSourcePending, ChatOutputDeliveryPending, ChatOutputCheckpointPending,
                    InheritedArtifactLearningPending, BestWorkCleanupPending) as error:
                raise RpcFault(-32021, str(error), error.data) from error

    def load(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        self._require_pending_idle_output_settled(params)
        from omni_core.basic_failure_recovery import retry_basic_failed_operation
        previous = self.brains.get(self._brain_id(params))
        if previous is not None:
            retry_basic_failed_operation(previous)
        brain = self._get(params, allow_load=True, runtime_config=params.get("config"))
        store = self._execution_store(params, brain=brain)
        saved = store.current()
        if "config" in params:
            try:
                runtime = self.reviewed_execution_runtime_config(brain, params["config"], store=store)
            except ValueError as error:
                raise RpcFault(-32602, str(error)) from error
            brain.update_config(runtime, persist_if_unchanged=False, include_summary=False)
            if saved is not None and saved["status"] == "suspended":
                from omni_core.execution_checkpoint import binding_for
                if saved["bindingId"] != binding_for(brain, saved["frontier"]["turnId"]):
                    raise RpcFault(-32602, "Reviewed runtime settings changed the paused neural checkpoint; exact continuation refused")
        store.mark_loaded()
        from omni_core.connected_execution import connected_execution_status
        if not (saved is not None and saved["status"] == "suspended") and not connected_execution_status(brain)["rootMutationHeld"]:
            brain._owned_activity_clock().resume()
        if self._cooperative_cancel.is_set():
            raise RpcFault(
                -32800,
                "brain load was cancelled after reaching a safe boundary",
                {"cancelled": True, "safeBoundary": True, "warm": True},
            )
        return brain.summary()

    def reload(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        self._require_pending_idle_output_settled(params)
        brain_id = self._brain_id(params)
        storage = self._storage(params, brain_id)
        from omni_core.idle_output_custody import require_no_pending_idle_output, IdleOutputDeliveryPending
        previous = self.brains.get(brain_id)
        try:
            if previous is not None:
                require_no_pending_idle_output(previous)
        except IdleOutputDeliveryPending as error:
            raise RpcFault(-32021, str(error), error.data) from error
        _lease, _newly_acquired = self._owner_lease(brain_id, storage)
        try:
            if previous is not None:
                from omni_core.basic_failure_recovery import retry_basic_failed_operation
                retry_basic_failed_operation(previous)
            self._discard_inline_generations(brain_id)
            previous = self.brains.get(brain_id)
            if previous is not None:
                previous.close()
                if self.brains.get(brain_id) is not previous:
                    raise RuntimeError("brain identity changed during reload retirement")
                del self.brains[brain_id]
            self._clear_inline_staging(storage / "engine")
            brain = AdaptiveBrain.load(storage, expected_brain_id=brain_id)
        except BaseException:
            if self.brains.get(brain_id) is None:
                self._release_owner_lease(brain_id)
            raise
        self.brains[brain_id] = brain
        self._ever_loaded_brains.add(brain_id)
        bind_trusted_backend_brain(self, brain)
        return brain.summary()

    def unload(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        self._require_pending_idle_output_settled(params)
        brain_id = self._brain_id(params)
        from omni_core.idle_output_custody import require_no_pending_idle_output, IdleOutputDeliveryPending
        previous = self.brains.get(brain_id)
        try:
            if previous is not None:
                require_no_pending_idle_output(previous)
        except IdleOutputDeliveryPending as error:
            raise RpcFault(-32021, str(error), error.data) from error
        if previous is not None:
            from omni_core.basic_failure_recovery import retry_basic_failed_operation
            retry_basic_failed_operation(previous)
        self._discard_inline_generations(brain_id)
        previous = self.brains.get(brain_id)
        if previous is not None:
            previous.close()
            if self.brains.get(brain_id) is not previous:
                raise RuntimeError("brain identity changed during unload retirement")
            del self.brains[brain_id]
        self._release_owner_lease(brain_id)
        return {"brainId": brain_id, "unloaded": previous is not None}

    def restore_snapshot(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        self._require_pending_idle_output_settled(params)
        brain_id = self._brain_id(params)
        storage = self._storage(params, brain_id)
        raw_snapshot = params.get("snapshotPath")
        if raw_snapshot:
            snapshot = Path(str(raw_snapshot)).expanduser().resolve()
            snapshot_root = (storage / "engine" / "snapshots").resolve()
            try:
                snapshot.relative_to(snapshot_root)
            except ValueError as error:
                raise RpcFault(
                    -32602, "snapshotPath must be inside engine/snapshots"
                ) from error
            saved = read_json(snapshot / "brain.json")
            declaration = saved.get("config", {}).get("native_architecture")
            basic = isinstance(declaration, dict) and declaration.get("formatVersion") in (6, 7)
            if basic and saved.get("brain_id") != brain_id:
                raise RpcFault(-32602, "Basic recovery point belongs to another brain")
            for filename in (("brain.json",) if basic else ("brain.json", "core.safetensors", "plasticity.safetensors")):
                source = snapshot / filename
                if not source.is_file():
                    raise RpcFault(-32602, "snapshot is missing %s" % filename)
            self._owner_lease(brain_id, storage)
            engine = storage / "engine"
            if basic:
                previous = self.brains.get(brain_id)
                if previous is not None:
                    # Main already unloads before recovery-point installation.
                    # Direct Worker callers must settle/retire the original
                    # actors BEFORE replacing the Root they reconcile against.
                    from omni_core.basic_failure_recovery import retry_basic_failed_operation
                    retry_basic_failed_operation(previous)
                    self._discard_inline_generations(brain_id)
                    previous.close()
                    if self.brains.get(brain_id) is not previous:
                        raise RuntimeError("brain identity changed during snapshot retirement")
                    del self.brains[brain_id]
            try:
                # Validate and materialize every blob referenced by the
                # immutable shard graph before brain.json can commit it.
                copy_substrate_snapshot(snapshot, engine)
                copy_mutable_state_snapshot(snapshot, engine)
            except (OSError, ValueError) as error:
                raise RpcFault(
                    -32602,
                    "snapshot neural state failed validation: %s" % error,
                ) from error
            for filename in (() if basic else ("core.safetensors", "plasticity.safetensors")):
                source = snapshot / filename
                temporary = engine / (filename + ".restore.tmp")
                shutil.copy2(str(source), str(temporary))
                os.replace(str(temporary), str(engine / filename))
            source = snapshot / "brain.json"
            temporary = engine / "brain.json.restore.tmp"
            shutil.copy2(str(source), str(temporary))
            os.replace(str(temporary), str(engine / "brain.json"))
        restored = self.reload(params, request_id)
        brain = self.brains[brain_id]
        from omni_core.basic_learning import basic_domain_for_brain
        if basic_domain_for_brain(brain) is not None:
            from omni_core.basic_native_state import basic_domain_state_record
            return {**restored, "basicNativeDomain": basic_domain_state_record(basic_domain_for_brain(brain))}
        brain.export_packed_ternary()
        return {**restored, "packedTernary": brain.packed_ternary_manifest}

    def update_config(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        self._require_pending_idle_output_settled(params)
        brain = self._get(params)
        raw = params.get("config")
        if not isinstance(raw, dict):
            raise RpcFault(-32602, "params.config must be an object")
        try:
            return brain.update_config(self.reviewed_execution_runtime_config(brain, raw))
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def side_chat_turn(self, params, request_id):
        from omni_core.side_chat import require_side_owner, infer_side_turn
        try:
            require_side_owner(self._brain_id(params))
            brain = self._get(params, allow_load=True)
            return infer_side_turn(brain, params.get("retained", []), params.get("turnId"),
                params.get("text"), self._request_cancel_check(request_id),
                allowed_reads=params.get("allowedReads", ()), observation=params.get("observation"),
                inherited_remaining=params.get("inheritedRemaining"))
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def side_chat_seal(self, params, request_id):
        from omni_core.side_chat import require_side_owner, seal_side_chat
        try:
            require_side_owner(self._brain_id(params))
            brain = self._get(params, allow_load=True)
            with self._outer_learning_scope(brain, params, request_id, "side_chat_seal"):
                return seal_side_chat(brain, params.get("turns"), params.get("retained"),
                    self._request_cancel_check(request_id))
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"cancelled": True}) from error
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def merge_overlay(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        target_id = str(params.get("targetBrainId", ""))
        source_id = str(params.get("sourceBrainId", ""))
        if not target_id or not source_id:
            raise RpcFault(
                -32602, "targetBrainId and sourceBrainId are required"
            )
        target_params = {
            "brainId": target_id,
            "storagePath": params.get("targetStoragePath"),
        }
        source_params = {
            "brainId": source_id,
            "storagePath": params.get("sourceStoragePath"),
        }
        include_context = params.get("includeRetainedContext", False)
        if type(include_context) is not bool:
            raise RpcFault(-32602, "includeRetainedContext must be a boolean")
        target = self._get(target_params)
        from omni_core.connected_execution import require_joint_mutation_allowed
        require_joint_mutation_allowed(target, operation="merge_overlay")
        expected_digest = str(params.get("expectedPreviewDigest", ""))
        if not expected_digest:
            raise RpcFault(
                -32602, "params.expectedPreviewDigest is required"
            )
        from omni_core.side_chat import SIDE_OWNER
        private_source = SIDE_OWNER.fullmatch(source_id) is not None
        close_source = (private_source or include_context) and source_id not in getattr(self, "brains", {source_id: None})
        source = self._get(source_params, allow_load=True) if close_source else self._get(source_params)
        def merge():
            if private_source and (not include_context or not getattr(source, "side_chat_merge_sha256", None)):
                raise ValueError("Side chat merge requires its exact sealed temporary native state.")
            if not include_context:
                return target.merge_overlay(source, expected_digest)
            from omni_core.retained_context_merge import bind_overlay_review, review_context_overlay
            with review_context_overlay(target, source) as context:
                original = target.preview_overlay(source)
                if bind_overlay_review(original, context)["digest"] != expected_digest:
                    raise ValueError("retained context or neural overlay changed after review; request a new preview")
                merged = target.merge_overlay(source, original["digest"], context_overlay=context)
                return {**merged, "reviewedDigest": expected_digest, "retainedContext": context.public}
        try:
            from omni_core.basic_learning import basic_domain_for_brain
            if basic_domain_for_brain(target) is not None:
                with self._outer_learning_scope(target, target_params, request_id, "merge_overlay"):
                    return merge()
            return merge()
        except ValueError as error:
            raise RpcFault(-32009, str(error)) from error
        finally:
            if close_source:
                self.unload(source_params, None)

    def full_merge_assemble(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        """Assemble private snapshots; never load or train the live parents."""
        from omni_core.full_merge import assemble_full_merge, require_full_merge_architecture
        brain_id = self._brain_id(params)
        storage = self._storage(params, brain_id)
        if brain_id in self.brains:
            raise RpcFault(-32009, "unload the unpublished merge before resuming its assembly")
        raw = params.get("config")
        if not isinstance(raw, dict) or not isinstance(params.get("parents"), list):
            raise RpcFault(-32602, "full merge requires reviewed config and parent snapshots")
        if any(name in raw for name in ("foundationModelId", "foundation_model_id")):
            raise RpcFault(-32602, "full merge cannot import a foreign foundation")
        try:
            architecture = require_full_merge_architecture(storage, params["parents"], raw,
                brain_id=brain_id, cancelled=self._request_cancel_check(request_id), metadata_scope=self.reserve_stdio_memory)
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error
        if architecture == "ultra":
            from omni_core.ultra_connected_merge import settings_from_external
            try:
                settings = settings_from_external(raw, root=storage, brain_id=brain_id,
                    declarations=params["parents"], cancelled=self._request_cancel_check(request_id),
                    metadata_scope=self.reserve_stdio_memory)
            except InterruptedError as error:
                raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error
        else:
            settings = OmniConfig.from_external(raw)
        _lease, newly_acquired = self._owner_lease(brain_id, storage)
        stream_id = str(params.get("streamId", ""))
        def progress(phase, data):
            self.notify("full-merge-progress", brain_id=brain_id, stream_id=stream_id,
                        data={"phase": phase, **data})
        try:
            return assemble_full_merge(storage, brain_id, params["parents"], settings,
                destination_config=raw, cancelled=self._request_cancel_check(request_id), progress=progress,
                metadata_scope=self.reserve_stdio_memory)
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error
        finally:
            if newly_acquired:
                self._release_owner_lease(brain_id)

    def full_merge_verify(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.full_merge import verify_full_merge, require_saved_full_merge_architecture
        brain_id = self._brain_id(params)
        storage = self._storage(params, brain_id)
        if brain_id in self.brains:
            raise RpcFault(-32009, "unload the unpublished merge before verifying its restart")
        try:
            require_saved_full_merge_architecture(storage, brain_id,
                cancelled=self._request_cancel_check(request_id), metadata_scope=self.reserve_stdio_memory)
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error
        _lease, newly_acquired = self._owner_lease(brain_id, storage)
        try:
            return verify_full_merge(storage, brain_id, cancelled=self._request_cancel_check(request_id),
                metadata_scope=self.reserve_stdio_memory)
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error
        finally:
            if newly_acquired:
                self._release_owner_lease(brain_id)

    def full_merge_activate_ingestion(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.connected_runtime import activate_pending_ingestion
        brain = self._get(params)
        if brain._connected_regions is None:
            raise RpcFault(-32602, "source adoption requires a merged native instance")
        pending_id, source_path, source_name = params.get("pendingId"), params.get("sourcePath"), params.get("sourceName")
        if not all(isinstance(value, str) and value for value in (pending_id, source_path, source_name)):
            raise RpcFault(-32602, "pendingId, sourcePath and original sourceName are required")
        try:
            return activate_pending_ingestion(brain, pending_id, Path(source_path), source_name,
                                              cancelled=self._request_cancel_check(request_id))
        except InterruptedError as error:
            raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error

    def preview_overlay(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        target_id = str(params.get("targetBrainId", ""))
        source_id = str(params.get("sourceBrainId", ""))
        if not target_id or not source_id:
            raise RpcFault(
                -32602, "targetBrainId and sourceBrainId are required"
            )
        target = self._get(
            {
                "brainId": target_id,
                "storagePath": params.get("targetStoragePath"),
            }
        )
        source_params = {"brainId": source_id, "storagePath": params.get("sourceStoragePath")}
        from omni_core.side_chat import SIDE_OWNER
        private_source = SIDE_OWNER.fullmatch(source_id) is not None
        include_context = params.get("includeRetainedContext", False)
        if type(include_context) is not bool:
            raise RpcFault(-32602, "includeRetainedContext must be a boolean")
        close_source = (private_source or include_context) and source_id not in getattr(self, "brains", {source_id: None})
        source = self._get(source_params, allow_load=True) if close_source else self._get(source_params)
        try:
            if private_source and (not include_context or not getattr(source, "side_chat_merge_sha256", None)):
                raise ValueError("Side chat merge requires its exact sealed temporary native state.")
            if include_context:
                from omni_core.retained_context_merge import bind_overlay_review, review_context_overlay
                with review_context_overlay(target, source) as context:
                    return bind_overlay_review(target.preview_overlay(source), context)
            return target.preview_overlay(source)
        except ValueError as error:
            raise RpcFault(-32009, str(error)) from error
        finally:
            if close_source:
                self.unload(source_params, None)


    def list_brains(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del params, request_id
        return {"brains": [brain.summary() for brain in self.brains.values()]}

    def state(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        return brain.state(include_events=int(params.get("eventLimit", 20)))

    @staticmethod
    def _trained_modality_capabilities(brain: AdaptiveBrain) -> Dict[str, bool]:
        def trained(modality: str) -> bool:
            return int(brain.modality_training.get(modality, 0)) > 0

        visual_input = bool(
            (brain.config.vision_enabled and trained("vision"))
            or (brain.config.image_enabled and trained("image"))
        )
        return {
            "imageNeural": visual_input,
            "audioNeural": bool(
                brain.config.audio_enabled and trained("audio")
            ),
            "videoNeural": bool(
                brain.config.video_enabled and trained("video")
            ),
            "imageGeneration": bool(
                brain.config.image_enabled and trained("image")
            ),
            "audioGeneration": bool(
                brain.config.audio_enabled and trained("audio")
            ),
            "videoGeneration": bool(
                brain.config.video_enabled and trained("video")
            ),
        }

    def modality_capabilities(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        capabilities = self._trained_modality_capabilities(brain)
        # The built-in audio decoder makes general sound. It is not trained as
        # ASR or intelligible TTS, so those capabilities must remain false.
        return {
            "brainId": brain.brain_id,
            "hardwareTier": str(brain.config.hardware_tier),
            "imagePerception": capabilities["imageNeural"],
            "audioPerception": capabilities["audioNeural"],
            "videoPerception": capabilities["videoNeural"],
            "imageGeneration": capabilities["imageGeneration"],
            "audioGeneration": capabilities["audioGeneration"],
            "videoGeneration": capabilities["videoGeneration"],
            "neuralSpeechRecognition": False,
            "neuralSpeechSynthesis": False,
            "audioRegionAvailable": bool(brain.config.audio_enabled),
            "speechPairedExamples": int(brain.modality_training.get("audio_speech_pairs", 0)),
            "speechQuality": ("unverified" if int(brain.modality_training.get("audio_speech_pairs", 0)) > 0 else "needs-speech-training"),
            "synchronizedVideoAudioGeneration": bool(
                capabilities["videoGeneration"]
                and capabilities["audioGeneration"]
            ),
            "sameBrainSubstrate": True,
            "hiddenBehavioralPrompt": False,
            "detail": (
                "Direct audio perception enters the same neural substrate; "
                "platform STT/TTS remain defaults. Own waveform output needs paired speech training; intelligibility is not verified."
            ),
        }

    def query_whole_brain(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.whole_brain_catalog import InspectionScratch
        from omni_core.whole_brain_inspection import query_whole_brain
        brain_id = self._brain_id(params)
        query = params.get("query", {})
        if not isinstance(query, dict):
            raise RpcFault(-32602, "params.query must be an object")
        storage = self._storage(params, brain_id)
        loaded = self.brains.get(brain_id)
        if loaded is not None and loaded.storage_path != storage:
            raise RpcFault(-32602, "whole-brain inspection storage identity mismatch")
        try:
            with InspectionScratch(self.reserve_stdio_memory) as scratch:
                return query_whole_brain(storage / "engine", brain_id, query,
                    admit=scratch.admit, cancelled=self._request_cancel_check(request_id))
        except InterruptedError as error:
            raise RpcFault(-32800, str(error)) from error
        except (ValueError, OSError, TypeError) as error:
            raise RpcFault(-32602, str(error)) from error

    def query_cortex(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.cortical_inspection import query_committed_cortex
        from omni_core.whole_brain_catalog import InspectionScratch
        from omni_core.inspection_resources import inspection_resources
        query = params.get("query", {})
        if not isinstance(query, dict):
            raise RpcFault(-32602, "params.query must be an object")
        brain_id = self._brain_id(params)
        try:
            with InspectionScratch(self.reserve_stdio_memory) as scratch, inspection_resources(scratch.admit, self._request_cancel_check(request_id)):
                return query_committed_cortex(self._storage(params, brain_id) / "engine", brain_id, query)
        except InterruptedError as error:
            raise RpcFault(-32800, str(error)) from error
        except (ValueError, OSError, TypeError) as error:
            raise RpcFault(-32602, str(error)) from error

    def cortex_activity(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        brain_id = self._brain_id(params)
        loaded = self.brains.get(brain_id)
        if loaded is None:
            return {"available": False, "observed": False, "observation": None,
                    "reason": "brain-not-loaded-no-inspection-model-created"}
        if self._storage(params, brain_id) != loaded.storage_path:
            raise RpcFault(-32602, "cortical activity storage identity mismatch")
        query = params.get("query", {})
        if not isinstance(query, dict) or not isinstance(query.get("enabled", False), bool):
            raise RpcFault(-32602, "invalid cortical activity request")
        module = str(query.get("module", ""))
        if len(module) > 512:
            raise RpcFault(-32602, "cortical activity module is too long")
        start, count = query.get("start", 0), query.get("count", 64)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, count)):
            raise RpcFault(-32602, "invalid cortical activity viewport")
        capture_id = query.get("captureId")
        if capture_id is not None and (not isinstance(capture_id, str) or not capture_id or len(capture_id) > 128):
            raise RpcFault(-32602, "invalid cortical activity capture identity")
        return loaded.core_pager.observation(module, enabled=query.get("enabled", False), start=start, count=count,
                                             capture_id=capture_id)

    def router_activity(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.router_spike_capture import query_router_spikes
        brain_id = self._brain_id(params)
        loaded = self.brains.get(brain_id)
        if loaded is not None and self._storage(params, brain_id) != loaded.storage_path:
            raise RpcFault(-32602, "router spike activity storage identity mismatch")
        try:
            return query_router_spikes(loaded, brain_id, params.get("query", {}))
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def router_activity_control(self, params: Dict[str, Any]) -> Dict[str, Any]:
        from omni_core.router_spike_capture import control_router_spikes
        brain_id = self._brain_id(params)
        loaded = self.brains.get(brain_id)
        if loaded is not None and self._storage(params, brain_id) != loaded.storage_path:
            raise RpcFault(-32602, "router spike control storage identity mismatch")
        try:
            return control_router_spikes(loaded, brain_id, params.get("query", {}))
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def query_concept_id_view(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.concept_id_views import IdView
        from omni_core.recall_views import id_page
        brain_id = self._brain_id(params)
        engine = self._storage(params, brain_id) / "engine"
        try:
            metadata = json.loads((engine / "brain.json").read_bytes())
            if metadata.get("brain_id") != brain_id:
                raise ValueError("concept ID query brain identity differs")
            descriptor = params.get("conceptIdView")
            source_owner = descriptor.get("brainId", "") if isinstance(descriptor, dict) else ""
            historical = source_owner != brain_id
            if historical and params.get("historicalInspection") is not True:
                raise ValueError("foreign concept view owner requires explicit historical read-only inspection")
            view = IdView(engine, descriptor, brain_id=source_owner if historical else brain_id,
                          turn_id=params.get("sourceTurnId", ""))
            page, coverage = id_page(view, byte_budget=65536, offset=params.get("offset", 0))
            return {"brainId": brain_id, "ids": page, **coverage,
                    "sourceBrainId": source_owner, "sourceTurnId": params.get("sourceTurnId", ""),
                    "ownership": "owned-historical-file" if historical else "current-brain-owned-file",
                    "historicalInspection": historical, "executionAuthorized": False,
                    "ancestryProvenance": "preserved-original-header; current-owned-copy; no inherited execution permission" if historical else "current-owner"}
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise RpcFault(-32602, str(error)) from error

    def query_substrate(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        brain_id = self._brain_id(params)
        query = params.get("query", {})
        if not isinstance(query, dict):
            raise RpcFault(-32602, "params.query must be an object")
        try:
            loaded = self.brains.get(brain_id)
            expected_live = None
            if loaded is not None:
                if self._storage(params, brain_id) != loaded.storage_path:
                    raise RpcFault(
                        -32602,
                        "brainId is already loaded from a different storagePath",
                    )
                self._owner_lease(brain_id, loaded.storage_path)
                expected_live = {
                    "activeGeneration": str(
                        (loaded.memory.persistence_manifest or {}).get(
                            "activeGeneration", ""
                        )
                    ),
                    "stateRevision": int(loaded.memory.state_revision),
                    "counts": {
                        "neurons": len(loaded.memory.neurons),
                        "assemblies": len(loaded.memory.assemblies),
                        "synapses": len(loaded.memory.synapses),
                    },
                    "attentionOverlay": loaded.memory.attention_overlay_metadata(),
                }
                if (loaded.memory.persistence_manifest or {}).get("format") == "omni-ultra-native-memory-component":
                    expected_live["persistence"] = loaded.memory.persistence_manifest
            # Inspection is a generation-bound read path. Never call `_get`
            # here: materializing millions of synapses would inflate immutable
            # shards into gigabytes of Python objects and serialize chat behind
            # a read-only map request.
            from omni_core.whole_brain_catalog import InspectionScratch
            from omni_core.inspection_resources import inspection_resources
            with InspectionScratch(self.reserve_stdio_memory) as scratch, inspection_resources(scratch.admit, self._request_cancel_check(request_id)):
                return query_persisted_substrate(
                    self._storage(params, brain_id) / "engine", brain_id, query, expected_live=expected_live)
        except InterruptedError as error:
            raise RpcFault(-32800, str(error)) from error
        except (OSError, TypeError, ValueError) as error:
            raise RpcFault(-32602, str(error)) from error

    def workspace(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        # The renderer's transparent Runtime Card must describe the worker's
        # measured placement, not reconstruct it from desktop configuration.
        return {
            **brain.workspace_snapshot(),
            "runtimeCard": brain.runtime_card(),
        }

    def fresh_attention(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        brain_id = self._brain_id(params)
        with self._inline_lock:
            inline_count = sum(
                1
                for record in self._inline_generations.values()
                if record.brain_id == brain_id
            )
        self._discard_inline_generations(brain_id)
        with self._observation_lock:
            observation_ids = [
                session_id
                for session_id, session in self._observation_sessions.items()
                if session.brain_id == brain_id
            ]
            for session_id in observation_ids:
                self._observation_sessions.pop(session_id, None)
        brain = self._get(params)
        operation_id = str(params.get("operationId") or request_id or "")
        try:
            result = brain.start_fresh_attention(operation_id)
        except Exception:
            # A pre-commit failure may have cleared transient RAM in this
            # object. Drop it so the next request reloads the last atomic disk
            # generation rather than treating partial in-memory state as live.
            previous = self.brains.pop(brain_id, None)
            if previous is not None:
                previous.close()
            raise
        if bool(result.get("pagedCleanupPending")):
            # brain.json already commits an empty page checkpoint. Reload will
            # transactionally remove unreachable rows before any new scratch
            # page can be admitted by this process.
            previous = self.brains.pop(brain_id, None)
            if previous is not None:
                previous.close()
        self.notify(
            "brain-mutated",
            brain_id=brain_id,
            progress=1.0,
            message="Fresh attention boundary committed.",
            data={
                "operationId": operation_id,
                "attentionEpoch": result["boundary"]["epoch"],
            },
        )
        return {
            **result,
            "inlineGenerationsCancelled": inline_count,
            "observationSessionsCancelled": len(observation_ids),
        }

    def feedback(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        text = params.get("text")
        direction = params.get("direction")
        if not isinstance(text, str):
            raise RpcFault(-32602, "params.text must be a string")
        if direction not in {"up", "down"}:
            raise RpcFault(-32602, "params.direction must be up or down")
        brain = self._get(params)
        try:
            return native_activity_call(brain, brain.feedback,
                text,
                str(direction),
                trace_id=str(params.get("traceId", "")),
                message_id=str(params.get("messageId", "")),
            )
        except Exception as error:
            # STDP, optional cortical learning and working state may have
            # changed before a checkpoint write fails. Keep only the last
            # brain.json-authoritative generation in this worker.
            brain_id = str(brain.brain_id)
            if self.brains.get(brain_id) is brain:
                self.brains.pop(brain_id, None)
                try:
                    brain.close()
                except Exception:
                    pass
                try:
                    self.brains[brain_id] = AdaptiveBrain.load(
                        brain.storage_path, expected_brain_id=brain_id
                    )
                except Exception:
                    # Fail closed: never reinsert the unacknowledged object.
                    pass
                restored = self.brains.get(brain_id)
                if restored is not None:
                    bind_trusted_backend_brain(self, restored)
            if isinstance(error, ValueError):
                raise RpcFault(-32602, str(error)) from error
            raise

    def idle_cycle(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        from omni_core.idle_output_custody import require_no_pending_idle_output, IdleOutputDeliveryPending
        try:
            loaded = self.brains.get(str(params.get("brainId", "")))
            if loaded is not None: require_no_pending_idle_output(loaded)
            schemas = AdaptiveBrain._normalize_tool_schemas(
                params.get("toolSchemas", [])
            )
            minimum_idle = _number(params.get("minimumIdleSeconds", 45.0))
            if minimum_idle < 0 or minimum_idle > 86_400:
                raise ValueError(
                    "minimumIdleSeconds must be between 0 and 86400"
                )
            deferred = self._background_idle_admission(params)
            if deferred is not None:
                return deferred
            brain = self._get(params)
            from omni_core.idle_steering import idle_request
            with idle_request(self, brain, str(request_id)) as direction:
                return native_activity_call(brain, brain.idle_cycle,
                    tool_schemas=schemas,
                    minimum_idle_seconds=minimum_idle,
                    cancel_check=self._cooperative_cancel.is_set,
                    _idle_handoff=direction,
                )
        except IdleOutputDeliveryPending as error:
            raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def steer_idle_speech(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.idle_steering import idle_request, validate_idle_steer, IdleSpeechOwnerUnavailable
        from omni_core.idle_speech import resume_idle_speech
        control = {key: value for key, value in params.items() if key != "storagePath"}
        try:
            validate_idle_steer(control)
            brain = self.brains.get(control["brainId"])
            if (brain is None or self.worker_role != "neural" or control["target"]["kind"] != "paused-job"
                    or Path(params.get("storagePath", "")).resolve() != Path(brain.engine_path).parent.resolve()):
                raise IdleSpeechOwnerUnavailable()
            with idle_request(self, brain, str(request_id), method="steer_idle_speech") as direction:
                direction.offer(control)
                result = native_activity_call(brain, resume_idle_speech, brain, preempted=lambda: False, handoff=direction)
                if not isinstance(result, dict) or "idleHandoff" not in result:
                    raise ValueError("idle source did not reach its exact committed handoff boundary")
                return result["idleHandoff"]
        except IdleSpeechOwnerUnavailable as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def idle_speech_handoff_status(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.idle_steering import idle_handoff_status, IdleSpeechOwnerUnavailable
        try:
            brain = self.brains.get(str(params.get("brainId", "")))
            if brain is None or self.worker_role != "neural": raise IdleSpeechOwnerUnavailable()
            return idle_handoff_status(brain, params)
        except IdleSpeechOwnerUnavailable as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def idle_speech_saved_presentation(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.idle_steering import IdleSpeechOwnerUnavailable
        from omni_core.idle_saved_presentation import present_saved_idle_speech
        try:
            brain = self.brains.get(str(params.get("brainId", "")))
            if brain is None or self.worker_role != "neural": raise IdleSpeechOwnerUnavailable()
            return present_saved_idle_speech(brain, params, self.notify)
        except IdleSpeechOwnerUnavailable as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def idle_speech_result_delivery(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.idle_steering import IdleSpeechOwnerUnavailable
        from omni_core.idle_output_custody import retry_idle_output, IdleOutputDeliveryPending
        try:
            brain = self.brains.get(str(params.get("brainId", "")))
            if brain is None or self.worker_role != "neural": raise IdleSpeechOwnerUnavailable()
            return retry_idle_output(brain, params, request_id)
        except IdleSpeechOwnerUnavailable as error: raise RpcFault(-32021, str(error), error.data) from error
        except IdleOutputDeliveryPending as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def idle_speech_result_receipt(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.idle_steering import IdleSpeechOwnerUnavailable
        from omni_core.idle_output_custody import acknowledge_idle_output
        try:
            brain = self.brains.get(str(params.get("brainId", "")))
            if brain is None or self.worker_role != "neural": raise IdleSpeechOwnerUnavailable()
            return acknowledge_idle_output(brain, params)
        except IdleSpeechOwnerUnavailable as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def chat_result_delivery(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.chat_output_custody import retry_chat_output, ChatOutputDeliveryPending
        try:
            brain = self.brains.get(str(params.get("brainId", "")))
            if brain is None or self.worker_role != "neural": raise ValueError("chat result requires its existing loaded neural owner")
            return retry_chat_output(brain, params, request_id)
        except ChatOutputDeliveryPending as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def chat_result_delivery_receipt(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.chat_output_custody import acknowledge_chat_output, ChatOutputDeliveryPending
        try:
            brain = self.brains.get(str(params.get("brainId", "")))
            if brain is None or self.worker_role != "neural": raise ValueError("chat receipt requires its existing loaded neural owner")
            return acknowledge_chat_output(brain, params)
        except ChatOutputDeliveryPending as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def chat_output_resume(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.chat_output_custody import (resume_chat_output, ChatOutputMaterializationPending,
            ChatOutputSourcePending, ChatOutputDeliveryPending, ChatOutputCheckpointPending)
        from omni_core.root_result_handoff import RootResultHandoffPending
        from omni_core.execution_checkpoint import OrdinaryFinalizationCompletionPending
        try:
            brain = self.brains.get(str(params.get("brainId", "")))
            if brain is None or self.worker_role != "neural": raise ValueError("chat output resume requires its existing loaded neural owner")
            return resume_chat_output(self, brain, params, request_id)
        except (ChatOutputMaterializationPending, ChatOutputSourcePending, ChatOutputDeliveryPending, ChatOutputCheckpointPending,
                RootResultHandoffPending, OrdinaryFinalizationCompletionPending) as error:
            raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def chat_output_ram_source(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.chat_output_ram import chat_output_ram_source
        from omni_core.chat_output_custody import ChatOutputCheckpointPending
        try:
            brain = self.brains.get(str(params.get("brainId", ""))) if type(params) is dict else None
            if brain is None or self.worker_role != "neural":
                raise ValueError("chat RAM source requires its existing loaded neural owner")
            return chat_output_ram_source(self, brain, params)
        except ChatOutputCheckpointPending as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def chat_output_review_ram(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.chat_output_ram import apply_chat_output_ram_review
        from omni_core.chat_output_custody import ChatOutputCheckpointPending
        try:
            brain = self.brains.get(str(params.get("brainId", ""))) if type(params) is dict else None
            if brain is None or self.worker_role != "neural":
                raise ValueError("chat RAM review requires its existing loaded neural owner")
            return apply_chat_output_ram_review(self, brain, params)
        except ChatOutputCheckpointPending as error: raise RpcFault(-32021, str(error), error.data) from error
        except ValueError as error: raise RpcFault(-32602, str(error)) from error

    def best_work_checkpoint_ram_source(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.best_work_checkpoint_ram import best_work_checkpoint_ram_source
        try: return best_work_checkpoint_ram_source(self, params)
        except (ValueError, OSError) as error: raise RpcFault(-32602, str(error)) from error

    def best_work_checkpoint_review_ram(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        from omni_core.best_work_checkpoint_ram import apply_best_work_checkpoint_ram_review
        try: return apply_best_work_checkpoint_ram_review(self, params)
        except (ValueError, OSError) as error:
            if getattr(error, "best_work_checkpoint_ram_applied", False): raise
            raise RpcFault(-32602, str(error)) from error

    def _background_idle_admission(
        self, params: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Defer optional work that cannot finish inside a bounded envelope.

        This check reads only the last committed scalar/count metadata and runs
        before ``_get``. A cold multi-gigabyte brain therefore cannot occupy
        the serial worker merely because the prompt-free scheduler woke first.
        Foreground load/chat remains authoritative and sees the untouched
        checkpoint.
        """

        brain_id = self._brain_id(params)
        engine_path = self._storage(params, brain_id) / "engine"
        metadata_path = engine_path / "brain.json"
        try:
            metadata_bytes = int(metadata_path.stat().st_size)
            if metadata_bytes > BACKGROUND_IDLE_MAX_METADATA_BYTES:
                return self._deferred_idle_result(
                    brain_id,
                    metadata_bytes=metadata_bytes,
                    substrate_entities=0,
                    substrate_shards=0,
                    dense_checkpoint_bytes=0,
                )
            metadata = json.loads(metadata_path.read_text("utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            # Let the authoritative load path report missing/corrupt state.
            return None
        if (
            not isinstance(metadata, dict)
            or str(metadata.get("brain_id", "")) != brain_id
        ):
            return None
        substrate = metadata.get("substrate", {})
        persistence = (
            substrate.get("persistence", {})
            if isinstance(substrate, dict)
            else {}
        )
        counts = (
            persistence.get("counts", {})
            if isinstance(persistence, dict)
            else {}
        )

        def nonnegative_integer(value: Any) -> int:
            return (
                int(value)
                if isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0
                else 0
            )

        substrate_entities = sum(
            nonnegative_integer(counts.get(name))
            for name in ("assemblies", "neurons", "synapses")
        )
        substrate_shards = nonnegative_integer(
            persistence.get("shardCount")
            if isinstance(persistence, dict)
            else None
        )
        dense_checkpoint_bytes = 0
        for name in ("core.safetensors", "plasticity.safetensors"):
            try:
                dense_checkpoint_bytes += int(
                    (engine_path / name).stat().st_size
                )
            except OSError:
                pass
        if (
            substrate_entities <= BACKGROUND_IDLE_MAX_SUBSTRATE_ENTITIES
            and substrate_shards <= BACKGROUND_IDLE_MAX_SUBSTRATE_SHARDS
            and dense_checkpoint_bytes
            <= BACKGROUND_IDLE_MAX_DENSE_CHECKPOINT_BYTES
        ):
            return None
        return self._deferred_idle_result(
            brain_id,
            metadata_bytes=metadata_bytes,
            substrate_entities=substrate_entities,
            substrate_shards=substrate_shards,
            dense_checkpoint_bytes=dense_checkpoint_bytes,
        )

    @staticmethod
    def _deferred_idle_result(
        brain_id: str,
        *,
        metadata_bytes: int,
        substrate_entities: int,
        substrate_shards: int,
        dense_checkpoint_bytes: int,
    ) -> Dict[str, Any]:
        return {
            "brainId": str(brain_id),
            "ran": False,
            "reason": "resource-envelope",
            "retryAfterSeconds": BACKGROUND_IDLE_RETRY_SECONDS,
            "actions": [],
            "admission": {
                "policy": "bounded-persisted-idle-v1",
                "metadataBytes": max(0, int(metadata_bytes)),
                "substrateEntities": max(0, int(substrate_entities)),
                "substrateShards": max(0, int(substrate_shards)),
                "denseCheckpointBytes": max(
                    0, int(dense_checkpoint_bytes)
                ),
                "limits": {
                    "metadataBytes": BACKGROUND_IDLE_MAX_METADATA_BYTES,
                    "substrateEntities": (
                        BACKGROUND_IDLE_MAX_SUBSTRATE_ENTITIES
                    ),
                    "substrateShards": BACKGROUND_IDLE_MAX_SUBSTRATE_SHARDS,
                    "denseCheckpointBytes": (
                        BACKGROUND_IDLE_MAX_DENSE_CHECKPOINT_BYTES
                    ),
                },
                "checkpointMutated": False,
                "brainLoadedByRequest": False,
            },
        }

    def _job(
        self,
        params: Dict[str, Any],
        request_id: Optional[str],
        kind: str,
    ):
        brain = self._get(params)
        job_id = str(params.get("jobId") or "")
        if job_id:
            brain.events.append(
                "job-start",
                {"kind": kind, "requestId": request_id},
                job_id=job_id,
            )
        self.notify(
            "job-progress",
            brain_id=brain.brain_id,
            job_id=job_id,
            progress=0.0,
            message="%s started" % kind,
        )

        def progress(
            value: float,
            message: str,
            data: Optional[Dict[str, Any]] = None,
        ) -> None:
            if job_id and job_id in self.cancelled_jobs:
                raise RpcFault(-32800, "job was cancelled")
            self.notify(
                "job-progress",
                brain_id=brain.brain_id,
                job_id=job_id,
                progress=value,
                message=message,
                data=data,
            )

        return brain, job_id, progress

    def _job_complete(
        self,
        brain: AdaptiveBrain,
        job_id: str,
        kind: str,
        result: Dict[str, Any],
    ) -> None:
        self.notify(
            "job-progress",
            brain_id=brain.brain_id,
            job_id=job_id,
            progress=1.0,
            message="%s complete" % kind,
            data={"promoted": result.get("promoted")},
        )
        if job_id:
            brain.events.append(
                "job-complete",
                {"kind": kind, "result": result},
                job_id=job_id,
            )

    def _restore_committed_brain_after_failed_chat(
        self,
        brain: AdaptiveBrain,
        *,
        prior_ledger_head: Optional[Mapping[str, Any]],
        turn_id: str,
        input_sha256: str,
    ) -> bool:
        """Recover failed work without discarding an unresolved native owner.

        The authoritative brain.json may represent either the prior turn or a
        just-committed turn whose post-save acknowledgement failed. Reloading
        that checkpoint preserves whichever state was actually committed,
        while dropping every in-memory mutation that never reached it. Basic's
        original operation instead owns its exact rollback/commit and cleanup
        fate; generic unload/reload cannot replace that retained owner.
        """

        brain_id = str(brain.brain_id)
        from omni_core.standard_action_selection import pending_standard_action_selection
        from omni_core.standard_action_outcome import pending_standard_observed_outcome
        from omni_core.best_work_cleanup import pending_best_work_retirements
        if (pending_standard_action_selection(brain) is not None
                or pending_standard_observed_outcome(brain) is not None
                or pending_best_work_retirements(brain)):
            # Its original file/journal owner must settle against the Root
            # it actually observed, not a newly loaded replacement brain.
            return False
        from omni_core.basic_native_factory import basic_brain_cleanup_domain
        if basic_brain_cleanup_domain(brain) is not None:
            from omni_core.basic_failure_recovery import retain_basic_failed_operation
            retain_basic_failed_operation(brain)
            # This is the actual private constructor/retirement association,
            # available even when a pending Basic host blocks normal reads.
            # Its phase has either restored/accepted its state or still owns
            # the exact unresolved cleanup. Never pop it or load a second
            # brain over it; returning False does NOT claim recovery/readiness.
            return False
        self._discard_inline_generations(brain_id)
        if self.brains.get(brain_id) is not brain:
            return False
        self.brains.pop(brain_id, None)
        storage = Path(brain.storage_path)
        try:
            brain.close()
        except Exception:
            # The stale object must stay unloaded even if its diagnostics
            # handles cannot be closed cleanly.
            pass
        try:
            committed = read_json(storage / "engine" / "brain.json")
            receipts = committed.get("completed_chat_turns", [])
            turn_committed = bool(
                isinstance(receipts, list)
                and any(
                    isinstance(receipt, Mapping)
                    and receipt.get("turnId") == turn_id
                    and receipt.get("inputSha256") == input_sha256
                    for receipt in receipts
                )
            )
            accepted = committed.get("accepted_chat_inputs", [])
            accepted_receipt = next((receipt for receipt in accepted if isinstance(receipt, Mapping)
                and receipt.get("turnId") == turn_id and receipt.get("inputSha256") == input_sha256), None) if isinstance(accepted, list) else None
            rollback_head = None
            if accepted_receipt is not None:
                rollback_head = committed.get("conversation")
                if not isinstance(rollback_head, Mapping): return False
                ledger = NeuralConversationLedger(storage / "engine" / "conversation.sqlite3", brain_id)
                try:
                    human = ledger.payload_by_id("message", str(accepted_receipt.get("humanMessageId", "")))
                    from omni_core.native_audio_chat import observed_input_sha256
                    if (not isinstance(human, Mapping) or human.get("role") != "human"
                        or human.get("input_accepted_before_reply") is not True or human.get("turn_id") != turn_id
                        or not isinstance(human.get("content"), str)
                        or observed_input_sha256(human) != input_sha256
                        or human.get("native_audio_input") != accepted_receipt.get("nativeAudioInput")): return False
                finally: ledger.close()
            elif not turn_committed and isinstance(prior_ledger_head, Mapping):
                rollback_head = prior_ledger_head
            if rollback_head is not None:
                ledger = NeuralConversationLedger(
                    storage / "engine" / "conversation.sqlite3", brain_id
                )
                try:
                    ledger.truncate_after_head(
                        int(rollback_head["headSequence"]),
                        str(rollback_head["headSha256"]),
                    )
                finally:
                    ledger.close()
        except Exception:
            # If the committed state or pre-turn ledger boundary cannot be
            # verified, leave the brain unloaded rather than admitting a
            # potentially orphaned turn into the next request.
            return False
        try:
            restored = AdaptiveBrain.load(
                storage, expected_brain_id=brain_id
            )
        except Exception:
            # A corrupt/unavailable checkpoint is a hard load failure, never
            # permission to continue from an unacknowledged mutable object.
            return False
        self.brains[brain_id] = restored
        bind_trusted_backend_brain(self, restored)
        return True

    def chat(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        brain_id = self._brain_id(params)
        stream_id = str(params.get("streamId", "")).strip() or str(request_id or uuid.uuid4().hex)
        session = ChatSteeringState(brain_id, stream_id, request_id=str(request_id or ""))
        key = (brain_id, stream_id)
        with self._steering_lock:
            reserved = self._chat_steering.get(key)
            if reserved is not None:
                if reserved.claimed or reserved.request_id != str(request_id or ""):
                    raise RpcFault(-32602, "this chat does not own the reserved steering session")
                session = reserved
            else:
                self._chat_steering[key] = session
            session.claimed = True
        try:
            return self._chat(params, request_id, session.requested.is_set)
        finally:
            self.close_native_mcp_turn(brain_id, stream_id)
            with self._steering_lock:
                if session.observation_inbox is not None: session.observation_inbox.close()
                self._chat_steering.pop(key, None)
                for action_id in session.imagination_actions:
                    with self._inline_lock:
                        record = self._inline_generations.get((brain_id, action_id))
                        if record is not None and not record.snapshot_started and not record.cancelled:
                            self._inline_generations.pop((brain_id, action_id), None)

    def _chat(self, params: Dict[str, Any], request_id: Optional[str],
              steer_check: Optional[Callable[[], bool]] = None, *, resume_payload=None, resume_manifest=None,
              execution_session=None) -> Dict[str, Any]:
        if resume_payload is not None:
            from omni_core.chat_finalization import NativeChatFinalizationCursor
            if type(resume_payload.get("cursor")) is NativeChatFinalizationCursor and execution_session is None:
                # Before _get, config switches, input handling or the sampling
                # inbox/sensory preamble. Only actual private Store authority
                # can enter this Single already-completed frontier.
                return self._chat_restored_finalization(params, request_id, resume_payload, resume_manifest)
        if params.get("nativeAudioInput") is not None and self._brain_id(params) not in self.brains:
            raise RpcFault(-32602, "Native audio chat requires the explicitly loaded brain; no implicit Load was performed")
        brain = execution_session.brain if execution_session is not None else self._get(params)
        authority_brain = execution_session.root if execution_session is not None else brain
        # The desktop's small, atomic switch is authoritative even when this
        # warm worker still holds a checkpoint from before Pause was pressed.
        # The next chat save persists this setting alongside the neural turn.
        if "onlineLearning" in params and execution_session is None:
            if not isinstance(params["onlineLearning"], bool):
                raise RpcFault(-32602, "params.onlineLearning must be a boolean")
            brain.config.online_learning = params["onlineLearning"]
        value = resume_payload["context"]["clean"] if resume_payload is not None else params.get("input", params.get("message", params.get("text")))
        if not isinstance(value, str):
            raise RpcFault(-32602, "params.input must be a string")
        try:
            tool_schemas = AdaptiveBrain._normalize_tool_schemas(resume_payload["context"]["normalized_tools"]
                if resume_payload is not None else params.get("toolSchemas", []))
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error
        stream_id = str(params.get("streamId", "")).strip()
        if stream_id and (
            len(stream_id) > 128
            or "\x00" in stream_id
            or any(character in "\r\n" for character in stream_id)
        ):
            raise RpcFault(-32602, "params.streamId is invalid")
        from omni_core.best_work_boundary import (best_work_deferred_action_enabled, best_work_deferred_handoff_scope,
            best_work_deferred_request_flags, pending_best_work_deferred_action)
        try:
            deferred_spawn_requested, deferred_start_requested = best_work_deferred_request_flags(params)
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error
        deferred_spawn_enabled = deferred_spawn_requested and bool(stream_id)
        deferred_start_enabled = deferred_start_requested and bool(stream_id)

        def accepts_deferred_action(action):
            return best_work_deferred_action_enabled(action, spawn=deferred_spawn_enabled, start=deferred_start_enabled)

        deferred_effect_id = deferred_visible_effect_id = None
        sequence = int(resume_manifest["worker"]["lastStreamSequence"]) + 1 if resume_manifest is not None else 0
        native_inherited = execution_session is not None and getattr(brain.config, "hardware_tier", None) == "ultra-workstation"
        if native_inherited:
            from omni_core.ultra_inherited_imagination_job import restore_committed_inherited_artifacts
            restore_committed_inherited_artifacts(self, execution_session)
        native_published_sequence = max(0, sequence - 1)
        if native_inherited: sequence = execution_session.next_stream_sequence(sequence)
        sequence_lock = threading.Lock()
        inline_records: List[InlineGeneration] = []
        control_turn_id = stream_id or str(request_id or uuid.uuid4().hex)
        turn_id = execution_session.original_turn_id if execution_session is not None else control_turn_id
        control_key = (authority_brain.brain_id, control_turn_id)
        published_text = str(resume_manifest["worker"]["publishedText"]) if resume_manifest is not None else ""
        published_actions = copy.deepcopy(resume_manifest["worker"]["actions"]) if resume_manifest is not None else []
        from omni_core.ponder_self_report import PonderPublicationTracker
        ponder_publications = PonderPublicationTracker()
        from omni_core.chat_tool_observation import ChatToolObservationInbox
        wait_ms = params.get("toolObservationWaitMs", 30_000)
        if type(wait_ms) is not int or not 0 <= wait_ms <= (1 << 53) - 1:
            raise RpcFault(-32602, "tool observation wait must be a nonnegative safe integer")
        admit_observation = lambda size: not brain.resource_policy.status(estimated_ram_bytes=size).get("memoryPressure")
        observation_cancelled = lambda: self._cooperative_cancel.is_set() or bool(steer_check is not None and steer_check())
        inherited_observation_options = {}
        if execution_session is not None and getattr(brain.config, "hardware_tier", None) == "ultra-workstation":
            from omni_core.ultra_connected_execution import UltraInheritedExecutionSession
            if type(execution_session) is not UltraInheritedExecutionSession:
                raise ValueError("native inherited inbox requires its exact current source session")
            inherited_observation_options["observation_authority"] = execution_session.observation_authority
        observation_inbox = ChatToolObservationInbox.from_suspension_state(resume_manifest["worker"]["inbox"], brain.brain_id,
            turn_id, admit_observation, cancelled=observation_cancelled, reserve_parse=brain.resource_policy.reserve_ram,
            **inherited_observation_options) if resume_manifest is not None else \
            ChatToolObservationInbox(brain.brain_id, turn_id, admit_observation, cancelled=observation_cancelled,
                wait_seconds=wait_ms / 1000.0, reserve_parse=brain.resource_policy.reserve_ram, **inherited_observation_options)
        for saved_action in published_actions:
            if saved_action.get("kind") == "imagine":
                observation_inbox.register(saved_action.get("actionId"), saved_action)
        from worker_lifecycle import RootOwnedObservationInbox
        owned_observation_inbox = RootOwnedObservationInbox(observation_inbox, execution_session) if execution_session is not None else observation_inbox
        with self._steering_lock:
            session = self._chat_steering.get(control_key)
            if session is not None:
                session.observation_inbox = owned_observation_inbox
                observation_inbox.self_wait_requested = session.self_wait_requested.is_set
                session.published_action_ids.update(action.get("actionId") for action in published_actions if action.get("actionId"))
                session.minimum_context_tokens = int(resume_manifest["minimumContextTokens"]) if resume_manifest is not None else int(brain.current_context.get("tokenCount", 0))
        if native_inherited:
            from omni_core.ultra_inherited_imagination_job import publish_native_imagination_files
            publish_native_imagination_files(self, execution_session)
        if execution_session is not None:
            pending = params.get("pendingObservations", [])
            if not isinstance(pending, list): raise RpcFault(-32602, "pendingObservations must be a list")
            for observation in pending:
                inward = execution_session.inward_observation(observation)
                if not observation_inbox.offer(inward).get("accepted"):
                    raise RpcFault(-32602, "The inherited result could not enter its retained native inbox")
        settlements = params.get("pendingNoResultActions", [])
        if (not isinstance(settlements, list) or (settlements and resume_manifest is None)
                or any(type(identifier) is not str or not re.fullmatch(r"[a-f0-9]{32}", identifier) for identifier in settlements)):
            raise RpcFault(-32602, "pending action completions require exact ids on a saved chat")
        for identifier in settlements:
            owned_observation_inbox.settle_without_result(identifier)
        if (execution_session is not None and resume_manifest is not None
                and any(action.get("bestWorkDeferredResult") is True for action in published_actions)):
            held = pending_best_work_deferred_action({"actions": published_actions, "inbox": observation_inbox.suspension_state()})
            if held is not None:
                visible_held = execution_session.action_id(held)
                original = execution_session.source_actions.get(visible_held)
                alias = execution_session.aliases.get(held) if native_inherited else None
                current_author = (not native_inherited or alias is not None and (
                    alias["rootBrainId"], alias["rootTurnId"], alias["rootExecutionId"]) == (
                    authority_brain.brain_id, control_turn_id, execution_session.entry["id"]))
                if (original is None or original.get("actionId") != held
                        or not current_author or original.get("bestWorkDeferredResult") is not True
                        or not accepts_deferred_action(original)):
                    raise RpcFault(-32602, "This saved Best Work handoff still awaits its original selected action outcome")
                # An unresolved inherited outbox can be reconstructed from
                # its sealed capsule without reissuing its marked proposal.
                # Only the root Main request that saw the original action
                # owns dispatch; no token or new tool may run on a retry.
                frontier = resume_manifest["frontier"]
                return {"brainId": authority_brain.brain_id, "turnId": control_turn_id,
                    "executionId": execution_session.entry["id"], "inputSha256": frontier["inputSha256"],
                    "suspended": True, "turnCommitted": False, "inheritedNative": True,
                    "publishedText": published_text, "resume": {**frontier, "turnId": control_turn_id},
                    "bestWorkEffectActionId": visible_held}
        if native_inherited: execution_session.retire_observed_effects(observation_inbox)
        from omni_core.native_audio_chat import validate_native_audio_input, observed_input_sha256
        audio_input = params.get("nativeAudioInput")
        if resume_payload is not None:
            input_sha256 = observed_input_sha256(resume_payload["context"].get("admitted_human_message") or {"content": value})
        elif audio_input is not None:
            if value:
                raise RpcFault(-32602, "Native audio chat must not substitute a transcript")
            try:
                audio_input = validate_native_audio_input(audio_input, brain_id=brain.brain_id, turn_id=turn_id)
            except ValueError as error:
                raise RpcFault(-32602, str(error)) from error
            input_sha256 = audio_input["inputSha256"]
        else:
            input_sha256 = hashlib.sha256(value.replace("\x00", "").strip().encode("utf-8")).hexdigest()
        ledger_head = brain.conversation.summary()
        prior_ledger_head = resume_manifest["worker"]["priorLedgerHead"] if resume_manifest is not None else (
            dict(ledger_head) if isinstance(ledger_head, Mapping) else None
        )
        grant_schemas = AdaptiveBrain._normalize_tool_schemas(params.get("toolSchemas", [])) if resume_payload is not None else tool_schemas
        imagination_grant = next(
            (
                str(schema.get("grant", "ask")).strip().lower()
                for schema in grant_schemas
                if schema.get("id") == "modality.imagine"
                and "generate" in schema.get("actions", [])
            ),
            "off",
        )
        with self._steering_lock:
            session = self._chat_steering.get(control_key)
            if session is not None: session.imagination_grant = imagination_grant

        output_scope = None

        def stream(kind: str, payload: Dict[str, Any], *, _native_effect_release=None) -> None:
            nonlocal sequence, published_text, native_published_sequence, deferred_effect_id, deferred_visible_effect_id
            if self._cooperative_cancel.is_set() and not (kind == "ponder-episode" and payload.get("state") == "finished"):
                raise ChatGenerationCancelled("chat generation was cancelled")
            if not stream_id:
                return
            visible = (execution_session.release_effect_event(_native_effect_release, kind, payload)
                if _native_effect_release is not None else execution_session.outward_event(kind, payload)) if execution_session is not None else payload
            if visible is None:
                return
            action: Optional[Dict[str, Any]] = None
            action_id = ""
            with self._steering_lock, sequence_lock:
                current_session = self._chat_steering.get(control_key)
                if (kind in {"token", "action", "ponder-self-report", "preview", "inline-started"}
                        and current_session is not None and current_session.self_wait_requested.is_set()):
                    return
                if (kind == "ponder-episode" and current_session is not None and current_session.self_wait_requested.is_set()
                        and (payload.get("state") != "finished" or payload.get("actionId") not in current_session.published_action_ids)):
                    return
                if kind == "token":
                    published_text += str(payload.get("delta", ""))
                    self.notify(
                        "chat-token",
                        brain_id=authority_brain.brain_id,
                        stream_id=stream_id,
                        sequence=sequence,
                        data={"delta": str(payload.get("delta", "")),
                              **{key: payload[key] for key in ("outputTokens", "outputElapsedMs", "tokensPerSecond")
                                 if key in payload}},
                    )
                elif kind == "input-accepted":
                    if (payload.get("turnId") != turn_id or payload.get("inputSha256") != input_sha256
                        or payload.get("committed") is not True or not isinstance(payload.get("humanMessageId"), str)
                        or not isinstance(payload.get("afterimageId"), str)):
                        raise RuntimeError("neural input admission has a different human/turn owner")
                    self.notify("chat-input-accepted", brain_id=authority_brain.brain_id, stream_id=stream_id,
                        sequence=sequence, data=dict(visible))
                elif kind == "action":
                    raw_action = payload.get("action")
                    action = raw_action if isinstance(raw_action, dict) else None
                    action_id = str(payload.get("actionId", ""))
                    visible_action, visible_action_id = visible.get("action"), str(visible.get("actionId", ""))
                    if action is not None and action.get("bestWorkDeferredResult") is True:
                        mapped_id = execution_session.action_id(action_id) if execution_session is not None else action_id
                        releasing = _native_effect_release is not None and native_inherited
                        if (not accepts_deferred_action(action) or current_session is None or not current_session.claimed
                                or current_session.request_id != str(request_id or "")
                                or current_session.requested.is_set()
                                or (deferred_effect_id != action_id if releasing else deferred_effect_id is not None)
                                or not re.fullmatch(r"[a-f0-9]{32}", action_id)
                                or visible_action_id != mapped_id):
                            raise RuntimeError("Best Work action handoff has no exact live checkpoint owner")
                        # Main sees this proposal, not dispatch authority. The
                        # next speech frontier must leave the parent writer.
                        deferred_effect_id = action_id
                        deferred_visible_effect_id = visible_action_id
                        current_session.best_work_effect_handoff = visible_action_id
                    if action is not None:
                        prior = next((index for index, value in enumerate(published_actions) if value.get("actionId") == action_id), None)
                        if prior is None: published_actions.append(copy.deepcopy(action))
                        else: published_actions[prior] = copy.deepcopy(action)
                    if action is not None and action.get("kind") == "imagine":
                        with self._steering_lock:
                            session = self._chat_steering.get(control_key)
                            if session is not None: session.imagination_actions[visible_action_id] = copy.deepcopy(visible_action)
                        with self._inline_lock:
                            key = (authority_brain.brain_id, visible_action_id)
                            if not native_inherited and imagination_grant == "ask" and key not in self._inline_generations:
                                self._inline_generations[key] = InlineGeneration(brain_id=authority_brain.brain_id, action_id=visible_action_id,
                                    stream_id=control_turn_id, signature=self._inline_signature(visible_action["arguments"]),
                                    staging_root=(authority_brain.engine_path / ".inline-imagination" / visible_action_id).resolve(), events=DeferredEventLog())
                    if action is not None:
                        observation_inbox.register(action_id, action)
                        if (getattr(brain.config, "hardware_tier", None) == "ultra-workstation" and execution_session is not None
                                and execution_session.effect_is_deferred(kind, payload)):
                            # Raw action+inbox enter the real capsule first.
                            # No host tool/permission event escapes before the
                            # selected cursor and root queue commit together.
                            return
                        if native_inherited and action.get("kind") == "imagine":
                            from omni_core.ultra_inherited_imagination_job import reserve_inherited_imagination
                            reserve_inherited_imagination(self, execution_session, action, visible_action)
                        self.register_exact_memory_action(control_key, visible_action_id, visible_action)
                    self.notify(
                        "chat-action",
                        brain_id=authority_brain.brain_id,
                        stream_id=stream_id,
                        sequence=(execution_session.effect_stream_sequence(_native_effect_release, kind, payload)
                            if _native_effect_release is not None else sequence),
                        action_id=visible_action_id,
                        data={"action": visible_action},
                    )
                    if current_session is not None:
                        current_session.published_action_ids.add(action_id)
                elif kind == "ponder-episode":
                    from omni_core.ponder_episode import validate_ponder_episode_frame
                    validate_ponder_episode_frame(payload)
                    validate_ponder_episode_frame(visible)
                    raw_action = copy.deepcopy(payload["action"])
                    prior = next((index for index, value in enumerate(published_actions) if value.get("actionId") == payload["actionId"]), None)
                    if prior is None: published_actions.append(raw_action)
                    else: published_actions[prior] = raw_action
                    self.notify("chat-ponder-episode", brain_id=authority_brain.brain_id, stream_id=stream_id,
                        sequence=sequence, action_id=visible["actionId"], data=visible)
                    if current_session is not None:
                        current_session.published_action_ids.add(payload["actionId"])
                elif kind == "preview":
                    preview_value = visible.get("preview")
                    if not isinstance(preview_value, dict):
                        raise RuntimeError("neural modality preview is invalid")
                    self.notify(
                        "modality-preview",
                        brain_id=authority_brain.brain_id,
                        job_id=str(payload.get("jobId", "")),
                        stream_id=stream_id,
                        sequence=sequence,
                        action_id=str(visible.get("actionId", "")),
                        progress=float(preview_value.get("progress", 0.0)),
                        message=str(preview_value.get("statusLabel", "")),
                        data={"preview": preview_value},
                    )
                elif kind == "cognition-progress":
                    if payload.get("phase") not in {"ponder", "best-work"}:
                        raise RuntimeError("neural cognition phase is invalid")
                    allowed = {"phase", "passes", "step", "branch", "ordinary", "admittedBranches", "completedBranches",
                               "elapsedMs", "delta", "entropy", "selectedAction", "schedulerYield", "concurrency", "active", "stopReason",
                               "episodeId", "totalCandidateTokens", "tokensPerSecond", "branches", "selectedBranch"}
                    if set(payload) - allowed:
                        raise RuntimeError("neural cognition progress contains unsupported fields")
                    self.notify("chat-cognition", brain_id=authority_brain.brain_id, stream_id=stream_id,
                                sequence=sequence, data=dict(visible))
                elif kind == "ponder-self-report":
                    from omni_core.ponder_self_report import validate_publication_frame
                    raw_frame = ponder_publications.accept(payload, published_actions)
                    visible_frame = validate_publication_frame(visible)
                    self.notify("chat-ponder-self-report", brain_id=authority_brain.brain_id, stream_id=stream_id,
                                sequence=sequence, action_id=visible_frame["actionId"], data=visible_frame)
                elif kind == "phase":
                    with self._steering_lock:
                        session = self._chat_steering.get(control_key)
                        if session is not None: session.generation_open = False
                    observation_inbox.close()
                    self.close_exact_memory_context(control_key, exact_memory)
                    if payload != {
                        "phase": "reply-complete-learning",
                        "replyComplete": True,
                        "turnCommitted": False,
                        "learning": True,
                        "saving": True,
                    }:
                        raise RuntimeError(
                            "neural chat phase event is invalid"
                        )
                    self.notify(
                        "chat-phase",
                        brain_id=authority_brain.brain_id,
                        stream_id=stream_id,
                        sequence=sequence,
                        data=dict(payload),
                    )
                elif kind == "inline-started":
                    self.notify("inline-imagination-started", brain_id=authority_brain.brain_id,
                                stream_id=stream_id, sequence=sequence,
                                action_id=str(visible.get("actionId", "")), data={"requestId": str(request_id or "")})
                else:
                    raise RuntimeError("unsupported neural chat stream event")
                if output_scope is not None:
                    prior = output_scope.stream_frontier()
                    output_scope.note_publication(max(prior["lastStreamSequence"],
                        execution_session.effect_stream_sequence(_native_effect_release, kind, payload)
                            if _native_effect_release is not None else sequence), published_text,
                        payload.get("outputTokens", prior["outputTokens"]) if kind == "token" else prior["outputTokens"])
                if native_inherited:
                    native_published_sequence = max(native_published_sequence,
                        execution_session.effect_stream_sequence(_native_effect_release, kind, payload)
                            if _native_effect_release is not None else sequence)
                if _native_effect_release is None: sequence += 1

            # The permission-bearing capability schema is authoritative. Ask
            # and Off actions must not begin work before the trusted Electron
            # permission controller approves them.
            if (
                kind == "action"
                and action is not None
                and imagination_grant in {"auto", "full"}
                and not native_inherited
            ):
                record = self._start_inline_generation(
                    brain,
                    str(visible.get("actionId", "")),
                    stream_id,
                    action,
                    lambda current, preview: stream(
                        "preview",
                        {
                            "actionId": action_id,
                            "jobId": current.job_id,
                            "preview": preview,
                        },
                    ),
                    lambda current: stream("inline-started", {"actionId": action_id}),
                    authority_brain=authority_brain, authority_action=visible.get("action"),
                )
                if record is not None and record not in inline_records:
                    inline_records.append(record)

        def chat_control_tick() -> None:
            from omni_core.chat_self_wait import self_wait_requested
            if self_wait_requested():
                return
            self.service_native_mcp_sampling(authority_brain.brain_id, control_turn_id)
            self.service_native_weight_inspection(authority_brain.brain_id, control_turn_id)
            if native_inherited:
                from omni_core.ultra_inherited_imagination_job import UltraInheritedImaginationJob
                for owned in tuple(self._native_imagination_jobs.values()):
                    if type(owned) is UltraInheritedImaginationJob and owned.session is execution_session and owned.phase == "authorized":
                        execution_session.request_imagination_checkpoint(owned)
            with self._steering_lock:
                session = self._chat_steering.get(control_key)
                pending = list(session.approved_imagination) if session is not None else []
                if session is not None: session.approved_imagination.clear()
            for identifier in pending:
                action = session.imagination_actions[identifier]
                neural_action = execution_session.argument_owner(identifier)[1] if execution_session is not None else action
                native_identifier = str(neural_action.get("actionId", neural_action.get("id", identifier)))
                if self._cooperative_cancel.is_set() or session.requested.is_set():
                    with self._inline_lock:
                        record = self._inline_generations.get((authority_brain.brain_id, identifier))
                        if record is not None:
                            record.cancelled = True; record.finished.set(); self._acknowledge_inline_cancellation(record)
                    continue
                record = self._start_inline_generation(brain, identifier, control_turn_id, neural_action,
                    lambda current, preview, source_id=native_identifier: stream("preview", {"actionId": source_id, "jobId": current.job_id, "preview": preview}),
                    lambda current, source_id=native_identifier: stream("inline-started", {"actionId": source_id}),
                    authority_brain=authority_brain, authority_action=action)
                if record is not None and record not in inline_records: inline_records.append(record)

        observation_inbox.service_pending = chat_control_tick

        def suspension_boundary() -> bool:
            if deferred_effect_id is not None:
                return True
            from omni_core.developmental_growth_allocation import uses_developmental_allocation_lock
            allocation = getattr(brain, "_check_developmental_allocation", None)
            if callable(allocation) and uses_developmental_allocation_lock(brain.config):
                try:
                    # Reuse the active watchdog sample rather than probing
                    # process families for every token. Return through the
                    # existing suspension hook so the decoder captures its
                    # exact prefix/cache/RNG, not a cancellation traceback.
                    sample = brain.resource_policy.check_active_pressure("chat allocation")
                    allocation(operation="chat", resource_status=sample)
                except NeuralStateResourcePause as error:
                    if error.status.get("rccAllocationLocked") is not True:
                        brain.resource_pause = {"reason": str(error), "readings": dict(error.status)}
                    return True
            if (execution_session is not None and getattr(brain.config, "hardware_tier", None) == "ultra-workstation"
                    and execution_session.effect_suspension_requested):
                return True
            with self._steering_lock:
                session = self._chat_steering.get(control_key)
                if session is None or not session.suspension_requested.is_set():
                    return False
            # A live artifact has its own authorized owner. Never turn Unload
            # into cancellation or drop it merely to report a released model.
            with self._inline_lock:
                return not any(record.brain_id == authority_brain.brain_id for record in self._inline_generations.values())

        def persist_suspension(context, cursor, continuation):
            nonlocal sequence
            store = self._execution_store(params, brain=brain) if execution_session is None else None
            with self._steering_lock, sequence_lock:
                session = self._chat_steering.get(control_key)
                if session is None:
                    raise RuntimeError("native checkpoint lost its active worker owner")
                session.suspension_freezing = True
                try:
                    worker_state = {"brainId": brain.brain_id, "turnId": turn_id,
                        "lastStreamSequence": native_published_sequence if native_inherited else max(0, sequence - 1), "publishedText": published_text,
                        "actions": published_actions, "inbox": observation_inbox.suspension_state(),
                        "priorLedgerHead": prior_ledger_head, "imaginationGrant": imagination_grant}
                except BaseException:
                    # A failed snapshot has not reached Store. Restore the
                    # same live owner while its control locks are still held.
                    session.suspension_freezing = False
                    raise
            try:
                if deferred_effect_id is not None:
                    activity = continuation.get("activity", {})
                    selected = activity.get("bestWorkEffect") or {}
                    if (continuation.get("phase") not in {"selected-replay", "single-pass"}
                            or pending_best_work_deferred_action(worker_state) != deferred_effect_id
                            or deferred_effect_id not in (selected.get("awaiting"), activity.get("ponderBestWorkWait"))
                            or native_inherited and set(execution_session._effect_events) != {deferred_effect_id}):
                        raise RuntimeError("Best Work handoff lost its selected decoder/inbox frontier")
                if execution_session is not None:
                    receipt = execution_session.resuspend(context, cursor, continuation, worker_state)
                    if native_inherited: sequence = execution_session.next_stream_sequence(sequence)
                    if deferred_effect_id is not None and not native_inherited:
                        from omni_core.best_work_checkpoint_ram import pin_best_work_checkpoint_ram
                        pin_best_work_checkpoint_ram(output_scope, worker_state, receipt["resume"]["checkpointId"],
                            deferred_effect_id, deferred_visible_effect_id)
                    return {**receipt, "inputSha256": input_sha256,
                        **({"bestWorkEffectActionId": deferred_visible_effect_id} if deferred_effect_id is not None else {})}
                with native_activity_scope(brain):
                    checkpoint = store.save(brain, context, cursor, phase=continuation["phase"], worker_state=worker_state,
                        journal=context["before_parameters"], continuation=continuation)
                if deferred_effect_id is not None:
                    from omni_core.best_work_checkpoint_ram import pin_best_work_checkpoint_ram
                    pin_best_work_checkpoint_ram(output_scope, worker_state, checkpoint["frontier"]["checkpointId"],
                        deferred_effect_id, deferred_visible_effect_id)
                return {"brainId": brain.brain_id, "turnId": turn_id, "inputSha256": input_sha256,
                    "suspended": True, "turnCommitted": False, "resume": checkpoint["frontier"],
                    **({"bestWorkEffectActionId": deferred_effect_id} if deferred_effect_id is not None else {})}
            except BaseException:
                session.suspension_freezing = False
                raise

        from omni_core.reply_execution_planner import bind_reply_controls, retire_reply_controls
        with self._steering_lock:
            reply_controls = bind_reply_controls(brain, request_id, control_turn_id,
                sessions=self._chat_steering, key=control_key, session=self._chat_steering.get(control_key),
                cancellation=self._cooperative_cancel) if execution_session is None and resume_payload is None else None
        live_sensory = None
        try:
            live_sensory = self.open_live_sensory(control_key, request_id)
            exact_memory = self.open_exact_memory_context(control_key, request_id)
        except BaseException:
            try:
                if live_sensory is not None:
                    self.close_live_sensory(control_key, live_sensory)
            finally:
                retire_reply_controls(brain, reply_controls)
            raise
        observation_inbox.supports_exact_memory_context = True
        observation_inbox.take_exact_memory_context = lambda **capacity: self.take_exact_memory_context(exact_memory, brain, **capacity)
        observation_inbox.exact_memory_pending = exact_memory.has_pending
        context_telemetry = LiveContextTelemetry()

        def note_live_context(count):
            nonlocal sequence
            maximum = int(brain.config.max_seq_len)
            if not self.note_context_occupancy(control_key, request_id, count, maximum) or not stream_id:
                return
            # The decoder supplied the actual retained input length, including
            # exact DMA values. No text/tensors or inferred counters are read.
            observed = context_telemetry.observe(count, maximum, authority_brain._attention_epoch())
            if observed is None:
                return
            with sequence_lock:
                if self._cooperative_cancel.is_set():
                    return
                self.notify("chat-context", brain_id=authority_brain.brain_id,
                            stream_id=stream_id, sequence=sequence, data=observed)
                if output_scope is not None:
                    prior = output_scope.stream_frontier()
                    output_scope.note_publication(sequence, published_text, prior["outputTokens"])
                sequence += 1

        observation_inbox.note_context_occupancy = note_live_context
        observation_inbox.live_sensory_conditioning = lambda current, step, episode: self.drain_live_sensory(
            live_sensory, brain, authority_brain, current, step, episode)
        observation_inbox.live_sensory_pending = live_sensory.has_pending
        from omni_core.best_work_controls import bind_best_work_controls, retire_best_work_controls
        with self._steering_lock:
            search_controls = bind_best_work_controls(brain, request_id, control_turn_id,
                sessions=self._chat_steering, key=control_key, session=self._chat_steering.get(control_key),
                cancellation=self._cooperative_cancel, worker=self) if execution_session is None else None
            quiet_session = self._chat_steering.get(control_key)

        def native_chat_call(*args, **kwargs):
            from omni_core.chat_self_wait import bind_chat_self_wait
            from omni_core.chat_branch_steering import bind_branch_steering
            def owns_branch_steering():
                return (quiet_session is not None and self._chat_steering.get(control_key) is quiet_session
                    and quiet_session.claimed and quiet_session.request_id == str(request_id or "") and quiet_session.generation_open
                    and not quiet_session.requested.is_set() and not self._cooperative_cancel.is_set())
            owns_deferred_scope = owns_branch_steering() if deferred_spawn_enabled or deferred_start_enabled else False
            with bind_chat_self_wait(quiet_session, self._steering_lock, cancelled=self._cooperative_cancel.is_set), \
                    bind_branch_steering(quiet_session, self._steering_lock, owner_check=owns_branch_steering), \
                    best_work_deferred_handoff_scope(deferred_spawn_enabled and owns_deferred_scope,
                        start_enabled=deferred_start_enabled and owns_deferred_scope):
                return native_activity_call(*args, **kwargs)

        try:
            from omni_core.chat_output_custody import issue_chat_output_request
            output_scope = issue_chat_output_request(self, brain, str(request_id or ""), turn_id=control_turn_id,
                input_sha256=input_sha256, execution_session=execution_session)
            output_scope.note_publication(max(0, sequence - 1), published_text,
                int(resume_manifest.get("frontier", {}).get("publishedTokens", 0)) if resume_manifest is not None else 0)
            # Actual same-policy reader/window exists before generation, so a
            # completed frontier can be checked without a new quota callback.
            output_scope.prepare_source_reader()
            if (native_inherited and execution_session.effect_checkpoint_pending and not self._cooperative_cancel.is_set()
                    and not (steer_check is not None and steer_check())):
                # An authenticated existing v3 outbox may have lost only its
                # transport ACK. Main reconciles the SAME issued effect/intent;
                # this never fabricates a fresh action or old parent grant.
                execution_session.release_checkpointed_effects(lambda kind, payload, key: stream(kind, payload, _native_effect_release=key))
            while True:
                result = native_chat_call(brain, brain.resume_chat, resume_payload, stream_callback=stream if stream_id else None,
                    cancel_check=self._cooperative_cancel.is_set, steer_check=steer_check,
                    tool_observation_provider=observation_inbox, chat_control_callback=chat_control_tick,
                    suspension_check=suspension_boundary, suspend_callback=persist_suspension) if resume_payload is not None else native_chat_call(brain, brain.chat,
                    value,
                    max_new_tokens=(
                        int(params["maxNewTokens"])
                        if params.get("maxNewTokens") is not None
                        else None
                    ),
                    seed=(
                        int(params["seed"])
                        if params.get("seed") is not None
                        else None
                    ),
                    tool_schemas=tool_schemas,
                    stream_callback=stream if stream_id else None,
                    turn_id=turn_id,
                    defer_slow_learning=True,
                    cancel_check=self._cooperative_cancel.is_set,
                    steer_check=steer_check,
                    temporary_steering_context=params.get("temporarySteeringContext"),
                    tool_observation_provider=observation_inbox,
                    chat_control_callback=chat_control_tick,
                    suspension_check=suspension_boundary,
                    suspend_callback=persist_suspension,
                    app_input=params.get("appInput"),
                    native_audio_input=audio_input,
                )
                if native_inherited and result.get("suspended") is True and deferred_effect_id is not None:
                    # Release just the proved fork action at the actual committed
                    # Root/source cursor cut, then leave this worker request.
                    # The host needs its writer back, not another local decode.
                    if not (self._cooperative_cancel.is_set() or steer_check is not None and steer_check()):
                        execution_session.rebind_checkpointed_effects()
                        execution_session.release_checkpointed_effects(
                            lambda kind, payload, key: stream(kind, payload, _native_effect_release=key),
                            best_work_action_id=deferred_effect_id)
                        from omni_core.best_work_checkpoint_ram import pin_best_work_checkpoint_ram
                        pin_best_work_checkpoint_ram(output_scope, execution_session.manifest["worker"], result["resume"]["checkpointId"],
                            deferred_effect_id, deferred_visible_effect_id)
                    break
                if not (execution_session is not None and getattr(brain.config, "hardware_tier", None) == "ultra-workstation"
                        and result.get("suspended") is True and execution_session.effect_checkpoint_pending):
                    break
                with self._steering_lock:
                    active_session = self._chat_steering.get(control_key)
                    if active_session is None: raise RuntimeError("native pre-effect checkpoint lost its actual worker invocation")
                    if (active_session.suspension_requested.is_set() or self._cooperative_cancel.is_set()
                            or steer_check is not None and steer_check()): break
                # CAS and all prior-source cleanup have settled. Rebind the
                # exact new cursor to the same native owner, prepay the next
                # source beforeimage, then release the real selected effect.
                # This is still the same worker request/turn, not a new chat.
                execution_session.rebind_checkpointed_effects()
                if execution_session._imagination_checkpoint_jobs:
                    execution_session.service_imagination_checkpoints()
                resume_payload, resume_manifest = execution_session.payload, execution_session.manifest
                if native_inherited:
                    from omni_core.ultra_inherited_imagination_observation import rebind_artifact_observation_frontier
                    rebind_artifact_observation_frontier(execution_session, observation_inbox)
                with self._steering_lock: active_session.suspension_freezing = False
                if native_inherited:
                    publish_native_imagination_files(self, execution_session)
                if self._cooperative_cancel.is_set() or steer_check is not None and steer_check(): break
                if execution_session._effect_events:
                    execution_session.release_checkpointed_effects(lambda kind, payload, key: stream(kind, payload, _native_effect_release=key))
        except ChatGenerationCancelled as error:
            # The model raises this only at a pre-commit boundary. Preserve
            # the warm brain for Steer; restarting a large loaded model here
            # would repeat the cold-load memory spike.
            for record in inline_records:
                with self._inline_lock:
                    record.cancelled = True
                    if record.future is not None:
                        record.future.cancel()
            raise RpcFault(
                -32800,
                str(error),
                {"cancelled": True, "safeBoundary": True},
            ) from error
        except Exception as error:
            from omni_core.chat_output_custody import (ChatOutputMaterializationPending, ChatOutputSourcePending,
                chat_output_checkpoint_pending, chat_output_retained_finalization_pending)
            from omni_core.root_result_handoff import root_result_handoff_pending
            root_pending = root_result_handoff_pending(output_scope, error)
            if root_pending is not None:
                raise RpcFault(-32021, str(root_pending), root_pending.data) from error
            checkpoint_error = chat_output_checkpoint_pending(output_scope, error) if output_scope is not None else None
            if checkpoint_error is not None:
                # The genuine saved source already owns this fate. Neither a
                # generic rollback nor another live finisher may replay it.
                raise RpcFault(-32021, str(checkpoint_error), checkpoint_error.data) from error
            if isinstance(error, ChatOutputMaterializationPending):
                # The generated Tensor/context/cursor are the original owned
                # frontier. A generic rollback would discard/rerun that work.
                raise RpcFault(-32021, str(error), error.data) from error
            retained_finalizer = chat_output_retained_finalization_pending(output_scope, error)
            if retained_finalizer is not None:
                # A known failed preparation can leave the SAME live cursor
                # without an output lease. That is still not rollback/new
                # generation authority. Changed sources remain retained but
                # explicitly unqualified, never a sourcePreserved grant.
                raise RpcFault(-32021, str(retained_finalizer), retained_finalizer.data) from error
            if output_scope is not None and output_scope.permit is not None and output_scope.permit.lease is not None:
                output_scope.retirement_required = True
                retained = ChatOutputSourcePending(output_scope, error)
                raise RpcFault(-32021, str(retained), retained.data) from error
            if output_scope is not None:
                try: output_scope.leave()
                except BaseException as cleanup:
                    retained = ChatOutputSourcePending(output_scope, cleanup)
                    raise RpcFault(-32021, str(retained), retained.data) from error
            if execution_session is not None and isinstance(error, LiveSensoryIntegrationFailed):
                # An inherited view borrows actual regional memory/packed
                # owners. Closing the view only restores scratch/RNG: it is
                # NOT rollback. Fence the root until explicit verified Load.
                if getattr(brain.config, "hardware_tier", None) != "ultra-workstation":
                    authority_brain._connected_recovery_required = True
            elif execution_session is None:
                self._restore_committed_brain_after_failed_chat(
                    brain,
                    prior_ledger_head=prior_ledger_head,
                    turn_id=turn_id,
                    input_sha256=input_sha256,
                )
            raise
        finally:
            try:
                self.close_exact_memory_context(control_key, exact_memory)
            finally:
                try:
                    self.close_live_sensory(control_key, live_sensory)
                finally:
                    retire_reply_controls(brain, reply_controls)
                    retire_best_work_controls(brain, search_controls)
                    if output_scope is not None and output_scope.active:
                        output_scope.leave()

        return self._complete_chat_output_result(result, output_scope, authority_brain, control_turn_id, input_sha256)

    def _chat_restored_finalization(self, params, request_id, payload, manifest):
        """Single finish-only source; Main cold-route activation stays separate."""
        from omni_core.chat_output_custody import (prepare_single_restored_chat_output,
            chat_output_checkpoint_pending, chat_output_retained_finalization_pending,
            ChatOutputMaterializationPending, ChatOutputSourcePending, _REQUEST_SLOT)
        cursor, scope = payload["cursor"], None
        brain = self.brains.get(params.get("brainId"))
        if brain is None or brain is not cursor.brain:
            raise RpcFault(-32004, "The original Single finalizer requires its same explicitly loaded brain")
        try:
            scope = prepare_single_restored_chat_output(self, brain, params, request_id, payload, manifest)
            # This method has its OWN exact admission guard for the RAM-origin
            # pin. Do not hold another guard through borrow or this callback.
            scope.prepare_source_reader()
            original = cursor.restore_origin_record()
            with cursor.admission_guard():
                scope.require()
                if scope.publication_frontier() != original:
                    raise ValueError("restored output scope changed its original saved publication")
                key = (brain.brain_id, original["turnId"])
                with self._steering_lock:
                    steering = self._chat_steering.get(key)
                    if (type(steering) is not ChatSteeringState or not steering.claimed
                            or steering.request_id != request_id or steering.brain_id != brain.brain_id
                            or steering.stream_id != original["turnId"]):
                        raise ValueError("restored finalizer lost its actual new-RPC steering owner")
            # The saved nine-field publication above remains historical.
            # A NEW real phase notification may advance the live stream, but
            # never fabricates another token or rewrites the saved record.
            next_sequence = original["lastStreamSequence"] + 1
            def stream(kind, value):
                nonlocal next_sequence
                if kind != "phase" or value != {"phase": "reply-complete-learning", "replyComplete": True,
                        "turnCommitted": False, "learning": True, "saving": True}:
                    raise ValueError("completed finalization cannot replay a token/action or introduce a new effect")
                with self._steering_lock:
                    if self._chat_steering.get(key) is not steering:
                        raise ValueError("restored finalization changed its actual phase receiver")
                    steering.generation_open = False
                self.notify("chat-phase", brain_id=brain.brain_id, stream_id=original["turnId"],
                    sequence=next_sequence, data=dict(value))
                scope.note_publication(next_sequence, original["publishedText"], original["outputTokens"])
                next_sequence += 1
            # NO admission guard spans the finisher: its real root mutation,
            # learning and commit use their existing actual source ownership.
            result = native_activity_call(brain, brain.resume_chat, payload,
                stream_callback=stream, cancel_check=self._cooperative_cancel.is_set)
        except Exception as error:
            scope = scope or brain.__dict__.get(_REQUEST_SLOT)
            retained = chat_output_checkpoint_pending(scope, error) if scope is not None else None
            if retained is None: retained = chat_output_retained_finalization_pending(scope, error)
            if retained is not None: raise RpcFault(-32021, str(retained), retained.data) from error
            if scope is not None and scope.permit is not None and scope.permit.lease is not None:
                scope.retirement_required = True
                retained = ChatOutputSourcePending(scope, error)
                raise RpcFault(-32021, str(retained), retained.data) from error
            # Pre-borrow validation leaves the genuine Store cursor/window
            # under its original owner. Never use generic chat rollback here.
            raise
        finally:
            if scope is not None and scope.active: scope.leave()
        return self._complete_chat_output_result(result, scope, brain, original["turnId"], original["inputSha256"])

    def _complete_chat_output_result(self, result, output_scope, authority_brain, control_turn_id, input_sha256):
        """Unchanged actual result validation/seal for sampling and finalizers."""
        if result.get("suspended") is True:
            return result
        if result.get("zeroTokenYield") is True and (result.get("steered") is True or result.get("nativeStopped") is True):
            steered = result.get("steered") is True
            raise RpcFault(-32801 if steered else -32802, "Chat stopped at a safe boundary before visible output.", {
                "brainId": authority_brain.brain_id, "turnId": control_turn_id,
                "inputSha256": input_sha256, "steered": steered, "nativeStopped": not steered,
                "zeroTokenYield": True, "safeBoundary": True, "warm": True})

        if result.get("noReply") is True:
            if result.get("text") != "" or result.get("turnCommitted") is not True:
                raise RuntimeError("no-reply must be an exact committed zero-text completion")

        # The actual root finisher supplied this exact result. Seal its whole
        # immutable body BEFORE post-commit callbacks or stdout serialization;
        # quota refusal retains the original result, never rolls chat back.
        from omni_core.chat_output_custody import (issue_chat_output_result,
            ChatOutputMaterializationPending, ChatOutputSourcePending, ChatOutputDeliveryPending)
        try:
            output_owner = issue_chat_output_result(output_scope, result)
        except (ChatOutputMaterializationPending, ChatOutputSourcePending, ChatOutputDeliveryPending) as error:
            raise RpcFault(-32021, str(error), error.data) from error

        # The owned text/fast-state receipt is already committed. Artifact
        # preview/codec work has an independent lifetime and must not hold the
        # neural RPC/write boundary after that receipt is ready.
        try:
            self.notify(
                "brain-mutated", brain_id=authority_brain.brain_id, progress=1.0,
                message=("Turn committed to fast episodic neural state; slow replay is queued in the background."
                    if result.get("trace", {}).get("slow_learning_job") else "Turn committed to fast episodic neural state."),
                data={"traceId": result["trace"]["id"], "slowLearningJob": result.get("trace", {}).get("slow_learning_job")})
        except BaseException as error:
            retained = output_owner.pending(error)
            raise RpcFault(-32021, str(retained), retained.data) from error
        return result

    def consolidate_chat_learning(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        brain = self._get(params)
        if "onlineLearning" in params:
            if not isinstance(params["onlineLearning"], bool):
                raise RpcFault(-32602, "params.onlineLearning must be a boolean")
            brain.config.online_learning = params["onlineLearning"]
        job_id = str(params.get("jobId", "")).strip()
        self.notify(
            "job-progress",
            brain_id=brain.brain_id,
            job_id=job_id or str(request_id or ""),
            progress=0.0,
            message="Replaying retained chat activity into slow parameters.",
        )
        try:
            with self._outer_learning_scope(brain, params, request_id, "queued-chat-replay"):
                result = native_activity_call(brain, brain.consolidate_pending_chat_learning,
                    job_id,
                    cancel_check=brain._learning_cancel_check,
                )
        except ChatGenerationCancelled as error:
            raise RpcFault(
                -32800,
                str(error),
                {"cancelled": True, "safeBoundary": True},
            ) from error
        self.notify(
            "brain-mutated",
            brain_id=brain.brain_id,
            job_id=str(result.get("jobId", job_id)),
            progress=1.0,
            message=(
                "Background cortical replay committed."
                if result.get("processed")
                else "No pending cortical replay was available."
            ),
            data=result,
        )
        return result

    def learn_action_result(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        brain = self._get(params)
        for key in ("evidenceId", "evidenceSha256"):
            if not isinstance(params.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", params[key]):
                raise RpcFault(-32602, "completed action evidence hash is invalid")
        if not isinstance(params.get("executionId"), str) or not re.fullmatch(r"[a-f0-9-]{36}", params["executionId"], re.I):
            raise RpcFault(-32602, "completed action execution identity is invalid")
        def progress(value: Any, message: str = "", metrics: Any = None) -> None:
            if self._cooperative_cancel.is_set():
                raise ChatGenerationCancelled("independent evidence learning paused at a committed boundary")
            self.notify("action-result-learning-progress", brain_id=brain.brain_id, job_id=params["evidenceId"],
                progress=float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None,
                message=message, data=metrics if metrics is not None else value)
        try:
            from omni_core.ultra_inherited_imagination_observation import inherited_artifact_learning_scope
            with self._outer_learning_scope(brain, params, request_id, "action-result-learning"), \
                    inherited_artifact_learning_scope(self, brain, params, request_id) as original:
                if original is not None and original.result is not None:
                    result = original.require_result()  # Original returned result: cleanup ACK only, never learner reentry.
                else:
                    result = native_activity_call(brain, brain.learn_action_result, evidence_id=params["evidenceId"], execution_id=params["executionId"],
                        evidence_path=params.get("evidencePath"), evidence_sha256=params["evidenceSha256"],
                        provenance=params.get("provenance"), progress=progress,
                        merge_continuation=params.get("mergeContinuation"))
                if original is not None: original.bind_result(result)
                return result
        except Exception:
            from omni_core.ultra_inherited_imagination_observation import retained_inherited_artifact_learning
            if retained_inherited_artifact_learning(self, brain, params) is not None:
                # SAME actual Source beforeimage/Complete state/result. Generic
                # unload would destroy its original-child/unknown Root fate.
                raise
            # Evidence learning is a real dataset transaction. Preserve its
            # last committed record cursor, but never keep a partially applied
            # uncommitted suffix warm for a retry. No external tool is called.
            self._restore_committed_brain_after_failed_chat(brain,
                prior_ledger_head=None, turn_id="", input_sha256="")
            raise

    def teach_fact(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        if self.worker_role != "neural" or set(params) - {"brainId", "storagePath", "text", "requestId"}:
            raise RpcFault(-32602, "Teach accepts an explicitly loaded brain, fact text and stable requestId only")
        self._require_pending_idle_output_settled(params)
        brain = self._get(params)
        from omni_core.teach_fact import TeachFactRefused
        try:
            with self._outer_learning_scope(brain, params, request_id, "teach-fact"):
                receipt = native_activity_call(brain, brain.teach_fact, params.get("text"), params.get("requestId"))
            return {"brainId": brain.brain_id, "teachFactReceipt": receipt, "metrics": brain.metrics(), "committed": True}
        except TeachFactRefused as error:
            raise RpcFault(-32602, str(error), error.data) from error

    def learn_capability_pack(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        brain = self._get(params)  # Explicit Load is required; never _get(...allow_load=True).
        try:
            with self._outer_learning_scope(brain, params, request_id, "capability-learning"):
                receipt = native_activity_call(brain, brain.learn_supplementary_capabilities, params.get("pack"),
                    steps=params.get("steps", 2), cancel_check=brain._learning_cancel_check)
        except Exception:
            self._restore_committed_brain_after_failed_chat(brain,
                prior_ledger_head=None, turn_id="", input_sha256="")
            raise
        duplicate = receipt.pop("duplicate", False)
        self.notify("brain-mutated", brain_id=brain.brain_id, progress=1.0,
            message="Declared capability teaching settled; learned use remains unverified.", data={"capabilityPack": receipt})
        return {"brainId": brain.brain_id, "committed": True, "duplicate": duplicate, "capabilityPack": receipt, "metrics": brain.metrics()}

    def rebind_learning_source(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.source_relocation import rebind_retained_source
        brain = self._get(params)
        try:
            return {"brainId": brain.brain_id, **rebind_retained_source(brain,
                path=str(params.get("path", "")), original_source_identity=str(params.get("originalSourceIdentity", "")),
                content_hash=str(params.get("contentHash", "")), source_name=str(params.get("sourceName", "")),
                transaction_id=str(params.get("transactionId", "")), parent_id=str(params.get("parentId", "")),
                source_identity_aliases=params.get("sourceIdentityAliases", []),
                cancelled=self._request_cancel_check(request_id))}
        except Exception:
            self._restore_committed_brain_after_failed_chat(brain, prior_ledger_head=None, turn_id="", input_sha256="")
            raise

    def learn_tool_route_outcome(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        """Commit one host-observed typed tool outcome to the route head.

        The original user utterance and the actual successful host invocation
        are supplied as separate typed fields. Generated assistant prose is
        never used as a route target. The brain owns event-id idempotency.
        """

        brain = self._get(params)
        try:
            with self._outer_learning_scope(brain, params, request_id, "tool-route-learning"):
                result = native_activity_call(brain, brain.learn_tool_route_experience,
                    utterance=str(params.get("utterance", "")),
                    tool_id=str(params.get("toolId", "")),
                    action=str(params.get("action", "")),
                    outcome=str(params.get("outcome", "")),
                    source="host-tool-outcome",
                    event_id=str(params.get("eventId", "")),
                    arguments=(
                        params.get("arguments")
                        if isinstance(params.get("arguments"), dict)
                        else None
                    ),
                    cancel_check=brain._learning_cancel_check,
                )
                if bool(result.get("applied")):
                    native_activity_call(brain, brain.save)
        except Exception:
            # Basic's original transaction keeps its own exact known/unknown
            # fate. Other brains keep this method's existing recovery path.
            from omni_core.basic_native_factory import basic_brain_cleanup_domain
            if basic_brain_cleanup_domain(brain) is not None:
                self._restore_committed_brain_after_failed_chat(brain,
                    prior_ledger_head=None, turn_id="", input_sha256="")
            else:
                brain_id = brain.brain_id
                storage = brain.storage_path
                previous = self.brains.pop(brain_id, None)
                if previous is not None:
                    previous.close()
                self.brains[brain_id] = AdaptiveBrain.load(
                    storage, expected_brain_id=brain_id
                )
                bind_trusted_backend_brain(self, self.brains[brain_id])
            raise
        if bool(result.get("applied")):
            self.notify(
                "brain-mutated",
                brain_id=brain.brain_id,
                progress=1.0,
                message="A confirmed tool outcome trained the neural route head.",
                data={"eventId": str(params.get("eventId", "")), **result},
            )
        return {
            "brainId": brain.brain_id,
            "routeLearning": result,
            "metrics": brain.metrics(),
        }

    def chat_receipt(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        """Read one atomically committed turn without loading neural tensors."""

        del request_id
        brain_id = self._brain_id(params)
        turn_id = AdaptiveBrain._validated_chat_turn_id(
            str(params.get("turnId", ""))
        )
        if not turn_id:
            raise RpcFault(-32602, "params.turnId is required")
        input_sha256 = str(params.get("inputSha256", ""))
        if not AdaptiveBrain._sha256_identifier(input_sha256):
            raise RpcFault(-32602, "params.inputSha256 is invalid")
        minimum_inference = params.get("minimumInferenceCount", 0)
        if (
            isinstance(minimum_inference, bool)
            or not isinstance(minimum_inference, int)
            or minimum_inference < 0
        ):
            raise RpcFault(
                -32602, "params.minimumInferenceCount is invalid"
            )
        metadata_path = self._storage(params, brain_id) / "engine" / "brain.json"
        try:
            if metadata_path.stat().st_size > 32 * 1024 * 1024:
                raise ValueError("engine metadata exceeds receipt query bound")
            metadata = json.loads(metadata_path.read_text("utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
            raise RpcFault(
                -32004, "committed chat state is unavailable"
            ) from error
        if (
            not isinstance(metadata, dict)
            or str(metadata.get("brain_id", "")) != brain_id
        ):
            raise RpcFault(-32004, "committed chat state identity is invalid")
        messages = metadata.get("messages", [])
        traces = metadata.get("traces", [])
        counters = metadata.get("counters", {})
        if (
            not isinstance(messages, list)
            or not isinstance(traces, list)
            or not isinstance(counters, dict)
        ):
            raise RpcFault(-32004, "committed chat state is invalid")
        inference_count = counters.get("inference_count", 0)
        plasticity_events = counters.get("plasticity_events", 0)
        consolidation_cycles = counters.get("consolidation_cycles", 0)
        if (
            isinstance(inference_count, bool)
            or not isinstance(inference_count, int)
            or inference_count < 0
            or isinstance(plasticity_events, bool)
            or not isinstance(plasticity_events, int)
            or plasticity_events < 0
            or isinstance(consolidation_cycles, bool)
            or not isinstance(consolidation_cycles, int)
            or consolidation_cycles < 0
        ):
            raise RpcFault(-32004, "committed chat counters are invalid")
        try:
            receipts = AdaptiveBrain._validated_completed_chat_turns(
                metadata.get("completed_chat_turns")
            )
        except ValueError as error:
            raise RpcFault(
                -32004, "committed chat receipts are invalid"
            ) from error
        receipt = next(
            (
                value
                for value in reversed(receipts)
                if value.get("turnId") == turn_id
                and value.get("inputSha256") == input_sha256
            ),
            None,
        )
        legacy_matched = False
        if receipt is not None:
            if (
                int(receipt["inferenceCount"]) != minimum_inference + 1
                or int(receipt["inferenceCount"]) != inference_count
            ):
                return self._missing_chat_receipt(
                    brain_id, turn_id, input_sha256, inference_count
                )
            human_id = str(receipt["humanMessageId"])
            brain_message_id = str(receipt["brainMessageId"])
            trace_id = str(receipt["traceId"])
            committed_inference = int(receipt["inferenceCount"])
            parameter_checksum = str(receipt["parameterChecksumAfter"])
        else:
            # One-way reconciliation for a turn committed just before this
            # receipt format shipped. Accept only the latest atomic pair and
            # exactly one inference beyond the caller's pre-turn baseline.
            # Once any receipt exists, never reinterpret a current-format
            # commit under another caller-provided turn id.
            if (
                receipts
                or inference_count != minimum_inference + 1
                or len(messages) < 2
            ):
                return self._missing_chat_receipt(
                    brain_id, turn_id, input_sha256, inference_count
                )
            human_candidate = messages[-2]
            brain_candidate = messages[-1]
            trace_candidate = traces[-1] if traces else None
            if (
                not isinstance(human_candidate, dict)
                or not isinstance(brain_candidate, dict)
                or not isinstance(trace_candidate, dict)
                or human_candidate.get("role") != "human"
                or brain_candidate.get("role") != "brain"
                or hashlib.sha256(
                    str(human_candidate.get("content", "")).encode("utf-8")
                ).hexdigest()
                != input_sha256
                or trace_candidate.get("input_sha256") != input_sha256
                or str(trace_candidate.get("created_at", ""))
                != str(brain_candidate.get("created_at", ""))
                or "turn_id" in human_candidate
                or "turn_id" in brain_candidate
                or "turn_id" in trace_candidate
            ):
                return self._missing_chat_receipt(
                    brain_id, turn_id, input_sha256, inference_count
                )
            human_id = str(human_candidate.get("id", ""))
            brain_message_id = str(brain_candidate.get("id", ""))
            trace_id = str(trace_candidate.get("id", ""))
            parameter_checksum = str(
                trace_candidate.get("parameter_checksum_after", "")
            )
            committed_inference = inference_count
            legacy_matched = True

        human_message = next(
            (
                value
                for value in messages
                if isinstance(value, dict) and value.get("id") == human_id
            ),
            None,
        )
        brain_message = next(
            (
                value
                for value in messages
                if isinstance(value, dict)
                and value.get("id") == brain_message_id
            ),
            None,
        )
        trace = next(
            (
                value
                for value in traces
                if isinstance(value, dict) and value.get("id") == trace_id
            ),
            None,
        )
        if receipt is not None and (
            human_message is None or brain_message is None or trace is None
        ):
            ledger = NeuralConversationLedger(
                metadata_path.parent / "conversation.sqlite3",
                brain_id,
            )
            try:
                human_message = ledger.payload_by_id("message", human_id)
                brain_message = ledger.payload_by_id(
                    "message", brain_message_id
                )
                trace = ledger.payload_by_id("trace", trace_id)
            finally:
                ledger.close()
        if (
            not isinstance(human_message, dict)
            or not isinstance(brain_message, dict)
            or not isinstance(trace, dict)
            or human_message.get("role") != "human"
            or brain_message.get("role") != "brain"
            or not human_id
            or not brain_message_id
            or not trace_id
            or not AdaptiveBrain._sha256_identifier(parameter_checksum)
            or trace.get("parameter_checksum_after") != parameter_checksum
            or hashlib.sha256(
                str(human_message.get("content", "")).encode("utf-8")
            ).hexdigest()
            != input_sha256
        ):
            raise RpcFault(-32004, "committed chat receipt references invalid state")
        if not legacy_matched and (
            human_message.get("turn_id") != turn_id
            or brain_message.get("turn_id") != turn_id
            or trace.get("turn_id") != turn_id
        ):
            raise RpcFault(-32004, "committed chat turn binding is invalid")
        from omni_core.chat_steering import validate_no_reply_turn
        try:
            no_reply = validate_no_reply_turn(human_message, brain_message, trace, receipt or {})
            from omni_core.chat_self_wait import validate_self_wait_turn
            validate_self_wait_turn(brain_message, trace, receipt or {})
        except ValueError as error:
            raise RpcFault(-32004, "committed no-reply evidence is invalid") from error

        def external_message(
            value: Dict[str, Any], *, trace_value: str = ""
        ) -> Dict[str, Any]:
            created_at = str(
                value.get("created_at", value.get("createdAt", ""))
            )
            result = {
                "id": str(value.get("id", "")),
                "role": str(value.get("role", "")),
                "content": str(value.get("content", "")),
                "createdAt": created_at,
            }
            runtime = value.get("runtime")
            if isinstance(runtime, str) and runtime:
                result["runtime"] = runtime
            if trace_value:
                result["traceId"] = trace_value
            epoch = value.get("attention_epoch", value.get("attentionEpoch"))
            if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0:
                result["attentionEpoch"] = epoch
            if value.get("generation_end") is not None:
                result["generation_end"] = value["generation_end"]
            if value.get("self_wait_id") is not None:
                result["self_wait_id"] = value["self_wait_id"]
            return result

        substrate = metadata.get("substrate", {})
        substrate_persistence = (
            substrate.get("persistence", {})
            if isinstance(substrate, dict)
            else {}
        )
        mutable_state = metadata.get("mutable_state", {})
        return {
            "format": "omni-chat-turn-receipt-query",
            "formatVersion": 1,
            "brainId": brain_id,
            "turnId": turn_id,
            "committed": True,
            "turnCommitted": True,
            "legacyMatched": legacy_matched,
            "inputSha256": input_sha256,
            "humanMessage": external_message(human_message),
            "brainMessage": external_message(
                brain_message, trace_value=trace_id
            ),
            "trace": dict(trace),
            "inferenceCount": committed_inference,
            "plasticityEvents": int(plasticity_events),
            "consolidationCycles": int(consolidation_cycles),
            "parameterChecksumAfter": parameter_checksum,
            "engineUpdatedAt": str(metadata.get("updated_at", "")),
            "substrateGeneration": str(
                substrate_persistence.get("activeGeneration", "")
            ),
            "mutableStateGeneration": str(
                mutable_state.get("activeGeneration", "")
                if isinstance(mutable_state, dict)
                else ""
            ),
            "idempotentCompletion": True,
            "noReply": no_reply,
            **({"selfWaitId": receipt["selfWaitId"]} if receipt is not None and "selfWaitId" in receipt else {}),
            **({"generationEnd": receipt["generationEnd"]}
               if receipt is not None and "generationEnd" in receipt else {}),
        }

    @staticmethod
    def _missing_chat_receipt(
        brain_id: str,
        turn_id: str,
        input_sha256: str,
        inference_count: int,
    ) -> Dict[str, Any]:
        return {
            "format": "omni-chat-turn-receipt-query",
            "formatVersion": 1,
            "brainId": brain_id,
            "turnId": turn_id,
            "committed": False,
            "turnCommitted": False,
            "inputSha256": input_sha256,
            "inferenceCount": max(0, int(inference_count)),
        }

    def train(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        texts = params.get("texts")
        if texts is None and isinstance(params.get("text"), str):
            texts = [params["text"]]
        if texts is not None and not (
            isinstance(texts, list)
            and all(isinstance(value, str) for value in texts)
        ):
            raise RpcFault(-32602, "params.texts must be a string array")
        source_ids = params.get("sourceIds")
        if source_ids is not None and not (
            isinstance(source_ids, list)
            and all(isinstance(value, str) for value in source_ids)
        ):
            raise RpcFault(-32602, "params.sourceIds must be a string array")
        if not any(
            isinstance(value, str) and value.replace("\x00", "").strip()
            for value in (texts or [])
        ) and not any(
            isinstance(value, str) and value.strip()
            for value in (source_ids or [])
        ):
            raise RpcFault(
                -32602,
                "training requires non-empty text or explicit retained sourceIds",
            )
        brain, job_id, progress = self._job(params, request_id, "training")
        with self._outer_learning_scope(brain, params, request_id, "slow-training"):
            result = native_activity_call(brain, brain.train,
                texts=texts,
                epochs=int(params.get("epochs", params.get("steps", 1))),
                learning_rate=(
                    _number(params.get("learningRate"))
                    if params.get("learningRate") is not None
                    else None
                ),
                source_ids=source_ids,
                progress=progress,
            )
        self._job_complete(brain, job_id, "training", result)
        return result

    def conversation_page(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        before_value = params.get("beforeSequence")
        before = None if before_value is None else int(before_value)
        limit = max(1, min(1000, int(params.get("limit", 100))))
        if before is not None and before < 1:
            raise RpcFault(-32602, "conversation cursor is invalid")
        kinds_value = params.get("kinds", ["message", "action", "trace"])
        if not isinstance(kinds_value, list) or any(
            item not in {"message", "action", "trace"}
            for item in kinds_value
        ):
            raise RpcFault(-32602, "conversation kinds are invalid")
        entries = brain.conversation.page(
            before_sequence=before,
            limit=limit,
            kinds=tuple(str(item) for item in kinds_value),
        )
        summary = brain.conversation.summary()
        first = entries[0]["sequence"] if entries else None
        return {
            "brainId": brain.brain_id,
            "entries": entries,
            "summary": summary,
            "hasOlder": bool(first is not None and first > 1),
            **(
                {"nextBeforeSequence": int(first)}
                if first is not None and first > 1
                else {}
            ),
        }

    def ingest(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        transaction_key = params.get("transactionKey", params.get("idempotencyKey", ""))
        if not isinstance(transaction_key, str) or (
            transaction_key and not re.fullmatch(r"[a-f0-9]{64}", transaction_key)
        ):
            raise RpcFault(-32602, "ingestion transaction key must be a lowercase sha256")
        if (
            params.get("transactionKey") is not None
            and params.get("idempotencyKey") is not None
            and params["transactionKey"] != params["idempotencyKey"]
        ):
            raise RpcFault(-32602, "ingestion idempotency keys disagree")
        brain, job_id, progress = self._job(params, request_id, "ingestion")
        try:
            from omni_core.training_whole_operation import training_job
            # This actual app submission captures only an explicitly armed
            # current owner review. A saved job manifest cannot rearm it on
            # resume/restart, and an unarmed job remains ordinary by default.
            with self._outer_learning_scope(brain, params, request_id, "dataset-ingestion"), \
                    training_job(brain, job_id, params):
                result = native_activity_call(brain, brain.ingest,
                    path=str(params["path"]) if params.get("path") else None,
                    text=(
                        str(params["text"])
                        if params.get("text") is not None
                        else None
                    ),
                    name=str(params.get("name", "")),
                    kind=str(params.get("kind", "")),
                    policy=str(params.get("policy", "encode")),
                    expected_hash=str(
                        params.get(
                            "contentHash", params.get("expectedSha256", "")
                        )
                    ),
                    committed_sqlite_snapshot=bool(
                        params.get("committedSqliteSnapshot", False)
                    ),
                    allow_replay=bool(params.get("allowReplay", False)),
                    epoch=int(params.get("epoch", 0)),
                    transaction_key=transaction_key,
                    progress=progress,
                )
        except Exception as error:
            # Ingestion mutates fast weights and assemblies as records stream,
            # but the durable cursor is committed only after the whole worker
            # call succeeds. Drop that in-memory object and reload the last
            # atomic checkpoint so retrying the same manifest record cannot
            # inherit a partial application.
            recovered_error: Exception = error
            if (
                not isinstance(
                    error,
                    (NeuralStateResourcePause, DatasetResourcePause),
                )
                and is_allocator_oom_error(error)
            ):
                brain._allocator_oom_count += 1
                brain._release_training_allocator_cache()
                recovered_error = brain._allocator_resource_pause(
                    error,
                    stage="ingestion",
                )
            brain_id = brain.brain_id
            storage = brain.storage_path
            previous = self.brains.pop(brain_id, None)
            if previous is not None:
                previous.close()
            restored = AdaptiveBrain.load(
                storage, expected_brain_id=brain_id
            )
            self.brains[brain_id] = restored
            bind_trusted_backend_brain(self, restored)
            resource_status: Optional[Dict[str, Any]] = None
            if isinstance(
                recovered_error,
                (NeuralStateResourcePause, DatasetResourcePause),
            ):
                resource_status = dict(recovered_error.status)
                resource_status.setdefault("recoverable", True)
                if resource_status.get("rccAllocationLocked") is True:
                    # The atomic dataset suffix is restored above, but the
                    # operational allocation lock belongs to that SAME held
                    # request and must survive replacement of its RAM host.
                    allocation = getattr(restored, "_check_developmental_allocation", None)
                    if callable(allocation):
                        allocation(operation="ingestion-recovery", resource_status=resource_status, raise_pause=False)
            runtime_downgrade: Optional[Dict[str, int]] = None
            if resource_status is not None and bool(
                resource_status.get("allocatorOutOfMemory", False)
            ):
                runtime_downgrade = restored.apply_allocator_oom_downgrade(
                    resource_status
                )
            active_checkpoints = [
                {
                    "transactionId": str(value.get("transactionId", "")),
                    "contentHash": str(value.get("contentHash", "")),
                    "epoch": int(value.get("epoch", 0)),
                    "policy": str(value.get("policy", "")),
                    "committedRecords": int(value.get("committedRecords", 0)),
                    "visitedRecords": int(value.get("visitedRecords", 0)),
                    "commitSequence": int(value.get("commitSequence", 0)),
                }
                for value in restored.ingestion_checkpoints.values()
            ]
            restored.events.append(
                "ingestion-rollback",
                {
                    "jobId": job_id,
                    "reason": (
                        "allocator pause; uncommitted record batch discarded"
                        if resource_status is not None
                        and bool(resource_status.get("allocatorOutOfMemory", False))
                        else "uncommitted record batch discarded"
                    ),
                    "activeCheckpoints": active_checkpoints,
                    "uncommittedLearningRepresentedAsCommitted": False,
                    "resourcePause": resource_status,
                    "runtimeDowngrade": runtime_downgrade,
                },
                job_id=job_id or None,
            )
            self.notify(
                "ingestion-rolled-back",
                brain_id=brain_id,
                job_id=job_id,
                progress=0.0,
                message=(
                    "Training paused and the last atomic checkpoint was restored; "
                    "resume will retry only the uncommitted dataset suffix."
                    if resource_status is not None
                    else "Partial ingestion was discarded; the last atomic "
                    "checkpoint was restored."
                ),
                data=(
                    {
                        "resourcePause": resource_status,
                        "runtimeDowngrade": runtime_downgrade,
                        "activeCheckpoints": active_checkpoints,
                    }
                    if resource_status is not None
                    else None
                ),
            )
            if resource_status is not None:
                if job_id:
                    restored.events.append(
                        "job-paused",
                        {
                            "kind": "ingestion",
                            "resourcePause": resource_status,
                            "runtimeDowngrade": runtime_downgrade,
                        },
                        job_id=job_id,
                    )
                raise RpcFault(
                    -32020,
                    str(recovered_error),
                    {
                        "recoverable": True,
                        "resourcePause": resource_status,
                        "runtimeDowngrade": runtime_downgrade,
                        "activeCheckpoints": active_checkpoints,
                    },
                ) from error
            raise
        self._job_complete(brain, job_id, "ingestion", result)
        return result

    @staticmethod
    def _observation_session_payload(
        session: LiveObservationSessionState,
    ) -> Dict[str, Any]:
        return {
            "id": session.session_id,
            "brainId": session.brain_id,
            "modalities": list(session.modalities),
            "permission": copy.deepcopy(session.permission),
            "retention": session.retention,
            "capabilities": dict(session.capabilities),
            "packetsAccepted": int(session.packets_accepted),
            "bytesAccepted": int(session.bytes_accepted),
            "lastSequence": int(session.last_sequence),
            "maxPacketBytes": int(session.max_packet_bytes),
            "createdAt": session.created_at,
            "rawPacketsStored": False,
            "datasetCoverageCommitted": False,
        }

    def start_observation(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        session_id = str(params.get("sessionId", "")).strip()
        if not session_id or len(session_id) > 128 or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
            for character in session_id
        ):
            raise RpcFault(-32602, "params.sessionId is invalid")
        raw_modalities = params.get("modalities")
        if (
            not isinstance(raw_modalities, list)
            or not raw_modalities
            or len(raw_modalities) > 3
        ):
            raise RpcFault(-32602, "params.modalities must be a non-empty array")
        modalities = tuple(str(value).strip().lower() for value in raw_modalities)
        if len(set(modalities)) != len(modalities) or any(
            value not in {"image", "audio", "video"} for value in modalities
        ):
            raise RpcFault(-32602, "params.modalities contains an invalid value")
        permission = params.get("permission")
        if not isinstance(permission, dict):
            raise RpcFault(-32602, "params.permission is required")
        source = str(permission.get("source", "")).strip().lower()
        granted_at = str(permission.get("grantedAt", "")).strip()
        device_hash = str(permission.get("deviceIdHash", "")).strip().lower()
        if (
            permission.get("granted") is not True
            or permission.get("scope") != "session"
            or source not in {"camera", "microphone", "screen", "mixed"}
            or not granted_at
            or len(granted_at) > 64
            or (device_hash and (
                len(device_hash) != 64
                or any(character not in "0123456789abcdef" for character in device_hash)
            ))
        ):
            raise RpcFault(-32602, "params.permission is invalid")
        permitted_modalities = {
            "camera": {"image", "video"},
            "microphone": {"audio"},
            "screen": {"image", "video"},
            "mixed": {"image", "audio", "video"},
        }[source]
        if set(modalities).difference(permitted_modalities):
            raise RpcFault(
                -32602,
                "capture permission source does not cover every requested modality",
            )
        retention = str(params.get("retention", "neural")).strip().lower()
        if retention not in {"working", "neural"}:
            raise RpcFault(-32602, "params.retention must be working or neural")
        max_packet_bytes = params.get("maxPacketBytes")
        if (
            isinstance(max_packet_bytes, bool)
            or not isinstance(max_packet_bytes, int)
            or max_packet_bytes < 1
        ):
            raise RpcFault(
                -32602,
                "params.maxPacketBytes must be a positive resource-derived integer",
            )
        available_memory = _available_memory_bytes()
        worker_resource_bound = (
            max(1, available_memory // 12)
            if available_memory is not None
            else max_packet_bytes
        )
        if max_packet_bytes > worker_resource_bound:
            raise RpcFault(
                -32020,
                "live observation packet envelope exceeds current worker resources",
                {
                    "recoverable": True,
                    "requestedPacketBytes": max_packet_bytes,
                    "resourceDerivedPacketBytes": worker_resource_bound,
                },
            )
        try:
            tool_schemas = AdaptiveBrain._normalize_tool_schemas(
                params.get("toolSchemas", [])
            )
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error
        readiness = self._trained_modality_capabilities(brain)
        capabilities = {
            "imageNeural": readiness["imageNeural"],
            "audioNeural": readiness["audioNeural"],
            "videoNeural": readiness["videoNeural"],
        }
        unavailable = [
            modality
            for modality in modalities
            if not capabilities[modality + "Neural"]
        ]
        if unavailable:
            raise RpcFault(
                -32021,
                "live neural path is not trained for: %s" % ", ".join(unavailable),
                {"capabilities": capabilities, "unavailableModalities": unavailable},
            )
        max_in_flight = params.get("maxInFlight", 1)
        capture = params.get("capture", {})
        capture_revision = capture.get("revision", 0) if isinstance(capture, dict) else None
        if type(max_in_flight) is not int or max_in_flight < 1 or type(capture_revision) is not int or capture_revision < 0:
            raise RpcFault(-32602, "invalid capture revision or transport capacity")
        session = LiveObservationSessionState(
            session_id=session_id,
            brain_id=brain.brain_id,
            modalities=modalities,
            permission={
                "source": source,
                "granted": True,
                "scope": "session",
                "grantedAt": granted_at,
                **({"deviceIdHash": device_hash} if device_hash else {}),
            },
            retention=retention,
            tool_schemas=[dict(value) for value in tool_schemas],
            capabilities=capabilities,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            max_packet_bytes=max_packet_bytes,
            max_in_flight=max_in_flight,
            capture_revision=capture_revision,
        )
        with self._observation_lock:
            if session_id in self._observation_sessions:
                raise RpcFault(-32602, "observation session already exists")
            self._observation_sessions[session_id] = session
        return self._observation_session_payload(session)

    def _decode_observation_packet(self, session, params):
        session_id = session.session_id
        modality = str(params.get("modality", "")).strip().lower()
        if modality not in session.modalities:
            raise RpcFault(-32602, "packet modality is not enabled for this session")
        sequence = params.get("sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise RpcFault(-32602, "packet sequence must be a non-negative integer")
        timestamp_ms = _number(params.get("timestampMs"))
        if timestamp_ms < 0:
            raise RpcFault(-32602, "packet timestampMs must be non-negative")
        mime_type = str(params.get("mimeType", "")).strip().lower()
        encoded = params.get("dataBase64")
        if not isinstance(encoded, str):
            raise RpcFault(-32602, "packet dataBase64 must be a string")
        maximum_encoded = ((session.max_packet_bytes + 2) // 3) * 4
        if len(encoded) > maximum_encoded:
            raise RpcFault(
                -32602,
                "live packet exceeds the %d-byte maximum"
                % session.max_packet_bytes,
            )
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError, TypeError) as error:
            raise RpcFault(-32602, "packet dataBase64 is invalid") from error
        if not payload or len(payload) > session.max_packet_bytes:
            raise RpcFault(
                -32602,
                "live packet must contain 1 to %d bytes"
                % session.max_packet_bytes,
            )
        settings = params.get("settings", {})
        if not isinstance(settings, dict):
            raise RpcFault(-32602, "packet settings must be an object")
        with self._observation_lock:
            current = self._observation_sessions.get(session_id)
            if current is None or current is not session or current.retired.is_set():
                raise RpcFault(-32004, "live observation session was stopped")
            if (params.get("brainId") != session.brain_id or
                    params.get("captureRevision") != session.capture_revision or
                    params.get("permissionSha256") != capture_permission_hash(session.permission)):
                raise RpcFault(-32602, "live capture owner, revision or permission changed")
            if sequence <= current.last_sequence:
                raise RpcFault(-32602, "packet sequence must increase monotonically")
            if timestamp_ms < current.last_timestamp_ms:
                raise RpcFault(-32602, "packet timestamp must not move backwards")
        return modality, mime_type, payload, settings, sequence, timestamp_ms

    def observe_packet(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        session_id = str(params.get("sessionId", "")).strip()
        with self._observation_lock:
            session = self._observation_sessions.get(session_id)
        if session is None or session.retired.is_set():
            raise RpcFault(-32004, "live observation session was not found")
        modality, mime_type, payload, settings, sequence, timestamp_ms = self._decode_observation_packet(session, params)
        if params.get("packetSha256") is not None and hashlib.sha256(payload).hexdigest() != params["packetSha256"]:
            raise RpcFault(-32602, "live capture byte checksum changed")
        brain = self._get({"brainId": session.brain_id, "storagePath": params.get("storagePath")})
        try:
            observation = native_activity_call(brain, brain.observe_live_packet,
                modality=modality,
                mime_type=mime_type,
                payload=payload,
                session_id=session_id,
                sequence=sequence,
                timestamp_ms=timestamp_ms,
                retention=session.retention,
                settings=settings,
                permission_source=str(session.permission["source"]),
                episode_assembly_id=session.episode_assembly_id,
                cancelled=session.retired.is_set,
            )
            if session.retention == "neural":
                session.episode_assembly_id = str(observation.get("assemblyId") or "")
                from omni_core.basic_learning import basic_domain_for_brain
                if basic_domain_for_brain(brain) is None:
                    native_activity_call(brain, brain.save)
            organic = {"ran": False, "actions": []}
        except Exception as error:
            if getattr(brain, "_native_execution_restore_required", False):
                # Exact placement restoration failed, not ordinary Stop or
                # transient pressure. Preserve the current learned owner and
                # uncommitted packet; never silently close/reload it here.
                raise RpcFault(-32020, "native observation is paused until explicit Unload after failed owner restoration",
                    {"resourcePause": {"paused": True, "recoverable": True, "reloadRequired": True,
                        "nativeOwnerRestoreFailed": True, "packetCommitted": False,
                        "datasetCoverageCommitted": False, "workerRestarted": False,
                        "failureStage": "live-%s-observation" % modality}}) from error
            if is_allocator_oom_error(error):
                brain._allocator_oom_count += 1
                brain._release_training_allocator_cache()
            brain_id = brain.brain_id
            storage = brain.storage_path
            previous = self.brains.pop(brain_id, None)
            if previous is not None:
                previous.close()
            self.brains[brain_id] = AdaptiveBrain.load(
                storage, expected_brain_id=brain_id
            )
            bind_trusted_backend_brain(self, self.brains[brain_id])
            if is_allocator_oom_error(error):
                status = self.brains[brain_id].resource_policy.status()
                status.update(
                    {
                        "recoverable": True,
                        "allocatorOutOfMemory": True,
                        "failureStage": "live-%s-observation" % modality,
                        "packetCommitted": False,
                        "datasetCoverageCommitted": False,
                    }
                )
                raise RpcFault(
                    -32020,
                    "live neural observation paused after allocator exhaustion",
                    {"resourcePause": status},
                ) from error
            raise
        with self._observation_lock:
            current = self._observation_sessions.get(session_id)
            if current is None:
                raise RpcFault(-32004, "live observation session was stopped")
            current.last_sequence = sequence
            current.last_timestamp_ms = timestamp_ms
            current.packets_accepted += 1
            current.bytes_accepted += len(payload)
            session_payload = self._observation_session_payload(current)
        return {
            "session": session_payload,
            "observation": observation,
            "actions": list(organic.get("actions", [])),
            "trace": organic.get("trace"),
        }

    def _finish_observation(
        self, params: Dict[str, Any], *, cancelled: bool
    ) -> Dict[str, Any]:
        session_id = str(params.get("sessionId", "")).strip()
        with self._observation_lock:
            session = self._observation_sessions.pop(session_id, None)
        if session is None:
            raise RpcFault(-32004, "live observation session was not found")
        payload = self._observation_session_payload(session)
        payload["state"] = "cancelled" if cancelled else "stopped"
        payload["rawPacketsStored"] = False
        brain = self.brains.get(session.brain_id)
        if brain is not None:
            session.retired.set()
            for slot in ("_ultra_live_video_windows", "_live_video_windows"):
                live_video = getattr(brain, slot, None)
                if live_video is not None: live_video.close_session(session_id)
        return payload

    def stop_observation(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        if params.get("retireOnly") is True:
            with self._observation_lock:
                session = self._observation_sessions.get(params.get("sessionId"))
                if session is None or session.brain_id != params.get("brainId"):
                    raise RpcFault(-32004, "capture retirement has no matching session")
                session.retired.set()
                return {**self._observation_session_payload(session), "state": "stopping"}
        return self._finish_observation(params, cancelled=False)

    def cancel_observation(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        if params.get("retireOnly") is True:
            return self.stop_observation(params, None)
        return self._finish_observation(params, cancelled=True)

    def resolve_observation_control(
        self, params: Dict[str, Any], request_id: Optional[str], *, persist=True
    ) -> Dict[str, Any]:
        del request_id
        session_id = str(params.get("sessionId", "")).strip()
        with self._observation_lock:
            session = self._observation_sessions.get(session_id)
        if session is None:
            raise RpcFault(-32004, "live observation session was not found")
        brain = self._get(params)
        if session.brain_id != brain.brain_id:
            raise RpcFault(-32602, "live observation control brain does not match")
        control = params.get("control")
        if not isinstance(control, dict):
            raise RpcFault(-32602, "params.control is required")
        try:
            actual = control.get("actual")
            if control.get("state") in {"applied", "reverted"} and isinstance(actual, dict):
                revision = actual.get("revision")
                if type(revision) is not int or revision != session.capture_revision + 1:
                    raise ValueError("live capture control revision does not follow the registered session")
            result = brain.record_live_observation_control(session_id=session_id, control=control)
            if control.get("state") in {"applied", "reverted"} and isinstance(actual, dict):
                with self._observation_lock:
                    session.capture_revision = revision
            if persist: native_activity_call(brain, brain.save)
            return result
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def generate_neural_speech(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        text, speech_id = params.get("text"), params.get("speechRequestId")
        if not isinstance(text, str) or not text.strip() or "\x00" in text or \
                not isinstance(speech_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", speech_id):
            raise RpcFault(-32602, "invalid same-brain speech waveform request")
        rate = _number(params.get("rate", 1.0))
        if rate <= 0:
            raise RpcFault(-32602, "speech presentation rate must be positive")
        try:
            require_parser_resources("speech text-to-idea conditioning", ram_bytes=len(text) * 64 + 131072)
        except DatasetResourcePause as error:
            raise RpcFault(-32020, "speech waveform generation paused at physical text allocation admission", {"resourcePause": error.status}) from error
        words = max(1, len(text.split()))
        result = self.generate_modality({**params, "modality": "audio", "prompt": text,
            "inputPath": "", "settings": {"outputMode": "auto", "sampleRate": 16000,
                "durationMs": max(250.0, words * 1000.0 / 3.0)}}, request_id)
        result["speech"] = {"requestId": speech_id, "source": "same-brain-audio-region",
            "textSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "textConditioned": True, "sameBrain": True, "externalModelUsed": False,
            "intelligibilityVerified": False,
            "pairedExamples": int(result.get("speechPairedExamples", 0)),
            "trainingState": "needs-speech-training" if not result.get("speechPairedExamples", 0) else "speech-quality-unverified"}
        return result

    def authorize_spontaneous_output(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        brain_id, job_id = params.get("brainId"), params.get("jobId")
        brain = self.brains.get(brain_id)
        if brain is None:
            raise RpcFault(-32602, "spontaneous output authorization requires an explicitly loaded native owner")
        try:
            brain.resource_policy.require_disk(65536, "spontaneous output scratch ownership")
            return self._spontaneous_output_leases.authorize(brain.engine_path, brain_id, job_id, params.get("origin") if isinstance(params.get("origin"), dict) else {})
        except (ValueError, OSError) as error:
            raise RpcFault(-32602, str(error)) from error

    def discard_spontaneous_output(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        try:
            return self._spontaneous_output_leases.discard(str(params.get("brainId", "")), str(params.get("jobId", "")), str(params.get("leaseId", "")))
        except (ValueError, OSError) as error:
            raise RpcFault(-32602, str(error)) from error

    def continue_inherited_imagination(self, params, request_id=None):
        # This method is intentionally absent from BOTH control whitelists and
        # the generic _get/prepare dispatch set. Only the SAME loaded owner's
        # real original cue/current rollback may execute; no Load is possible.
        from omni_core.ultra_inherited_imagination_deferred import continue_deferred_imagination
        from omni_core.ultra_inherited_imagination_files import validate_continuation_request
        from omni_core.ultra_complete_commit import UltraCompletePublicationPending
        from omni_core.idle_speech import IdleSpeechConflictError
        try:
            validate_continuation_request(params)
            return continue_deferred_imagination(self, params, request_id)
        except IdleSpeechConflictError as error:
            raise RpcFault(-32021, str(error), error.data) from error
        except (ValueError, TypeError) as error:
            raise RpcFault(-32602, str(error)) from error
        except NeuralStateResourcePause as error:
            raise RpcFault(-32020, str(error), {"resourcePause": error.status}) from error
        except UltraCompletePublicationPending as error:
            raise RpcFault(-32020, str(error), {"resourcePause": {"paused": True, "recoverable": True,
                "nativeImaginationPending": True, "completeAcknowledgementUnresolved": True}}) from error

    def acknowledge_inherited_imagination(self, params, request_id=None):
        del request_id
        from omni_core.ultra_inherited_imagination_job import acknowledge_native_imagination, prune_native_imagination_receipts
        try:
            result = acknowledge_native_imagination(self, params)
            root = self.brains.get(params["brainId"])
            if root is not None:
                target = params["delivery"]
                prune_native_imagination_receipts(self, root,
                    excluding=(target["brainId"], target["jobId"], target["resultSha256"]))
            return result
        except (ValueError, TypeError) as error: raise RpcFault(-32602, str(error)) from error

    def prepare_inherited_imagination_discard(self, params, request_id=None):
        # Normal SAME-loaded serial DATA only; never whitelisted for control,
        # generic _get/Load, model construction or backend extension injection.
        from omni_core.ultra_inherited_imagination_job import prepare_native_imagination_discard
        try: return prepare_native_imagination_discard(self, params, request_id)
        except (ValueError, TypeError) as error: raise RpcFault(-32602, str(error)) from error
        except NeuralStateResourcePause as error: raise RpcFault(-32020, str(error), {"resourcePause": error.status}) from error

    def discard_inherited_imagination_data(self, params, request_id=None):
        from omni_core.ultra_inherited_imagination_job import discard_native_imagination_data
        try: return discard_native_imagination_data(self, params, request_id)
        except (ValueError, TypeError) as error: raise RpcFault(-32602, str(error)) from error
        except NeuralStateResourcePause as error: raise RpcFault(-32020, str(error), {"resourcePause": error.status}) from error

    def generate_modality(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        # Resolve a known inherited action BEFORE _job/_get can load or run
        # the ordinary decoder path. Routing data selects only this refusal;
        # genuine native output is exclusively claimed from its issued file
        # holder through the separate bounded data controls.
        from omni_core.ultra_inherited_imagination_job import native_imagination_route
        native_key = (self._brain_id(params), self._valid_inline_action_id(params.get("neuralActionId")))
        if (native_key in self._native_imagination_jobs
                or native_imagination_route(self, *native_key) is not None):
            raise RpcFault(-32020, "native inherited imagination requires its original retained file-only owner",
                {"resourcePause": {"paused": True, "recoverable": True, "nativeImaginationOwnerRequired": True}})
        brain, job_id, progress = self._job(
            params, request_id, "modality-generation"
        )
        spontaneous_output = None
        if params.get("spontaneousOutputLeaseId") is not None:
            try:
                spontaneous_output = self._spontaneous_output_leases.consume(brain.brain_id, job_id, str(params["spontaneousOutputLeaseId"]))
            except ValueError as error:
                raise RpcFault(-32602, str(error)) from error
        if params.get("inlineClaimRequired") is True and (brain.brain_id, self._valid_inline_action_id(params.get("neuralActionId"))) not in self._inline_generations:
            raise RpcFault(-32602, "owned inline artifact is unavailable; it must not be regenerated")
        try:
            inline_result = self._claim_inline_generation(brain, params, job_id)
        except NeuralStateResourcePause as error:
            raise RpcFault(-32020, "inline artifact snapshot awaits physical resources", {"resourcePause": error.status}) from error
        except ModalityGenerationCancelled as error:
            raise RpcFault(-32800, "job was cancelled", {"modalityCancelled": True, "safeBoundary": True}) from error
        except MediaResourcePause as error:
            demand = error.demand
            status = brain.resource_policy.status(
                estimated_write_bytes=demand.output_bytes,
                estimated_ram_bytes=demand.working_bytes,
            )
            raise RpcFault(
                -32020,
                "modality generation paused at the live resource watermark",
                {
                    "resourcePause": status,
                    "mediaDemand": {
                        "stage": demand.stage,
                        "completedUnits": demand.completed_units,
                        "totalUnits": demand.total_units,
                        "workingBytes": demand.working_bytes,
                        "outputBytes": demand.output_bytes,
                    },
                },
            ) from error
        except Exception as error:
            if not is_allocator_oom_error(error):
                raise
            brain._allocator_oom_count += 1
            brain._release_training_allocator_cache()
            status = brain.resource_policy.status()
            status.update(
                {
                    "recoverable": True,
                    "allocatorOutOfMemory": True,
                    "failureStage": "inline-modality-generation",
                    "artifactCommitted": False,
                    "neuralStateRollbackRequired": False,
                    "retryWithSmallerMediaProfile": True,
                }
            )
            raise RpcFault(
                -32020,
                "modality generation paused after allocator exhaustion",
                {"resourcePause": status},
            ) from error
        if inline_result is not None:
            progress(0.98, "Committing the imagination formed during chat")
            self._job_complete(
                brain,
                job_id,
                "modality-generation",
                inline_result,
            )
            return inline_result
        progress(0.2, "Activating internal idea vectors")
        preview_revision = 0

        def preview(
            generation_progress: float,
            mime_type: str,
            payload: bytes,
            details: Dict[str, Any],
        ) -> None:
            nonlocal preview_revision
            cache_key = hashlib.sha256(
                (job_id or str(request_id or "unbound-preview")).encode("utf-8")
            ).hexdigest()[:32]
            digest, artifact_path = _write_content_addressed_preview(
                brain.engine_path / PREVIEW_CACHE_DIRECTORY / cache_key,
                mime_type,
                payload,
            )
            bounded_progress = 0.2 + 0.75 * max(
                0.0, min(float(generation_progress), 1.0)
            )
            status_label = _preview_status(details)
            preview_value: Dict[str, Any] = {
                **copy.deepcopy(details),
                "schemaVersion": 1,
                "producer": "same-brain-decoder",
                "payloadSha256": digest,
                "artifactPath": str(artifact_path),
                "revision": preview_revision,
                "progress": bounded_progress,
                "statusLabel": status_label,
                "mimeType": mime_type,
            }
            embedded_media = inline_media_data_url(mime_type, payload)
            if embedded_media is not None:
                preview_value["dataUrl"] = embedded_media
            self.notify(
                "modality-preview",
                brain_id=brain.brain_id,
                job_id=job_id,
                sequence=preview_revision,
                progress=bounded_progress,
                message=status_label,
                data={"preview": preview_value},
            )
            preview_revision += 1

        modality = str(params.get("modality", ""))
        try:
            result = native_activity_call(brain, brain.generate_modality,
                modality=modality,
                prompt=str(params.get("prompt", "")),
                concept_ids=params.get("conceptIds"),
                concept_id_view=params.get("conceptIdView"),
                source_turn_id=str(params.get("sourceTurnId", "")),
                input_path=str(params.get("inputPath", "")),
                settings=(
                    params.get("settings")
                    if isinstance(params.get("settings"), dict)
                    else {}
                ),
                seed=(
                    int(params["seed"])
                    if params.get("seed") is not None
                    else None
                ),
                preview_callback=preview,
                cancel_check=lambda: bool(
                    job_id and job_id in self.cancelled_jobs
                ) or self._cooperative_cancel.is_set(),
                owned_output_directory=spontaneous_output,
            )
        except ModalityGenerationCancelled as error:
            raise RpcFault(-32800, "job was cancelled", {"modalityCancelled": True, "safeBoundary": True}) from error
        except MediaResourcePause as error:
            demand = error.demand
            status = brain.resource_policy.status(
                estimated_write_bytes=demand.output_bytes,
                estimated_ram_bytes=demand.working_bytes,
            )
            raise RpcFault(
                -32020,
                "modality generation paused at the live resource watermark",
                {
                    "resourcePause": status,
                    "mediaDemand": {
                        "stage": demand.stage,
                        "completedUnits": demand.completed_units,
                        "totalUnits": demand.total_units,
                        "workingBytes": demand.working_bytes,
                        "outputBytes": demand.output_bytes,
                    },
                },
            ) from error
        except Exception as error:
            if not is_allocator_oom_error(error):
                raise
            brain._allocator_oom_count += 1
            brain._release_training_allocator_cache()
            status = brain.resource_policy.status()
            status.update(
                {
                    "recoverable": True,
                    "allocatorOutOfMemory": True,
                    "failureStage": "%s-generation" % (modality or "modality"),
                    "artifactCommitted": False,
                    "neuralStateRollbackRequired": False,
                    "retryWithSmallerMediaProfile": True,
                }
            )
            raise RpcFault(
                -32020,
                "modality generation paused after allocator exhaustion",
                {"resourcePause": status},
            ) from error
        if params.get("speechRequestId"):
            result["speechPairedExamples"] = max(0, int(brain.modality_training.get("audio_speech_pairs", 0)))
        self._job_complete(brain, job_id, "modality-generation", result)
        return result

    def weight_inspect(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.weight_space import inspect_weights
        brain = self._get(params, allow_load=False)
        try:
            return inspect_weights(brain, target=params.get("target"), component=params.get("component", "weight"),
                offset=params.get("offset", 0), count=params.get("count", 128),
                base_parameter_checksum=params.get("baseParameterChecksum"),
                cancelled=self._request_cancel_check(request_id))
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def weight_program(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.weight_programming import native_weight_program_step
        brain = self._get(params, allow_load=False)
        try:
            return native_weight_program_step(brain, {key: value for key, value in params.items() if key != "storagePath"},
                cancelled=self._request_cancel_check(request_id))
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error
        except InterruptedError as error:
            raise RpcFault(-32800, str(error)) from error

    def weight_unlearning_count_tokens(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.unlearning_sources import count_removed_tokens
        brain = self._get(params, allow_load=False)
        try:
            return count_removed_tokens(brain, {key: value for key, value in params.items() if key != "storagePath"},
                cancelled=self._request_cancel_check(request_id))
        except (ValueError, InterruptedError) as error:
            raise RpcFault(-32800 if isinstance(error, InterruptedError) else -32602, str(error)) from error

    def weight_unlearning_sources(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.unlearning_sources import native_source_page
        brain = self._get(params, allow_load=False)
        try:
            return native_source_page(brain, {key: value for key, value in params.items() if key != "storagePath"},
                cancelled=self._request_cancel_check(request_id))
        except (ValueError, InterruptedError) as error:
            raise RpcFault(-32800 if isinstance(error, InterruptedError) else -32602, str(error)) from error

    def weight_unlearning_prepare_sources(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.unlearning_sources import prepare_native_source_cleanup
        brain = self._get(params, allow_load=False)
        try:
            return prepare_native_source_cleanup(brain, {key: value for key, value in params.items() if key != "storagePath"},
                cancelled=self._request_cancel_check(request_id))
        except (ValueError, InterruptedError) as error:
            raise RpcFault(-32800 if isinstance(error, InterruptedError) else -32602, str(error)) from error

    def weight_unlearning_apply(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.unlearning_sources import apply_native_source_cleanup
        brain = self._get(params, allow_load=False)
        try:
            return apply_native_source_cleanup(brain, {key: value for key, value in params.items() if key != "storagePath"},
                cancelled=self._request_cancel_check(request_id))
        except InterruptedError as error:
            raise RpcFault(-32800, str(error)) from error
        except Exception:
            previous = self.brains.pop(brain.brain_id, None)
            if previous is not None: previous.close()
            raise

    def weight_unlearning_begin(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.unlearning_private import begin_private_operation
        del request_id
        if set(params) - {"brainId", "storagePath", "requestId", "operationId", "fenceSha256"}:
            raise RpcFault(-32602, "private unlearning begin contains unsupported fields")
        brain = self._get(params, allow_load=False)
        return begin_private_operation(self, brain, params.get("operationId"), params.get("fenceSha256"))

    def weight_clear_context(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        from omni_core.weight_programming import clear_weight_program_context, validate_context_clear_request
        brain = self._get(params, allow_load=False)
        brain_id = brain.brain_id
        clean = {key: value for key, value in params.items() if key != "storagePath"}
        try:
            validate_context_clear_request(brain, clean)
        except (ValueError, InterruptedError) as error:
            raise RpcFault(-32800 if isinstance(error, InterruptedError) else -32602, str(error)) from error
        cancelled = self._request_cancel_check(request_id)
        if cancelled():
            raise RpcFault(-32800, "Private native context clear stopped before its boundary")
        # Retained output is user data, not disposable context. Require its
        # existing delivery/discard workflow instead of deleting its files.
        with self._inline_lock:
            if any(record.brain_id == brain_id for record in self._inline_generations.values()) or any(
                    owner == brain_id for owner, _action in self._native_imagination_jobs):
                raise NeuralStateResourcePause("Private context clearing waits for the retained native output owner",
                    {"paused": True, "recoverable": True, "nativeImaginationPending": True})
        self.cancel_native_mcp_for_brain(brain_id, "private-context-cleared")
        with self._observation_lock:
            for session_id, session in list(self._observation_sessions.items()):
                if session.brain_id == brain_id:
                    self._observation_sessions.pop(session_id, None)
        try:
            result = clear_weight_program_context(brain, clean, cancelled=cancelled)
        except InterruptedError as error:
            raise RpcFault(-32800, str(error)) from error
        except Exception:
            # Just as Fresh Attention, an ambiguous RAM clear cannot remain
            # current. No implicit reload/retry or data deletion is allowed.
            previous = self.brains.pop(brain_id, None)
            if previous is not None:
                previous.close()
            raise
        self.notify("brain-mutated", brain_id=brain_id, progress=1.0,
            message="Private unlearning attention boundary committed.",
            data={"operationId": result["requestId"], "attentionEpoch": result["freshAttentionEpoch"]})
        return result

    def evolution_propose(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        nap = params.get("nap", False)
        if type(nap) is not bool:
            raise RpcFault(-32602, "params.nap must be boolean")
        practice = params.get("practice", False)
        if type(practice) is not bool:
            raise RpcFault(-32602, "params.practice must be boolean")
        if practice and (nap or params.get("weightPatch") is not None
                or params.get("architectureChange") is not None or params.get("latentReplay", False)
                or params.get("texts") or params.get("text") or params.get("sourceIds")
                or params.get("geometryHoldouts") is not None or params.get("napDevelopment") is not None):
            raise RpcFault(-32602, "Autonomous practice uses isolated task contracts, not source edits, user material, Nap or latent replay")
        if params.get("napDevelopment") is not None and not nap:
            raise RpcFault(-32602, "Nap practice checks require an explicit Nap operation")
        if nap and (params.get("weightPatch") is not None or params.get("architectureChange") is not None
                    or params.get("latentReplay", False)):
            raise RpcFault(-32602, "Nap cannot combine a weight patch, architecture mutation or legacy replay")
        brain, job_id, progress = self._job(
            params, request_id, "neural-evolution-proposal"
        )
        texts = params.get("texts")
        if texts is None and isinstance(params.get("text"), str):
            texts = [params["text"]]
        if texts is not None and not (
            isinstance(texts, list)
            and all(isinstance(value, str) for value in texts)
        ):
            raise RpcFault(-32602, "params.texts must be a string array")
        source_ids = params.get("sourceIds")
        if source_ids is not None and not (
            isinstance(source_ids, list)
            and all(isinstance(value, str) for value in source_ids)
        ):
            raise RpcFault(-32602, "params.sourceIds must be a string array")
        objectives = params.get("objectives")
        if objectives is not None and not (
            isinstance(objectives, list)
            and all(isinstance(value, str) for value in objectives)
        ):
            raise RpcFault(-32602, "params.objectives must be a string array")
        provenance = params.get("provenance")
        if provenance is not None and not isinstance(provenance, dict):
            raise RpcFault(-32602, "params.provenance must be an object")
        architecture = params.get("architectureChange")
        if architecture is not None and not isinstance(architecture, dict):
            raise RpcFault(
                -32602, "params.architectureChange must be an object"
            )
        geometry_holdouts = params.get("geometryHoldouts")
        if geometry_holdouts is not None and not isinstance(geometry_holdouts, dict):
            raise RpcFault(-32602, "params.geometryHoldouts must be a typed object")
        try:
            with self._outer_learning_scope(brain, params, request_id, "evolution-proposal"), \
                    learning_phase(brain, "evolution-proposal"):
                result = NeuralEvolutionManager(brain).propose(
                    texts=texts,
                    source_ids=source_ids,
                    epochs=int(params.get("epochs", params.get("steps", 1))),
                    learning_rate=(
                        _number(params.get("learningRate"))
                        if params.get("learningRate") is not None
                        else None
                    ),
                    latent_replay=bool(params.get("latentReplay", False)),
                    objectives=objectives,
                    provenance=provenance,
                    architecture_change=architecture,
                    weight_patch=params.get("weightPatch"),
                    geometry_holdouts=geometry_holdouts,
                    recursive_parent_candidate_id=params.get("recursiveParentCandidateId"),
                    progress=progress,
                    cancel_check=brain._learning_cancel_check,
                    **({"nap": True, "nap_development": params.get("napDevelopment")} if nap else {}),
                    **({"practice": True} if practice else {}),
                )
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error
        self._job_complete(brain, job_id, "neural-evolution-proposal", result)
        return result

    def evolution_evaluate(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        candidate_id = str(params.get("candidateId", ""))
        if not candidate_id:
            raise RpcFault(-32602, "params.candidateId is required")
        brain = self._get(params)
        try:
            with self._outer_learning_scope(brain, params, request_id, "evolution-evaluation"), \
                    learning_phase(brain, "evolution-evaluation"):
                return NeuralEvolutionManager(brain).evaluate(candidate_id, cancel_check=brain._learning_cancel_check)
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def evolution_list(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        return NeuralEvolutionManager(self._get(params)).list()

    def evolution_promote(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        candidate_id = str(params.get("candidateId", ""))
        if not candidate_id:
            raise RpcFault(-32602, "params.candidateId is required")
        brain = self._get(params)
        if brain.__dict__.get("_ultra_native_host") is not None and params.get("prepareNativeInstallation") is True:
            from omni_core.ultra_native_evolution import prepare_runtime_selection
            with self._outer_learning_scope(brain, params, request_id, "evolution-install-prepare"):
                return prepare_runtime_selection(NeuralEvolutionManager(brain), candidate_id, "promote", params.get("operationId"))
        try:
            with self._outer_learning_scope(brain, params, request_id, "evolution-promotion"), \
                    learning_phase(brain, "evolution-promotion"):
                result = NeuralEvolutionManager(brain).promote(candidate_id,
                    geometry_authorization=params.get("geometryAuthorization"))
        except (ValueError, PermissionError) as error:
            raise RpcFault(-32602, str(error)) from error
        previous = self.brains.pop(brain.brain_id, None)
        if previous is not None:
            previous.close()
        reloaded = AdaptiveBrain.load(
            brain.storage_path, expected_brain_id=brain.brain_id
        )
        self.brains[brain.brain_id] = reloaded
        bind_trusted_backend_brain(self, reloaded)
        result["runtimeCard"] = reloaded.runtime_card()
        return result

    def evolution_reject(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        candidate_id = str(params.get("candidateId", ""))
        if not candidate_id:
            raise RpcFault(-32602, "params.candidateId is required")
        try:
            return NeuralEvolutionManager(self._get(params)).reject(
                candidate_id, str(params.get("reason", ""))
            )
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def evolution_rollback(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        candidate_id = str(params.get("candidateId", ""))
        if not candidate_id:
            raise RpcFault(-32602, "params.candidateId is required")
        brain = self._get(params)
        if brain.__dict__.get("_ultra_native_host") is not None and params.get("prepareNativeInstallation") is True:
            from omni_core.ultra_native_evolution import prepare_runtime_selection
            with self._outer_learning_scope(brain, params, request_id, "evolution-rollback-prepare"):
                return prepare_runtime_selection(NeuralEvolutionManager(brain), candidate_id, "rollback", params.get("operationId"))
        try:
            with self._outer_learning_scope(brain, params, request_id, "evolution-rollback"), \
                    learning_phase(brain, "evolution-rollback"):
                result = NeuralEvolutionManager(brain).rollback(
                    candidate_id, force=bool(params.get("force", False))
                )
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error
        previous = self.brains.pop(brain.brain_id, None)
        if previous is not None:
            previous.close()
        reloaded = AdaptiveBrain.load(
            brain.storage_path, expected_brain_id=brain.brain_id
        )
        self.brains[brain.brain_id] = reloaded
        bind_trusted_backend_brain(self, reloaded)
        result["runtimeCard"] = reloaded.runtime_card()
        return result

    def export_ternary(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        return brain.export_packed_ternary()

    def snapshot(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        brain = self._get(params)
        with self._outer_learning_scope(brain, params, request_id, "snapshot"):
            return brain.snapshot(str(params.get("label", "snapshot")))

    def checkpoint(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        operation_id = str(params.get("operationId", "")).strip()
        if not operation_id:
            raise RpcFault(-32602, "params.operationId is required")
        brain = self._get(params)
        try:
            with self._outer_learning_scope(brain, params, request_id, "checkpoint"):
                return brain.checkpoint(operation_id)
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error

    def trace(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        limit = max(1, min(int(params.get("limit", 50)), 1000))
        return {"brainId": brain.brain_id, "traces": brain.traces[-limit:]}

    def events(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        brain = self._get(params)
        return {
            "brainId": brain.brain_id,
            "integrity": brain.events.integrity(),
            "events": brain.events.recent(int(params.get("limit", 100))),
        }

    def cancel(self, params: Dict[str, Any], request_id: Optional[str]) -> Dict[str, Any]:
        del request_id
        job_id = str(params.get("jobId", ""))
        if not job_id:
            raise RpcFault(-32602, "params.jobId is required")
        self.cancelled_jobs.add(job_id)
        reason = str(params.get("reason", "")).strip() or "Cancelled by operator."
        requested_candidates = params.get("candidateIds", [])
        if not (
            isinstance(requested_candidates, list)
            and all(
                isinstance(value, str)
                and len(value) == 32
                and all(character in "0123456789abcdef" for character in value)
                for value in requested_candidates
            )
        ):
            raise RpcFault(-32602, "params.candidateIds must contain hex identifiers")
        requested_candidate_ids = set(requested_candidates)
        acknowledged_candidate_ids: List[str] = []
        brain_id = self._brain_id(params, required=False)
        storage = self._storage(params, brain_id) if brain_id else None
        if storage is not None:
            candidates_root = storage / "engine" / "candidates"
            if candidates_root.is_dir():
                for directory in candidates_root.iterdir():
                    record_path = directory / "candidate.json"
                    if (
                        directory.is_symlink()
                        or not directory.is_dir()
                        or not record_path.is_file()
                    ):
                        continue
                    try:
                        record = read_json(record_path)
                    except (OSError, ValueError, json.JSONDecodeError):
                        continue
                    candidate_id = str(record.get("id", ""))
                    if (
                        directory.name != candidate_id
                        or len(candidate_id) != 32
                        or any(
                            character not in "0123456789abcdef"
                            for character in candidate_id
                        )
                    ):
                        continue
                    provenance = record.get("provenance", {})
                    provenance_request_id = (
                        str(provenance.get("runtimeRequestId", ""))
                        if isinstance(provenance, dict)
                        else ""
                    )
                    if not (
                        candidate_id in requested_candidate_ids
                        or provenance_request_id == job_id
                    ):
                        continue
                    if record.get("kind") != "neural-evolution":
                        continue
                    if record.get("status") not in {
                        "promoted",
                        "rolled-back",
                    }:
                        atomic_write_json(
                            record_path,
                            {
                                **record,
                                "status": "rejected",
                                "reason": reason,
                                "rejectedAt": time.strftime(
                                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                                ),
                                "cancelledJobId": job_id,
                                "cancellationAcknowledged": True,
                            },
                        )
                    acknowledged_candidate_ids.append(candidate_id)
        inline_cancelled = 0
        cleanup: List[InlineGeneration] = []
        with self._inline_lock:
            for key, record in list(self._inline_generations.items()):
                if record.job_id != job_id:
                    continue
                record.cancelled = True
                if record.future is not None:
                    record.future.cancel()
                self._inline_generations.pop(key, None)
                cleanup.append(record)
                inline_cancelled += 1
        for record in cleanup:
            if record.future is None or record.future.done():
                self._remove_inline_root(record)
        event_id = ""
        if storage is not None:
            loaded = self.brains.get(brain_id)
            owns_log = loaded is None
            events = (
                EventLog(storage / "engine" / "events.sqlite3", brain_id)
                if owns_log
                else loaded.events
            )
            try:
                existing = next(
                    (
                        event
                        for event in events.recent(10_000)
                        if event.get("kind") == "job-cancelled"
                        and event.get("jobId") == job_id
                    ),
                    None,
                )
                event_id = (
                    str(existing.get("eventId", ""))
                    if isinstance(existing, dict)
                    else events.append(
                        "job-cancelled",
                        {
                            "kind": str(params.get("kind", "runtime-job")),
                            "reason": reason,
                            "candidateIds": sorted(acknowledged_candidate_ids),
                            "workerPid": os.getpid(),
                            "terminationPrecededAcknowledgement": True,
                        },
                        job_id=job_id,
                    )
                )
            finally:
                if owns_log:
                    events.close()
            self.notify(
                "job-cancelled",
                brain_id=brain_id,
                job_id=job_id,
                progress=0.0,
                message="%s cancelled" % str(params.get("kind", "runtime-job")),
                data={
                    "acknowledged": True,
                    "candidateIds": sorted(acknowledged_candidate_ids),
                },
            )
        return {
            "jobId": job_id,
            "cancelled": True,
            "acknowledged": True,
            "eventId": event_id,
            "candidateIds": sorted(acknowledged_candidate_ids),
            "inlineGenerationsCancelled": inline_cancelled,
        }

    def shutdown(
        self, params: Dict[str, Any], request_id: Optional[str]
    ) -> Dict[str, Any]:
        del params, request_id
        self.running = False
        self._stop_device_reporting()
        self.shutdown_native_mcp_sampling()
        self._shutdown_inline_generations()
        with self._observation_lock:
            self._observation_sessions.clear()
        for brain in list(self.brains.values()):
            brain.close()
        self.brains.clear()
        self._release_all_owner_leases()
        return {"stopping": True}

    def dispatch(self, request: Any) -> Optional[Dict[str, Any]]:
        checkpoint_ram = isinstance(request, dict) and request.get("method") in (
            "best_work_checkpoint_ram_source", "best_work_checkpoint_review_ram")
        if not checkpoint_ram:
            self._cleanup_expired_inline_generations()
        if not isinstance(request, dict):
            raise RpcFault(-32600, "request must be a JSON object")
        if request.get("jsonrpc") != "2.0":
            raise RpcFault(-32600, "jsonrpc must equal '2.0'")
        request_id = request.get("id")
        if request_id is not None and not isinstance(request_id, (str, int)):
            raise RpcFault(-32600, "id must be a string or number")
        method = request.get("method")
        if not isinstance(method, str):
            raise RpcFault(-32600, "method must be a string")
        params = request.get("params", {})
        if not isinstance(params, dict):
            raise RpcFault(-32602, "params must be an object")
        acceleration = request.get("accelerationEnabled", True)
        if type(acceleration) is not bool:
            raise RpcFault(-32600, "accelerationEnabled must be a boolean")
        if not acceleration and method in {
            "decoder_execution_capture_next", "decoder_execution_calibrate", "decoder_execution_apply",
            "cached_decoder_execution_arm", "native_operation_auto_arm",
        }:
            raise RpcFault(-32021, "Acceleration is off in Appearance → Performance.")
        params = dict(params)
        private_unlearning_token = params.pop("__unlearningOperationToken", None)
        handler = self.methods.get(method)
        if handler is None:
            raise RpcFault(-32601, "method not found: %s" % method)
        correlated_id = str(request_id) if request_id is not None else ""
        owner = CodecOwner(correlated_id, str(params.get("brainId", "")), str(params.get("jobId", "")),
            str(params.get("streamId", "")), str(params.get("neuralActionId", "")))
        cooperatively_cancellable = method in {
            *SPARSE_READ_METHODS,
            "sparse_substrate_apply",
            "admit_app_observation",
            "full_merge_assemble",
            "full_merge_verify",
            "full_merge_activate_ingestion",
            "hardware_topology",
            "hardware_projection_profile",
            "load",
            "chat",
            "resume_chat",
            "resume_inherited_chat",
            "consolidate_chat_learning",
            "learn_action_result",
            "learn_tool_route_outcome",
            "learn_capability_pack",
            "teach_fact",
            "weight_inspect",
            "weight_program",
            "weight_clear_context",
            "weight_unlearning_count_tokens",
            "weight_unlearning_sources",
            "weight_unlearning_prepare_sources",
            "weight_unlearning_apply",
            "weight_unlearning_begin",
            "rebind_learning_source",
            "configure_video_runtime",
            "generate_neural_speech",
            "generate_modality",
            "continue_inherited_imagination",
            "prepare_inherited_imagination_discard",
            "discard_inherited_imagination_data",
            "idle_cycle",
            "steer_idle_speech",
            "side_chat_turn", "side_chat_seal",
            "train", "ingest", "checkpoint", "snapshot",
            "evolution.propose", "evolution_propose", "evolution.evaluate", "evolution_evaluate",
            "evolution.promote", "evolution_promote", "evolution.rollback", "evolution_rollback",
        }
        if cooperatively_cancellable:
            self._cooperative_cancel.clear()
            with self._active_request_lock:
                self._active_request = (method, correlated_id)
                self._artifact_request_owner = owner if method in {"generate_modality", "generate_neural_speech", "continue_inherited_imagination"} else None
        def execute_request():
            # Serialized neural dispatch is a quiescent migration boundary.
            # State/inspection/export requests do not move execution devices.
            if self.worker_role == "neural" and method in {
                "resume_chat", "resume_inherited_chat", "continue_inherited_imagination",
            }:
                # Retained cursors are not quiescent placement migrations,
                # but they still honor the SAME selected-allocation lock.
                allocation = getattr(self._get(params), "_check_developmental_allocation", None)
                if callable(allocation):
                    allocation(operation=method)
            if self.worker_role == "neural" and method in {
                "chat", "consolidate_chat_learning", "learn_tool_route_outcome", "learn_capability_pack", "rebind_learning_source", "learn_action_result", "teach_fact",
                "train", "ingest", "generate_modality", "generate_neural_speech", "idle_cycle", "feedback",
                "observe_packet", "fresh_attention", "full_merge_activate_ingestion",
                "evolution.propose", "evolution_propose", "evolution.evaluate", "evolution_evaluate",
                "evolution.promote", "evolution_promote", "evolution.rollback", "evolution_rollback",
            }:
                self._require_pending_idle_output_settled(params)
                brain = self._get(params)
                if method != "idle_cycle":
                    from omni_core.idle_speech import require_idle_mutation_allowed, IdleSpeechConflictError
                    from omni_core.idle_output_custody import IdleOutputDeliveryPending
                    try:
                        require_idle_mutation_allowed(brain, operation=method)
                    except (IdleSpeechConflictError, IdleOutputDeliveryPending) as error:
                        raise RpcFault(-32021, str(error), error.data) from error
                from omni_core.connected_execution import require_joint_mutation_allowed
                require_joint_mutation_allowed(brain, operation=method)
                prepare = getattr(brain, "prepare_native_execution", None)
                if callable(prepare):
                    prepare(operation=method, quiescent=True)
            gateway = getattr(self, "_codec_gateway", None)
            loaded = getattr(self, "brains", {}).get(str(params.get("brainId", "")))
            policy = getattr(loaded, "resource_policy", None)
            # Both selected-Start RPCs are metadata-only. A new watchdog
            # would itself sample/reconcile the original RAM lease cohort.
            active = None if checkpoint_ram else getattr(policy, "active_operation", None)
            with (active(method) if callable(active) else nullcontext()), owned_request_path(loaded, method, correlated_id), \
                    (gateway.scope(owner, lambda: self._cooperative_cancel.is_set() or bool(owner.job_id and owner.job_id in self.cancelled_jobs)) if gateway else nullcontext()):
                # Fetch after extension activation, so a scoped patch to the
                # actual method table controls this request too.
                return self.methods[method](params, correlated_id or None)
        from omni_core.ultra_complete_abort import CompleteEnclosingAbortAcknowledged
        from omni_core.unlearning_fence import SourceCleanupRequired
        try:
            from omni_core.unlearning_private import private_operation_request
            with acceleration_scope(acceleration), private_operation_request(self, private_unlearning_token, method, params):
                loaded = self.brains.get(str(params.get("brainId", "")))
                if loaded is not None and method not in {"health", "shutdown", "cancel", "weight_program", "weight_inspect",
                        "weight_clear_context", "weight_unlearning_begin", "weight_unlearning_sources", "weight_unlearning_count_tokens",
                        "weight_unlearning_prepare_sources", "weight_unlearning_apply", "evolution.list", "evolution_list"}:
                    from omni_core.unlearning_fence import require_brain_source_fence
                    require_brain_source_fence(loaded)
                    from omni_core.unlearning_fence import reject_source
                    reject_source(loaded, turn_ids=tuple(value for value in (params.get("turnId"), params.get("streamId")) if isinstance(value, str) and value))
                result = run_trusted_backend_request(
                    self, method, params, correlated_id or None, execute_request,
                )
        except SourceCleanupRequired as error:
            raise RpcFault(-32021, str(error), error.data) from error
        except CompleteEnclosingAbortAcknowledged as error:
            # Historical child selections are preserved. This is an acknowledged
            # original-root abort, never a successful learning/Save response.
            raise RpcFault(-32021, str(error), error.data) from error
        except CodecRuntimeCancelled as error:
            raise RpcFault(-32800, str(error), {"codecRuntimeCancelled": True, "safeBoundary": True}) from error
        except ChatGenerationCancelled as error:
            raise RpcFault(-32800, str(error), {"cancelled": True, "safeBoundary": True}) from error
        except NeuralStateResourcePause as error:
            # Includes admission before the method body. Preserve the exact
            # recoverable status for Main/UI; never downgrade this to a generic
            # exception or silently continue without the requested growth.
            if error.status.get("rccAllocationLocked") is True:
                loaded = getattr(self, "brains", {}).get(str(params.get("brainId", "")))
                allocation = getattr(loaded, "_check_developmental_allocation", None)
                if callable(allocation):
                    allocation(operation=method, resource_status=error.status, raise_pause=False)
            raise RpcFault(-32020, str(error), {"resourcePause": error.status}) from error
        finally:
            if cooperatively_cancellable:
                with self._active_request_lock:
                    if self._active_request == (method, correlated_id):
                        self._active_request = None
                        self._artifact_request_owner = None
                self._cooperative_cancel.clear()
            if method in {"resume_chat", "resume_inherited_chat"}:
                key = (str(params.get("brainId", "")), str(params.get("streamId", "")))
                with self._steering_lock:
                    reservation = self._chat_steering.get(key)
                    if reservation is not None and not reservation.claimed and reservation.request_id == correlated_id:
                        self._chat_steering.pop(key, None)
        if request_id is None:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}


from omni_core.mps_prefix_feature_bank import register_worker_provenance as _register_mps_worker_provenance
_register_mps_worker_provenance(globals())


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise RpcFault(-32602, "numeric parameter is invalid") from error
    if not (number == number and abs(number) != float("inf")):
        raise RpcFault(-32602, "numeric parameter must be finite")
    return number


def _available_memory_bytes() -> Optional[int]:
    """Best-effort live physical-memory probe without a product byte limit."""

    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("available_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return max(1, int(status.available_physical))
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        if page_size > 0 and available_pages > 0:
            return page_size * available_pages
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return None


def main() -> int:
    from omni_core.jsonl_span_runtime import initialize_at_worker_startup
    if initialize_at_worker_startup() and getattr(sys, "frozen", False) is True and sys.version_info[:3] == (3, 11, 9):
        # Capture the optional receipt definitions on the stock worker, not
        # on the first image request after user code has had a chance to run.
        from omni_core import standard_image_source_read as _image_source_read  # noqa: F401
        from omni_core.basic_activity import initialize_basic_stride_reader
        from omni_core.cpu_prefix_finite import initialize_at_worker_startup as initialize_prefix_finite
        initialize_basic_stride_reader()
        initialize_prefix_finite()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    worker = Worker()
    cooperative_signal = (
        getattr(signal, "SIGBREAK", None)
        if os.name == "nt"
        else getattr(signal, "SIGUSR1", None)
    )
    if cooperative_signal is not None:
        signal.signal(
            cooperative_signal,
            lambda _signum, _frame: worker.request_cooperative_cancel(),
        )
    try:
        serve_worker_stdio(worker, ProtocolLineReader(sys.stdin.buffer.fileno()), Worker._send,
                           _available_memory_bytes, RpcFault)
    finally:
        worker._stop_device_reporting()
        for brain in worker.brains.values():
            try:
                brain.close()
            except Exception:
                pass
        worker._shutdown_inline_generations()
        worker._release_all_owner_leases()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
