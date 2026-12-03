"""Closed runtime/kernel/hardware seal for exact stochastic continuation.

Import/export may preserve this declaration on another machine. Executing its
frontier requires an identical supported runtime, not merely a device string.
No automatic conversion, reseeding or speculative cache replay is performed.
"""
from __future__ import annotations

from functools import lru_cache
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _seal_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


# Shared by exact continuation and Auto performance profiles. The combined
# dependency walk fits this bounded metadata cache; it holds no source bytes.
@lru_cache(maxsize=1024)
def _file_seal(path, identity):
    result = hashlib.sha256()
    source = Path(path)
    with source.open("rb") as stream:
        if _seal_identity(os.fstat(stream.fileno())) != identity:
            raise ValueError("runtime source changed before hashing")
        # Also used by Auto profiles under their smaller fingerprint grant.
        for block in iter(lambda: stream.read(65536), b""):
            result.update(block)
        if _seal_identity(os.fstat(stream.fileno())) != identity or _seal_identity(source.stat()) != identity:
            raise ValueError("runtime source changed during hashing")
    return result.hexdigest()


def _digest(path):
    return _file_seal(str(path), _seal_identity(path.stat()))


@lru_cache(maxsize=1)
def _darwin_sysctl_function():
    # Cache only the immutable ABI binding, NEVER changing hardware values.
    if sys.platform != "darwin": return None
    try:
        function = ctypes.CDLL(None, use_errno=True).sysctlbyname
        function.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p, ctypes.c_size_t]
        function.restype = ctypes.c_int
        return function
    except (OSError, AttributeError, TypeError, RuntimeError): return None


def _darwin_hardware_value(key):
    """The same three read-only sysctl values, without launching processes.

    The known optional flag is CTLTYPE_INT; model/brand are NUL-terminated
    strings. Unknown ABI/types/errors preserve the existing sysctl CLI path.
    """
    if key not in {"hw.model", "machdep.cpu.brand_string", "hw.optional.arm64"}: return None
    function = _darwin_sysctl_function()
    if function is None: return None
    try:
        name = key.encode("ascii")
        if key == "hw.optional.arm64":
            value, size = ctypes.c_int32(), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int32))
            if function(name, ctypes.byref(value), ctypes.byref(size), None, 0) != 0 or size.value != ctypes.sizeof(value):
                return None
            return str(value.value)
        size = ctypes.c_size_t()
        if function(name, None, ctypes.byref(size), None, 0) != 0 or not 1 <= size.value <= 4096: return None
        capacity = size.value
        buffer = ctypes.create_string_buffer(capacity)
        if function(name, buffer, ctypes.byref(size), None, 0) != 0 or not 1 <= size.value <= capacity: return None
        raw = buffer.raw[:size.value]
        if not raw.endswith(b"\0"): return None
        return raw.split(b"\0", 1)[0].decode("utf-8").strip()
    except (OSError, ValueError, TypeError, UnicodeError, OverflowError, RuntimeError, ctypes.ArgumentError):
        return None


def _hardware(device):
    body = {"machine": platform.machine(), "processor": platform.processor(),
        "cpuCapability": torch.backends.cpu.get_cpu_capability()}
    if sys.platform == "darwin":
        # Fixed read-only keys only; no shell or user-provided command strings.
        for key in ("hw.model", "machdep.cpu.brand_string", "hw.optional.arm64"):
            value = _darwin_hardware_value(key)
            if value is not None:
                body[key] = value
                continue
            result = subprocess.run(["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=2, check=False)
            body[key] = result.stdout.strip() if result.returncode == 0 else "unavailable"
    elif sys.platform.startswith("linux"):
        cpu = Path("/proc/cpuinfo")
        if cpu.is_file():
            with cpu.open(encoding="utf-8") as stream:
                for line in stream:
                    name, separator, value = line.partition(":")
                    if separator and name.strip() in {"vendor_id", "model name", "cpu family", "model", "stepping", "flags", "Features", "CPU implementer", "CPU architecture", "CPU part", "CPU revision"}:
                        body.setdefault(name.strip(), value.strip())
                    if not line.strip() and len(body) > 3:
                        break
    elif sys.platform == "win32":
        body["processorIdentifier"] = os.environ.get("PROCESSOR_IDENTIFIER", "unavailable")
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        body["accelerator"] = {key: str(getattr(properties, key, "unavailable")) for key in
            ("name", "major", "minor", "total_memory", "multi_processor_count", "uuid")}
    elif device.type not in {"cpu", "mps"}:
        from .accelerator_storage import optional_device_snapshot, optional_storage_execution
        from .optional_packed_kernels import native_packed_capability
        if not optional_storage_execution(str(device)):
            raise ValueError("exact continuation has no hardware compatibility seal for this backend")
        snapshot = optional_device_snapshot(torch, str(device))
        receipt = next((proof for architecture in ("ultra26", "standard16", "basic3")
            if (proof := native_packed_capability(str(device), architecture=architecture, device_snapshot=snapshot)) is not None), None)
        if receipt is None or not receipt.cpu_fallback_disabled:
            raise ValueError("exact accelerator continuation requires its actual qualified packed-runtime identity")
        body["accelerator"] = {"identity": list(receipt.identity),
            "architectures": list(receipt.architectures), "operations": sorted(receipt.operations),
            "cpuFallbackDisabled": True}
    return body


def capture_execution_compatibility(device):
    device = torch.device(device)
    directory = Path(__file__).parent
    source_names = ("execution_compatibility.py", "model.py", "brain.py", "connected_regions.py", "cooperative_generation.py", "generation_cursor.py", "activity_clock.py", "working_activity.py", "working_attention_paging.py", "cold_kv_pair.py", "offload.py", "execution_rng.py",
        "packed_connections.py", "packed_native_kernel.py", "expert_activation.py", "parallel_experts.py", "image_contrastive.py", "generation_invocation.py", "generation_forward.py", "connected_recall_wave.py", "vsa.py", "ponder_frontier.py", "ponder_episode.py", "native_action_protocol.py", "best_work.py", "best_work_parallel.py", "best_work_round.py", "best_work_wave.py", "best_work_chat.py", "best_work_controls.py", "cached_whole_operation_native.py", "decoder_execution_native.py", "whole_path_execution.py", "live_sensory_conditioning.py", "cached_operation_layout.py", "cached_activity_snapshot.py", "cached_operation_snapshot.py", "reply_execution_planner.py", "best_work_frontier.py", "execution_state_codec.py", "execution_checkpoint.py", "kernels/weighted_ternary.cpp", "kernels/weighted_ternary.metal")
    source_names += ("ultra_best_work_wave.py", "ultra_best_work_recall.py", "ultra_best_work_source.py",
        "ultra_best_work_cohort.py", "standard_best_work_cohort.py", "ultra_activity_lifecycle.py", "connected_recall_binding.py")
    source_names += ("best_work_boundary.py", "best_work_ponder_control.py", "best_work_feedback.py", "best_work_synthesis.py",
        "best_work_tool.py", "supplementary_capabilities.py", "paged_neuron_metadata.py",
        "chat_branch_steering.py", "chat_tool_observation.py",
        "fixed_kv_tail.py", "shared_kv_tail.py", "hot_kv_append.py", "best_work_prefix_cohorts.py", "native_token_sampling.py", "utf8_text_boundary.py", "ultra_device_sampling.py",
        "paged_recall_graph.py", "paged_recurrent_spreading.py", "recall_source_counts.py",
        "metal_packed_i8_matrix.py", "kernels/packed_i8_matrix.metal", "cooperative_projection.py",
        "cuda_packed_integer.py", "kernels/packed_device_integer.h", "kernels/packed_device_integer.cu",
        "prefix_feature_bank.py",
        "router_state_paging.py", "training_randomness.py", "native_draft_lookup.py",
        "cooperative_projection_plans.py",
        "ultra_temporal.py", "ultra_torch_layout.py",
        "metal_compile_mode.py", "ultra_float_projection_kernel.py", "native_device_residency.py",
        "process_device_usage.py", "connected_prefix_bank.py", "connected_prefix_codec.py", "ultra_packed_slices.py", "paged_read_session.py",
        "persistent_prefix_reuse.py", "working_page_records.py", "ultra_packed_tile_cache.py", "ultra_direct_activity.py", "checkpoint_cache_anchor.py",
        "vulkan_packed_integer.py", "shared_resource_ledger.py", "native_core_paging.py", "drive_pool.py",
        "persistent_cache_auth.py", "trusted_backend_extensions.py", "../cache_auth_bootstrap.py", "video_frame_preparation.py",
        "native_speed_calibration.py", "bounded_tensor_io.py", "authenticated_prefix_index.py",
        "standard_measured_projection.py", "standard_cpu_swiglu.py", "standard_cpu_swiglu_runtime.py", "kernels/standard_cpu_swiglu.cpp",
        "standard_metal_residual_rms.py", "standard_metal_rotary.py", "standard_metal_decode_boundary.py",
        "standard_cpu_tiled_i8.py", "kernels/standard_cpu_tiled_i8.cpp", "kernels/standard_cpu_decode_i8.cpp",
        "measured_cooperative_search.py", "mps_prefix_feature_bank.py", "frozen_runtime_code.py", "staged_readout.py", "staged_readout_projection.py", "staged_readout_round.py", "standard_staged_pricing.py", "fitted_standard_projection.py", "pure_generation_delta.py", "execution_instrumentation.py", "prefix_code_closure.py", "ultra_host_resources.py", "ultra_device_activity.py",
        "portable_lookahead.py", "ultra_lookahead.py", "staged_qkv_batch.py", "jacobi_draft.py", "heuristic_draft.py",
        "cached_decoder_native.py",
        "kernels/packed_vulkan_integer.h", "kernels/packed_vulkan_integer.comp",
        "kernels/packed_vulkan_integer.cpp")
    source_names += ("nap_memory.py", "nap_state.py", "nap_recycling.py", "mini_nap_recycling.py", "teach_fact.py", "generation_history.py", "idle_speech.py", "idle_steering.py", "idle_saved_presentation.py", "idle_output_custody.py", "chat_output_wire.py", "idle_device_source.py", "standard_idle_checkpoint_fate.py", "residual_loop.py", "best_work_layer_loop.py", "decoder_path_execution.py",
        "chat_output_custody.py", "chat_output_ram.py", "chat_saved_origin_refusal.py", "chat_finalization.py", "chat_finalization_tensor_reader.py", "chat_finalization_sources.py", "chat_finalization_checkpoint.py",
        "whole_path_scheduler.py", "parameter_diagnostics.py", "standard_regional.py", "standard_regional_layout.py",
        "standard_regional_history.py", "standard_regional_generation.py", "standard_regional_tensor_read.py", "standard_image_source_read.py", "standard_regional_learning.py",
        "standard_column_digest_batch.py", "kernels/standard_column_batch.c",
        "standard_regional_replay.py",
        "ultra_evolution_anchor_coordinates.py",
        "standard_regional_eligibility.py",
        "standard_regional_feedback.py",
        "standard_action_selection.py", "standard_action_outcome.py",
        "conversation_ledger.py", "online_replay.py", "slow_state_snapshot.py", "tokenizer.py", "exact_prefix_reuse.py",
        "packed_collective.py", "packed_collective_hooks.py", "packed_collective_tiles.py", "packed_gradient_tiles.py",
        "config.py", "ultra_source_initialization.py", "native_architecture.py", "standard_native_architecture.py", "standard_native_factory.py",
        "standard_connected_runtime.py", "standard_connected_learning.py", "ultra_inherited_imagination.py",
        "ultra_inherited_imagination_files.py", "ultra_inherited_imagination_restore.py",
        "ultra_inherited_imagination_generation.py", "ultra_inherited_imagination_job.py",
        "ultra_inherited_imagination_receipt.py",
        "root_result_handoff.py", "ultra_inherited_imagination_family.py", "ultra_inherited_imagination_deferred.py",
        "ultra_complete_commit.py", "ultra_complete_abort.py", "ultra_connected_device.py", "ultra_fresh_device.py",
        "connected_execution_owner.py", "full_merge.py", "connected_execution.py", "connected_transaction.py", "connected_runtime.py",
        "ultra_inherited_imagination_observation.py",
        "ultra_inherited_imagination_publication.py", "root_metadata_publication.py",
        "standard_readiness.py", "standard_readiness.json", "modalities.py", "native_sensory_feedback.py",
        "standard_sensory.py", "standard_sensory_layout.py", "app_observation_content.py", "mcp_sampling.py",
        "native_audio_chat.py", "native_live_audio.py", "native_task_media.py", "mcp_sampling_media.py", "speech_training.py", "weight_space.py", "weight_space_actions.py", "weight_programming.py", "fresh_attention.py", "unlearning_sources.py", "unlearning_fence.py", "unlearning_ledger.py", "unlearning_replay.py", "unlearning_private.py", "basic_evolution_checkpoint.py", "checkpoint_file_cache.py",
        "web_image_observation.py", "operation_auto_policy.py", "ultra_connected_width.py")
    # Same canonical ordinary+Ultra collector, not a parallel Basic seal.
    # Install-private ABI3/4 directory overrides still need a separate actual
    # cursor/runtime binary binding; hashing source never grants that route.
    source_names += ("basic_ternary_layout.py", "basic_ternary_codec.py", "basic_native_kernel.py",
        "basic_table_kernel.py", "basic_packed_owner.py", "basic_activity.py", "basic_group_update.py",
        "basic_native_factory.py", "basic_native_state.py", "basic_autograd.py", "basic_collective.py",
        "basic_learning.py", "basic_training_namespace.py", "basic_batch_snapshot.py", "basic_outer_fate.py", "basic_control_batch.py",
        "basic_table_layout.py", "basic_tables.py", "basic_table_learning.py", "native_projection_construction.py",
        "basic_gain_layout.py", "basic_gain_kernel.py", "basic_gains.py", "basic_gain_learning.py", "kernels/basic_gains.cpp",
        "basic_kernel_bindings.py",
        "basic_liquid_layout.py", "basic_liquid.py", "basic_liquid_learning.py", "liquid.py",
        "basic_ltc_layout.py", "basic_ltc.py", "basic_ltc_learning.py",
        "basic_router_layout.py", "basic_router.py", "basic_router_activity.py", "basic_router_batch.py", "basic_router_runtime.py",
        "basic_substrate.py", "basic_host_phase.py", "basic_brain_factory.py", "basic_brain_restore.py", "basic_brain_controls.py", "basic_native_architecture.py", "basic_experience_learning.py", "spiking.py",
        "basic_parameter_accounting.py", "basic_parameter_diagnostics.py", "basic_ingestion_checkpoint.py", "basic_whole_brain_catalog.py", "basic_media_learning.py",
        "basic_origin.py", "basic_identity_transport.py", "basic_checkpoint.py", "basic_failure_recovery.py", "basic_overlay.py",
        "basic_connected_layout.py", "basic_connected_state.py", "basic_connected_source.py", "basic_connected_provenance.py",
        "basic_connected_factory.py", "basic_connected_plan.py", "basic_connected_load.py", "basic_connected_rng.py", "basic_connected_memory.py",
        "basic_connected_birth.py", "basic_connected_activity.py", "basic_connected_brain.py",
        "basic_connected_merge.py", "basic_connected_snapshot.py", "basic_connected_growth.py", "basic_connected_catalog.py",
        "basic_preview.py", "basic_generation.py", "basic_best_work_reads.py", "basic_connected_best_work.py", "basic_action_calibration.py", "basic_action_retention.py", "basic_tool_learning.py",
        "basic_cortical_inspection.py", "basic_execution_state.py", "basic_sensory_learning.py", "basic_slow_learning.py", "basic_slow_subphase.py",
        "basic_query_memory.py", "basic_ttt_memory.py", "basic_shared_ttt.py", "basic_request_adaptation.py", "basic_weight_protection.py",
        "prefill_whole_operation_native.py",
        "basic_brain_growth_layout.py", "basic_brain_growth.py", "basic_readiness.json",
        "basic_convolution_layout.py", "basic_convolution_kernel.py", "basic_convolutions.py", "basic_convolution_learning.py",
        "kernels/basic_convolution.cpp", "kernels/basic_convolution_vision.cpp",
        "kernels/basic_radix3.cpp", "kernels/basic_tables.cpp")
    if sys.platform == "linux":
        source_names += ("linux_vulkan_artifacts.py",)
    from .accelerator_storage import optional_storage_execution
    if optional_storage_execution(str(device)):
        # Existing CPU/MPS seals remain byte-for-byte unchanged. Optional
        # runtime seals additionally bind their actual new consumer closure.
        source_names += ("optional_packed_kernels.py", "optional_projection_library.py", "optional_native_execution.py",
            "ultra_device_activity.py", "ultra_device_resources.py", "ultra_native_device.py",
            "ultra_device_projection.py", "ultra_device_convolution.py", "ultra_device_modality_table.py",
            "ultra_device_sampling.py", "ultra_device_tensor_state.py", "accelerator_storage.py")
    # Default native resource/helper provenance participates in exact execution.
    source_names += (
        "offload.py",
        "device_resources.py",
        "shared_resource_ledger.py",
        "ultra_device_resources.py",
        "managed_process_memory.py",
        "darwin_memory.py",
        "darwin_process_memory.py",
        "owner_process_inventory.py",
        "device_topology.py",
        "demand_allocation.py",
        "developmental_growth_allocation.py",
        "device_family_accounting.py",
        "accelerator_storage.py",
        "optional_native_execution.py",
        "graph_npu.py",
        "packed_native_kernel.py",
        "ultra_device_activity.py",
        "ultra_device_projection.py",
        "ultra_projection_tile_batch.py", "ultra_attention_tile.py",
        "ultra_cpu_paged_tile.py",
        "ultra_torch.py",
        "ultra_native_kernel.py",
        "ultra_connections.py",
        "ultra_paged_connections.py",
        "jsonl_span_runtime.py",
        "ultra_working_continuation.py",
        "../managed_memory_inventory.py",
        "../device_usage_scope.py",
        "../accelerator_bootstrap.py",
    )
    source_names += ("kernels/native_zig_pcm24.zig", "kernels/native_zig_pcm24.c")
    files = {name: _digest(directory / name) for name in source_names}
    for name in ("_native_draft_copy.so", "omni_standard_cpu_tiled_i8.dylib", "_standard_column_batch.so", "_native_zig_pcm24.so"):
        path = directory / name
        if path.is_file():
            files[name] = _digest(path)
    native = directory / "native"
    if native.is_dir():
        for path in sorted(native.iterdir()):
            if path.is_file() and path.suffix in {".so", ".dylib", ".dll", ".json", ".spv", ".txt"}:
                files["native/" + path.name] = _digest(path)
    torch_root = Path(torch.__file__).parent
    torch_files = {"_C": _digest(Path(torch._C.__file__))}
    library_directory = torch_root / "lib"
    if library_directory.is_dir():
        for path in sorted(library_directory.iterdir()):
            if path.is_file() and path.suffix in {".so", ".dylib", ".dll"}:
                torch_files[path.name] = _digest(path)
    body = {"format": "omni-exact-runtime-compatibility", "version": 1, "backend": str(device),
        "python": {"implementation": platform.python_implementation(), "version": platform.python_version(), "byteorder": sys.byteorder},
        "system": {"name": platform.system(), "release": platform.release(), "hardware": _hardware(device)},
        "torch": {"version": str(torch.__version__), "gitVersion": torch.version.git_version,
            "cuda": torch.version.cuda, "build": hashlib.sha256(torch.__config__.show().encode()).hexdigest(), "libraries": torch_files},
        "kernels": files, "threads": {"intraOp": torch.get_num_threads(), "interOp": torch.get_num_interop_threads()},
        "determinism": {"algorithms": torch.are_deterministic_algorithms_enabled(),
            "warnOnly": torch.is_deterministic_algorithms_warn_only_enabled(), "cudnnBenchmark": torch.backends.cudnn.benchmark,
            "cudnnDeterministic": torch.backends.cudnn.deterministic, "matmulTf32": torch.backends.cuda.matmul.allow_tf32}}
    from .frozen_runtime_code import capture_frozen_runtime_code
    frozen_code = capture_frozen_runtime_code()
    if frozen_code is not None:
        # Source sidecars are still checked above; separately bind the actual
        # live frozen-loader archive/executable rather than treating sidecars
        # as evidence of which compiled Python implementation is running.
        body["frozenRuntimeCode"] = frozen_code
    from .trusted_backend_extensions import current_backend_fingerprint
    backend_fingerprint = current_backend_fingerprint()
    if backend_fingerprint is not None:
        body["trustedBackendExtensionsSha256"] = backend_fingerprint
        files["trusted_backend_extensions.py"] = _digest(directory / "trusted_backend_extensions.py")
    return {"declaration": body, "sha256": hashlib.sha256(_canonical(body)).hexdigest()}


def validate_execution_compatibility(value):
    if (type(value) is not dict or set(value) != {"declaration", "sha256"} or type(value["declaration"]) is not dict
            or value["declaration"].get("format") != "omni-exact-runtime-compatibility" or value["declaration"].get("version") != 1
            or value["sha256"] != hashlib.sha256(_canonical(value["declaration"])).hexdigest()):
        raise ValueError("saved exact runtime compatibility seal is invalid")
    return value


def require_execution_compatibility(value, device):
    if value is None:
        raise ValueError("this saved frontier predates the exact runtime compatibility seal; exact restore is unsupported")
    validate_execution_compatibility(value)
    if value != capture_execution_compatibility(device):
        raise ValueError("exact restore is unsupported on this changed kernel, Python/PyTorch build, device, hardware or threading runtime")


def execution_compatibility_status(manifest):
    """Read-only disclosure; historical activity can be preserved but not guessed."""
    try:
        require_execution_compatibility(manifest.get("runtimeCompatibility"), manifest["backend"])
        payload = manifest.get("payload")
        fields = dict(payload.get("entries", [])) if isinstance(payload, dict) and payload.get("kind") == "map" else {}
        if "activityClock" not in fields:
            raise ValueError("this saved frontier has no sealed paused activity clock; exact restore is unsupported")
        return {"compatible": True}
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        return {"compatible": False, "reason": str(error)}
