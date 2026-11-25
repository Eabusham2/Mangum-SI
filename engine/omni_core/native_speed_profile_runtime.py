"""Bind untrusted calibration hints to the actual loaded owner and runtime.

Only structural metadata and existing source-generation references are hashed.
Tensor contents, source text, observations and sampled results are never read
or persisted. A saved hint is not exact-execution or route authority.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from functools import lru_cache
from pathlib import Path

from .execution_compatibility import _digest as _source_sha
from .native_speed_profiles import NativeSpeedProfile, SpeedProfileStore, _profile_ram_scope, profile_fingerprint

_STRUCTURAL = ("in_features", "out_features", "dimensions", "embedding_dim", "num_embeddings", "n_heads", "head_dim",
    "slots", "iterations", "eps", "base", "leak", "threshold", "neurons", "query_chunk_tokens", "key_chunk_tokens",
    "query_chunk_slots", "max_seq_len", "max_cached_tokens", "solver_steps", "widths", "input_size", "hidden_size",
    "mode", "dropout", "pre_neurons", "post_neurons", "in_channels", "out_channels", "kernel_size", "stride",
    "padding", "dilation", "groups", "padding_mode", "output_size", "inplace")
_SOURCES = ("acceleration.py", "native_speed_profiles.py", "native_speed_profile_runtime.py", "native_speed_calibration.py",
    "whole_path_execution.py", "operation_auto_policy.py", "cached_whole_operation_auto.py", "cached_whole_operation_native.py",
    "training_whole_operation.py", "operation_auto_registry.py",
    "prefill_whole_operation_auto.py", "prefill_whole_operation_native.py", "forward_whole_operation_auto.py",
    "forward_whole_operation_native.py", "decoder_execution_native.py", "model.py", "native_token_sampling.py",
    "packed_native_kernel.py", "basic_native_kernel.py", "ultra_native_kernel.py", "cooperative_projection.py",
    "optional_packed_kernels.py", "basic_optional_kernels.py", "ultra_device_sampling.py", "ultra_device_projection.py",
    "cuda_packed_integer.py", "metal_packed_i8_matrix.py", "exact_prefix_reuse.py", "prefix_feature_bank.py",
    "metal_compile_mode.py", "ultra_float_projection_kernel.py",
    "native_device_residency.py", "process_device_usage.py", "connected_prefix_bank.py", "connected_prefix_codec.py", "ultra_packed_slices.py",
    "working_attention_paging.py", "cold_kv_pair.py", "hot_kv_append.py", "fixed_kv_tail.py", "shared_kv_tail.py", "paged_read_session.py", "persistent_prefix_reuse.py", "working_page_records.py",
    "ultra_packed_tile_cache.py", "ultra_direct_activity.py", "checkpoint_cache_anchor.py", "vulkan_packed_integer.py",
    "shared_resource_ledger.py", "native_core_paging.py", "persistent_cache_auth.py",
    "trusted_backend_extensions.py", "../cache_auth_bootstrap.py", "video_frame_preparation.py", "bounded_tensor_io.py",
    "authenticated_prefix_index.py", "standard_measured_projection.py", "standard_cpu_swiglu.py", "standard_metal_residual_rms.py",
    "standard_cpu_swiglu_runtime.py", "standard_metal_rotary.py", "standard_cpu_tiled_i8.py", "kernels/standard_cpu_tiled_i8.cpp",
    "kernels/standard_cpu_decode_i8.cpp",
    "measured_cooperative_search.py", "basic_kernel_bindings.py",
    "standard_image_source_read.py", "standard_column_digest_batch.py", "kernels/standard_column_batch.c", "native_draft_lookup.py",
    "native_live_audio.py", "kernels/native_zig_pcm24.zig", "kernels/native_zig_pcm24.c",
    "ultra_connections.py", "ultra_paged_connections.py", "mps_prefix_feature_bank.py", "generation_history.py",
    "root_metadata_publication.py", "frozen_runtime_code.py", "drive_pool.py", "offload.py", "basic_batch_snapshot.py",
    "staged_readout.py", "staged_readout_projection.py", "staged_readout_round.py", "pure_generation_delta.py", "generation_forward.py", "generation_invocation.py", "standard_regional_history.py", "standard_regional_generation.py", "packed_connections.py", "execution_instrumentation.py", "prefix_code_closure.py", "best_work_controls.py", "standard_regional_tensor_read.py", "ultra_host_resources.py", "ultra_device_activity.py",
    "portable_lookahead.py", "ultra_lookahead.py", "staged_qkv_batch.py", "standard_staged_pricing.py",
    "fitted_standard_projection.py", "heuristic_draft.py", "jacobi_draft.py", "cached_decoder_native.py")


# Invalidate stored tuning when the admitted native resource callgraph changes.
_SOURCES += (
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
    "ultra_cpu_projection.py",
    "ultra_cpu_paged_tile.py",
    "ultra_torch.py",
    "jsonl_span_runtime.py",
    "ultra_working_continuation.py",
    "basic_ternary_layout.py",
    "basic_ternary_codec.py",
    "basic_packed_owner.py",
    "basic_tables.py",
    "basic_gains.py",
    "basic_activity.py",
    "basic_brain_controls.py",
    "basic_native_factory.py",
    "native_projection_construction.py",
    "basic_media_learning.py",
    "basic_table_layout.py",
    "router_state_paging.py",
    "training_randomness.py",
    "cooperative_projection_plans.py",
    "ultra_source_initialization.py",
    "ultra_temporal.py",
    "ultra_torch_layout.py",
    "connected_transaction.py",
    "reply_execution_planner.py",
    "whole_path_scheduler.py",
    "../managed_memory_inventory.py",
    "../device_usage_scope.py",
    "../accelerator_bootstrap.py",
)


def _append(hasher, value):
    for chunk in json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(value):
        hasher.update(chunk.encode("utf-8"))
    hasher.update(b"\n")


def _read_hardware_identity(device):
    # Existing read-only device descriptor, not a second discovery/controller.
    import torch
    from .execution_compatibility import _hardware
    return _hardware(torch.device(device))


_stable_hardware_identity = lru_cache(maxsize=2)(_read_hardware_identity)


def _hardware_identity(device):
    # CPU and integrated Metal hardware stay fixed for this process. Indexed
    # and optional accelerator routes can get a new device or runtime receipt
    # without changing their device string. Recheck their actual binding.
    if device in {"cpu", "mps"}:
        return _stable_hardware_identity(device)
    return _read_hardware_identity(device)


def _runtime_sha(brain):
    import torch
    from .trusted_backend_extensions import current_backend_fingerprint
    from .frozen_runtime_code import capture_frozen_runtime_code
    hasher, directory = hashlib.sha256(), Path(__file__).parent
    sources = _SOURCES + (("linux_vulkan_artifacts.py",) if sys.platform == "linux" else ())
    for name in sources:
        path = directory / name
        _append(hasher, [name, _source_sha(path)])
    for name in ("_native_draft_copy.so", "omni_standard_cpu_tiled_i8.dylib", "_standard_column_batch.so", "_native_zig_pcm24.so"):
        path = directory / name
        if path.is_file():
            _append(hasher, [name, _source_sha(path)])
    for subdirectory in (directory / "kernels", directory / "native"):
        if not subdirectory.is_dir(): continue
        for path in sorted(subdirectory.iterdir()):
            if path.is_file() and path.suffix in {".cpp", ".cu", ".cuh", ".hip", ".h", ".metal", ".metallib", ".comp", ".spv", ".txt", ".so", ".dylib", ".dll", ".json"}:
                _append(hasher, [str(path.relative_to(directory)), _source_sha(path)])
    _append(hasher, {"platform": [sys.implementation.name, platform.python_version(), sys.byteorder,
        platform.system(), platform.release(), platform.machine()], "hardware": _hardware_identity(str(brain.device)),
        "torch": [str(torch.__version__), torch.version.git_version, torch.version.cuda, torch.version.hip,
            hashlib.sha256(torch.__config__.show().encode()).hexdigest()],
        "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "determinism": [torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, torch.backends.cuda.matmul.allow_tf32],
        "backendExtensions": current_backend_fingerprint()})
    frozen_code = capture_frozen_runtime_code()
    if frozen_code is not None:
        _append(hasher, {"frozenRuntimeCode": frozen_code})
    return hasher.hexdigest()


def _model_sha(brain, operation):
    hasher, closure = hashlib.sha256(), operation["closure"]
    # The model source generation and serialized learning count distinguish
    # changed models without reading any weight or inventing an exact seal.
    _append(hasher, {"owner": str(brain.brain_id), "generation": getattr(brain, "mutable_state_manifest", None),
        "trainingSteps": getattr(brain, "counters", {}).get("training_steps"),
        "architecture": {name: getattr(brain.config, name, None) for name in
            ("architecture", "d_model", "n_layers", "n_heads", "vocab_size", "max_seq_len", "idea_dimensions")}})
    for identifier, module in closure["modules"].items():
        structural = {name: getattr(module, name) for name in _STRUCTURAL
            if type(getattr(module, name, None)) in {int, float, str, bool, tuple, list}}
        _append(hasher, [closure["names"][identifier], type(module).__module__, type(module).__name__, structural,
            [[name, list(value.shape), str(value.dtype)] for name, value in getattr(module, "_buffers", {}).items()
             if value is not None and name not in getattr(module, "_non_persistent_buffers_set", ())]])
    for name, region in closure.get("regions", ()):
        identity = region.identity
        _append(hasher, [name, identity.region_id, identity.parent_id, identity.generation_sha256])
    return hasher.hexdigest()


def _geometry_sha(operation):
    hasher = hashlib.sha256()
    context_range = operation.get("contextRange")
    for name in ("window", "cue", "attention_mask", "tensor"):
        value = operation.get(name)
        if value is None: continue
        shape = list(value.shape)
        # Retained decoding already declares its exact structural page/tile
        # range. Group only within that range, never shorten the real context.
        if name == "window" and context_range is not None and len(shape) == 2:
            shape[1] = [context_range["minimumTokens"], context_range["maximumTokens"]]
        _append(hasher, [name, shape, str(value.dtype)])
    _append(hasher, [context_range, operation.get("prefixGeometry"), operation.get("forwardGeometry"),
        operation.get("use_global_workspace"), operation.get("sampling", {}).get("top_k"),
        operation.get("sampling", {}).get("noise")])
    return hasher.hexdigest()


def make_native_speed_profile(ops, operation, review, candidates):
    brain = ops.brain
    # Opaque/old one-shot frontiers keep full ordinary qualification; a missing
    # structural binding never becomes a loose model-name-only profile.
    if not isinstance(operation.get("closure"), dict): return None
    count = len(operation["closure"]["modules"])
    with _profile_ram_scope(brain.resource_policy.reserve_ram(max(262144, count * 4096), "native speed-profile structural fingerprints")):
        fingerprint = profile_fingerprint(model_sha256=_model_sha(brain, operation), runtime_sha256=_runtime_sha(brain),
            geometry_sha256=_geometry_sha(operation), identity=operation["identity"], candidates=candidates)
        store = SpeedProfileStore(Path(brain.engine_path) / "state" / "native-speed-profiles.sqlite3",
            reserve_ram=brain.resource_policy.reserve_ram, require_disk=brain.resource_policy.require_disk)
        return NativeSpeedProfile(store, fingerprint, candidates)
