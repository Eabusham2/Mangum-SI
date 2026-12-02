"""Exact Ultra activity implementation seal, without changing old manifests.

The ordinary platform/Python/Torch/compiler-library declaration is reused, not
reimplemented. This one explicit dependency table adds the actual packed26,
six-role, paging and execution-gate sources plus each selected ABI2 binary.
It describes executable compatibility, never learned parameter identity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .execution_compatibility import capture_execution_compatibility, _digest
from .ultra_native_kernel import UltraProjectionExecutor, UltraNativeKernel
from .ultra_native_runtime import ultra_native_owners


ULTRA_EXECUTION_SOURCES = (
    "ultra_execution_compatibility.py", "native_projection_construction.py",
    "ultra_best_work_wave.py",
    "ultra_best_work_recall.py", "ultra_best_work_source.py",
    "ultra_activity_lifecycle.py", "ultra_best_work_cohort.py",
    "ultra_native_brain_host.py", "ultra_source_initialization.py", "ultra_native_budget.py",
    "ultra_native_construction.py", "ultra_native_factory.py", "ultra_native_execution.py",
    "ultra_native_auxiliary.py", "ultra_native_checkpoint.py", "ultra_native_neural_state.py",
    "ultra_native_rollback.py", "ultra_native_topology.py", "ultra_native_growth.py", "ultra_native_fingerprint.py",
    "ultra_native_growth_journal.py", "ultra_native_modality_table.py", "ultra_native_regional_layout.py",
    "ultra_geometry_journal.py", "ultra_native_geometry.py", "ultra_native_width.py", "ultra_native_width_layout.py", "ultra_connected_width.py",
    "ultra_native_router_geometry.py", "ultra_router_geometry_journal.py", "ultra_projection_coordinates.py",
    "ultra_projection_geometry.py", "ultra_recurrence_geometry.py", "ultra_width_activity.py", "ultra_history_geometry.py",
    "ultra_native_regional.py", "ultra_native_architecture.py", "native_action_kinds.py", "ultra_parameter_diagnostics.py",
    "ultra_action_outcome.py", "ultra_action_spatial.py", "ultra_tool_timing.py", "ultra_inherited_tool_timing.py", "chat_tool_observation.py",
    "ultra_native_runtime.py", "ultra_native_cortical_ownership.py", "ultra_native_cortical_runtime.py",
    "portable_lookahead.py", "ultra_lookahead.py", "heuristic_draft.py",
    "ultra_native_cortical_learning.py", "ultra_native_learning.py", "ultra_torch_cortex.py", "ultra_torch_coordination.py",
    "ultra_coordination_layout.py",
    "ultra_torch.py", "ultra_torch_layout.py", "ultra_torch_ops.py", "ultra_torch_growth.py", "ultra_torch_paged_state.py", "jsonl_span_runtime.py",
    "ultra_native_training.py", "ultra_working_continuation.py", "teach_fact.py", "training_randomness.py", "generation_history.py", "frozen_runtime_code.py", "drive_pool.py", "staged_readout.py", "staged_readout_projection.py", "staged_readout_round.py", "pure_generation_delta.py", "execution_instrumentation.py", "prefix_code_closure.py",
    "ultra_connected_ownership.py", "ultra_connected_native.py", "ultra_connected_activity.py",
    "ultra_connected_layout.py", "ultra_connected_host.py", "ultra_connected_device.py", "ultra_fresh_device.py", "ultra_connected_architecture.py", "ultra_connected_runtime.py",
    "ultra_connected_regions.py", "ultra_connected_birth.py", "ultra_connected_merge.py", "ultra_connected_slow.py", "ultra_inherited_execution.py",
    "ultra_connected_restore.py", "ultra_connected_execution_files.py", "ultra_inherited_binding.py", "ultra_inherited_authority.py", "ultra_connected_transaction.py",
    "ultra_connected_execution.py", "ultra_inherited_imagination.py", "ultra_connected_stop.py", "ultra_pending_ownership.py", "ultra_cursor_cache.py",
    "ultra_inherited_imagination_files.py", "ultra_inherited_imagination_restore.py",
    "ultra_inherited_imagination_generation.py", "ultra_inherited_imagination_job.py",
    "ultra_inherited_imagination_receipt.py",
    "ultra_inherited_imagination_observation.py",
    "ultra_inherited_imagination_publication.py", "root_metadata_publication.py",
    "root_result_handoff.py", "ultra_inherited_imagination_family.py", "ultra_inherited_imagination_deferred.py",
    "ultra_complete_commit.py",
    "connected_execution.py", "connected_execution_owner.py", "connected_transaction.py", "connected_runtime.py", "full_merge.py", "conversation_ledger.py",
    "memory_lifecycle.py", "slow_state_snapshot.py", "concept_id_views.py", "native_audio_chat.py",
    "ultra_connections.py", "ultra_paged_connections.py", "ultra_paged_activity.py",
    "ultra_paged_gradients.py", "ultra_native_kernel.py", "ultra_state_store.py", "checkpoint_read_ahead.py",
    "ultra_dynamics.py", "ultra_cortex.py", "ultra_temporal.py", "ultra_spiking.py",
    "ultra_substrate.py", "ultra_substrate_graph.py", "ultra_substrate_topology.py", "ultra_substrate_paging.py", "ultra_substrate_activity.py",
    "ultra_substrate_checkpoint.py", "ultra_substrate_mutation.py", "ultra_substrate_mutation_group.py", "ultra_verified_store_source.py", "ultra_sql_scratch.py",
    "ultra_paged_vsa_vectors.py", "ultra_vsa_vectors.py", "ultra_vsa_row.py", "ultra_episodic.py",
    "ultra_recurrent_controls.py", "ultra_coordination.py", "ultra_prediction.py", "ultra_learned_delays.py",
    "ultra_refinement.py", "ultra_native_refinement.py", "ultra_refinement_host.py", "ultra_qualified_refinement.py", "ultra_evolution_random.py",
    "ultra_evolution_anchor_coordinates.py",
    "ultra_contextual_episodes.py", "ultra_episode_replay.py", "ultra_slow_host.py", "ultra_slow_state_snapshot.py", "ultra_slow_recent.py",
    "ultra_live_clock.py", "ultra_live_video.py", "ultra_host_resources.py", "ultra_inventory.py",
    "ultra_device_convolution.py", "ultra_device_projection.py", "ultra_device_resources.py",
    "ultra_cpu_projection.py", "ultra_operator_kernel.py", "measured_cooperative_search.py", "basic_kernel_bindings.py",
    "ultra_device_activity.py", "ultra_native_device.py", "ultra_device_recurrence.py", "ultra_device_tensor_state.py",
    "ultra_app_activity.py", "ultra_device_sampling.py", "ultra_attention_tile.py",
    "ultra_device_modality_table.py",
    "ultra_device_working_restore.py", "ultra_complete_device.py", "ultra_composite_restore_source.py",
    "ultra_complete_state.py", "ultra_host_activity_state.py", "ultra_execution_checkpoint.py",
    "ultra_metadata_publication.py", "ultra_metadata_history.py", "ultra_metadata_identity.py", "ultra_complete_atomic.py",
    "ultra_live_host_snapshot.py", "ultra_execution_sources.py", "ultra_execution_tensor_writer.py", "ultra_execution_tensor_reader.py",
    "idle_speech.py", "idle_device_source.py", "idle_steering.py", "idle_saved_presentation.py", "idle_output_custody.py", "chat_output_wire.py", "standard_idle_checkpoint_fate.py", "ultra_complete_pending.py",
    "chat_output_custody.py", "chat_output_ram.py", "chat_saved_origin_refusal.py", "chat_finalization.py", "chat_finalization_tensor_reader.py", "chat_finalization_sources.py", "chat_finalization_checkpoint.py",
    "standard_regional.py", "standard_regional_layout.py", "standard_regional_history.py", "standard_regional_generation.py",
    "standard_regional_tensor_read.py", "standard_regional_learning.py",
    "standard_regional_replay.py",
    "standard_regional_eligibility.py",
    "standard_regional_feedback.py",
    "standard_action_selection.py", "standard_action_outcome.py",
    "online_replay.py",
    "packed_collective.py", "packed_collective_hooks.py", "packed_collective_tiles.py", "packed_gradient_tiles.py",
    "standard_native_architecture.py", "standard_native_factory.py", "standard_readiness.py", "standard_readiness.json",
    "standard_connected_runtime.py", "standard_connected_learning.py",
    "native_sensory_feedback.py", "standard_sensory.py", "standard_sensory_layout.py",
    "app_observation_content.py", "mcp_sampling.py", "mcp_sampling_media.py", "web_image_observation.py",
    "native_live_audio.py", "native_task_media.py", "speech_training.py", "weight_space.py", "weight_space_actions.py", "weight_programming.py", "fresh_attention.py", "unlearning_sources.py", "unlearning_fence.py", "unlearning_ledger.py", "unlearning_replay.py", "unlearning_private.py", "basic_evolution_checkpoint.py",
    "ultra_working_state.py", "ultra_private_restore.py", "ultra_sqlite_state.py", "ultra_whole_brain_catalog.py",
    "ultra_native_identity.py", "ultra_identity_rebind.py", "ultra_parent_rebind.py", "ultra_identity_provenance.py", "ultra_private_parent.py",
    "ultra_connected_complete_header.py", "ultra_complete_group.py", "ultra_complete_abort.py", "ultra_held_fingerprint.py", "ultra_connected_complete.py",
    "ultra_inspection_connected.py", "ultra_cortical_inspection.py", "ultra_substrate_inspection.py",
    "ultra_inspection_memory_sources.py",
    "ultra_private_recall.py", "ultra_private_sampling.py",
    "ultra_checkpoint_noop.py",
    "spiking.py", "liquid.py", "modalities.py", "operation_auto_policy.py",
    "chat_continuation.py", "chat_steering.py", "recent_token_activity.py", "temporary_steering_context.py", "tokenizer.py", "exact_prefix_reuse.py",
    "kernels/ultra_weighted_ternary.cpp", "kernels/ultra_weighted_ternary.metal",
    "native_token_sampling.py", "utf8_text_boundary.py", "ultra_device_sampling.py",
    "metal_packed_i8_matrix.py", "kernels/packed_i8_matrix.metal", "cooperative_projection.py",
    "cuda_packed_integer.py", "kernels/packed_device_integer.h", "kernels/packed_device_integer.cu",
    "prefix_feature_bank.py",
    "metal_compile_mode.py",
    "ultra_float_projection_kernel.py", "native_device_residency.py", "process_device_usage.py",
    "connected_prefix_bank.py", "connected_prefix_codec.py",
    "ultra_packed_slices.py",
    "paged_read_session.py",
    "persistent_prefix_reuse.py", "working_page_records.py", "ultra_packed_tile_cache.py", "ultra_direct_activity.py", "checkpoint_cache_anchor.py",
    "vulkan_packed_integer.py", "shared_resource_ledger.py", "native_core_paging.py",
    "persistent_cache_auth.py", "trusted_backend_extensions.py", "../cache_auth_bootstrap.py", "video_frame_preparation.py",
    "native_speed_calibration.py", "bounded_tensor_io.py", "authenticated_prefix_index.py",
    "standard_measured_projection.py", "measured_cooperative_search.py", "mps_prefix_feature_bank.py",
    "kernels/packed_vulkan_integer.h", "kernels/packed_vulkan_integer.comp",
    "kernels/packed_vulkan_integer.cpp",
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
    "../managed_memory_inventory.py",
    "../device_usage_scope.py",
    "../accelerator_bootstrap.py",
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _executors(owners):
    result = []
    for owner in owners:
        executor = owner.executor
        if type(executor) is not UltraProjectionExecutor:
            raise ValueError("exact Ultra activity requires a supported actual projection executor")
        kernel = executor.native
        if kernel is not None:
            if type(kernel) is not UltraNativeKernel or _digest(kernel.path) != kernel.sha256:
                raise ValueError("exact Ultra activity kernel no longer matches its verified ABI2 binary")
        result.append((owner.owner_id, executor.status()))
    return tuple(result)


def capture_ultra_execution_compatibility(root, device="cpu"):
    """Descriptor3 and typed activity share this same exported seal API."""
    from .ultra_native_cortical_runtime import execution_read, _regions, VERSION as activity_protocol
    from .ultra_torch_cortex import VERSION as cortical_protocol
    with execution_read(root, kind="snapshot"):
        owners = ultra_native_owners(root)
        regions = _regions(root)
        controls = regions[0].control_owner
        size = 4 * 1024 * 1024 + len(owners) * 2048
        lease = regions[0].resources.acquire(size, "Ultra exact implementation compatibility proof")
        declaration = None
        try:
            executors = _executors(owners)
            directory = Path(__file__).parent
            base = capture_execution_compatibility(device)
            sources = {name: _digest(directory / name) for name in ULTRA_EXECUTION_SOURCES}
            if _executors(owners) != executors or ultra_native_owners(root) != owners:
                raise RuntimeError("Ultra executor/owner closure changed during compatibility capture")
            declaration = {"format": "omni-ultra-exact-activity-runtime", "version": 1,
                "baseRuntimeSha256": base["sha256"], "sources": sources,
                "projectionExecutors": executors, "nativeKernelAbi": 2,
                "activityProtocol": "ultra-generation-v1", "activityStateVersion": activity_protocol,
                "corticalCursorProtocol": cortical_protocol, "nativeRoleQueueProtocol": 1}
            return {"declaration": declaration, "sha256": hashlib.sha256(_canonical(declaration)).hexdigest()}
        finally:
            controls.retire(lease, declaration, size)


def require_ultra_execution_compatibility(expected_sha256, root, device="cpu"):
    if (type(expected_sha256) is not str or len(expected_sha256) != 64 or
            any(value not in "0123456789abcdef" for value in expected_sha256)):
        raise ValueError("Ultra activity lost its exact implementation compatibility binding")
    actual = capture_ultra_execution_compatibility(root, device)
    if actual["sha256"] != expected_sha256:
        raise ValueError("Ultra activity cannot execute on changed source, platform, Python/Torch/compiler ABI, threads or packed kernel")
    return actual


__all__ = ["ULTRA_EXECUTION_SOURCES", "capture_ultra_execution_compatibility", "require_ultra_execution_compatibility"]
