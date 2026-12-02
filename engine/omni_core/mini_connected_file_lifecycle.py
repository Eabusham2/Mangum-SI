"""One regional lifecycle effect for a completely learned media record."""
import torch

from .parameter_diagnostics import native_parameter_read_only


RECORD_IMPORTANCE = .82


def record_lifecycle_admission(region, learned):
    identity = region.identity
    return {"regionId": identity.region_id, "sourceParentId": identity.parent_id,
        "assembly_id": f"{identity.region_id}/{learned['assembly_id']}", "novelty": learned["novelty"]}


@torch.no_grad()
def settle_file_media_lifecycle(brain, admitted, loss, *, kind, cancelled):
    if not getattr(brain, "_mini_connected_regional_lifecycles", None):
        return ()
    from .mini_connected_lifecycle_runtime import settle_regional_admissions

    if cancelled():
        raise InterruptedError("Connected Mini file sensory lifecycle stopped before measurement")
    cortex = brain._mini_connected_cortex
    with brain.resource_policy.reserve_ram(65536 + 8 * brain.memory.dimensions + 24 * sum(cortex.widths),
                                           "Connected Mini whole-record lifecycle readout"):
        with native_parameter_read_only():
            cue, count = brain.memory._media_reference_cues(row["assembly_id"] for row in admitted)
            if cue is None or count != len(cortex.widths) or count != len(admitted):
                raise ValueError("Connected Mini file lifecycle requires every original whole-record assembly")
            idea = torch.tanh(cortex.memory_bridge(cue.reshape(1, -1)))
            spiking = {}
            if brain.config.spiking_dynamics:
                steps, threshold = 2, 0.
                if brain.config.liquid_dynamics:
                    state = torch.cat([region.liquid_state.detach() for region in cortex._require()], dim=-1)
                    _, controls = cortex.liquid(idea, state=state, elapsed=1.)
                    steps = max(2, int(round(float(controls["ponder_scale"].mean()))))
                    threshold = tuple(float(offset) for offset in controls["threshold_offset"][0])
                idea, spiking = cortex.route(idea, steps=steps, learn=False, threshold_offset=threshold)
        # Use the actual completed record's objective, not text preview loss
        # or a second training/replay pass over any of the file's windows.
        return settle_regional_admissions(brain, admitted, {"idea": idea, "spiking": spiking, "training": {"loss": loss}},
            source=f"media-{kind}", importance=RECORD_IMPORTANCE, cancelled=cancelled)
