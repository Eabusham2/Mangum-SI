"""Torch-free native cortical gate/delay codebook and initial codes.

This is shared by trusted pre-construction sizing and the actual native
operator. Each family is one signed26 int8 code plus one int16 remainder per
role/neuron; no saved document can replace these physical ranges.
"""

COORDINATION_RANGES = {
    "gate_bias": (-1., 1.),
    "gate_input": (-1., 1.),
    "gate_feedback": (-1., 1.),
    "gate_state": (-1., 1.),
    "gate_pending": (-1., 1.),
    "transmission_delay": (0., 26.),
}
INITIAL_CODES = {"gate_bias": 26, "gate_input": 0, "gate_feedback": 0,
    "gate_state": 0, "gate_pending": 0, "transmission_delay": -26}

__all__ = ["COORDINATION_RANGES", "INITIAL_CODES"]
