"""Normalization constants and default hyperparameters."""

# InterStab-N beta parameter (controls sensitivity to non-target motion)
INTERSTAB_N_BETA = 0.05

# InterStab-L dynamic gating: minimum flow magnitude to consider video non-static
INTERSTAB_L_FLOW_THRESHOLD = 0.5

# InterStab-L: minimum frame gap for long-term pairs
INTERSTAB_L_MIN_GAP = 8

# Default number of frames to sample for VLM-based metrics
VLM_DEFAULT_NUM_FRAMES = 8

# Scene transition detection threshold (HSV diff)
SCENE_TRANSITION_THRESHOLD = 30.0

# Normalization ranges for metrics (min, max) - empirically calibrated
METRIC_NORM_RANGES: dict[str, tuple[float, float]] = {
    "imaging_quality": (0.0, 1.0),
    "temporal_flicker": (0.0, 1.0),
    "motion_smoothness": (0.0, 1.0),
    "content_alignment": (0.0, 1.0),
    "dynamic_degree": (0.0, 1.0),
    "camera_control": (0.0, 1.0),
    "object_control": (0.0, 1.0),
    "scene_transition": (0.0, 1.0),
    "interstab_l": (0.0, 1.0),
    "interstab_n": (0.0, 1.0),
    "intercov": (0.0, 1.0),
    "interorder": (0.0, 1.0),
}

# Default dimension weights for composite score (equal weighting)
# "agentic" is excluded since AgenticScore is a separate composite metric
DEFAULT_DIMENSION_WEIGHTS = {
    "quality": 1.0 / 3,
    "controllability": 1.0 / 3,
    "interaction": 1.0 / 3,
}

# All valid dimension names
VALID_DIMENSIONS = {"quality", "controllability", "interaction", "agentic"}
