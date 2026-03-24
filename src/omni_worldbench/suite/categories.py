"""Scene type and interaction level definitions."""

from omni_worldbench.types import InteractionLevel, SceneType

# Re-export for convenience
__all__ = ["SceneType", "InteractionLevel"]

SCENE_TYPE_DESCRIPTIONS = {
    SceneType.GENERAL: "General everyday scenes",
    SceneType.AUTONOMOUS_DRIVING: "Autonomous driving scenarios (DriveLM)",
    SceneType.ROBOTICS: "Embodied robotics tasks (InternData-A1)",
    SceneType.GAME: "Game and simulation environments (Sekai)",
}

INTERACTION_LEVEL_DESCRIPTIONS = {
    InteractionLevel.L1_INTRA_OBJECT: "Effects within a single object (e.g., optical phenomena)",
    InteractionLevel.L2_INTER_OBJECT: "Direct influence between objects (e.g., collision, heating)",
    InteractionLevel.L3_ENVIRONMENT: "Environment-scale chain reactions",
}
