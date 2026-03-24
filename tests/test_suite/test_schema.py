"""Tests for prompt schema."""

from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import EntitySpec, EventSpec, InteractionLevel, SceneType


def test_prompt_spec_minimal():
    p = PromptSpec(prompt_id="test", text="A cat sits on a mat.")
    assert p.prompt_id == "test"
    assert p.scene_type == SceneType.GENERAL
    assert p.interaction_level == InteractionLevel.L1_INTRA_OBJECT
    assert len(p.entities) == 0
    assert len(p.events) == 0


def test_prompt_spec_full():
    p = PromptSpec(
        prompt_id="test_full",
        text="A ball rolls and hits a glass.",
        scene_type=SceneType.GENERAL,
        interaction_level=InteractionLevel.L2_INTER_OBJECT,
        entities=[
            EntitySpec(name="ball", expected_actions=["roll", "hit"]),
            EntitySpec(name="glass", expected_actions=["fall"]),
        ],
        events=[
            EventSpec(description="ball rolls", order=1),
            EventSpec(description="ball hits glass", order=2, expected_outcome="glass falls"),
        ],
    )
    assert len(p.entities) == 2
    assert len(p.events) == 2
    assert p.events[0].order < p.events[1].order
