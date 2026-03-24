# Omni-WorldBench

A comprehensive, interaction-centric evaluation benchmark for video-based world models.

Based on the paper: _"Omni-WorldBench: Towards a Comprehensive Interaction-Centric Evaluation for World Models"_ ([arXiv:2603.22212](https://arxiv.org/abs/2603.22212))

## Overview

Omni-WorldBench evaluates world models (video generation models) on their ability to faithfully represent **how interactions drive state transitions across space and time** — going beyond conventional visual quality metrics like FID and FVD.

The benchmark consists of two components:

- **Omni-WorldSuite** — A structured prompt suite (1,068 prompts) organized by scene type and interaction complexity level
- **Omni-Metric** — An evaluation framework with **13 metrics across 4 dimensions**, plus an integrated AgenticScore

### Evaluation Dimensions

| Dimension           | Metrics                                                                                 | Description                                      |
| ------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------ |
| **Quality**         | Imaging Quality, Temporal Flicker, Motion Smoothness, Content Alignment, Dynamic Degree | Standard video generation quality                |
| **Controllability** | Camera Control, Object Control, Scene Transition                                        | How well the model follows instructions          |
| **Interaction**     | InterStab-L, InterStab-N, InterCov, InterOrder                                          | Causal interaction fidelity (novel contribution) |
| **Agentic**         | AgenticScore                                                                            | MLLM-based adaptive composite score              |

### Key Formulas

- **InterStab-L**: `s(i,j) = 0.5 × [SSIM_gray(I_i, I_j) + cos(φ(I_i), φ(I_j))]` — Long-term stability with dynamic gating
- **InterStab-N**: `exp(-E_non / (β × min(H, W)))` — Non-target region stability
- **InterCov**: `(1/|O|) × Σ I(v_o = 1)` — VLM-verified semantic validity of interaction outcomes
- **InterOrder**: `2K_s / (K(K-1))` — Temporal ordering accuracy of causal events
- **AgenticScore**: `w₁A_I + w₂A_G + w₃A_C` — Adaptively weighted composite via MLLM

## Installation

```bash
# Core (CPU-only, no VLM)
pip install .

# With PyTorch + CLIP (for content alignment, optical flow)
pip install ".[torch,clip]"

# With VLM backends
pip install ".[vlm-openai]"     # OpenAI GPT-4o
pip install ".[vlm-anthropic]"  # Anthropic Claude

# Everything
pip install ".[all]"

# Development
pip install ".[dev]"
```

## Quick Start

### Evaluate a single video

```bash
omni-worldbench evaluate-single \
  --video path/to/video.mp4 \
  --prompt "A ball rolls across a table and knocks over a glass" \
  --vlm-backend mock \
  --device cpu
```

### Evaluate a batch

```bash
omni-worldbench evaluate \
  --video-dir path/to/videos/ \
  --prompt-suite path/to/prompts.json \
  --vlm-backend openai \
  --vlm-model gpt-4o \
  --output-dir ./results \
  --format both
```

### List available metrics

```bash
omni-worldbench list-metrics
```

### Python API

```python
from omni_worldbench.config import EvalConfig
from omni_worldbench.pipeline.evaluator import OmniWorldBenchEvaluator
from omni_worldbench.suite.schema import PromptSpec

config = EvalConfig()
config.vlm.type = "openai"
config.extraction.device = "cuda"

evaluator = OmniWorldBenchEvaluator(config)

prompt = PromptSpec(
    prompt_id="demo",
    text="A robot arm picks up a red block and places it on a blue block",
)

result = evaluator.evaluate_video("generated_video.mp4", prompt)
print(f"Composite Score: {result.composite_score:.3f}")

for dim_name, dim_result in result.dimensions.items():
    print(f"  {dim_name}: {dim_result.score:.3f}")
    for m_name, m_result in dim_result.metric_results.items():
        print(f"    {m_name}: {m_result.score:.3f}")
```

## Prompt Suite Format

Prompts are defined as JSON:

```json
[
  {
    "prompt_id": "general_001",
    "text": "A ball rolls across a table and knocks over a glass",
    "scene_type": "general",
    "interaction_level": "L2_inter_object",
    "entities": [
      { "name": "ball", "expected_actions": ["roll", "hit"] },
      { "name": "glass", "expected_actions": ["fall"] }
    ],
    "events": [
      { "description": "ball starts rolling", "order": 1 },
      {
        "description": "ball hits glass",
        "order": 2,
        "expected_outcome": "glass falls over"
      },
      { "description": "glass falls over", "order": 3 }
    ]
  }
]
```

### Scene Types

- `general` — Everyday scenes
- `autonomous_driving` — Driving scenarios
- `robotics` — Embodied manipulation tasks
- `game` — Game/simulation environments

### Interaction Levels

- `L1_intra_object` — Effects within a single object (e.g., light refraction)
- `L2_inter_object` — Direct influence between objects (e.g., collision)
- `L3_environment` — Environment-scale chain reactions

## VLM Backends

Metrics like InterCov, InterOrder, ObjectControl, and AgenticScore require a VLM backend:

| Backend        | Config                    | Required Package |
| -------------- | ------------------------- | ---------------- |
| Mock (testing) | `--vlm-backend mock`      | None             |
| OpenAI         | `--vlm-backend openai`    | `openai`         |
| Anthropic      | `--vlm-backend anthropic` | `anthropic`      |

Set the appropriate API key environment variable (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`).

## Architecture

```
src/omni_worldbench/
├── suite/           # Prompt management (schema, loader, filtering)
├── extraction/      # Optical flow (RAFT/Farneback), camera motion, entity tracking
├── metrics/
│   ├── quality/         # 5 video quality metrics
│   ├── controllability/ # 3 control metrics
│   ├── interaction/     # 4 interaction fidelity metrics (paper's core)
│   └── agentic/         # AgenticScore (3 agents + adaptive weighting)
├── backends/        # Pluggable VLM backends (OpenAI, Anthropic, Mock)
├── pipeline/        # Evaluation orchestrator, runner, aggregator
├── reporting/       # JSON/CSV export, console tables, leaderboard
├── video/           # Video I/O and preprocessing
└── cli.py           # CLI interface
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Skip GPU/API tests
pytest tests/ -v -m "not gpu and not api"
```

## License

MIT
