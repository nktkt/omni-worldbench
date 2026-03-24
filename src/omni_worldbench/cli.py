"""CLI interface for Omni-WorldBench."""

from __future__ import annotations

from pathlib import Path

import click


@click.group()
@click.version_option()
def main():
    """Omni-WorldBench: Interaction-centric evaluation for world models."""
    pass


@main.command()
@click.option("--config", type=click.Path(exists=True), default=None, help="YAML config file")
@click.option("--video-dir", type=click.Path(exists=True), required=True, help="Directory of videos")
@click.option("--prompt-suite", type=click.Path(exists=True), required=True, help="Prompt suite JSON")
@click.option("--dimensions", type=str, default=None, help="Comma-separated dimensions to evaluate")
@click.option("--vlm-backend", type=str, default=None, help="VLM backend type")
@click.option("--vlm-model", type=str, default=None, help="VLM model name")
@click.option("--output-dir", type=click.Path(), default="./results", help="Output directory")
@click.option("--device", type=str, default=None, help="Device (cpu/cuda)")
@click.option("--num-frames", type=int, default=None, help="Number of frames to sample")
@click.option("--format", "output_format", type=click.Choice(["json", "csv", "both"]), default="json")
def evaluate(config, video_dir, prompt_suite, dimensions, vlm_backend, vlm_model,
             output_dir, device, num_frames, output_format):
    """Evaluate videos against a prompt suite."""
    from omni_worldbench.config import EvalConfig
    from omni_worldbench.pipeline.evaluator import OmniWorldBenchEvaluator
    from omni_worldbench.reporting.report import export_csv, print_summary
    from omni_worldbench.reporting.results import save_results
    from omni_worldbench.suite.loader import PromptSuiteLoader

    # Load config
    if config:
        eval_config = EvalConfig.from_yaml(config)
    else:
        eval_config = EvalConfig()

    # Override from CLI flags
    if dimensions:
        eval_config.metrics.dimensions = dimensions.split(",")
    if vlm_backend:
        eval_config.vlm.type = vlm_backend
    if vlm_model:
        eval_config.vlm.model = vlm_model
    if device:
        eval_config.extraction.device = device
    if num_frames:
        eval_config.num_frames = num_frames
    eval_config.output_dir = Path(output_dir)

    # Load prompts
    loader = PromptSuiteLoader.from_json(prompt_suite)
    click.echo(f"Loaded {len(loader)} prompts")

    # Match videos to prompts
    video_dir = Path(video_dir)
    video_files = sorted(video_dir.glob("*.mp4")) + sorted(video_dir.glob("*.avi"))
    click.echo(f"Found {len(video_files)} videos")

    # Match videos to prompts by index
    pairs = []
    prompts = loader.prompts
    for i, video_path in enumerate(video_files):
        if i < len(prompts):
            pairs.append((video_path, prompts[i]))

    if len(video_files) != len(prompts):
        click.echo(
            f"Warning: {len(video_files)} videos vs {len(prompts)} prompts. "
            f"Paired {len(pairs)} by index."
        )

    if not pairs:
        click.echo("No video-prompt pairs found. Ensure video filenames match prompt IDs.")
        return

    # Evaluate
    evaluator = OmniWorldBenchEvaluator(eval_config)
    results = evaluator.evaluate_batch(pairs)

    # Output
    print_summary(results)

    out = eval_config.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if output_format in ("json", "both"):
        save_results(results, out / "results.json")
        click.echo(f"Results saved to {out / 'results.json'}")

    if output_format in ("csv", "both"):
        export_csv(results, out / "results.csv")
        click.echo(f"CSV saved to {out / 'results.csv'}")


@main.command()
@click.option("--video", type=click.Path(exists=True), required=True, help="Video file path")
@click.option("--prompt", type=str, required=True, help="Text prompt")
@click.option("--config", type=click.Path(exists=True), default=None, help="YAML config file")
@click.option("--vlm-backend", type=str, default="mock", help="VLM backend type")
@click.option("--device", type=str, default="cpu", help="Device")
def evaluate_single(video, prompt, config, vlm_backend, device):
    """Evaluate a single video."""
    from omni_worldbench.config import EvalConfig
    from omni_worldbench.pipeline.evaluator import OmniWorldBenchEvaluator
    from omni_worldbench.reporting.report import print_summary
    from omni_worldbench.suite.schema import PromptSpec

    if config:
        eval_config = EvalConfig.from_yaml(config)
    else:
        eval_config = EvalConfig()

    eval_config.vlm.type = vlm_backend
    eval_config.extraction.device = device

    prompt_spec = PromptSpec(prompt_id="single", text=prompt)
    evaluator = OmniWorldBenchEvaluator(eval_config)
    result = evaluator.evaluate_video(video, prompt_spec)
    print_summary([result], title="Single Video Evaluation")


@main.command()
def list_metrics():
    """List all available metrics."""
    from rich.console import Console
    from rich.table import Table

    from omni_worldbench.registry import discover_all, list_metrics as _list

    discover_all()
    console = Console()
    table = Table(title="Available Metrics")
    table.add_column("Name", style="cyan")
    table.add_column("Dimension", style="magenta")
    table.add_column("Requires VLM", justify="center")
    table.add_column("Requires Extraction", style="dim")

    for name, cls in sorted(_list().items()):
        table.add_row(
            name,
            cls.dimension,
            "Yes" if cls.requires_vlm else "No",
            ", ".join(cls.requires_extraction) if cls.requires_extraction else "-",
        )

    console.print(table)


if __name__ == "__main__":
    main()
