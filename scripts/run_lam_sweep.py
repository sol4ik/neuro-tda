"""
Run a sweep over loss.lam values (0.0 → 1.0, step 0.1).

Each experiment is saved to its own sub-directory inside ``output_dir``:
    <output_dir>/lam_<value>/config.yaml   – patched config
    <output_dir>/lam_<value>/...           – tensorboard events, best_model.pt

Usage:
    python run_lam_sweep.py [OPTIONS] [CONFIG]
"""
import copy
import subprocess
import sys
from pathlib import Path

import typer
import yaml
from loguru import logger

app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def main(
    config: Path = typer.Argument(
        Path("configs/alexnet_classification.yaml"),
        help="Base experiment config YAML.",
    ),
    train_script: Path = typer.Option(
        Path("train.py"),
        "--train-script", "-t",
        help="Training script to invoke for each run.",
    ),
    output_dir: Path = typer.Option(
        Path("runs/lam_sweep"),
        "--output-dir", "-o",
        help="Root directory where per-experiment sub-directories are created.",
    ),
    lam_min: float = typer.Option(0.0, "--lam-min", help="Start of lam range (inclusive)."),
    lam_max: float = typer.Option(1.0, "--lam-max", help="End of lam range (inclusive)."),
    lam_step: float = typer.Option(0.1, "--lam-step", help="Step size for lam interpolation."),
):
    n_steps = round((lam_max - lam_min) / lam_step)
    lam_values = [round(lam_min + i * lam_step, 10) for i in range(n_steps + 1)]

    logger.info(f"Base config : {config}")
    logger.info(f"Train script: {train_script}")
    logger.info(f"Output dir  : {output_dir}")
    logger.info(f"lam values  : {lam_values}")

    with open(config) as f:
        base_cfg = yaml.safe_load(f)

    base_run_name = Path(base_cfg["tensorboard"]["log_dir"]).name

    for lam in lam_values:
        run_name = f"{base_run_name}_lam={lam:.10g}"
        exp_dir = output_dir / run_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        cfg = copy.deepcopy(base_cfg)
        cfg["loss"]["lam"] = round(lam, 10)
        cfg["tensorboard"]["log_dir"] = str(exp_dir)
        cfg["tensorboard"]["run_name"] = run_name

        cfg_path = exp_dir / "config.yaml"
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False)

        logger.info(f"Starting experiment  lam={lam:.10g}  →  {exp_dir}")
        subprocess.run([sys.executable, str(train_script), str(cfg_path)], check=True)
        logger.info(f"Finished experiment  lam={lam:.10g}")

    logger.info("Sweep complete.")


if __name__ == "__main__":
    app()
