"""Select an exact training epoch without assuming a particular batch size."""

from pathlib import Path
from omegaconf import OmegaConf


def evaluation_checkpoint(public, benchmark, explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    epoch = OmegaConf.select(
        public, f"evaluation.{benchmark}.checkpoint_epoch",
        default=35 if benchmark == "libero" else 30,
    )
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise ValueError(f"evaluation.{benchmark}.checkpoint_epoch must be a positive integer")
    directory = OmegaConf.select(public, "evaluation.checkpoint_dir")
    if directory:
        directory = Path(directory)
    elif public.assets.stage2_checkpoint:
        directory = Path(public.assets.stage2_checkpoint).expanduser().parent.parent
    else:
        directory = Path(public.run.output_root) / public.run.name
    directory = directory.expanduser().resolve()
    config_path = directory / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Cannot select epoch {epoch}: missing {config_path}. "
            "Set evaluation.checkpoint_dir to a Stage 2 training output directory "
            "or pass --checkpoint to select a file explicitly."
        )
    saved = OmegaConf.load(config_path)
    if not str(OmegaConf.select(saved, "framework.name", default="")).endswith("Stage2"):
        raise ValueError(f"Evaluation requires Stage 2 training metadata: {config_path}")
    steps_per_epoch = OmegaConf.select(saved, "trainer.steps_per_epoch")
    if isinstance(steps_per_epoch, bool) or not isinstance(steps_per_epoch, int) or steps_per_epoch <= 0:
        raise ValueError(
            f"Missing or invalid trainer.steps_per_epoch in {config_path}; "
            "pass --checkpoint explicitly rather than guessing an epoch."
        )
    step = epoch * steps_per_epoch
    checkpoint = directory / "checkpoints" / f"steps_{step}_pytorch_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing epoch-{epoch} checkpoint (step {step}): {checkpoint}. "
            "Finish/save that epoch, choose another evaluation.checkpoint_dir, "
            "or pass --checkpoint explicitly. final_model is not assumed to be this epoch."
        )
    return checkpoint
