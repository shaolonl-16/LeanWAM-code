"""Per-loss parameter-gradient norms without touching optimizer gradients."""

import torch
import torch.distributed as dist


class LossGradientMonitor:
    """Probe one shared block before the normal backward on sampled optimizer steps."""

    def __init__(
        self, block, loss_weights, *, label, block_path, interval, accumulation_steps=1, process_group=None
    ):
        self.parameters = tuple((p for p in block.parameters() if p.requires_grad))
        if not self.parameters:
            raise ValueError(f"Gradient monitoring block has no trainable parameters: {block_path}")
        if interval <= 0 or accumulation_steps <= 0:
            raise ValueError("Gradient monitoring interval and accumulation steps must be positive")
        self.loss_weights = dict(loss_weights)
        self.label, self.block_path = (label, block_path)
        self.interval, self.accumulation_steps = (interval, accumulation_steps)
        self.process_group = process_group
        self._step = None
        self._sums = {}

    def measure(self, losses, *, step, sync_gradients):
        """Return raw/weighted L2 norms at the update boundary, on every rank."""
        if step % self.interval:
            return {}
        if self._step not in (None, step):
            raise RuntimeError("Gradient monitor missed an optimizer-update boundary")
        self._step = step
        for name in self.loss_weights:
            loss = losses[name]
            if loss.numel() != 1:
                raise ValueError(f"Gradient monitoring requires a scalar {name}")
            gradients = (
                torch.autograd.grad(loss, self.parameters, retain_graph=True, allow_unused=True)
                if loss.requires_grad
                else (None,) * len(self.parameters)
            )
            vector = torch.cat(
                [
                    (
                        g.detach().float().reshape(-1)
                        if g is not None
                        else torch.zeros(p.numel(), device=p.device, dtype=torch.float32)
                    )
                    for p, g in zip(self.parameters, gradients)
                ]
            )
            del gradients
            vector.div_(self.accumulation_steps)
            if name not in self._sums:
                self._sums[name] = vector
            else:
                self._sums[name].add_(vector)
        if not sync_gradients:
            return {}
        metrics = {}
        for name, weight in self.loss_weights.items():
            vector = self._sums[name]
            if dist.is_initialized():
                dist.all_reduce(vector, group=self.process_group)
                vector.div_(dist.get_world_size(self.process_group))
            norm = torch.linalg.vector_norm(vector).item()
            metrics[f"loss_grad_norm/{self.label}/{name}"] = norm
            metrics[f"weighted_loss_grad_norm/{self.label}/{name}"] = abs(weight) * norm
        self._sums.clear()
        self._step = None
        return metrics


def build_loss_gradient_monitor(model, cfg, *, accumulation_steps=1, process_group=None):
    """Select the actual last retained block, never a hard-coded layer index."""
    if not cfg.trainer.get("log_loss_grad_norm", False):
        return None
    name = cfg.framework.name
    if name == "LeanWAMStage1":
        path = "future_extractor.qformer.blocks"
        label = "fe_last_block"
        names = ("action", "video", "semantic", "geometric")
    elif name == "LeanWAMStage2":
        path = "qwen_vl_interface.model.model.language_model.layers"
        label = "qwen_last_block"
        names = ("action", "distill_fe", "distill_video")
    else:
        return None
    blocks = model.get_submodule(path)
    if len(blocks) == 0:
        raise ValueError(f"Gradient monitoring found no blocks at {path}")
    frequency = int(cfg.trainer.logging_frequency)
    interval = int(cfg.trainer.get("loss_grad_norm_interval", 0)) or frequency
    if frequency <= 0 or interval <= 0 or interval % frequency:
        raise ValueError(
            "loss_grad_norm_interval must be 0 (logging_frequency) or a positive multiple of logging_frequency"
        )
    weights = cfg.framework.future_extractor.loss_weights
    from leanwam.models.spec import active_losses

    enabled = active_losses(cfg.framework, 1 if name == "LeanWAMStage1" else 2)
    return LossGradientMonitor(
        blocks[-1],
        {f"{key}_loss": float(weights[key]) for key in names if enabled[key]},
        label=label,
        block_path=f"{path}.{len(blocks) - 1}",
        interval=interval,
        accumulation_steps=accumulation_steps,
        process_group=process_group,
    )
