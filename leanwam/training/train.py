# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""
import json
import math
import os
import time
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from leanwam.data import build_dataloader
from leanwam.models.base import build_framework
from leanwam.training.config_tracker import AccessTrackedConfig, wrap_config
from leanwam.training.loss_grad_monitor import build_loss_gradient_monitor
from leanwam.training.trainer_tools import TrainerUtils, build_lr_scheduler, build_param_lr_groups

deepspeed_plugin = None if os.environ.get("LEANWAM_DISABLE_DEEPSPEED") == "1" else DeepSpeedPlugin()
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin)
accelerator.print(accelerator.state)


def _unwrap_model(accelerator, model):
    """Avoid importing a broken optional DeepSpeed install in single-GPU mode."""
    if os.environ.get("LEANWAM_DISABLE_DEEPSPEED") == "1":
        return model.module if hasattr(model, "module") else model
    return accelerator.unwrap_model(model)


def _get_state_dict(accelerator, model):
    if os.environ.get("LEANWAM_DISABLE_DEEPSPEED") == "1":
        return _unwrap_model(accelerator, model).state_dict()
    return accelerator.get_state_dict(model)


os.environ["TOKENIZERS_PARALLELISM"] = "false"
logger = get_logger(__name__)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)
    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)
    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)
    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()
    return vla_train_dataloader


def resolve_epoch_schedule(cfg, dataloader: DataLoader, accelerator: Accelerator) -> None:
    """Resolve epoch-based settings before constructing the LR scheduler.

    ``dataloader`` has not been sharded by Accelerate yet.  Its length is the
    number of per-device micro-batches for one unsharded pass, so divide by
    world size and gradient accumulation to obtain optimizer updates/epoch.
    """
    configured_accumulation = int(cfg.trainer.get("gradient_accumulation_steps", 1))
    if configured_accumulation != accelerator.gradient_accumulation_steps:
        raise ValueError(
            f"trainer.gradient_accumulation_steps does not match Accelerate/DeepSpeed: {configured_accumulation} != {accelerator.gradient_accumulation_steps}. Keep both at the same value so epoch and LR schedules remain correct."
        )
    save_after_epochs = float(cfg.trainer.get("save_after_epochs", 0))
    if not math.isfinite(save_after_epochs) or save_after_epochs < 0:
        raise ValueError("trainer.save_after_epochs must be finite and nonnegative")
    num_epochs = cfg.trainer.get("num_train_epochs", None)
    if num_epochs is None:
        if save_after_epochs > 0:
            raise ValueError("trainer.save_after_epochs requires trainer.num_train_epochs")
        return
    num_epochs = float(num_epochs)
    if num_epochs <= 0:
        raise ValueError(f"trainer.num_train_epochs must be positive, got {num_epochs}")
    if dataloader.drop_last:
        per_rank_micro_batches = len(dataloader) // accelerator.num_processes
    else:
        per_rank_micro_batches = math.ceil(len(dataloader) / accelerator.num_processes)
    updates_per_epoch = math.ceil(per_rank_micro_batches / accelerator.gradient_accumulation_steps)
    if updates_per_epoch <= 0:
        raise ValueError("The selected training dataset produced zero batches.")
    cfg.trainer.steps_per_epoch = updates_per_epoch
    cfg.trainer.max_train_steps = math.ceil(num_epochs * updates_per_epoch)
    cfg.trainer.save_after_steps = math.floor(save_after_epochs * updates_per_epoch)
    warmup_ratio = cfg.trainer.get("warmup_ratio", None)
    if warmup_ratio is not None:
        warmup_ratio = float(warmup_ratio)
        if not 0.0 <= warmup_ratio < 1.0:
            raise ValueError(f"trainer.warmup_ratio must be in [0, 1), got {warmup_ratio}")
        cfg.trainer.num_warmup_steps = round(cfg.trainer.max_train_steps * warmup_ratio)
    for epoch_key, step_key in (
        ("save_interval_epochs", "save_interval"),
        ("eval_interval_epochs", "eval_interval"),
    ):
        interval_epochs = cfg.trainer.get(epoch_key, None)
        if interval_epochs is not None:
            interval_epochs = float(interval_epochs)
            if interval_epochs <= 0:
                raise ValueError(f"trainer.{epoch_key} must be positive")
            cfg.trainer[step_key] = max(1, round(interval_epochs * updates_per_epoch))
    logger.info(
        "Epoch schedule: examples=%d, unsharded_batches=%d, world_size=%d, gradient_accumulation=%d, updates_per_epoch=%d, epochs=%s, max_steps=%d, warmup_steps=%d",
        len(dataloader.dataset),
        len(dataloader),
        accelerator.num_processes,
        accelerator.gradient_accumulation_steps,
        updates_per_epoch,
        num_epochs,
        cfg.trainer.max_train_steps,
        cfg.trainer.num_warmup_steps,
    )


def setup_optimizer_and_scheduler(
    model, cfg
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
        fused=True,
    )
    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")
    lr_scheduler = build_lr_scheduler(optimizer=optimizer, cfg=cfg)
    return (optimizer, lr_scheduler)


class VLATrainer(TrainerUtils):

    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        self.completed_steps = 0
        self.loss_gradient_monitor = None
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)
        self._save_initial_configs()
        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()
        freeze_modules = (
            self.config.trainer.freeze_modules
            if self.config and hasattr(self.config.trainer, "freeze_modules")
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)
        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator, self.model, self.optimizer, self.vla_train_dataloader
        )
        self._init_loss_gradient_monitor()
        self._init_wandb()

    def _init_loss_gradient_monitor(self):
        if not self.config.trainer.get("log_loss_grad_norm", False):
            return
        distributed_type = self.accelerator.distributed_type
        if distributed_type == DistributedType.DEEPSPEED:
            if self.model.zero_optimization_stage() > 2:
                raise ValueError(
                    "Per-loss block gradient monitoring supports DeepSpeed ZeRO-0/1/2, not ZeRO-3"
                )
            group = self.model.data_parallel_group
        elif distributed_type in (DistributedType.NO, DistributedType.MULTI_GPU, DistributedType.MULTI_CPU):
            group = getattr(self.model, "process_group", None)
        else:
            raise ValueError(f"Per-loss block gradient monitoring does not support {distributed_type}")
        self.loss_gradient_monitor = build_loss_gradient_monitor(
            _unwrap_model(self.accelerator, self.model),
            self.config,
            accumulation_steps=self.accelerator.gradient_accumulation_steps,
            process_group=group,
        )
        if self.loss_gradient_monitor is not None and self.accelerator.is_main_process:
            logger.info(
                "Per-loss gradient monitor: block=%s, interval=%d optimizer steps; raw and weighted L2 norms before clipping, averaged across data-parallel ranks",
                self.loss_gradient_monitor.block_path,
                self.loss_gradient_monitor.interval,
            )

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases (best-effort; must not block training)."""
        self._wandb_enabled = False
        if os.environ.get("WANDB_MODE") == "disabled" or os.environ.get("WANDB_DISABLED", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            self.accelerator.wait_for_everyone()
            return
        if self.accelerator.is_main_process:
            try:
                wandb.init(
                    name=self.config.run_id,
                    dir=os.path.join(self.config.output_dir, "wandb"),
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    group="vla-train",
                )
                self._wandb_enabled = True
            except Exception as exc:
                logger.warning(f"W&B init failed; continuing without W&B: {exc}")
                self._wandb_enabled = False
        self.accelerator.wait_for_everyone()

    def _save_initial_configs(self):
        """Save full config and training script at the very start of training."""
        if not self.accelerator.is_main_process:
            return
        output_dir = Path(self.config.output_dir)
        if isinstance(self.config, AccessTrackedConfig):
            full_cfg = self.config.unwrap()
        else:
            full_cfg = self.config
        full_yaml_path = output_dir / "config.full.yaml"
        OmegaConf.save(full_cfg, full_yaml_path, resolve=True)
        logger.info(f"📝 Full config saved at {full_yaml_path}")
        if isinstance(self.config, AccessTrackedConfig):
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved at {output_dir / 'config.yaml'}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint
        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(
                    self.model, self.resume_from_checkpoint, reload_modules=None
                )
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return
            logger.warning(
                f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch."
            )
            self.completed_steps = 0
        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(
                self.model, pretrained_checkpoint, reload_modules=reload_modules
            )
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(
                f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}"
            )
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save current training state."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
            state_dict = _get_state_dict(self.accelerator, self.model)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, checkpoint_path + "_model.safetensors")
            elif save_format == "pt":
                torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")
            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                logger.info("✅ Configuration files saved")
        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        if (
            self.accelerator.sync_gradients
            and self.completed_steps % self.config.trainer.logging_frequency == 0
            and (rank == 0)
        ):
            last_lrs = self.lr_scheduler.get_last_lr()
            for i, group in enumerate(self.optimizer.param_groups):
                group_name = group.get("name", str(i))
                metrics[f"learning_rate/{group_name}"] = last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
            steps_per_epoch = int(self.config.trainer.get("steps_per_epoch", len(self.vla_train_dataloader)))
            metrics["epoch"] = round(self.completed_steps / steps_per_epoch, 2)
            if getattr(self, "_wandb_enabled", False):
                try:
                    wandb.log(metrics, step=self.completed_steps)
                except Exception as exc:
                    self._wandb_enabled = False
                    logger.warning(f"W&B log failed; disabling W&B: {exc}")
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)
        return batch_vla

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )
        while self.completed_steps < min(
            self.config.trainer.max_train_steps,
            self.config.trainer.get("stop_after_steps", self.config.trainer.max_train_steps),
        ):
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()
            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()
            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1
            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )
            if (
                self.accelerator.sync_gradients
                and self.completed_steps > 0
                and (self.completed_steps % self.config.trainer.eval_interval == 0)
            ):
                step_metrics = self.eval_action_model(step_metrics, examples=batch_vla)
            step_metrics["timing/data"] = t_end_data - t_start_data
            step_metrics["timing/model"] = t_end_model - t_start_model
            self._log_metrics(step_metrics)
            if (
                self.accelerator.sync_gradients
                and self.completed_steps >= self.config.trainer.get("save_after_steps", 0)
                and (self.completed_steps % self.config.trainer.save_interval == 0)
            ):
                self._save_checkpoint()
            if self.completed_steps >= self.config.trainer.max_train_steps:
                break
        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None, examples=None) -> float:
        """Run simple action-eval on current batch and attach score to metrics."""
        if examples is None:
            examples = self._get_next_batch()
        if self.config.framework.name == "LeanWAMStage1":
            return step_metrics
        actions = [example["action"] for example in examples]
        eval_model = _unwrap_model(self.accelerator, self.model)
        was_training = eval_model.training
        eval_model.eval()
        try:
            output_dict = eval_model.predict_action(
                examples=examples,
                use_ddim=True,
                num_ddim_steps=int(self.config.framework.action_model.get("num_inference_timesteps", 10)),
            )
        finally:
            if was_training:
                eval_model.train()
        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            step_metrics["mse_score"] = score / num_pots
        del examples
        if dist.is_initialized():
            dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")
            if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                threshold = float(self.model.gradient_clipping())
                logger.info(f"  Effective DeepSpeed gradient clipping = {threshold} (0 disables clipping)")
                requested = float(self.config.trainer.gradient_clipping or 0.0)
                if threshold != requested:
                    logger.warning(
                        f"trainer.gradient_clipping={requested} differs from DeepSpeed's {threshold}; DeepSpeed uses its own gradient_clipping config."
                    )

    def _clip_gradients_and_get_metrics(self):
        """Report the pre-clipping norm only at optimizer-update boundaries."""
        if not self.accelerator.sync_gradients:
            return {}
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            threshold = float(self.model.gradient_clipping())
            norm = None if self.accelerator.optimizer_step_was_skipped else self.model.get_global_grad_norm()
        else:
            threshold = float(self.config.trainer.gradient_clipping or 0.0)
            norm = self.accelerator.clip_grad_norm_(
                self.model.parameters(), threshold if threshold > 0 else math.inf
            )
        metrics = {"grad_clip_threshold": threshold}
        if norm is not None:
            metrics["grad_norm"] = float(norm.detach().item() if isinstance(norm, torch.Tensor) else norm)
        return metrics

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = output_dict.get("total_loss", action_loss)
            loss_gradient_metrics = {}
            monitor = getattr(self, "loss_gradient_monitor", None)
            if monitor is not None:
                loss_gradient_metrics = monitor.measure(
                    output_dict, step=self.completed_steps + 1, sync_gradients=self.accelerator.sync_gradients
                )
            self.accelerator.backward(total_loss)
            gradient_metrics = self._clip_gradients_and_get_metrics()
            self.optimizer.step()
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()
        metrics = {"action_dit_loss": action_loss.item()}
        metrics.update(loss_gradient_metrics)
        metrics.update(gradient_metrics)
        metrics.update(
            {
                name: value.detach().item()
                for name, value in output_dict.items()
                if isinstance(value, torch.Tensor) and value.numel() == 1
            }
        )
        return metrics

    def _finalize_training(self):
        """Training end processing."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = _get_state_dict(self.accelerator, self.model)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
            elif save_format == "pt":
                torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")
        if self.accelerator.is_main_process and getattr(self, "_wandb_enabled", False):
            try:
                wandb.finish()
            except Exception:
                pass
        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")
    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")
    output_dir = setup_directories(cfg=cfg)
    vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    resolve_epoch_schedule(cfg, vla_train_dataloader, accelerator)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)
    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )
    trainer.prepare_training()
    trainer.train()
    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
