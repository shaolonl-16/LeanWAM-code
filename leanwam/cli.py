"""Small, explicit public entry points for the two training stages and deployment."""

import argparse
import json
import os
from pathlib import Path
import sys
from omegaconf import OmegaConf
from .config import load_config, legacy_config, require, policy_seed, execution_horizon


def parser():
    p = argparse.ArgumentParser(prog="leanwam")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("config", "train", "cache", "infer", "serve", "evaluate"):
        q = sub.add_parser(name)
        if name in ("config", "train", "cache"):
            q.add_argument("stage", type=int, choices=(1, 2))
        q.add_argument("--config")
        q.add_argument("--local")
        q.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        if name in ("infer", "serve", "evaluate"):
            q.add_argument("--checkpoint")
            q.add_argument("--backend", choices=("pytorch", "jax"))
        if name == "train":
            q.add_argument("--single-gpu", action="store_true")
            q.add_argument(
                "--steps", type=int, help="Stop after this many updates; keep the full LR schedule"
            )
        if name == "cache":
            q.add_argument("--output", required=True)
            q.add_argument("--write", action="store_true")
            q.add_argument("--stage1-cache")
            q.add_argument("--batch-size", type=int, default=4)
            q.add_argument("--workers", type=int, default=4)
            q.add_argument("--device", default="cuda")
        if name == "infer":
            q.add_argument("--input", required=True)
            q.add_argument("--output", required=True)
        if name == "serve":
            q.add_argument("--host", default="127.0.0.1")
            q.add_argument("--port", type=int, default=10095)
        if name == "evaluate":
            q.add_argument("benchmark", choices=("libero", "libero_plus"))
            q.add_argument("--output", required=True)
            q.add_argument("--gpus")
            q.add_argument("--suite")
            q.add_argument("--trials", type=int)
            q.add_argument("--max-tasks", type=int, default=-1)
            q.add_argument("--dry-run", action="store_true")
            q.add_argument("--resume", action="store_true")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    public = load_config(getattr(a, "stage", 2), a.config, a.local, a.set)
    if getattr(a, "backend", None):
        public.inference.backend = a.backend
    if a.command == "config":
        print(OmegaConf.to_yaml(public))
        return
    if a.command == "train":
        require(public, "data.root", "assets.dino", "assets.cosmos")
        if a.stage == 2:
            require(public, "assets.qwen", "assets.stage1_checkpoint")
        if a.single_gpu:
            os.environ["LEANWAM_DISABLE_DEEPSPEED"] = "1"
        if not public.run.wandb_project:
            os.environ["WANDB_MODE"] = "disabled"
        cfg = legacy_config(public)
        if a.steps is not None:
            if a.steps < 1:
                raise ValueError("--steps must be positive")
            cfg.trainer.stop_after_steps = a.steps
        output = Path(cfg.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(public, output / "leanwam.yaml")
        cfg.config_yaml = str((output / "leanwam.yaml").resolve())
        from .training.train import main as train

        train(cfg)
        return
    if a.command == "cache":
        require(public, "data.root", "assets.dino", "assets.cosmos")
        require(public, "assets.vggt" if a.stage == 1 else "assets.stage1_checkpoint")
        cfg = legacy_config(public)
        cfg.datasets.vla_data.feature_cache_dir = None
        output = Path(a.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        snapshot = output / "producer_config.yaml"
        OmegaConf.save(cfg, snapshot)
        from .cache import run, distributed_context

        args = argparse.Namespace(
            config=str(snapshot),
            kind=f"stage{a.stage}",
            output=str(output),
            write=a.write,
            stage1_cache=a.stage1_cache,
            batch_size=a.batch_size,
            workers=a.workers,
            rebuild=[],
            min_free_fraction=0.05,
            sync_timeout_seconds=3600,
        )
        rank, world, device = distributed_context(a.device)
        run(args, [], rank, world, device)
        return
    if a.command == "infer":
        import numpy as np
        from .policy import load_policy

        inputs = np.load(a.input, allow_pickle=False)
        sample = dict(
            image=[inputs["head"], inputs["wrist"]],
            lang=str(inputs["instruction"].item()),
            state=inputs["state"].reshape(1, 8),
        )
        policy = load_policy(public, a.checkpoint)
        actions = policy.predict_action([sample])["actions"]
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        np.save(a.output, actions)
        print(json.dumps(dict(shape=list(actions.shape), checkpoint=policy.checkpoint_validation)))
        return
    if a.command == "serve":
        from .serving.server import serve

        serve(public, a.checkpoint, a.host, a.port)
        return
    if a.command == "evaluate":
        from .evaluation.parallel import build_plan, run
        from .evaluation.checkpoints import evaluation_checkpoint

        require(public, "assets.dino", "assets.qwen")
        checkpoint = evaluation_checkpoint(public, a.benchmark, a.checkpoint)
        public.assets.stage2_checkpoint = str(checkpoint)
        public.inference.execution_horizon = execution_horizon(public, a.benchmark)
        public.evaluation.benchmark = a.benchmark
        home = "libero_plus" if a.benchmark == "libero_plus" else "libero"
        require(public, f"evaluation.{home}_home", f"evaluation.{home}_config")
        output = Path(a.output).resolve()
        # Keep planning snapshots outside result roots, so dry-run remains resumable.
        snapshot = output.parent / ".leanwam_configs"
        snapshot.mkdir(parents=True, exist_ok=True)
        import hashlib

        snapshot = snapshot / (hashlib.sha256(str(output).encode()).hexdigest()[:16] + ".yaml")
        OmegaConf.save(public, snapshot)
        e = public.evaluation
        env = dict(
            BENCHMARK=a.benchmark,
            CHECKPOINT=str(checkpoint),
            OUTPUT_ROOT=str(output),
            GPU_IDS=a.gpus or e.gpus,
            BASE_PORT=str(e.base_port),
            TASK_SUITES=a.suite or " ".join(e.suites),
            MAX_TASKS=str(a.max_tasks),
            ACTION_EXECUTION_HORIZON=str(public.inference.execution_horizon),
            POLICY_BACKEND=public.inference.backend,
            UNNORM_KEY=public.inference.unnorm_key,
            POLICY_PYTHON=e.policy_python or sys.executable,
            LIBERO_PYTHON=e.benchmark_python or sys.executable,
            LIBERO_HOME=e[home + "_home"],
            LIBERO_CONFIG_PATH=e[home + "_config"],
            LEANWAM_CONFIG=str(snapshot),
            JAX_POLICY_SEED=str(policy_seed(public)),
        )
        if a.trials is not None:
            env["TRIALS"] = str(a.trials)
        plan = build_plan(env)
        if a.dry_run:
            print(json.dumps(plan, indent=2))
            return
        raise SystemExit(run(plan, a.resume))


if __name__ == "__main__":
    main()
