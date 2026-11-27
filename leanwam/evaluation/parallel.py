"""Partition LIBERO tasks across policy/simulator workers and validate every result."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
from leanwam.evaluation.sharding import select_task_ids, write_json_atomic
from leanwam.evaluation.ports import assign_policy_ports
from leanwam.inference_options import INFERENCE_KEYS

SUITE_COUNTS = {
    "libero": dict(libero_spatial=10, libero_object=10, libero_goal=10, libero_10=10),
    "libero_plus": dict(libero_spatial=2402, libero_object=2518, libero_goal=2591, libero_10=2519),
}


def parse_gpu_ids(value):
    value = str(value)
    ids = []
    for part in value.split(","):
        part = part.strip()
        if re.fullmatch(r"\d+", part):
            ids.append(int(part))
        elif re.fullmatch(r"\d+-\d+", part):
            first, last = map(int, part.split("-"))
            if first > last:
                raise ValueError(f"Invalid GPU range: {part}")
            ids.extend(range(first, last + 1))
        else:
            raise ValueError(f"Invalid GPU_IDS: {value}; use 0-7 or 0,1,2,3")
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("GPU_IDS must contain unique GPU indices")
    return ids


def build_plan(env):
    backend = env.get("POLICY_BACKEND", "pytorch")
    if backend not in ("pytorch", "jax"):
        raise ValueError("POLICY_BACKEND must be pytorch or jax")
    benchmark = env.get("BENCHMARK", "libero").replace("-", "_")
    if benchmark not in SUITE_COUNTS:
        raise ValueError("BENCHMARK must be libero or libero_plus (one benchmark per run)")
    if not env.get("CHECKPOINT"):
        raise ValueError("Set CHECKPOINT to the Stage 2 checkpoint .pt file")
    checkpoint = Path(env["CHECKPOINT"]).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    for filename in ("config.yaml", "dataset_statistics.json"):
        if not (checkpoint.parent.parent / filename).is_file():
            raise FileNotFoundError(f"Missing {filename} in {checkpoint.parent.parent}")
    gpus = parse_gpu_ids(env.get("GPU_IDS", "0"))
    default_suites = list(SUITE_COUNTS[benchmark])
    suites = env.get("TASK_SUITES", " ".join(default_suites)).split()
    if not suites or len(suites) != len(set(suites)) or set(suites) - SUITE_COUNTS[benchmark].keys():
        raise ValueError("TASK_SUITES must contain distinct supported suite names")
    # Share GPUs sequentially when there are fewer GPUs than suites. With
    # eight GPUs and four suites this preserves the original two shards/suite.
    per_suite, extra = divmod(len(gpus), len(suites))
    shard_counts = [max(1, per_suite + (i < extra)) for i in range(len(suites))]
    trials = int(env.get("TRIALS", "1" if benchmark == "libero_plus" else "50"))
    if trials < 1:
        raise ValueError("TRIALS must be positive")
    execution_horizon = env.get("ACTION_EXECUTION_HORIZON", "16")
    if not re.fullmatch(r"[1-9][0-9]*", execution_horizon):
        raise ValueError("ACTION_EXECUTION_HORIZON must be a positive integer")
    if backend == "jax" and int(execution_horizon) > 16:
        raise ValueError("The JAX policy predicts 16 actions; execution horizon must be <=16")
    max_tasks = int(env.get("MAX_TASKS", "-1"))
    base_port = int(env.get("BASE_PORT", "11095"))
    if not 1 <= base_port <= 65535 - sum(shard_counts) + 1:
        raise ValueError("BASE_PORT/job count produces an invalid TCP port")
    tag = f"{checkpoint.parent.parent.name}_{checkpoint.parent.name}_{checkpoint.stem}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = Path(
        env.get("OUTPUT_ROOT", str(ROOT / "outputs/evaluation" / tag / benchmark / stamp))
    ).resolve()
    for key in ("LIBERO_HOME", "LIBERO_CONFIG_PATH", "LEANWAM_CONFIG"):
        if not env.get(key):
            raise ValueError(f"Missing evaluation setting: {key}")
    inference_config = Path(env["LEANWAM_CONFIG"]).resolve()
    from omegaconf import OmegaConf

    public = OmegaConf.load(inference_config)
    inference_options = {key: bool(public.inference.get(key, False)) for key in INFERENCE_KEYS}
    default_policy_python = sys.executable
    default_home = Path(env["LIBERO_HOME"])
    default_config = Path(env["LIBERO_CONFIG_PATH"])
    runtime = {
        "POLICY_BACKEND": backend,
        "POLICY_PYTHON": env.get("POLICY_PYTHON", default_policy_python),
        "LIBERO_PYTHON": env.get("LIBERO_PYTHON", sys.executable),
        "LIBERO_HOME": env.get("LIBERO_HOME", str(default_home)),
        "LIBERO_CONFIG_PATH": env.get("LIBERO_CONFIG_PATH", str(default_config)),
        "BENCHMARK": benchmark,
        "CHECKPOINT": str(checkpoint),
        "TRIALS": str(trials),
        "ACTION_EXECUTION_HORIZON": execution_horizon,
        "INFERENCE_CONFIG": str(inference_config),
        "LEANWAM_CONFIG": str(inference_config),
        "POLICY_SEED": str(public.inference.seed),
        "MUJOCO_GL": env.get("MUJOCO_GL", "egl"),
        "PYOPENGL_PLATFORM": env.get("PYOPENGL_PLATFORM", "egl"),
        "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "4"),
        "PYTHONUNBUFFERED": "1",
    }
    if backend == "jax":
        runtime.update(
            JAX_VLM_PATH=str(Path(env.get("JAX_VLM_PATH", str(public.assets.qwen))).resolve()),
            JAX_POLICY_SEED=str(int(env.get("JAX_POLICY_SEED", "20261113"))),
            UNNORM_KEY=env.get("UNNORM_KEY", "franka"),
            XLA_PYTHON_CLIENT_PREALLOCATE=env.get("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
            JAX_COMPILATION_CACHE_DIR=env.get("JAX_COMPILATION_CACHE_DIR", str(ROOT / "cache/jax")),
        )
    jobs = []
    for suite, shards in zip(suites, shard_counts):
        for shard in range(shards):
            index = len(jobs)
            task_ids = select_task_ids(SUITE_COUNTS[benchmark][suite], shards, shard, max_tasks)
            jobs.append(
                {
                    "suite": suite,
                    "shard_index": shard,
                    "num_shards": shards,
                    "gpu_id": gpus[index % len(gpus)],
                    "port": base_port + index,
                    "output": str(output / suite / f"shard_{shard:02d}"),
                    "task_ids": task_ids,
                    "expected_episodes": len(task_ids) * trials,
                }
            )
    return {
        "benchmark": benchmark,
        "checkpoint": str(checkpoint),
        "output_root": str(output),
        "policy_backend": backend,
        "runtime": runtime,
        "inference_options": inference_options,
        "trials_per_task": trials,
        "max_tasks": max_tasks,
        "unnorm_key": env.get("UNNORM_KEY", "franka"),
        "jobs": jobs,
    }


def estimate_timing(plan, jobs, now, heartbeat=None):
    """Estimate wall time from the remaining workload on the slowest GPU."""
    start = plan.get("attempt_started_at_unix", plan.get("started_at_unix"))
    elapsed = max(0, plan.get("finished_at_unix", now) - start) if start is not None else None
    rows = []
    for job in jobs:
        done, target = job["completed_episodes"], job["expected_episodes"]
        remaining = max(0, target - done)
        eta = 0.0 if not remaining else elapsed * remaining / done if elapsed and done else None
        rows.append(
            dict(
                suite=job["suite"],
                shard_index=job["shard_index"],
                gpu_id=job["gpu_id"],
                completed_episodes=done,
                expected_episodes=target,
                remaining_seconds=eta,
            )
        )
    failed = any(
        j.get("exit_code") not in (None, 0)
        or (j.get("exit_code") == 0 and j["completed_episodes"] < j["expected_episodes"])
        for j in jobs
    )
    finished = all(
        j.get("exit_code") == 0 and j["completed_episodes"] == j["expected_episodes"] for j in jobs
    )
    stale = heartbeat is not None and now - heartbeat > 120
    status = (
        "stopped_or_failed"
        if failed
        else (
            "complete"
            if finished
            else (
                "stale_status"
                if stale
                else (
                    "warming_up"
                    if any(r["remaining_seconds"] is None for r in rows)
                    else "finalizing" if all(r["remaining_seconds"] == 0 for r in rows) else "estimating"
                )
            )
        )
    )
    eta = None
    if status in ("complete", "estimating", "finalizing"):
        per_gpu = {}
        for row in rows:
            gpu = row["gpu_id"]
            per_gpu[gpu] = per_gpu.get(gpu, 0) + row["remaining_seconds"]
        eta = max(per_gpu.values(), default=0)
    return dict(
        status=status,
        elapsed_seconds=elapsed,
        remaining_seconds=eta,
        estimated_finish_utc=(
            datetime.fromtimestamp(now + eta, timezone.utc).isoformat() if status == "estimating" else None
        ),
        method=(
            "max_gpu_sum_shard_lifetime_average_including_startup"
            if len({row["gpu_id"] for row in rows}) < len(rows)
            else "max_shard_lifetime_average_including_startup"
        ),
        shards=rows,
    )


def timing_lines(result):
    timing = result["timing"]
    elapsed, eta = timing["elapsed_seconds"], timing["remaining_seconds"]
    lines = [
        f"ETA status: {timing['status']}",
        f"Elapsed: {elapsed / 3600:.2f} hours" if elapsed is not None else "Elapsed: unknown",
        f"Estimated remaining: {eta / 3600:.2f} hours" if eta is not None else "Estimated remaining: N/A",
    ]
    if timing["estimated_finish_utc"]:
        lines.append(f"Estimated finish (UTC): {timing['estimated_finish_utc']}")
    for row in timing["shards"]:
        value = row["remaining_seconds"]
        label = f"{value / 3600:.2f} hours" if value is not None and eta is not None else "N/A"
        lines.append(
            f"  {row['suite']}/shard_{row['shard_index']:02d} gpu={row['gpu_id']}: "
            f"{row['completed_episodes']}/{row['expected_episodes']}, remaining {label}"
        )
    lines.append(
        "ETA is approximate: startup, task difficulty and stalls can change it; finalization is not estimated."
    )
    return lines


def aggregate(plan, now=None, heartbeat=None):
    """Count actual episodes, never average unequal shard percentages."""
    suites, categories, seen = {}, {}, set()
    all_complete = True
    job_results = []
    for job in plan["jobs"]:
        bucket = suites.setdefault(job["suite"], dict(expected_episodes=0, completed_episodes=0, successes=0))
        bucket["expected_episodes"] += job["expected_episodes"]
        path = Path(job["output"]) / "summary.json"
        job_result = {
            key: job.get(key)
            for key in ("suite", "shard_index", "gpu_id", "pid", "exit_code", "expected_episodes")
        }
        job_result["completed_episodes"] = 0
        job_results.append(job_result)
        if not path.is_file():
            # An empty shard is skipped by the launcher and has no result file.
            all_complete &= not job["task_ids"] and job.get("exit_code") == 0
            continue
        data = json.loads(path.read_text())
        if (
            data["checkpoint"] != plan["checkpoint"]
            or data["suite"] != job["suite"]
            or data["task_ids"] != job["task_ids"]
            or data["num_shards"] != job["num_shards"]
            or data["shard_index"] != job["shard_index"]
            or data["trials_per_task"] != plan["trials_per_task"]
        ):
            raise ValueError(f"Shard provenance/task assignment mismatch: {path}")
        _validate_shard_summary(plan, job, data, path)
        counted = {row["task_id"] for row in data["tasks"] if row["episodes"] == plan["trials_per_task"]}
        all_complete &= data["complete"] and job.get("exit_code") == 0 and counted == set(job["task_ids"])
        for task in data["tasks"]:
            identity = (job["suite"], task["task_id"])
            if identity in seen:
                raise ValueError(f"Duplicate task result: {identity}")
            seen.add(identity)
            job_result["completed_episodes"] += task["episodes"]
            bucket["completed_episodes"] += task["episodes"]
            bucket["successes"] += task["successes"]
            if task.get("category"):
                category = categories.setdefault(task["category"], dict(completed_episodes=0, successes=0))
                category["completed_episodes"] += task["episodes"]
                category["successes"] += task["successes"]
    overall = {
        key: sum(row[key] for row in suites.values())
        for key in ("expected_episodes", "completed_episodes", "successes")
    }
    for row in [overall, *suites.values(), *categories.values()]:
        row["success_rate"] = (
            row["successes"] / row["completed_episodes"] if row["completed_episodes"] else None
        )
    return {
        "benchmark": plan["benchmark"],
        "checkpoint": plan["checkpoint"],
        "complete": bool(all_complete),
        "overall": overall,
        "suites": suites,
        "categories": categories,
        "jobs": job_results,
        "timing": estimate_timing(plan, job_results, time.time() if now is None else now, heartbeat),
    }


def save_summary(plan):
    result = aggregate(plan)
    output = Path(plan["output_root"])
    write_json_atomic(output / "summary.json", result)
    lines = [
        f"Benchmark: {plan['benchmark']}",
        f"Checkpoint: {plan['checkpoint']}",
        f"Complete: {result['complete']}",
    ]
    lines.extend(timing_lines(result))
    for name, row in [
        ("overall", result["overall"]),
        *result["suites"].items(),
        *result["categories"].items(),
    ]:
        rate = f"{row['success_rate'] * 100:.2f}%" if row["success_rate"] is not None else "N/A"
        target = f" / target {row['expected_episodes']}" if "expected_episodes" in row else ""
        lines.append(f"{name}: {row['successes']}/{row['completed_episodes']} = {rate}{target}")
    temporary = output / "summary.txt.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(output / "summary.txt")
    return result


def stop_workers(workers):
    # Every worker owns a new process group, including its policy and simulator.
    for process, _ in workers:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    while any(process.poll() is None for process, _ in workers) and time.monotonic() < deadline:
        time.sleep(0.1)
    for process, _ in workers:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _validate_shard_summary(plan, job, data, path):
    expected = {
        "checkpoint": plan["checkpoint"],
        "suite": job["suite"],
        "task_ids": job["task_ids"],
        "num_shards": job["num_shards"],
        "shard_index": job["shard_index"],
        "trials_per_task": plan["trials_per_task"],
    }
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(
                f"Cannot resume: {key} mismatch in {path}; expected {value!r}, found {data.get(key)!r}"
            )
    seen = set()
    for row in data.get("tasks", []):
        task_id = row.get("task_id")
        episodes, successes = row.get("episodes"), row.get("successes")
        if task_id in seen or task_id not in job["task_ids"]:
            raise ValueError(f"Cannot resume: invalid or duplicate task {task_id} in {path}")
        if (
            not isinstance(episodes, int)
            or not isinstance(successes, int)
            or not 0 <= successes <= episodes <= plan["trials_per_task"]
        ):
            raise ValueError(f"Cannot resume: invalid task counts in {path}: {row!r}")
        seen.add(task_id)
    rows = data.get("tasks", [])
    for field, expected_count in (
        ("completed_episodes", sum(r["episodes"] for r in rows)),
        ("successes", sum(r["successes"] for r in rows)),
        ("expected_episodes", job["expected_episodes"]),
    ):
        if data.get(field) != expected_count:
            raise ValueError(f"Inconsistent {field} in {path}")


def _resume_pending_tasks(plan, job):
    path = Path(job["output"]) / "summary.json"
    if not path.is_file():
        return list(job["task_ids"]), False
    data = json.loads(path.read_text())
    _validate_shard_summary(plan, job, data, path)
    complete = {row["task_id"] for row in data.get("tasks", []) if row["episodes"] == plan["trials_per_task"]}
    return [task_id for task_id in job["task_ids"] if task_id not in complete], True


def _inspect_resume(plan):
    """Validate provenance and determine unfinished tasks without changing files."""
    output = Path(plan["output_root"])
    config_path = output / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Cannot resume without {config_path}")
    previous = json.loads(config_path.read_text())
    if previous.get("policy_backend", "pytorch") != plan.get("policy_backend", "pytorch"):
        raise ValueError("Cannot resume with a different policy_backend; use a new OUTPUT_ROOT")
    for key in ("POLICY_SEED", "LIBERO_HOME", "LIBERO_CONFIG_PATH"):
        if previous.get("runtime", {}).get(key) != plan["runtime"].get(key):
            raise ValueError(f"Cannot resume with different {key}")
    if plan.get("policy_backend") == "jax":
        for key in ("JAX_VLM_PATH", "JAX_POLICY_SEED"):
            if previous.get("runtime", {}).get(key) != plan["runtime"].get(key):
                raise ValueError(f"Cannot resume with different {key}")
    defaults = dict.fromkeys(INFERENCE_KEYS, False)
    if dict(defaults, **previous.get("inference_options", {})) != dict(
        defaults, **plan.get("inference_options", {})
    ):
        raise ValueError("Cannot resume with different inference_options; use a new OUTPUT_ROOT")
    for key in ("benchmark", "checkpoint", "trials_per_task", "max_tasks", "unnorm_key"):

        if previous.get(key) != plan.get(key):
            raise ValueError(
                f"Cannot resume: {key} differs from run_config.json "
                f"({previous.get(key)!r} != {plan.get(key)!r})"
            )
    previous_horizon = previous.get("runtime", {}).get("ACTION_EXECUTION_HORIZON")
    current_horizon = plan.get("runtime", {}).get("ACTION_EXECUTION_HORIZON")
    if previous_horizon != current_horizon:
        raise ValueError(
            "Cannot resume with a different ACTION_EXECUTION_HORIZON: "
            f"{previous_horizon!r} != {current_horizon!r}"
        )
    identity_keys = ("suite", "shard_index", "num_shards", "task_ids", "expected_episodes")
    if len(previous.get("jobs", [])) != len(plan["jobs"]):
        raise ValueError("Cannot resume with a different shard count")
    for old_job, job in zip(previous["jobs"], plan["jobs"]):
        for key in identity_keys:
            if old_job.get(key) != job.get(key):
                raise ValueError(f"Cannot resume: shard assignment differs for {key}")

    for job in plan["jobs"]:
        pending, has_summary = _resume_pending_tasks(plan, job)
        job["pending_task_ids"] = pending
        job["resume_shard"] = has_summary
    return previous


def _prepare_resume(plan):
    """Snapshot old summaries only when there is actual work to resume."""
    previous = _inspect_resume(plan)
    output = Path(plan["output_root"])
    config_path = output / "run_config.json"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup = output / "resume_history" / stamp
    copied = []
    for source in (output / "summary.txt", output / "summary.json", config_path):
        if source.is_file():
            destination = backup / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.append(str(destination.relative_to(output)))
    pending_total = 0
    for job in plan["jobs"]:
        pending_total += len(job["pending_task_ids"])
        source = Path(job["output"]) / "summary.json"
        if source.is_file():
            destination = backup / job["suite"] / f"shard_{job['shard_index']:02d}_summary.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.append(str(destination.relative_to(output)))
    plan["started_at_unix"] = previous.get("started_at_unix", config_path.stat().st_mtime)
    plan["attempt_started_at_unix"] = time.time()
    attempts = list(previous.get("resume_attempts", []))
    attempts.append(
        {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "pending_tasks": pending_total,
            "backup_files": copied,
        }
    )
    plan["resume_attempts"] = attempts
    write_json_atomic(config_path, plan)
    print(f"Resume snapshot: {backup}", flush=True)
    print(f"Resume plan: {pending_total} unfinished tasks; completed tasks will be skipped.", flush=True)


def inspect_output(plan, resume=False):
    """Classify missing/lock-only directories as fresh; never discard results."""
    output = Path(plan["output_root"])
    entries = {path.name for path in output.iterdir()} - {".eval.lock"} if output.exists() else set()
    if resume and "run_config.json" in entries:
        _inspect_resume(plan)
        return True
    if entries:
        if resume:
            raise FileNotFoundError(
                f"Cannot resume without {output / 'run_config.json'}; "
                "existing artifacts will not be overwritten"
            )
        raise FileExistsError(
            f"Output directory is not empty: {output}. Use a new OUTPUT_ROOT or rerun with --resume."
        )
    for job in plan["jobs"]:
        job["pending_task_ids"] = list(job["task_ids"])
        job["resume_shard"] = False
    return False


@contextmanager
def output_lock(output):
    """Keep one lock inode and release it even when startup validation fails."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".eval.lock").open("a+") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another evaluation process is already using {output}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)


def run(plan, resume=False):
    output = Path(plan["output_root"])
    with output_lock(output):
        resume = inspect_output(plan, resume)
        if resume and not any(job["pending_task_ids"] for job in plan["jobs"]):
            print(f"Already complete; skipping {output} (results unchanged)", flush=True)
            return 0
        return _run_locked(plan, resume)


def _run_locked(plan, resume):
    output = Path(plan["output_root"])
    runtime = dict(os.environ, **plan["runtime"])
    # The legacy entrypoints treat any nonempty DEBUG (even "release") as an
    # instruction to wait for a debugger. Batch workers must run unattended.
    runtime.pop("DEBUG", None)
    runtime["PYTHONPATH"] = runtime["LIBERO_HOME"]
    config_path = Path(runtime["LIBERO_CONFIG_PATH"]) / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing benchmark path config: {config_path}")
    evaluator = "libero_plus" if plan["benchmark"] == "libero_plus" else "libero"
    subprocess.run(
        [runtime["LIBERO_PYTHON"], "-m", f"leanwam.evaluation.{evaluator}", "--help"],
        cwd=output,
        env=runtime,
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=120,
    )
    assign_policy_ports(plan["jobs"])
    if resume:
        _prepare_resume(plan)
    else:
        plan["started_at_unix"] = time.time()
        # A fresh output prevents mixing checkpoints and double counting old results.
        with (output / "run_config.json").open("x") as handle:
            json.dump(plan, handle, indent=2)
    # All workers use the planned switches, even if the user's YAML changes
    # during a long evaluation. JSON is also valid YAML.
    inference_snapshot = output / "inference_config.yaml"
    write_json_atomic(inference_snapshot, {"framework": plan["inference_options"]})
    runtime["INFERENCE_CONFIG"] = str(inference_snapshot)
    workers = []
    interrupted = False

    def on_signal(signum, frame):
        raise KeyboardInterrupt

    old_handlers = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGINT, signal.SIGTERM)}

    def start_job(job):
        if not job["pending_task_ids"]:
            job["exit_code"] = 0
            print(
                f"Skipped completed {job['suite']} shard {job['shard_index']}/{job['num_shards']} "
                f"({len(job['task_ids'])} tasks already complete)",
                flush=True,
            )
            return False
        directory = Path(job["output"])
        directory.mkdir(parents=True, exist_ok=True)
        child_env = dict(
            runtime,
            GPU_ID=str(job["gpu_id"]),
            PORT=str(job["port"]),
            CUDA_VISIBLE_DEVICES=str(job["gpu_id"]),
            MUJOCO_EGL_DEVICE_ID=str(job["gpu_id"]),
            TASK_SUITE=job["suite"],
            OUTPUT=str(directory),
        )
        command = [
            runtime["POLICY_PYTHON"],
            "-m",
            "leanwam.evaluation.worker",
            "--args.num-shards",
            str(job["num_shards"]),
            "--args.shard-index",
            str(job["shard_index"]),
            "--args.max-tasks",
            str(plan["max_tasks"]),
            "--args.unnorm-key",
            plan["unnorm_key"],
        ]
        if resume:
            command.extend(["--args.task-ids", ",".join(map(str, job["pending_task_ids"]))])
            if job["resume_shard"]:
                command.append("--args.resume")
        with (directory / "eval.log").open("a" if resume else "w") as log:
            if resume:
                log.write(
                    f"\n===== RESUME {datetime.now(timezone.utc).isoformat()} "
                    f"pending_tasks={job['pending_task_ids']} =====\n"
                )
                log.flush()
            process = subprocess.Popen(
                command,
                cwd=directory,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        workers.append((process, job))
        job["pid"] = process.pid
        job["exit_code"] = None
        print(
            f"Started GPU {job['gpu_id']} {job['suite']} shard {job['shard_index']}/{job['num_shards']} PID={process.pid}",
            flush=True,
        )
        return True

    pending = list(plan["jobs"])
    try:
        last_eta_log = 0
        while True:
            for process, job in workers:
                job["exit_code"] = process.poll()
            busy_gpus = {job["gpu_id"] for _, job in workers if job["exit_code"] is None}
            for job in pending[:]:
                if job["pending_task_ids"] and job["gpu_id"] in busy_gpus:
                    continue
                if start_job(job):
                    busy_gpus.add(job["gpu_id"])
                pending.remove(job)
            result = save_summary(plan)
            if time.monotonic() - last_eta_log >= 60:
                print("[ETA] " + " | ".join(timing_lines(result)[:3]), flush=True)
                last_eta_log = time.monotonic()
            if not pending and all(job["exit_code"] is not None for _, job in workers):
                break
            time.sleep(5)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        stop_workers(workers)
        for process, job in workers:
            job["exit_code"] = process.returncode
        plan["finished_at_unix"] = time.time()
        save_summary(plan)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    result = save_summary(plan)
    print(f"Results: {output / 'summary.txt'}", flush=True)
    return 130 if interrupted else (0 if result["complete"] else 1)


def read_status(output):
    """Read-only snapshot, including older runs and renamed result directories."""
    output = Path(output).resolve()
    config_path = output / "run_config.json"
    plan = json.loads(config_path.read_text())
    plan.setdefault("started_at_unix", config_path.stat().st_mtime)
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary and summary.get("checkpoint") != plan["checkpoint"]:
        raise ValueError("Summary checkpoint does not match run_config.json")
    states = {(j["suite"], j["shard_index"]): j for j in summary.get("jobs", [])}
    for job in plan["jobs"]:
        job["output"] = str(output / job["suite"] / f"shard_{job['shard_index']:02d}")
        state = states.get((job["suite"], job["shard_index"]), {})
        job.update({key: state.get(key) for key in ("pid", "exit_code")})
    heartbeat = summary_path.stat().st_mtime if summary_path.exists() else config_path.stat().st_mtime
    if all(j.get("exit_code") is not None for j in plan["jobs"]):
        plan["finished_at_unix"] = heartbeat
    return aggregate(plan, heartbeat=heartbeat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print assignments without launching any processes"
    )
    parser.add_argument(
        "--status",
        metavar="OUTPUT_ROOT",
        help="Show progress and ETA for an existing run without changing it",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume OUTPUT_ROOT, skipping tasks already complete"
    )
    args = parser.parse_args()
    if args.status:
        result = read_status(args.status)
        print(f"Benchmark: {result['benchmark']}\nCheckpoint: {result['checkpoint']}")
        row = result["overall"]
        print(f"Episodes: {row['completed_episodes']}/{row['expected_episodes']}")
        print("\n".join(timing_lines(result)))
        return 0
    plan = build_plan(os.environ)
    if args.dry_run:
        if args.resume:
            continuing = inspect_output(plan, resume=True)
            pending = sum(len(job["pending_task_ids"]) for job in plan["jobs"])
            plan["resume_action"] = (
                "skip_complete" if continuing and not pending else "resume" if continuing else "start_fresh"
            )
        print(json.dumps(plan, indent=2))
        return 0
    print(
        f"Benchmark: {plan['benchmark']}\nCheckpoint: {plan['checkpoint']}\nOutput: {plan['output_root']}",
        flush=True,
    )
    return run(plan, resume=args.resume)


if __name__ == "__main__":
    sys.exit(main())
