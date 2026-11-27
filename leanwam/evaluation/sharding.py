"""Task partitioning and atomic progress files shared by both LIBERO clients."""

import json
from pathlib import Path


def select_task_ids(num_tasks, num_shards=1, shard_index=0, max_tasks=-1):
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Require num_shards >= 1 and 0 <= shard_index < num_shards")
    count = num_tasks if max_tasks <= 0 else min(max_tasks, num_tasks)
    return list(range(shard_index, count, num_shards))


def parse_task_ids(value):
    """Parse a comma-separated task list used by task-level resume runs."""
    if value is None or not str(value).strip():
        return None
    try:
        task_ids = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid task_ids value: {value!r}") from exc
    if not task_ids or len(task_ids) != len(set(task_ids)) or any(task_id < 0 for task_id in task_ids):
        raise ValueError("task_ids must contain distinct non-negative integers")
    return task_ids


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


class ShardProgress:
    def __init__(self, args, task_ids, resume=False):
        if args.num_trials_per_task < 1:
            raise ValueError("num_trials_per_task must be positive")
        self.path = Path(args.video_out_path) / "summary.json"
        expected = {
            "checkpoint": str(Path(args.pretrained_path).resolve()),
            "suite": args.task_suite_name,
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "task_ids": list(task_ids),
            "trials_per_task": args.num_trials_per_task,
            "seed": args.seed,
            "num_steps_wait": args.num_steps_wait,
            "expected_episodes": len(task_ids) * args.num_trials_per_task,
        }
        self.records = {}
        if resume:
            if not self.path.is_file():
                raise FileNotFoundError(f"Cannot resume missing shard summary: {self.path}")
            self.data = json.loads(self.path.read_text())
            for key, value in expected.items():
                if self.data.get(key) != value:
                    raise ValueError(
                        f"Resume provenance mismatch for {key} in {self.path}: "
                        f"expected {value!r}, found {self.data.get(key)!r}"
                    )
            for row in self.data.get("tasks", []):
                task_id = row.get("task_id")
                if task_id not in task_ids:
                    raise ValueError(f"Unassigned task {task_id} in {self.path}")
                if task_id in self.records:
                    raise ValueError(f"Duplicate task {task_id} in {self.path}")
                episodes, successes = row.get("episodes"), row.get("successes")
                if not isinstance(episodes, int) or not isinstance(successes, int):
                    raise ValueError(f"Invalid task counts in {self.path}: {row!r}")
                if not 0 <= successes <= episodes <= args.num_trials_per_task:
                    raise ValueError(f"Invalid task counts in {self.path}: {row!r}")
                self.records[task_id] = row
        else:
            self.data = expected
        self.save()

    def record(self, task_id, task_name, episodes, successes, category=None):
        if task_id not in self.data["task_ids"]:
            raise ValueError(f"Task {task_id} is not assigned to this shard")
        if not 0 <= successes <= episodes <= self.data["trials_per_task"]:
            raise ValueError("Invalid episode/success counts")
        self.records[task_id] = {
            "task_id": task_id,
            "task_name": task_name,
            "episodes": episodes,
            "successes": successes,
            "category": category,
        }
        self.save()

    def save(self):
        rows = list(self.records.values())
        episodes = sum(row["episodes"] for row in rows)
        successes = sum(row["successes"] for row in rows)
        self.data.update(
            tasks=rows,
            completed_episodes=episodes,
            successes=successes,
            success_rate=successes / episodes if episodes else None,
            complete=episodes == self.data["expected_episodes"],
        )
        write_json_atomic(self.path, self.data)
