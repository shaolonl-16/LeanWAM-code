"""Own one server/client pair; the parent launcher owns this process group."""

import os
from pathlib import Path
import signal
import websockets.sync.client
import subprocess
import sys
import time


def main():
    env = dict(os.environ)
    output = Path(env["OUTPUT"])
    server = [
        env["POLICY_PYTHON"],
        "-m",
        "leanwam",
        "serve",
        "--config",
        env["LEANWAM_CONFIG"],
        "--checkpoint",
        env["CHECKPOINT"],
        "--port",
        env["PORT"],
    ]
    evaluator = [
        env["LIBERO_PYTHON"],
        "-m",
        "leanwam.evaluation." + env["BENCHMARK"],
        "--args.pretrained-path",
        env["CHECKPOINT"],
        "--args.host",
        "127.0.0.1",
        "--args.port",
        env["PORT"],
        "--args.task-suite-name",
        env["TASK_SUITE"],
        "--args.num-trials-per-task",
        env["TRIALS"],
        "--args.video-out-path",
        str(output),
    ]
    if env["BENCHMARK"] == "libero_plus":
        evaluator += ["--args.log-path", str(output)]
    evaluator += sys.argv[1:]
    processes = []

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    with (output / "policy.log").open("a") as log:
        try:
            policy_env = dict(env)
            policy_env.pop("PYTHONPATH", None)
            policy = subprocess.Popen(server, env=policy_env, stdout=log, stderr=subprocess.STDOUT)
            processes.append(policy)
            deadline = time.monotonic() + 600
            while True:
                if policy.poll() is not None:
                    raise RuntimeError("Policy exited; inspect policy.log")
                try:
                    with websockets.sync.client.connect(
                        f"ws://127.0.0.1:{env['PORT']}", open_timeout=1, proxy=None
                    ):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Policy startup timed out")
                    time.sleep(1)
            env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            client = subprocess.Popen(evaluator, env=env, cwd=output)
            processes.append(client)
            return client.wait()
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
