"""TCP port checks shared by the LIBERO scheduler and per-GPU launcher."""

import errno
import socket


def check_policy_port(port):
    # Match asyncio's POSIX server behavior: allow old TIME_WAIT connections,
    # but never share a live listener (SO_REUSEPORT is deliberately not enabled).
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", port))
        sock.listen(1)


def assign_policy_ports(jobs):
    """Keep requested ports when available; record alternatives for busy ports."""
    reserved = {job["port"] for job in jobs}
    candidate = max(reserved, default=1023) + 1
    for job in jobs:
        if not job["pending_task_ids"]:
            continue
        requested = job["port"]
        try:
            check_policy_port(requested)
            continue
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
        while candidate <= 65535:
            port = candidate
            candidate += 1
            if port in reserved:
                continue
            try:
                check_policy_port(port)
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                continue
            reserved.add(port)
            job["port"] = port
            print(
                f"Policy port {requested} is busy; using {port} for "
                f"{job['suite']}/shard_{job['shard_index']:02d}",
                flush=True,
            )
            break
        else:
            raise RuntimeError(f"No free policy ports above {max(reserved)}; choose a lower BASE_PORT")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    try:
        check_policy_port(args.port)
    except OSError as exc:
        raise SystemExit(f"Policy port {args.port} is unavailable: {exc}") from exc
