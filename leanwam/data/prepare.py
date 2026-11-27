"""Download the exact LIBERO LeRobot exports and install modality metadata."""

import argparse
import json
from pathlib import Path

SUITES = ("object", "goal", "spatial", "10")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    template = Path(__file__).parents[1] / "configs/libero_modality.json"
    expected = json.loads(template.read_text())
    for suite in SUITES:
        name = f"libero_{suite}_no_noops_1.0.0_lerobot"
        folder = Path(args.root).expanduser().resolve() / name
        if args.download:
            from huggingface_hub import snapshot_download

            snapshot_download(f"IPEC-COMMUNITY/{name}", repo_type="dataset", local_dir=folder)
        info = folder / "meta/info.json"
        if not info.is_file():
            raise FileNotFoundError(f"Missing {info}; use --download or supply the LeRobot exports")
        for subdir in ("data", "videos"):
            if not (folder / subdir).is_dir():
                raise FileNotFoundError(folder / subdir)
        metadata = json.loads(info.read_text())
        if metadata.get("codebase_version") != "v2.1":
            raise ValueError(f"Expected a LeRobot v2.1 export: {info}")
        path = folder / "meta/modality.json"
        if path.exists() and json.loads(path.read_text()) != expected:
            raise ValueError(f"Refusing to replace differing modality metadata: {path}")
        if not path.exists():
            path.write_text(template.read_text())
        print(
            json.dumps(
                dict(
                    dataset=name,
                    frames=metadata["total_frames"],
                    episodes=metadata["total_episodes"],
                    modality=str(path),
                )
            )
        )


if __name__ == "__main__":
    main()
