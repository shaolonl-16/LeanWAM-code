"""Write a separate LIBERO path configuration without importing or modifying its checkout."""

import argparse
from pathlib import Path
import yaml

p = argparse.ArgumentParser()
p.add_argument("--home", required=True)
p.add_argument("--config", required=True)
a = p.parse_args()
root = Path(a.home).expanduser().resolve() / "libero/libero"
paths = dict(
    benchmark_root=root,
    bddl_files=root / "bddl_files",
    init_states=root / "init_files",
    assets=root / "assets",
    datasets=root.parent / "datasets",
)
for key in ("bddl_files", "init_states", "assets"):
    if not paths[key].is_dir():
        raise FileNotFoundError(f"Missing benchmark {key}: {paths[key]}")
output = Path(a.config).expanduser().resolve()
output.mkdir(parents=True, exist_ok=True)
file = output / "config.yaml"
data = {k: str(v) for k, v in paths.items()}
if file.exists() and yaml.safe_load(file.read_text()) != data:
    raise FileExistsError(f"Refusing to overwrite different settings: {file}")
file.write_text(yaml.safe_dump(data))
print(file)
