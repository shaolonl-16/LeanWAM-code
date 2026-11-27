"""Keep derived metadata outside the read-only demonstration tree."""

import hashlib
import os
from pathlib import Path
import shutil


def writable_metadata_path(source, dataset):
    root = Path(os.environ.get("LEANWAM_METADATA_CACHE", "cache/data_metadata")).expanduser().resolve()
    key = hashlib.sha256(str(Path(dataset).resolve()).encode()).hexdigest()[:20]
    target = root / key / Path(source).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() and Path(source).is_file():
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    return target
