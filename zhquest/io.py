"""Stable experiment fingerprints and atomic JSON writes."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def freeze_json(path, content):
    if path.is_file():
        if json.loads(path.read_text()) != content:
            raise ValueError(f"Settings or inputs changed: {path}. Choose a new output directory.")
        return
    atomic_json(path, content)


def now():
    return datetime.now(timezone.utc).isoformat()
