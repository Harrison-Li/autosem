"""Atomic checkpoint I/O, manifests and source identity for exact resume."""

import hashlib
import json
from pathlib import Path

from autosem.utils.paths import DEFAULT_CHECKPOINT, PACKAGE, WEIGHT_MANIFEST


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_json(path: Path, value: dict | list) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_hash() -> str:
    sources = ("data", "engine", "losses", "models", "utils")
    paths = sorted(p for group in sources for p in (PACKAGE / group).rglob("*.py"))
    return hashlib.sha256("".join(sha256(p) for p in paths).encode()).hexdigest()


def read_manifest(path: Path) -> dict:
    sidecar = Path(str(path) + ".json")
    if path.resolve() != DEFAULT_CHECKPOINT and sidecar.is_file():
        return json.loads(sidecar.read_text())
    return json.loads(WEIGHT_MANIFEST.read_text())


def checkpoint_manifest(path: Path) -> dict:
    manifest = read_manifest(path)
    if manifest["cellpose_version"] != "3.1.1.3" or sha256(path) != manifest["sha256"]:
        raise ValueError(f"Checkpoint version or SHA-256 mismatch: {path}")
    return manifest


def save_weights(path: Path, state: dict, metadata: dict) -> None:
    import torch

    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
    write_json(
        Path(str(path) + ".json"),
        {
            **metadata,
            "model": "cyto3-sem",
            "cellpose_version": "3.1.1.3",
            "filename": path.name,
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        },
    )
