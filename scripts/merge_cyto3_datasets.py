"""Merge strict cyto3 exports without changing instance masks or split assignments."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import shutil

from autosem.data.dataset import read_dataset, read_pair
from autosem.utils.checkpoints import sha256, write_json

SPLITS = ("train", "val", "test")
POLICIES = ("quality", "channels", "image_filter", "mask_filter", "min_train_masks",
            "instance_policy", "quality_policy", "id_policy")


def fingerprint(value: dict | list) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def copy_pair(job: tuple, output: Path, merged_fingerprint: str) -> tuple:
    prefix, root, identity, split, entry = job
    if Path(entry["scene_id"]).name != entry["scene_id"] or entry["scene_id"] in (".", ".."):
        raise ValueError(f"Invalid scene ID: {entry['scene_id']}")
    image, _ = read_pair(root, entry, identity["fingerprint"])
    record = json.loads((root / entry["record"]).read_text())
    if record["split"] != split or record["instances"] != entry["instances"] or record["reasons"]:
        raise ValueError(f"Invalid strict record: {root / entry['record']}")
    scene_id = f"{prefix}_{entry['scene_id']}"
    source = {"dataset": str(root), "fingerprint": identity["fingerprint"], "scene_id": entry["scene_id"],
              "record": entry["record"], "record_sha256": sha256(root / entry["record"])}
    row = {**entry, "scene_id": scene_id, "image": f"{split}/{scene_id}_img.png",
           "masks": f"{split}/{scene_id}_masks.png", "record": f"records/{scene_id}.json",
           "source_directory": str(root.parent / entry["source_directory"]), "source_export": source}
    checksums = {row[key]: record["files_sha256"][entry[key]] for key in ("image", "masks")}
    pixel_hash = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
    audit = {**record, "scene_id": scene_id, "fingerprint": merged_fingerprint,
             "files_sha256": checksums, "source_directory": row["source_directory"],
             "source_export": source, "image_pixels_sha256": pixel_hash}
    destination = output / row["record"]
    if destination.exists() and json.loads(destination.read_text()) != audit:
        raise ValueError(f"Merged record changed: {destination}")
    for key in ("image", "masks"):
        path = output / row[key]
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            shutil.copyfile(root / entry[key], temporary)
            if sha256(temporary) != checksums[row[key]]:
                raise ValueError(f"Copy checksum mismatch: {temporary}")
            temporary.replace(path)
        elif sha256(path) != checksums[row[key]]:
            raise ValueError(f"Merged file corrupted: {path}")
    if not destination.exists():
        write_json(destination, audit)
    return split, row, pixel_hash


def merge(inputs: list[Path], output: Path, workers: int = 8) -> dict:
    if len(inputs) < 2 or workers < 1:
        raise ValueError("Provide at least two input exports and a positive worker count")
    output = output.resolve()
    sources, jobs, summaries = [], [], []
    policy = None
    for i, path in enumerate(inputs, 1):
        print(f"Checking source {i}: {path}", flush=True)
        root, splits, identity = read_dataset(path)
        if output == root or output in root.parents or root in output.parents:
            raise ValueError("Output must be separate from each input export")
        contract = json.loads((root / "dataset.json").read_text())
        summary = json.loads((root / "summary.json").read_text())
        if fingerprint(contract) != identity["fingerprint"]:
            raise ValueError(f"Source fingerprint mismatch: {root}")
        current = {key: contract[key] for key in POLICIES}
        if policy is not None and current != policy:
            raise ValueError("Source export policies differ")
        policy = current
        prefix = f"batch{i:02d}"
        sources.append({"prefix": prefix, "path": str(root), **identity})
        summaries.append(summary)
        for split, entries in splits.items():
            jobs.extend((prefix, root, identity, split, entry) for entry in entries)
    if len({s["fingerprint"] for s in sources}) != len(sources):
        raise ValueError("Same dataset supplied more than once")
    contract = {"schema_version": 1, **policy, "sources": sources,
                "source_fingerprint": fingerprint(sources), "merger_sha256": sha256(Path(__file__)),
                "merge_policy": "copy exact image/mask bytes; prefix scene IDs; preserve splits; reject duplicate image pixels"}
    merged_fingerprint = fingerprint(contract)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = output / "dataset.json"
        if config.exists():
            if json.loads(config.read_text()) != contract:
                raise ValueError("Output has a different merge contract; choose a new output")
        elif any(p.name != ".lock" for p in output.iterdir()):
            raise ValueError("Output is not empty")
        else:
            write_json(config, contract)
        for folder in (*SPLITS, "records"):
            (output / folder).mkdir(exist_ok=True)
        rows = {s: [] for s in SPLITS}
        seen = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = pool.map(lambda job: copy_pair(job, output, merged_fingerprint), jobs)
            for index, (split, row, pixel_hash) in enumerate(results, 1):
                if pixel_hash in seen:
                    raise ValueError(f"Duplicate image pixels: {seen[pixel_hash]} and {row['scene_id']}; merge not published")
                seen[pixel_hash] = (split, row["scene_id"])
                rows[split].append(row)
                if index % 250 == 0 or index == len(jobs):
                    print(f"Verified/copied {index}/{len(jobs)} pairs", flush=True)
        entries = [entry for split in SPLITS for entry in rows[split]]
        profiles = Counter(entry["surface_profile"] for entry in entries)
        source_count = sum(s["source_images"] for s in summaries)
        summary = {"complete": True, "all_splits_nonempty": all(rows.values()),
                   "fingerprint": merged_fingerprint, "source_images": source_count,
                   "exported_images": len(entries), "excluded_images": source_count - len(entries),
                   "split_counts": {s: len(rows[s]) for s in SPLITS},
                   "exported_instances": sum(entry["instances"] for entry in entries),
                   "exported_profiles": dict(profiles), "duplicate_images": 0,
                   "checksums_verified": True, "source_batches": len(sources)}
        for split in SPLITS:
            path = output / f"{split}.jsonl"
            temporary = path.with_suffix(".tmp")
            temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows[split]))
            temporary.replace(path)
        write_json(output / "summary.json", summary)
        read_dataset(output)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    merge(args.inputs, args.output, args.workers)
