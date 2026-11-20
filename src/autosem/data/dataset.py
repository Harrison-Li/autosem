"""Read strict SEM exports and stream paired images and cached flow labels."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from autosem.data.transforms import transform_pair
from autosem.utils.checkpoints import sha256


def read_dataset(path: Path) -> tuple[Path, dict, dict]:
    root = path.resolve()
    if (root / "cyto3/summary.json").is_file():
        root /= "cyto3"
    summary = json.loads((root / "summary.json").read_text())
    contract = json.loads((root / "dataset.json").read_text())
    if not summary.get("complete") or contract.get("quality") != "strict":
        raise ValueError("Use a completed strict cyto3 export, not raw samples or scale-bar figures")
    splits, seen = {}, set()
    for split in ("train", "val", "test"):
        entries = [
            json.loads(line) for line in (root / f"{split}.jsonl").read_text().splitlines() if line.strip()
        ]
        if len(entries) != summary["split_counts"][split] or not entries:
            raise ValueError(f"Incomplete or empty {split} manifest")
        for entry in entries:
            if Path(entry["scene_id"]).name != entry["scene_id"] or entry["scene_id"] in {"", ".", ".."}:
                raise ValueError("Invalid scene ID in dataset manifest")
            if entry["scene_id"] in seen:
                raise ValueError("Scene duplicated across dataset splits")
            seen.add(entry["scene_id"])
            for key in ("image", "masks", "record"):
                relative = Path(entry[key])
                file = root / relative
                if relative.is_absolute() or ".." in relative.parts or not file.is_file():
                    raise ValueError(f"Invalid or missing {key}: {file}")
            if not entry["image"].endswith("_img.png") or not entry["masks"].endswith("_masks.png"):
                raise ValueError("Expected original _img.png and instance _masks.png pairs")
        splits[split] = entries
    identity = {
        "fingerprint": summary["fingerprint"],
        "dataset_sha256": sha256(root / "dataset.json"),
        "manifests": {s: sha256(root / f"{s}.jsonl") for s in splits},
    }
    return root, splits, identity


def read_pair(root: Path, entry: dict, fingerprint: str) -> tuple[np.ndarray, np.ndarray]:
    record = json.loads((root / entry["record"]).read_text())
    if (
        not record["accepted"]
        or record["fingerprint"] != fingerprint
        or record["scene_id"] != entry["scene_id"]
    ):
        raise ValueError(f"Invalid export record: {entry['scene_id']}")
    for key in ("image", "masks"):
        if sha256(root / entry[key]) != record["files_sha256"][entry[key]]:
            raise ValueError(f"Checksum mismatch: {entry[key]}")
    image = np.asarray(Image.open(root / entry["image"]))
    mask = np.asarray(Image.open(root / entry["masks"]))
    if image.ndim != 2 or image.dtype != np.uint8 or mask.shape != image.shape or mask.dtype.kind not in "ui":
        raise ValueError(f"Expected grayscale image and matching integer instance mask: {entry['scene_id']}")
    ids = np.unique(mask)
    if not np.array_equal(ids, np.arange(entry["instances"] + 1)) or entry["instances"] < 1:
        raise ValueError(f"Invalid instance IDs: {entry['scene_id']}")
    return image, mask


def prepare_cache(
    root: Path, entries: list, cache: Path, fingerprint: str, device, rank: int, world: int
) -> None:
    from autosem.models.cellpose import dynamics, utils

    assigned = entries[rank::world]
    for index, entry in enumerate(assigned):
        _, mask = read_pair(root, entry, fingerprint)
        target = cache / f"{entry['scene_id']}.npz"
        mask_hash = sha256(root / entry["masks"])
        if target.exists():
            with np.load(target, allow_pickle=False) as data:
                valid = (
                    str(data["mask_sha256"]) == mask_hash
                    and data["target"].shape == (3, *mask.shape)
                    and np.isfinite(data["target"]).all()
                    and float(data["diameter"]) >= 5
                )
            if not valid:
                raise ValueError(f"Invalid flow cache; remove {target} and resume")
        else:
            diameter = max(5.0, float(utils.diameters(mask)[0]))
            flow = dynamics.labels_to_flows([mask.copy()], device=device)[0][1:]
            if not np.isfinite(flow).all():
                raise ValueError(f"Nonfinite target flow: {entry['scene_id']}")
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, target=flow, diameter=diameter, mask_sha256=mask_hash)
            temporary.replace(target)
        if index % 25 == 0 or index + 1 == len(assigned):
            print(f"rank {rank}: verified/prepared flows {index + 1}/{len(assigned)}", flush=True)


class SEMDataset:
    def __init__(
        self,
        root: Path,
        entries: list,
        cache: Path,
        crop: int,
        seed: int,
        training: bool,
        diam_mean: float,
        scale_range: float,
    ):
        self.root, self.entries, self.cache = root, entries, cache
        self.crop, self.seed, self.training = crop, seed, training
        self.diam_mean, self.scale_range, self.epoch = diam_mean, scale_range, 0

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        entry = self.entries[index]
        image = np.asarray(Image.open(self.root / entry["image"]))
        with np.load(self.cache / f"{entry['scene_id']}.npz", allow_pickle=False) as data:
            target, diameter = data["target"], float(data["diameter"])
        return transform_pair(
            image,
            target,
            diameter,
            self.diam_mean,
            self.crop,
            self.scale_range,
            self.training,
            self.seed,
            self.epoch,
            index,
        )


def make_loader(dataset: SEMDataset, sampler, batch_size: int, workers: int, device: str) -> DataLoader:
    options = {"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}
    return DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device == "cuda",
        **options,
    )
