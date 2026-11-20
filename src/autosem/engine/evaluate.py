"""Evaluate full images for instance segmentation and counting; never uses GT diameter."""

import argparse
import json
from pathlib import Path

from autosem.data.dataset import read_dataset, read_pair
from autosem.utils.checkpoints import checkpoint_manifest, sha256, write_json
from autosem.utils.paths import DEFAULT_CHECKPOINT
import numpy as np
import torch
from autosem.models.cellpose import metrics, models


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--diameter",
        type=float,
        default=30.0,
        help="Fixed inference diameter in pixels, matching detector default",
    )
    p.add_argument("--min-size", type=int, default=15)
    p.add_argument("--limit", type=int, default=0, help="0 means entire split")
    a = p.parse_args()
    if a.diameter <= 0 or a.min_size < 0 or a.limit < 0:
        p.error("Invalid diameter, min-size or limit")
    if a.output.exists():
        p.error("Output already exists; choose a new report path")
    root, splits, identity = read_dataset(a.dataset)
    entries = splits[a.split][: a.limit or None]
    device = torch.device(a.device)
    torch.set_num_threads(4)
    checkpoint = a.checkpoint.resolve()
    report = {
        "dataset": identity,
        "split": a.split,
        "images": len(entries),
        "diameter": a.diameter,
        "min_size": a.min_size,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "results": {},
    }
    checkpoint_manifest(checkpoint)
    model = models.CellposeModel(
        pretrained_model=str(checkpoint), device=device, gpu=device.type == "cuda"
    )
    rows = []
    for i, entry in enumerate(entries):
        image, truth = read_pair(root, entry, identity["fingerprint"])
        prediction = model.eval(
            image,
            channels=[0, 0],
            normalize=True,
            diameter=a.diameter,
            min_size=a.min_size,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
        )[0]
        ap, tp, fp, fn = metrics.average_precision(truth, prediction, threshold=[0.5, 0.75])
        predicted_count = int(np.count_nonzero(np.unique(prediction)))
        intersection = np.count_nonzero((truth > 0) & (prediction > 0))
        union = np.count_nonzero((truth > 0) | (prediction > 0))
        rows.append(
            {
                "scene_id": entry["scene_id"],
                "true_count": entry["instances"],
                "predicted_count": predicted_count,
                "count_error": predicted_count - entry["instances"],
                "ap50": float(ap[0]),
                "ap75": float(ap[1]),
                "foreground_iou": intersection / max(1, union),
                "tp": tp.tolist(),
                "fp": fp.tolist(),
                "fn": fn.tolist(),
            }
        )
        print(
            f"{checkpoint.name} {i + 1}/{len(entries)}: true={entry['instances']} predicted={predicted_count}",
            flush=True,
        )
    errors = np.array([r["count_error"] for r in rows])
    report["results"]["finetuned"] = {
        "checkpoint_sha256": sha256(checkpoint),
        "count_mae": float(np.abs(errors).mean()),
        "count_bias": float(errors.mean()),
        "count_rmse": float(np.sqrt((errors**2).mean())),
        **{k: float(np.mean([r[k] for r in rows])) for k in ("ap50", "ap75", "foreground_iou")},
        "per_image": rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.output, report)
    print(
        json.dumps(
            {
                name: {k: v for k, v in result.items() if k != "per_image"}
                for name, result in report["results"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
