"""Segment one SEM image and export its original-coordinate uint32 instance mask."""

import argparse
import json
from pathlib import Path

import numpy as np

from autosem.data.images import decode_image
from autosem.engine.inference import CytoEngine, DEFAULTS
from autosem.engine.measurement import filtered_labels
from autosem.engine.segmentation import RunOptions, segment_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New .npy mask file")
    parser.add_argument("--checkpoint", type=Path, help="Weights with adjacent checksum manifest")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-side", type=int, default=1024, choices=[0, 512, 1024, 2048])
    parser.add_argument("--content-height", type=int)
    for name in ("diameter", "min_size", "flow_threshold", "cellprob_threshold"):
        parser.add_argument("--" + name.replace("_", "-"), type=type(DEFAULTS[name]), default=DEFAULTS[name])
    parser.add_argument("--invert", action="store_true")
    args = parser.parse_args()
    if args.output.suffix != ".npy" or args.output.exists():
        parser.error("Choose a new .npy output path")
    rgb, _ = decode_image(args.image.read_bytes())
    options = RunOptions(**{k: getattr(args, k) for k in (*DEFAULTS, "max_side", "content_height")})
    params = options.model_dump()
    params["content_height"] = options.analysis_height(*rgb.shape[:2])
    _, cleaned, excluded, metadata = segment_image(rgb, CytoEngine(args.checkpoint, args.device), params)
    labels = filtered_labels(cleaned, excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.save(stream, labels, allow_pickle=False)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "instances": int(np.count_nonzero(np.unique(labels))),
                "checkpoint_sha256": metadata["checkpoint_sha256"],
            }
        )
    )
