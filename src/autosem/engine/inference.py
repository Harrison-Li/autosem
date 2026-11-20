"""Thin adapter around the unchanged Cellpose 3.1.1.3 source."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import numpy as np

from autosem.utils.checkpoints import read_manifest, sha256
from autosem.utils.paths import DEFAULT_CHECKPOINT

DEFAULTS = {
    "diameter": 30.0,
    "min_size": 15,
    "flow_threshold": 0.4,
    "cellprob_threshold": 0.0,
    "invert": False,
}


class CytoEngine:
    def __init__(self, checkpoint: Path | None = None, device: str | None = None):
        path = checkpoint or os.environ.get("SEM_CHECKPOINT") or DEFAULT_CHECKPOINT
        self.checkpoint = Path(path).expanduser().resolve()
        self.manifest = read_manifest(self.checkpoint)
        if self.manifest["cellpose_version"] != "3.1.1.3":
            raise ValueError("Checkpoint must use bundled Cellpose 3.1.1.3")
        self.device = device or os.environ.get("SEM_DEVICE", "cpu")
        self.model = None
        self.lock = threading.Lock()
        self.metadata = {}

    def status(self) -> dict:
        return {
            "model": self.manifest["model"],
            "version": self.manifest["cellpose_version"],
            "checkpoint_available": self.checkpoint.is_file(),
            "loaded": self.model is not None,
            "device": self.device,
            "checkpoint_sha256": self.manifest["sha256"],
            "checkpoint_epoch": self.manifest.get("epoch"),
        }

    def _load(self) -> None:
        if self.model is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {self.checkpoint}")
        digest = sha256(self.checkpoint)
        if digest != self.manifest["sha256"]:
            raise ValueError("cyto3 checkpoint SHA-256 mismatch; refusing to load")

        start = time.perf_counter()
        import torch
        from autosem.models.cellpose import models

        device = self.device
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device != "cpu" and not device.startswith("cuda"):
            raise ValueError("SEM_DEVICE must be cpu, auto, cuda, or cuda:<index>")
        torch_device = torch.device(device)
        if torch_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use SEM_DEVICE=cpu")
        torch.set_num_threads(4)
        model = models.CellposeModel(
            gpu=torch_device.type == "cuda",
            device=torch_device,
            pretrained_model=str(self.checkpoint),
        )
        self.device = str(model.device)
        self.metadata = {
            "model": self.manifest["model"],
            "cellpose_version": self.manifest["cellpose_version"],
            "checkpoint_sha256": digest,
            "checkpoint_bytes": self.checkpoint.stat().st_size,
            "checkpoint_epoch": self.manifest.get("epoch"),
            "dataset_fingerprint": self.manifest.get("dataset_fingerprint"),
            "parameters_count": sum(parameter.numel() for parameter in model.net.parameters()),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": self.device,
            "threads": torch.get_num_threads(),
            "load_seconds": time.perf_counter() - start,
        }
        self.model = model

    def predict(self, rgb: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
        import torch

        with self.lock:
            self._load()
            options = {name: params.get(name, value) for name, value in DEFAULTS.items()}
            use_cuda = self.model.device.type == "cuda"
            if use_cuda:
                torch.cuda.synchronize(self.model.device)
            start = time.perf_counter()
            with torch.inference_mode():
                result = self.model.eval(rgb, **options, normalize=True, batch_size=8, channels=[0, 0])
            if use_cuda:
                torch.cuda.synchronize(self.model.device)
            elapsed = time.perf_counter() - start
            labels = np.asarray(result[0], dtype=np.uint32)
            if labels.shape != rgb.shape[:2]:
                raise RuntimeError("Cellpose returned a mask with the wrong image dimensions")
            metadata = {
                **self.metadata,
                "inference_seconds": elapsed,
                "input_shape": list(rgb.shape),
                "parameters": options,
                "instances": np.count_nonzero(np.unique(labels)),
            }
            return labels, metadata
