"""Measure CUDA forward latency for the deployed CPnet topology on synthetic inputs."""

import argparse
import json
from statistics import median

import torch

from autosem.models.network import build_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.batches, args.batch_size) < 1:
        parser.error("Batch count and size must be positive")
    torch.manual_seed(42)
    net = build_network().eval().cuda()
    image = torch.randn(args.batch_size, 2, 224, 224, device="cuda")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    with torch.inference_mode():
        for _ in range(5):
            net(image)
        for _ in range(args.batches):
            start.record()
            field = net(image)[0]
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    if not field.isfinite().all():
        raise RuntimeError("Nonfinite network output")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "precision": "float32",
                "input_shape": list(image.shape),
                "batches": len(times),
                "median_batch_ms": median(times),
            }
        )
    )


if __name__ == "__main__":
    main()
