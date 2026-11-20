"""Fine-tune bundled cyto3 with torchrun DDP; stream images and cache target flows."""

from __future__ import annotations

import argparse
from datetime import timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import time

from autosem.data.dataset import SEMDataset, make_loader, prepare_cache, read_dataset
from autosem.losses.segmentation import segmentation_loss
from autosem.models.network import build_network
from autosem.utils.checkpoints import checkpoint_manifest, save_weights, sha256, source_hash, write_json
from autosem.utils.config import configure_training

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--pretrained", type=Path)
    p.add_argument(
        "--train-scope",
        choices=["decoder", "full"],
        help="decoder freezes encoder weights and BatchNorm statistics; full updates all trainable layers",
    )
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, help="Per GPU; effective batch is this times GPU count")
    p.add_argument("--workers", type=int, help="CPU data workers per GPU")
    p.add_argument("--crop", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--scale-range", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument(
        "--resume", action="store_true", help="Resume last.pt in output; also reuse partial flow preparation"
    )
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--limit-train", type=int, default=0, help="Smoke tests only; 0 means all")
    p.add_argument("--limit-val", type=int, default=0, help="Smoke tests only; 0 means all")
    p.add_argument("--precision", choices=["float32", "bf16"])
    p.add_argument("--warmup-epochs", type=int)
    p.add_argument("--min-lr-ratio", type=float)
    p.add_argument(
        "--checkpoint-every", type=int, help="Save training state every N epochs and on completion"
    )
    a = configure_training(p)
    if a.checkpoint_every < 1:
        p.error("checkpoint_every must be positive")
    if a.warmup_epochs < 0 or not 0 <= a.min_lr_ratio <= 1:
        p.error("Invalid LR schedule")
    if (
        min(a.epochs, a.batch_size, a.crop) < 1
        or a.crop % 16
        or min(a.workers, a.limit_train, a.limit_val) < 0
    ):
        p.error(
            "Positive epochs/batch/crop required; crop must be divisible by 16; workers/limits cannot be negative"
        )
    if (
        not 0 < a.learning_rate < 1
        or not 0 <= a.scale_range <= 2
        or not math.isfinite(a.weight_decay)
        or a.weight_decay < 0
    ):
        p.error("Invalid learning rate, weight decay or scale range")
    return a


def epoch_loss(net, batches: DataLoader, device: torch.device, optimizer=None, precision="float32") -> float:
    total = torch.zeros(2, dtype=torch.float64, device=device)
    net.train(optimizer is not None)
    model = net.module if isinstance(net, DDP) else net
    if not any(p.requires_grad for p in model.downsample.parameters()):
        # train() recursively enables BatchNorm updates, even for frozen parameters.
        model.downsample.eval()
    with torch.set_grad_enabled(optimizer is not None):
        for x, target in batches:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                prediction = net(x)[0]
            # Exact bundled Cellpose 3 flow MSE/2 + foreground BCE, in float32.
            loss = segmentation_loss(target, prediction)
            valid = torch.isfinite(loss).to(torch.int32)
            if optimizer is not None and dist.is_initialized():
                dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if not valid.item():
                raise FloatingPointError("Nonfinite loss; checkpoint from previous epoch is intact")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
            total[0] += loss.detach().double() * len(x)
            total[1] += len(x)
    if dist.is_initialized():
        dist.all_reduce(total)
    return (total[0] / total[1]).item()


def publish(output: Path, state: dict, splits: dict, complete: bool = False) -> None:
    contract = state["contract"]
    metadata = {
        "dataset_fingerprint": contract["dataset"]["fingerprint"],
        "epoch": state["best_epoch"],
        "val_loss": state["best_loss"],
        "training_source_sha256": contract["source_sha256"],
        "train_scope": contract["settings"]["train_scope"],
        "selection_metric": "synthetic_val_loss",
    }
    save_weights(output / "sem_cyto3_best", state["best_model"], metadata)
    write_json(output / "history.json", state["history"])
    if complete:
        save_weights(
            output / "sem_cyto3_last",
            state["model"],
            {**metadata, "epoch": state["epoch"], "val_loss": state["history"][-1]["val_loss"]},
        )
        write_json(
            output / "summary.json",
            {
                "complete": True,
                "epochs": state["epoch"],
                "best_epoch": state["best_epoch"],
                "best_val_loss": state["best_loss"],
                "train_images": len(splits["train"]),
                "val_images": len(splits["val"]),
                "test_images_held_out": len(splits["test"]),
                "world_size": contract["world_size"],
                "smoke_test": bool(contract["settings"]["limit_train"] or contract["settings"]["limit_val"]),
            },
        )


def run(args: argparse.Namespace, rank: int, world: int, device: torch.device) -> None:
    if rank == 0:
        print(f"Checking dataset manifests and file presence: {args.dataset}", flush=True)
    root, splits, identity = read_dataset(args.dataset)
    pretrained = args.pretrained.resolve()
    manifest = checkpoint_manifest(pretrained)
    for split, limit in (("train", args.limit_train), ("val", args.limit_val)):
        if limit:
            splits[split] = splits[split][:limit]
    if len(splits["train"]) < world:
        raise ValueError("Training set is smaller than the number of ranks")
    if rank == 0:
        print(f"Dataset: {root}\nSplits: { {s: len(v) for s, v in splits.items()} }", flush=True)
        print(
            f"Torch {torch.__version__}; {world} process(es); {device}; global batch {args.batch_size * world}",
            flush=True,
        )
        print(f"Training scope: {args.train_scope}; pretrained: {pretrained}", flush=True)
        print(
            "Training uses raw grayscale images; scale-bar figures are excluded. Test split is held out.",
            flush=True,
        )
    if args.check_only:
        if rank == 0:
            print(
                "Preflight passed (manifests, file presence, pretrained hash, device, distributed startup)."
            )
        return

    output = args.output.resolve()
    settings = {
        k: v
        for k, v in vars(args).items()
        if k
        not in {
            "dataset",
            "output",
            "pretrained",
            "config",
            "model_config",
            "resume",
            "check_only",
            "prepare_only",
            "workers",
        }
    }
    settings["model_spec_sha256"] = sha256(args.model_config)
    contract = {
        "dataset": identity,
        "settings": settings,
        "world_size": world,
        "pretrained_sha256": manifest["sha256"],
        "source_sha256": source_hash(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
    }
    lock = None
    setup_error = None
    if rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=True)
            lock = (output / ".lock").open("w")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            config = output / "run.json"
            if config.exists():
                if not args.resume or json.loads(config.read_text()) != contract:
                    raise ValueError(
                        "Output already exists: use --resume with identical settings/source or a NEW output"
                    )
            elif args.resume:
                raise ValueError("Cannot resume: run.json missing")
            else:
                write_json(config, contract)
            (output / "flows").mkdir(exist_ok=True)
        except Exception as exc:
            setup_error = str(exc) or type(exc).__name__
    errors = [setup_error]
    if world > 1:
        dist.broadcast_object_list(errors, src=0)
    if errors[0]:
        raise RuntimeError(errors[0])
    try:
        prepare_cache(
            root,
            splits["train"] + splits["val"],
            output / "flows",
            identity["fingerprint"],
            device,
            rank,
            world,
        )
        if world > 1:
            dist.barrier()
        if args.prepare_only:
            return

        torch.manual_seed(args.seed)
        net = build_network(args.model_config).to(device)
        net.load_state_dict(torch.load(pretrained, map_location=device, weights_only=True), strict=True)
        net.downsample.requires_grad_(args.train_scope == "full")
        diameters = []
        for entry in splits["train"]:
            with np.load(output / "flows" / f"{entry['scene_id']}.npz") as data:
                diameters.append(float(data["diameter"]))
        net.diam_labels.data.fill_(float(np.mean(diameters)))
        parameters = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
        if rank == 0:
            print(
                f"Trainable parameters: {sum(p.numel() for p in parameters):,}; "
                f"frozen: {sum(p.numel() for p in net.parameters() if not p.requires_grad):,}",
                flush=True,
            )
        start, best, best_epoch, best_state, history = 0, math.inf, 0, None, []
        checkpoint = output / "last.pt"
        if args.resume and checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["contract"] != contract:
                raise ValueError("Checkpoint contract differs from this run")
            net.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            start, best, best_epoch = state["epoch"], state["best_loss"], state["best_epoch"]
            best_state, history = state["best_model"], state["history"]
            if rank == 0:
                print(f"Resuming after epoch {start}", flush=True)
        if start >= args.epochs:
            if rank == 0:
                publish(output, state, splits, complete=True)
                print("All configured epochs already completed.")
            return
        train_net = (
            DDP(net, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else net
        )
        train_data = SEMDataset(
            root,
            splits["train"],
            output / "flows",
            args.crop,
            args.seed,
            True,
            net.diam_mean.item(),
            args.scale_range,
        )
        val_data = SEMDataset(
            root,
            splits["val"],
            output / "flows",
            args.crop,
            args.seed,
            False,
            net.diam_mean.item(),
            args.scale_range,
        )
        train_sampler = DistributedSampler(train_data, num_replicas=world, rank=rank, seed=args.seed)
        train_loader = make_loader(train_data, train_sampler, args.batch_size, args.workers, args.device)
        # No validation padding/duplicates. Bypass DDP forward so unequal shard lengths are safe.
        val_loader = make_loader(
            val_data, range(rank, len(val_data), world), args.batch_size, args.workers, args.device
        )
        if start == 0:
            best = epoch_loss(net, val_loader, device, precision=args.precision)
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if rank == 0:
                print(f"Pretrained baseline: val={best:.5f}; epoch 0 remains eligible as best.", flush=True)
        for epoch in range(start, args.epochs):
            began = time.monotonic()
            train_data.epoch = epoch
            train_sampler.set_epoch(epoch)
            torch.manual_seed(args.seed + epoch * world + rank)
            warmup = min(args.warmup_epochs, args.epochs)
            lr = args.learning_rate * (
                (epoch + 1) / warmup
                if epoch < warmup
                else args.min_lr_ratio
                + (1 - args.min_lr_ratio)
                * (1 + math.cos(math.pi * (epoch - warmup) / max(1, args.epochs - warmup - 1)))
                / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            training_loss = epoch_loss(train_net, train_loader, device, optimizer, args.precision)
            if world > 1:
                # Evaluate the same rank-0 BatchNorm running statistics on all shards.
                for buffer in net.buffers():
                    dist.broadcast(buffer, src=0)
            validation_loss = epoch_loss(net, val_loader, device, precision=args.precision)
            if rank == 0:
                cpu_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                if validation_loss < best:
                    best, best_epoch, best_state = validation_loss, epoch + 1, cpu_state
                row = {
                    "epoch": epoch + 1,
                    "train_loss": training_loss,
                    "val_loss": validation_loss,
                    "lr": lr,
                    "seconds": time.monotonic() - began,
                }
                history.append(row)
                state = {
                    "epoch": epoch + 1,
                    "model": cpu_state,
                    "optimizer": optimizer.state_dict(),
                    "best_model": best_state,
                    "best_loss": best,
                    "best_epoch": best_epoch,
                    "history": history,
                    "contract": contract,
                }
                if (epoch + 1) % args.checkpoint_every == 0 or epoch + 1 == args.epochs:
                    temporary = output / "last.pt.tmp"
                    torch.save(state, temporary)
                    temporary.replace(checkpoint)
                    publish(output, state, splits)
                print(
                    f"Epoch {epoch + 1}/{args.epochs}: train={training_loss:.5f} val={validation_loss:.5f} "
                    f"best={best:.5f} lr={lr:.2g} seconds={row['seconds']:.1f}",
                    flush=True,
                )
            if world > 1:
                dist.barrier()
        if rank == 0:
            publish(output, state, splits, complete=True)
            print(f"Completed. Detector checkpoint: {output / 'sem_cyto3_best'}", flush=True)
    finally:
        if lock is not None:
            lock.close()


def main() -> None:
    args = arguments()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.set_num_threads(1)
    if args.device == "cuda":
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
        if not torch.cuda.is_available() or torch.cuda.device_count() < local_world:
            raise RuntimeError(
                f"CUDA rank {local_rank} unavailable: Torch={torch.__version__}, "
                f"CUDA={torch.version.cuda}, visible GPUs={torch.cuda.device_count()}. "
                f"Select a CUDA-enabled SEM_TRAIN_PYTHON and allocate {local_world} GPUs."
            )
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=2))
    try:
        if world > 1:
            # NCCL initialization is lazy; force a real collective before claiming preflight passed.
            probe = torch.ones(1, device=device)
            dist.all_reduce(probe)
            if probe.item() != world:
                raise RuntimeError("Distributed startup collective failed")
        run(args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
