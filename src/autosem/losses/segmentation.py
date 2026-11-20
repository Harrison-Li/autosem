"""Cellpose's flow regression and foreground classification objective."""

import torch
from autosem.models.cellpose.train import _loss_fn_seg


def segmentation_loss(target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    # The original implementation takes a NumPy target in (foreground, dy, dx) order.
    return _loss_fn_seg(target.numpy(), prediction.float(), prediction.device)
