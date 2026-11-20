from pathlib import Path

import torch
from torch.utils.data import DataLoader

from autosem.data.dataset import SEMDataset, prepare_cache, read_dataset
from autosem.engine.train import epoch_loss
from autosem.models.network import build_network


def test_overfit_one_batch_with_frozen_encoder(tmp_path):
    torch.manual_seed(19)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    root, splits, identity = read_dataset(Path(__file__).resolve().parents[1] / "data/fixtures/tiny")
    prepare_cache(root, splits["train"], tmp_path, identity["fingerprint"], device, 0, 1)
    dataset = SEMDataset(root, splits["train"], tmp_path, 64, 7, False, 30, 0)
    batches = DataLoader(dataset, batch_size=2)
    net = build_network()
    net.downsample.requires_grad_(False)
    frozen = {k: v.clone() for k, v in net.downsample.state_dict().items()}
    optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=0.001)
    losses = [epoch_loss(net, batches, device, optimizer) for _ in range(10)]
    assert losses[-1] < 0.75 * losses[0], losses
    for k, v in net.downsample.state_dict().items():
        torch.testing.assert_close(v, frozen[k], rtol=0, atol=0)
