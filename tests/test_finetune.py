import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from autosem.data.dataset import SEMDataset, prepare_cache, read_dataset, read_pair
from autosem.losses.segmentation import segmentation_loss
from autosem.engine.inference import CytoEngine

DATASET = Path(__file__).resolve().parents[1] / "data/fixtures/tiny"


def copy_fixture(root):
    shutil.copytree(DATASET, root)


def test_pair_checks_reject_corruption(tmp_path):
    copy_fixture(tmp_path / "dataset")
    root, splits, identity = read_dataset(tmp_path / "dataset")
    entry = splits["train"][0]
    image, mask = read_pair(root, entry, identity["fingerprint"])
    assert image.shape == mask.shape == (64, 64)
    (root / entry["masks"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        read_pair(root, entry, identity["fingerprint"])


def test_dataset_rejects_split_leakage(tmp_path):
    copy_fixture(tmp_path / "dataset")
    root = tmp_path / "dataset"
    train_entry = json.loads((root / "train.jsonl").read_text().splitlines()[0])
    val = (root / "val.jsonl").read_text().splitlines()
    val[0] = json.dumps(train_entry)
    (root / "val.jsonl").write_text("\n".join(val))
    with pytest.raises(ValueError, match="duplicated"):
        read_dataset(root)


def test_loss_matches_flow_and_foreground_contract():
    torch.manual_seed(2)
    target = np.zeros((2, 3, 16, 16), np.float32)
    target[:, 0, 3:10, 3:10] = 1
    target[:, 1, 3:10, 3:10] = 0.6
    target[:, 2, 3:10, 3:10] = 0.8
    prediction = torch.randn(2, 3, 16, 16, requires_grad=True)
    actual = segmentation_loss(torch.from_numpy(target), prediction)
    expected = torch.nn.functional.mse_loss(prediction[:, :2], torch.tensor(target[:, 1:] * 5)) / 2
    expected += torch.nn.functional.binary_cross_entropy_with_logits(prediction[:, 2], torch.tensor(target[:, 0]))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(prediction.grad).all()


def test_export_loads_in_detector_and_detects_tampering(tmp_path, monkeypatch):
    from autosem.models.network import build_network
    from autosem.utils.checkpoints import save_weights

    checkpoint = tmp_path / "sem_best"
    save_weights(checkpoint, build_network().state_dict(), {"epoch": 3})
    monkeypatch.setenv("SEM_CHECKPOINT", str(checkpoint))
    engine = CytoEngine(device="cpu")
    engine._load()
    assert engine.status()["model"] == "cyto3-sem"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key, value in engine.model.net.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    checkpoint.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        CytoEngine(device="cpu")._load()


def test_validation_transform_is_fixed_and_sparse_targets_retained(tmp_path):
    copy_fixture(tmp_path / "dataset")
    root, splits, identity = read_dataset(tmp_path / "dataset")
    sparse = splits["train"][0]
    cache = tmp_path / "flows"
    cache.mkdir()
    prepare_cache(root, [sparse], cache, identity["fingerprint"], torch.device("cpu"), 0, 1)
    data = SEMDataset(root, [sparse], cache, 224, 42, False, 30., 0.5)
    x, y = data[0]
    data.epoch = 100
    xx, yy = data[0]
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_array_equal(y, yy)
    assert x.shape == (2, 224, 224) and y.shape == (3, 224, 224)
    assert set(np.unique(y[0])) <= {0., 1.}
    assert (cache / f"{sparse['scene_id']}.npz").is_file()
