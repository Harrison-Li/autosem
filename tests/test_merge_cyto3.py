import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from autosem.data.dataset import read_dataset, read_pair
from autosem.utils.checkpoints import sha256
from scripts import merge_cyto3_datasets as module


def make_export(root, seed):
    root.mkdir()
    (root / "records").mkdir()
    contract = dict(quality="strict", channels=[0, 0], image_filter="_img", mask_filter="_masks",
                    min_train_masks=1, instance_policy="visible", quality_policy="strict", id_policy="consecutive", seed=seed)
    fingerprint = module.fingerprint(contract)
    rng = np.random.default_rng(seed)
    for split in module.SPLITS:
        (root / split).mkdir()
        name = f"{split}_000000"
        image, mask = f"{split}/{name}_img.png", f"{split}/{name}_masks.png"
        Image.fromarray(rng.integers(0, 255, (32, 32), dtype=np.uint8)).save(root / image)
        labels = np.zeros((32, 32), np.uint16)
        labels[2:10, 2:10] = 1
        labels[12:20, 12:20] = 2
        Image.fromarray(labels).save(root / mask)
        entry = dict(scene_id=name, image=image, masks=mask, record=f"records/{name}.json", instances=2,
                     source_directory=f"samples/{split}/{name}", surface_profile="spheres")
        record = dict(scene_id=name, accepted=True, fingerprint=fingerprint, split=split, reasons=[], instances=2,
                      files_sha256={image: sha256(root / image), mask: sha256(root / mask)})
        (root / entry["record"]).write_text(json.dumps(record))
        (root / f"{split}.jsonl").write_text(json.dumps(entry) + "\n")
    (root / "dataset.json").write_text(json.dumps(contract))
    (root / "summary.json").write_text(json.dumps(dict(complete=True, fingerprint=fingerprint,
        split_counts={s: 1 for s in module.SPLITS}, source_images=3, exported_images=3, exported_instances=6)))
    return root


def test_merge_names_splits_bytes_and_resume(tmp_path):
    sources = [make_export(tmp_path / f"source{i}", i) for i in (1, 2)]
    output = tmp_path / "merged"
    summary = module.merge(sources, output, workers=2)
    assert summary["split_counts"] == dict(train=2, val=2, test=2)
    assert summary["exported_images"] == 6 and summary["exported_instances"] == 12
    root, splits, identity = read_dataset(output)
    for split, entries in splits.items():
        for i, entry in enumerate(entries, 1):
            assert entry["scene_id"] == f"batch{i:02d}_{split}_000000"
            read_pair(root, entry, identity["fingerprint"])
            for key in ("image", "masks"):
                old = sources[i - 1] / split / Path(entry[key]).name.removeprefix(f"batch{i:02d}_")
                assert (root / entry[key]).read_bytes() == old.read_bytes()
    assert module.merge(sources, output, workers=2) == summary
    image = root / splits["train"][0]["image"]
    image.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="corrupted"):
        module.merge(sources, output, workers=2)


def test_duplicate_pixels_rejected_across_splits(tmp_path):
    first = make_export(tmp_path / "first", 1)
    second = make_export(tmp_path / "second", 2)
    target = second / "val/val_000000_img.png"
    target.write_bytes((first / "train/train_000000_img.png").read_bytes())
    path = second / "records/val_000000.json"
    record = json.loads(path.read_text())
    record["files_sha256"]["val/val_000000_img.png"] = sha256(target)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Duplicate image pixels"):
        module.merge([first, second], tmp_path / "merged")
    assert not (tmp_path / "merged/summary.json").exists()


def test_bad_source_hash_and_repeated_batch_rejected(tmp_path):
    first = make_export(tmp_path / "first", 1)
    second = make_export(tmp_path / "second", 2)
    with pytest.raises(ValueError, match="more than once"):
        module.merge([first, first], tmp_path / "same")
    (second / "train/train_000000_masks.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        module.merge([first, second], tmp_path / "bad")
    assert not (tmp_path / "bad/summary.json").exists()
