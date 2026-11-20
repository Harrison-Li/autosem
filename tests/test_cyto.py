import pytest

from autosem.engine.inference import CytoEngine
from autosem.utils.paths import DEFAULT_CHECKPOINT, ROOT


def test_status_does_not_load_model():
    engine = CytoEngine()
    assert engine.status() == {
        "model": "cyto3-sem", "version": "3.1.1.3", "checkpoint_available": DEFAULT_CHECKPOINT.is_file(),
        "loaded": False, "device": "cpu",
        "checkpoint_sha256": engine.manifest["sha256"], "checkpoint_epoch": 100,
    }


def test_missing_checkpoint_does_not_fall_back(tmp_path):
    engine = CytoEngine(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="Missing checkpoint"):
        engine._load()
    assert not engine.status()["loaded"]


def test_corrupt_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "cyto3"
    checkpoint.write_bytes(b"not trusted weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        CytoEngine(checkpoint)._load()


def test_deployed_checkpoint_uses_pinned_manifest():
    engine = CytoEngine(DEFAULT_CHECKPOINT)
    assert engine.checkpoint == ROOT / "weights" / engine.manifest["filename"]
    assert engine.manifest["sha256"] == "6471c52a9e51b46c03344bd73256fcf58b36b5b015f1eb6998f74fce50fb5481"
