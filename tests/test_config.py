import sys

import pytest
import yaml

from autosem.engine.train import arguments
from autosem.utils.paths import CONFIGS


def test_composed_yaml_and_cli_precedence(tmp_path, monkeypatch):
    data = yaml.safe_load((CONFIGS / "data/dataset.yaml").read_text())
    data.update(batch_size=3, crop=32)
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data))
    config = yaml.safe_load((CONFIGS / "train.yaml").read_text())
    config.update(data_config="data.yaml", model_config=str(CONFIGS / "model/cyto3.yaml"))
    config["checkpointing"]["checkpoint_every"] = 2
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(path), "--batch-size", "4"])
    args = arguments()
    assert (args.batch_size, args.crop, args.checkpoint_every) == (4, 32, 2)
    data["batch_sze"] = 5
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit):
        arguments()
