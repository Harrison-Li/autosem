"""Load training defaults from YAML before applying explicit CLI overrides."""

import argparse
from pathlib import Path

import yaml

from autosem.utils.paths import CONFIGS, ROOT


def configure_training(parser: argparse.ArgumentParser) -> argparse.Namespace:
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--config", type=Path, default=CONFIGS / "train.yaml")
    selected, _ = selector.parse_known_args()
    parser.add_argument("--config", type=Path, default=selected.config, help="Training YAML")
    try:
        config = yaml.safe_load(selected.config.read_text())
        directory = selected.config.resolve().parent
        data = yaml.safe_load((directory / config.pop("data_config")).read_text())
        model_spec = directory / config.pop("model_config")
        optimizer = config.pop("optimizer")
        schedule = config.pop("schedule")
        checkpointing = config.pop("checkpointing")
        if optimizer.pop("name") != "adamw" or schedule.pop("name") != "warmup_cosine":
            raise ValueError("cyto3 training uses the adamw optimizer and warmup_cosine schedule")
        defaults = {}
        for group in (config, data, optimizer, schedule, checkpointing):
            if defaults.keys() & group.keys():
                raise ValueError("Duplicate YAML settings")
            defaults.update(group)
        for key in ("dataset", "pretrained", "output"):
            defaults[key] = str(ROOT / defaults[key])
        actions = {a.dest: a for a in parser._actions}
        fields = {
            "dataset",
            "pretrained",
            "output",
            "train_scope",
            "epochs",
            "batch_size",
            "workers",
            "crop",
            "learning_rate",
            "weight_decay",
            "scale_range",
            "seed",
            "device",
            "precision",
            "warmup_epochs",
            "min_lr_ratio",
            "checkpoint_every",
        }
        if defaults.keys() != fields:
            raise ValueError(f"Missing or unknown training settings: {sorted(defaults.keys() ^ fields)}")
        for key, value in defaults.items():
            action = actions[key]
            if action.choices and value not in action.choices:
                raise ValueError(f"Invalid {key}: {value!r}")
            if action.type is not None:
                defaults[key] = action.type(value)
        if not model_spec.is_file():
            raise FileNotFoundError(model_spec)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
        parser.error(f"Invalid config {selected.config}: {error}")
    parser.set_defaults(**defaults, model_config=model_spec)
    return parser.parse_args()
