"""Resolve packaged resources separately from local models, data and outputs."""

import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
_CHECKOUT = PACKAGE.parent.parent
_EDITABLE = (_CHECKOUT / "src/autosem").resolve() == PACKAGE and (
    _CHECKOUT / "configs/train.yaml"
).is_file()
ROOT = Path(os.environ.get("SEM_PROJECT_DIR", _CHECKOUT if _EDITABLE else Path.cwd())).expanduser().resolve()
CONFIGS = _CHECKOUT / "configs" if _EDITABLE else PACKAGE / "resources/configs"
WEIGHT_MANIFEST = _CHECKOUT / "weights/manifest.json" if _EDITABLE else PACKAGE / "resources/manifest.json"
DEFAULT_CHECKPOINT = ROOT / "weights" / json.loads(WEIGHT_MANIFEST.read_text())["filename"]
