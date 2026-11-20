"""Pure cyto3 forward model. Output channels are dy, dx and foreground logit."""

from pathlib import Path

import yaml

from autosem.models.cellpose.resnet_torch import CPnet
from autosem.utils.paths import CONFIGS


def build_network(spec: Path = CONFIGS / "model/cyto3.yaml") -> CPnet:
    with spec.open() as stream:
        architecture = yaml.safe_load(stream)
    if set(architecture) != {"nbase", "nout", "sz"}:
        raise ValueError("Expected CPnet architecture fields nbase, nout and sz")
    return CPnet(**architecture, mkldnn=False)
