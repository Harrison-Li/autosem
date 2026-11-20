"""Shared web and CLI inference at original image coordinates."""

from typing import Literal
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from autosem.engine.inference import CytoEngine
from autosem.engine.instrument_marks import suppress_instrument_marks


class RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: Literal["finetuned_v2"] = "finetuned_v2"
    diameter: FiniteFloat = Field(default=30, ge=5, le=1000)
    min_size: int = Field(default=15, ge=1, le=1000000)
    flow_threshold: FiniteFloat = Field(default=0.4, ge=0, le=3)
    cellprob_threshold: FiniteFloat = Field(default=0, ge=-10, le=10)
    invert: bool = False
    max_side: int = Field(default=1024)
    content_height: int | None = Field(default=None, ge=16)

    def analysis_height(self, height: int, width: int) -> int:
        if self.max_side not in (0, 512, 1024, 2048):
            raise ValueError("推理最长边需为 0、512、1024 或 2048")
        if self.content_height is not None and self.content_height > height:
            raise ValueError("分析区域不能超过原图高度")
        content_height = self.content_height or height
        factor = min(1.0, self.max_side / max(content_height, width)) if self.max_side else 1.0
        if min(round(content_height * factor), round(width * factor)) < 16:
            raise ValueError("缩小后分析区域过窄，请选择原始分辨率或增加分析高度")
        return content_height


def segment_image(rgb: np.ndarray, engine: CytoEngine, parameters: dict):
    height, width = rgb.shape[:2]
    content_height = parameters["content_height"]
    limit = parameters["max_side"]
    factor = min(1.0, limit / max(content_height, width)) if limit else 1.0
    target = (round(width * factor), round(content_height * factor))
    image = np.asarray(Image.fromarray(rgb[:content_height]).resize(target, Image.Resampling.LANCZOS))
    params = {
        key: parameters[key]
        for key in ("diameter", "min_size", "flow_threshold", "cellprob_threshold", "invert")
    }
    params["diameter"] *= factor
    params["min_size"] = max(1, round(params["min_size"] * factor**2))
    labels, metadata = engine.predict(image, params)
    if labels.shape != image.shape[:2] or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise RuntimeError("模型返回了无效的实例标签")
    restored = np.asarray(
        Image.fromarray(labels.astype(np.int32), mode="I").resize(
            (width, content_height), Image.Resampling.NEAREST
        )
    )
    full = np.zeros((height, width), dtype=np.uint32)
    full[:content_height] = restored
    cleaned, annotation_ids = suppress_instrument_marks(rgb, full)
    metadata.update(
        inference_parameters=params,
        resize_factor=factor,
        input_shape=list(image.shape),
        labels_shape=list(full.shape),
        source_coordinate_system="original image pixels",
    )
    return full, cleaned, annotation_ids, metadata
