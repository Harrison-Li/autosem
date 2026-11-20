"""Decode the first SEM image plane in original pixel coordinates."""

import hashlib
import io

import numpy as np
from PIL import Image, UnidentifiedImageError


class ImageContentError(Exception):
    """An image with unsupported dimensions or intensities."""


def decode_image(data: bytes) -> tuple[np.ndarray, dict]:
    try:
        with Image.open(io.BytesIO(data)) as source:
            width, height = source.size
            if min(width, height) < 16 or max(width, height) > 4096:
                raise ImageContentError("图像边长需在 16–4096 像素之间；请先裁剪超大图像")
            metadata = {
                "original_mode": source.mode,
                "frame": 0,
                "frames": getattr(source, "n_frames", 1),
                "width": width,
                "height": height,
                "intensity_conversion": "RGB uint8",
            }
            if source.mode.startswith("I") or source.mode == "F":
                values = np.asarray(source, dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ImageContentError("图像包含非有限像素")
                low, high = np.percentile(values, [1, 99])
                normalized = (
                    np.clip((values - low) / (high - low), 0, 1) * 255
                    if high > low
                    else np.zeros_like(values)
                )
                rgb = np.repeat(normalized.astype(np.uint8)[..., None], 3, axis=2)
                metadata.update(
                    intensity_conversion="first plane p1–p99 mapped to uint8",
                    percentiles=[float(low), float(high)],
                )
            else:
                rgb = np.asarray(source.convert("RGB")).copy()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("无法读取该图像，请上传 PNG/JPG/TIFF") from error
    metadata["upload_sha256"] = hashlib.sha256(data).hexdigest()
    return rgb, metadata
