"""Measure printed rulers and read their physical length for user confirmation."""

from __future__ import annotations

import math
import re
import threading

import cv2
import numpy as np
from PIL import Image

from .instrument_marks import PrintedRuler, annotation_intensity, printed_rulers

UNIT_TO_NM = {
    "pm": 1e-3,
    "å": 0.1, "a": 0.1, "angstrom": 0.1,
    "nm": 1.0, "纳米": 1.0,
    "um": 1e3, "µm": 1e3, "μm": 1e3, "micron": 1e3, "microns": 1e3, "微米": 1e3,
    "mm": 1e6, "毫米": 1e6,
    "cm": 1e7, "厘米": 1e7,
    "m": 1e9, "米": 1e9,
}
UNIT_PATTERN = re.compile(
    r"(?<![\w.,])([+-]?\d+(?:[.,]\d+)?)\s*(pm|nm|µm|μm|um|mm|cm|å|angstrom|microns?|纳米|微米|毫米|厘米|米|m)(?![a-z])",
    re.IGNORECASE,
)

_OCR = None
_OCR_LOCK = threading.Lock()


def _ocr():
    global _OCR
    with _OCR_LOCK:
        if _OCR is None:
            try:
                from rapidocr_onnxruntime import RapidOCR

                _OCR = RapidOCR()
            except Exception:  # OCR is optional
                _OCR = False
    return _OCR or None


def parse_length(text: str) -> tuple[float, str, float] | None:
    """'1.00 µm' -> (1.0, 'µm', 1000.0 nm). Returns None if no length is found."""
    normalized = text.replace("μ", "µ").replace("Μ", "µ").replace("−", "-")
    if re.search(r"\b(?:WD|working\s+distance)(?=\b|\d)|\d\s*kV\b", normalized, re.IGNORECASE):
        return None
    match = UNIT_PATTERN.search(normalized)
    if not match or re.search(r"\d\s+$", normalized[:match.start()]):
        return None
    value = float(match.group(1).replace(",", "."))
    unit = match.group(2)
    factor = UNIT_TO_NM.get(unit.lower()) or UNIT_TO_NM.get(unit)
    if factor is None:
        return None
    length_nm = value * factor
    if not math.isfinite(length_nm) or length_nm <= 0:
        return None
    return value, unit, length_nm


def find_bar(image: np.ndarray) -> dict | None:
    """Locate the widest thin bright horizontal component (the scale bar)."""
    grey = image.mean(axis=2) if image.ndim == 3 else image.astype(np.float32)
    height, width = grey.shape
    bright = (grey > 170).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    best = None
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if w < 0.04 * width or w > 0.7 * width or h > max(14, 0.03 * height) or w < 5 * h:
            continue
        # A bar is a solid run: most of its bounding box is filled along a row.
        component = labels[y : y + h, x : x + w] == index
        longest_row = int(component.sum(axis=1).max())
        if longest_row < 0.9 * w:
            continue
        rank = (w, y)  # widest first, lower in the image preferred
        if best is None or rank > best[0]:
            best = (rank, {"bar_px": longest_row, "bbox": [x, y, x + w, y + h]})
    return best[1] if best else None


def _read_crop(ocr, crop: np.ndarray, origin: tuple, zoom: int, target: tuple,
               focused: bool) -> tuple[dict | None, list[dict]]:
    x0, y0, x1, y1 = target
    if zoom > 1:
        crop = np.asarray(Image.fromarray(crop).resize((crop.shape[1] * zoom, crop.shape[0] * zoom), Image.Resampling.BICUBIC))
    result, _ = ocr(np.ascontiguousarray(crop))
    center_target = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
    texts, tokens, parsed = [], [], []
    for box, text, confidence in result or []:
        pts = np.asarray(box, dtype=np.float32) / zoom + np.asarray(origin, dtype=np.float32)
        center = pts.mean(axis=0)
        entry = {"text": text, "confidence": round(float(confidence), 3), "center": [round(float(center[0]), 1), round(float(center[1]), 1)]}
        texts.append(entry)
        low, high = pts.min(axis=0), pts.max(axis=0)
        if focused and (high[1] < y0 or low[1] > y1):
            continue
        tokens.append((entry, low, high))
    # RapidOCR can split "100 nm" into adjacent number and unit boxes.
    groups = []
    for token in sorted(tokens, key=lambda item: item[1][0]):
        entry, low, high = token
        for group in groups:
            _, prev_low, prev_high = group[-1]
            height = max(high[1] - low[1], prev_high[1] - prev_low[1])
            overlap = min(high[1], prev_high[1]) - max(low[1], prev_low[1])
            gap = low[0] - prev_high[0]
            if overlap >= 0.5 * height and -0.25 * height <= gap <= 1.5 * height:
                group.append(token)
                break
        else:
            groups.append([token])
    for group in groups:
        entry = group[0][0]
        low = np.min([item[1] for item in group], axis=0)
        high = np.max([item[2] for item in group], axis=0)
        th = max(1, high[1] - low[1])
        if max(x0 - high[0], low[0] - x1) > (0.5 if focused else 2) * th:
            continue
        if not focused and max(y0 - high[1], low[1] - y1) > 3 * th:
            continue
        if len(group) > 1:
            entry = {"text": " ".join(item[0]["text"] for item in group),
                     "confidence": min(item[0]["confidence"] for item in group),
                     "center": ((low + high) / 2).tolist()}
        length = parse_length(entry["text"])
        if length is not None:
            distance = float(np.linalg.norm(np.asarray(entry["center"]) - center_target))
            parsed.append((distance, entry, length))
    if not parsed:
        return None, texts
    parsed.sort(key=lambda item: item[0])
    _, entry, (value, unit, nm) = parsed[0]
    return {"text": entry["text"], "confidence": entry["confidence"], "value": value, "unit": unit, "length_nm": nm}, texts


def _read_context(ocr, image: np.ndarray, bbox: tuple, label_box: tuple | None = None) -> tuple[dict | None, list[dict]]:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = bbox
    pad_x, pad_y = int(0.15 * width), int(0.09 * height)
    left, top = max(0, x0 - pad_x), max(0, y0 - pad_y)
    crop = image[top:min(height, y1 + pad_y), left:min(width, x1 + pad_x)]
    zoom = 2 if max(crop.shape[:2]) < 900 else 1
    return _read_crop(ocr, crop, (left, top), zoom, label_box or bbox, focused=label_box is not None)


def _read_ruler(ocr, image: np.ndarray, ruler: PrintedRuler) -> tuple[dict | None, list[dict], bool]:
    """Read an isolated legend on the original pixels and on its recovered ink."""
    x0, y0, x1, y1 = ruler.label_box
    h = y1 - y0
    pad_x, pad_y = max(8, round(3.5 * h)), max(6, round(0.8 * h))
    left, top = max(0, x0 - pad_x), max(0, y0 - pad_y)
    crop = image[top:y1 + pad_y, left:x1 + pad_x]
    gray = annotation_intensity(crop, on_white=ruler.panel_rows is not None and not ruler.light)
    ink = gray >= ruler.threshold if ruler.light else gray <= 255 - ruler.threshold
    clean = np.where(ink, 0, 255).astype(np.uint8)
    zoom = max(2, min(5, math.ceil(40 / h)))
    context, texts = _read_context(ocr, image, ruler.bbox, ruler.label_box)
    readings = [context] if _usable(context, 0.6) else []
    views = (cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB), crop)
    for view in (views[:1] if _usable(context) else views):
        label, seen = _read_crop(ocr, view, (left, top), zoom, ruler.label_box, focused=True)
        texts.extend(seen)
        if _usable(label, 0.6):
            readings.append(label)
    if not readings:
        # The text detector can split individual glyphs even on a clean line.
        # Read the located legend as a single line and require both views to agree.
        pad = max(3, round(0.4 * h))
        gy = slice(max(0, y0 - top - pad), y1 - top + pad)
        gx = slice(max(0, x0 - left - pad), x1 - left + pad)
        for view in views:
            line = cv2.resize(view[gy, gx], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            items, _ = ocr(line, use_det=False, use_cls=False)
            if not items or len(items) != 1:
                continue
            text, confidence = items[0]
            entry = {"text": text, "confidence": round(float(confidence), 3),
                     "center": [(x0 + x1) / 2, (y0 + y1) / 2]}
            texts.append(entry)
            length = parse_length(text) if UNIT_PATTERN.fullmatch(text.strip()) else None
            if length:
                label = {**entry, "value": length[0], "unit": length[1], "length_nm": length[2]}
                if _usable(label):
                    readings.append(label)
        if len(readings) < 2:
            return None, texts, False
    if len({entry["length_nm"] for entry in readings}) > 1:
        return None, texts, True
    best = max(readings, key=lambda entry: entry["confidence"], default=None)
    # A marginal reading needs the same number and unit in another view.
    if not _usable(best, 0.75 if len(readings) >= 2 else 0.8):
        best = None
    return best, texts, False


def _usable(label: dict | None, confidence: float = 0.8) -> bool:
    # A lost micro prefix often leaves an isolated 'm'. Require the user to supply its unit.
    return label is not None and label["confidence"] >= confidence and label["unit"].lower() not in {"m", "米"}


def _geometry(bbox: tuple, endpoints: tuple, kind: str) -> dict:
    left, right = map(float, endpoints)
    y = float((bbox[1] + bbox[3]) / 2)
    return {"found": True, "bar_px": right - left, "bar_bbox": [int(v) for v in bbox],
            "bar_line": [[left, y], [right, y]], "bar_kind": kind, "texts": []}


def detect_scale_bar(image: np.ndarray) -> dict:
    rulers = sorted(printed_rulers(image), key=lambda r: (
        r.label_box is not None, r.panel_rows is not None, r.kind != "bar", r.endpoints[1] - r.endpoints[0]
    ), reverse=True)
    if rulers:
        labeled = [r for r in rulers if r.label_box is not None]
        candidates = [(_geometry(r.bbox, r.endpoints, r.kind), r) for r in (labeled or rulers[:1])]
    else:
        bar = find_bar(image)
        if bar is None:
            return {"found": False, "message": "未能定位标尺，请手动标两端。"}
        x0, y0, x1, y1 = bar["bbox"]
        left = (x0 + x1 - bar["bar_px"]) / 2
        candidates = [(_geometry(bar["bbox"], (left, left + bar["bar_px"]), "bar"), None)]
    first = candidates[0][0]
    ocr = _ocr()
    valid = []
    conflict = len(candidates) > 4
    for result, ruler in candidates[:4]:
        if ocr is None:
            break
        if ruler is not None and ruler.label_box is not None:
            label, texts, disagreed = _read_ruler(ocr, image, ruler)
            conflict |= disagreed
        else:
            label, texts = _read_context(ocr, image, tuple(result["bar_bbox"]))
            if not _usable(label):
                label = None
        result["texts"] = texts
        if label:
            valid.append({**result, **label, "pixel_size_nm": label["length_nm"] / result["bar_px"]})
    if valid and not conflict:
        best = valid[0]
        if all(math.isclose(v["pixel_size_nm"], best["pixel_size_nm"], rel_tol=0.02) for v in valid):
            return best
        conflict = True
    first["message"] = ("标尺候选或两次读数不一致，请核对端点并填写长度和单位。" if conflict else
                        "已定位标尺，长度文字或单位未能确认，请手动填写。")
    return first
