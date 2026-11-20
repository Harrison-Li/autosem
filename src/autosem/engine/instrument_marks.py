"""Identify predicted instances on printed SEM annotations in original coordinates."""

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np


def _bounds(boxes: list) -> tuple:
    x0, y0, x1, y1 = zip(*boxes)
    return min(x0), min(y0), max(x1), max(y1)


def annotation_intensity(image: np.ndarray, *, on_white: bool = False) -> np.ndarray:
    if image.ndim == 2:
        return image
    # A saturated colored stroke can share its brightest channel with white paper.
    return image.min(axis=2) if on_white else image.max(axis=2)


@dataclass
class PrintedRuler:
    parts: list
    endpoints: tuple
    kind: str
    label_box: tuple | None
    glyphs: list
    light: bool
    threshold: int
    panel_rows: tuple[int, int] | None

    @property
    def bbox(self) -> tuple:
        return _bounds(self.parts)


def _rulers(boxes: np.ndarray, stats: np.ndarray, components: np.ndarray, indices: np.ndarray, height: int) -> list:
    width = components.shape[1]
    _, _, w, h, area = stats.T
    solid = area >= 0.94 * w * h
    wide = (w >= max(16, 0.04 * width)) & (w <= 0.7 * width) & (w >= 1.5 * h) & (h <= max(20, 0.08 * height))
    rulers = []
    for i in np.flatnonzero(wide):
        x0, y0, x1, y1 = boxes[i]
        if solid[i]:
            if w[i] >= 6 * h[i] and h[i] <= max(16, 0.04 * height):
                rulers.append(([boxes[i]], (x0, x1), "bar"))
            continue
        # Even a short H-shaped ruler has a thin continuous shaft and two tall, narrow caps.
        component = components[y0:y1, x0:x1] == indices[i]
        shaft = np.flatnonzero(component.sum(axis=1) >= 0.98 * w[i])
        if not shaft.size:
            continue
        if w[i] < 6 * h[i] and (shaft[-1] - shaft[0] + 1 != shaft.size or shaft.size > 0.35 * h[i]
                                or shaft[0] < 0.1 * h[i] or shaft[-1] >= 0.9 * h[i]):
            continue
        caps = np.flatnonzero(component.sum(axis=0) >= 0.85 * h[i])
        limit = max(3, round(0.06 * w[i]))
        left, right = caps[caps < limit], caps[caps >= w[i] - limit]
        if (left.size and right.size and left.size + right.size == caps.size
                and left[0] == 0 and right[-1] == w[i] - 1
                and left[-1] + 1 == left.size and w[i] - right[0] == right.size):
            rulers.append(([boxes[i]], (x0 + left.mean() + 0.5, x0 + right.mean() + 0.5), "capped"))

    # Some instruments print a row of equal, regularly spaced vertical ticks.
    ticks = (area >= 0.82 * w * h) & (h >= 4) & (h <= max(14, 0.04 * height)) & (h >= 2 * w)
    rows = defaultdict(list)
    for box in boxes[ticks]:
        top, bottom = box[1], box[3]
        key = (top, bottom)
        if key not in rows:
            key = next(((top + dy, bottom + db) for dy in (0, -1, 1) for db in (0, -1, 1)
                        if (top + dy, bottom + db) in rows), key)
        rows[key].append(tuple(box))
    sequences = []
    for row in rows.values():
        row.sort()
        run = []
        for i in range(len(row) - 3):
            four = row[i:i + 4]
            widths = [right - left for left, _, right, _ in four]
            gaps = np.diff([box[0] for box in four])
            if (max(widths) - min(widths) <= 1 and min(gaps) >= 2 * max(widths)
                    and max(gaps) - min(gaps) <= max(2, 0.1 * min(gaps))):
                if run and run[-1] == four[-2]:
                    run.append(four[-1])
                else:
                    run = four
                    sequences.append(run)
    for run in sequences:
        left = (run[0][0] + run[0][2]) / 2
        right = (run[-1][0] + run[-1][2]) / 2
        if right - left >= max(16, 0.04 * width):
            rulers.append((run, (left, right), "ticks"))
    return rulers


def _words(boxes: np.ndarray, stats: np.ndarray, shape: tuple, height: int) -> list:
    _, _, w, h, area = stats.T
    glyphs = boxes[(h >= 4) & (h <= max(16, 0.06 * height)) & (w <= 2 * h)
                   & (area >= 0.1 * w * h) & (area < 0.94 * w * h)]
    # Join nearby glyphs at mid-height so adjacent text lines stay separate.
    bands = np.zeros(shape, dtype=np.uint8)
    for x0, y0, x1, y1 in glyphs:
        pad = max(2, (y1 - y0) // 2)
        third = (y1 - y0) // 3
        bands[y0 + third:y1 - third, max(0, x0 - pad):x1 + pad] = 1
    _, word_ids = cv2.connectedComponents(bands)
    groups = defaultdict(list)
    for box in glyphs:
        x0, y0, x1, y1 = box
        groups[word_ids[(y0 + y1) // 2, (x0 + x1) // 2]].append(box)
    words = []
    for group in groups.values():
        if len(group) >= 2:
            box = _bounds(group)
            if box[3] - box[1] <= 1.7 * np.median([g[3] - g[1] for g in group]):
                words.append(box)
    return words


def _search_regions(band: np.ndarray, offset: int, height: int) -> list[tuple[int, int, bool | None]]:
    """Partition an edge band into specimen and uniform strips with known ink polarity."""
    pixels = band.astype(np.int16)
    median = np.median(band, axis=1).astype(np.int16)
    # Allow for JPEG ringing and antialiasing on the panel background.
    uniform = (np.abs(pixels - median[:, None]) <= 12).mean(axis=1) >= 0.9
    panels = []
    for polarity in (median <= 36, median >= 219):
        levels = median[uniform & polarity]
        if not levels.size:
            continue
        bg = np.bincount(levels).argmax()
        flat = (np.abs(pixels - bg) <= 12).mean(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, flat >= 0.55, False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start < 12 or (start == 0 and stop == len(band)):
                continue
            # A search-window boundary is not evidence of a panel edge.
            if (start == 0 and offset > 0) or (stop == len(band) and offset + stop < height):
                continue
            if start and (flat[max(0, start - 3):start].mean() > 0.45 or flat[start:start + 5].max() < 0.9):
                continue
            if stop < len(band) and (flat[stop:stop + 3].mean() > 0.45 or flat[stop - 5:stop].max() < 0.9):
                continue
            panels.append((int(start), int(stop), bool(bg < 128)))

    regions, cursor = [], 0
    for start, stop, light_ink in sorted(panels):
        # The outline and compression halo can break into long horizontal fragments.
        if cursor < start - 3:
            regions.append((cursor, start - 3, None))
        regions.append((start, stop, light_ink))
        cursor = stop + 3
    if cursor < len(band):
        regions.append((cursor, len(band), None))
    return regions


def _nearest_word(bounds: tuple, words: list) -> tuple | None:
    left, top, right, bottom = bounds
    choices = []
    for box in words:
        x0, y0, x1, y1 = box
        th = y1 - y0
        dx, dy = max(left - x1, x0 - right), max(top - y1, y0 - bottom)
        if (dx < 0 and dy < 0) or max(dx, dy) > 2.5 * th:
            continue
        alignment = min(abs(x0 - left), abs(x1 - right), abs((x0 + x1 - left - right) / 2))
        choices.append((max(0, dx) + max(0, dy) + 0.25 * alignment, box))
    return min(choices)[1] if choices else None


def _band_rulers(ink: np.ndarray, height: int, offset: int, light: bool, threshold: int,
                 panel: tuple[int, int] | None) -> list[PrintedRuler]:
    _, components, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    indices = np.arange(1, len(stats))
    if panel is None:
        if offset:
            indices = indices[stats[indices, 1] > 0]
        if offset + len(ink) < height:
            indices = indices[stats[indices, 1] + stats[indices, 3] < len(ink)]
    stats = stats[indices]
    x, y, w, h, area = stats.T
    boxes = np.column_stack((x, y, x + w, y + h))
    rulers = _rulers(boxes, stats, components, indices, height)
    if not rulers:
        return []
    words = _words(boxes, stats, ink.shape, height)
    delta = np.array([0, offset, 0, offset])
    found = []
    for parts, endpoints, kind in rulers:
        bounds = _bounds(parts)
        label = _nearest_word(bounds, words)
        glyphs = []
        if label is not None:
            _, top, _, bottom = label
            for x0, y0, x1, y1 in words:
                if min(y1, bottom) - max(y0, top) < 0.7 * max(y1 - y0, bottom - top):
                    continue
                within = (x >= x0) & (x + w <= x1) & (y >= y0) & (y + h <= y1)
                glyph = (w <= 2 * h) & ((area < 0.94 * w * h) | (w <= 0.35 * (y1 - y0)))
                glyphs.extend(boxes[within & glyph] + delta)
        found.append(PrintedRuler(list(np.asarray(parts) + delta), endpoints, kind,
                                  tuple(np.asarray(label) + delta) if label is not None else None,
                                  glyphs, light, threshold, panel))
    return found


def _same_ruler(first: PrintedRuler, second: PrintedRuler) -> bool:
    if first.light != second.light:
        return False
    a, b = np.asarray(first.bbox), np.asarray(second.bbox)
    if np.abs(a - b).max() <= 3:
        return True
    if first.kind != "ticks" or second.kind != "ticks" or np.abs(a[[1, 3]] - b[[1, 3]]).max() > 2:
        return False
    span_a, span_b = a[2] - a[0], b[2] - b[0]
    return min(a[2], b[2]) - max(a[0], b[0]) >= 0.8 * min(span_a, span_b)


def printed_rulers(rgb: np.ndarray) -> list[PrintedRuler]:
    intensity = annotation_intensity(rgb)
    height = intensity.shape[0]
    margin = max(1, height // 4)
    candidates = []
    for offset in (0, height - margin):
        band = intensity[offset:offset + margin]
        for start, stop, light_ink in _search_regions(band, offset, height):
            region = (annotation_intensity(rgb[offset + start:offset + stop], on_white=True)
                      if light_ink is False else band[start:stop])
            panel = (offset + start, offset + stop) if light_ink is not None else None
            for light in ((light_ink,) if panel else (True, False)):
                contrast = region if light else 255 - region
                for level in ((255, 235, 96) if panel else (255, 235)):
                    ink = (contrast >= level).astype(np.uint8)
                    candidates.extend(_band_rulers(ink, height, offset + start, light, level, panel))
    found = []
    for ruler in candidates:
        matches = [i for i, old in enumerate(found) if _same_ruler(old, ruler)]
        versions = [found[i] for i in matches] + [ruler]
        for i in reversed(matches):
            found.pop(i)
        found.append(max(versions, key=lambda r: (r.label_box is not None, len(r.parts))))
    return found


def suppress_instrument_marks(rgb: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, set[int]]:
    """Keep recoverable mark IDs and clip printed pixels from overlapping specimen IDs."""
    rulers = [r for r in printed_rulers(rgb) if r.label_box is not None]
    if not rulers:
        return labels, set()
    footprint = np.zeros(labels.shape, dtype=bool)
    printed = np.zeros_like(footprint)
    intensity = annotation_intensity(rgb)
    for ruler in rulers:
        if ruler.panel_rows is not None:
            top, bottom = ruler.panel_rows
            footprint[top:bottom] = True
            printed[top:bottom] = True
            continue
        for x0, y0, x1, y1 in ruler.parts + ruler.glyphs:
            footprint[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1] = True
            patch = intensity[y0:y1, x0:x1]
            ink = patch >= ruler.threshold if ruler.light else patch <= 255 - ruler.threshold
            printed[y0:y1, x0:x1] |= ink
    ids, counts = np.unique(labels, return_counts=True)
    areas = dict(zip(ids, counts))
    ink_ids = labels[printed]
    ink_counts = dict(zip(*np.unique(ink_ids, return_counts=True)))
    ids, counts = np.unique(labels[footprint], return_counts=True)
    excluded = {int(i) for i, n in zip(ids, counts) if i and n >= 0.65 * areas[i]
                and ink_counts.get(i, 0) >= 0.15 * areas[i]}
    cleaned = labels.copy()
    cleaned[printed] = np.where(np.isin(ink_ids, list(excluded)), ink_ids, 0)
    return cleaned, excluded
