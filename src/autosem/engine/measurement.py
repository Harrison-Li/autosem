"""Measurements in original image coordinates; zero is background."""

from __future__ import annotations

import csv
import io
import math

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage


def describe_instances(labels: np.ndarray, content_height: int) -> list[dict]:
    foreground = labels > 0
    ids, inverse, counts = np.unique(labels[foreground], return_inverse=True, return_counts=True)
    compact = np.zeros(labels.shape, dtype=np.int32)
    compact[foreground] = inverse + 1
    rows = []
    for instance_id, area, bounds in zip(ids, counts, ndimage.find_objects(compact)):
        sy, sx = bounds
        local = labels[sy, sx] == instance_id
        yy, xx = np.nonzero(local)
        contours, _ = cv2.findContours(local.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            polygon = cv2.approxPolyDP(contour, 0.6, True)[:, 0, :]
            polygons.append((polygon + [sx.start, sy.start]).tolist())
        rows.append({
            "instance_id": int(instance_id), "area_px2": int(area),
            "equivalent_diameter_px": math.sqrt(4 * int(area) / math.pi),
            "centroid_x_px": float(xx.mean() + sx.start),
            "centroid_y_px": float(yy.mean() + sy.start),
            "touches_border": sx.start == 0 or sy.start == 0 or sx.stop == labels.shape[1] or sy.stop == content_height,
            "polygon": polygons[0] if polygons else [], "polygons": polygons,
        })
    return rows


def summarize(rows: list[dict], excluded: set[int], calibration: dict | None, width: int, content_height: int) -> dict:
    scale = calibration["pixel_size_nm"] if calibration else None
    instances = []
    for row in rows:
        instance = {**row, "excluded": row["instance_id"] in excluded}
        if scale is not None:
            instance.update(area_nm2=row["area_px2"] * scale**2,
                            equivalent_diameter_nm=row["equivalent_diameter_px"] * scale)
        instances.append(instance)
    kept = [row for row in instances if not row["excluded"]]
    key = "equivalent_diameter_nm" if scale is not None else "equivalent_diameter_px"
    diameters = [row[key] for row in kept]
    hist, edges = np.histogram(diameters, bins=min(20, max(1, math.ceil(math.sqrt(len(kept)))))) if kept else ([], [])
    return {
        "count": len(kept), "raw_count": len(rows), "excluded_count": len(rows) - len(kept),
        "border_count": sum(row["touches_border"] for row in kept),
        "unit": "nm" if scale is not None else "px", "calibration": calibration,
        "median_diameter": float(np.median(diameters)) if diameters else None,
        "coverage": sum(row["area_px2"] for row in kept) / (width * content_height),
        "instances": instances,
        "histogram": {"counts": np.asarray(hist).tolist(), "edges": np.asarray(edges).tolist()},
    }


def filtered_labels(labels: np.ndarray, excluded: set[int]) -> np.ndarray:
    result = labels.copy()
    if excluded:
        result[np.isin(result, list(excluded))] = 0
    return result


def overlay_bytes(rgb: np.ndarray, instances: list[dict]) -> bytes:
    canvas = np.ascontiguousarray(rgb.copy())
    for row in instances:
        if row["excluded"] and row.get("instrument_annotation"):
            continue
        color = (239, 94, 83) if row["excluded"] else (30, 210, 188)
        for polygon in row["polygons"]:
            contour = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [contour], True, color, 1, cv2.LINE_AA)
    output = io.BytesIO()
    Image.fromarray(canvas).save(output, format="PNG")
    return output.getvalue()


def measurements_csv(rows: list[dict]) -> bytes:
    fields = ["instance_id", "area_px2", "equivalent_diameter_px", "area_nm2", "equivalent_diameter_nm",
              "centroid_x_px", "centroid_y_px", "touches_border", "excluded", "instrument_annotation"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")
