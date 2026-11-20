#!/usr/bin/env python3
"""Procedural, label-first multi-morphology nanoparticle SEM simulator.

This is a fast 2.5-D renderer rather than an electron-transport simulator.  The
geometry is generated first, so semantic/instance masks and measurements remain
exactly aligned with the rendered image.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


FACES = ((0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2))
SCALE_BAR_VALUES_UM = (
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1000.0,
)
MORPHOLOGIES = (
    "tetrahedron",
    "sphere",
    "polymer_blob",
    "triangular_plate",
    "cube",
    "rod",
    "octahedron",
)
MORPHOLOGY_SIZE_DEFINITIONS = {
    "tetrahedron": "edge_length",
    "sphere": "diameter",
    "polymer_blob": "equivalent_diameter",
    "triangular_plate": "edge_length",
    "cube": "edge_length",
    "rod": "diameter",
    "octahedron": "edge_length",
}
MORPHOLOGY_PROJECTED_AREA_FACTORS = {
    # Approximate mean 2-D silhouette area divided by nominal_size**2 after
    # random pose.  These values keep automatic population counts comparable
    # across morphology choices without pretending to be metrology constants.
    "tetrahedron": 0.36,
    "sphere": math.pi / 4.0,
    "polymer_blob": 0.69,
    "triangular_plate": 0.40,
    "cube": 0.72,
    "rod": 0.0,  # computed from the requested aspect ratio
    "octahedron": 0.60,
}
SHAPE_PARAMETER_LIMITS = {
    "shape_variation": (0.0, 1.0),
    "tetra_height_ratio": (0.45, 1.60),
    "tetra_apex_offset": (0.0, 0.75),
    "sphere_aspect_ratio": (0.55, 1.80),
    "sphere_roughness": (0.0, 0.22),
    "polymer_aspect_ratio": (0.55, 1.90),
    "polymer_irregularity": (0.0, 0.65),
    "polymer_flatness": (0.25, 1.25),
    "plate_asymmetry": (0.0, 0.70),
    "plate_thickness_ratio": (0.02, 0.50),
    "cube_aspect_ratio": (0.55, 1.80),
    "cube_shear": (0.0, 0.45),
    "rod_aspect_ratio": (1.2, 8.0),
    "rod_taper": (0.0, 0.70),
    "octahedron_aspect_ratio": (0.55, 1.80),
    "octahedron_asymmetry": (0.0, 0.55),
}
DEFAULT_SHAPE_PARAMETERS = {
    "shape_variation": 0.28,
    "tetra_height_ratio": 1.0,
    "tetra_apex_offset": 0.14,
    "sphere_aspect_ratio": 1.0,
    "sphere_roughness": 0.045,
    "polymer_aspect_ratio": 1.12,
    "polymer_irregularity": 0.32,
    "polymer_flatness": 0.62,
    "plate_asymmetry": 0.18,
    "plate_thickness_ratio": 0.14,
    "cube_aspect_ratio": 1.0,
    "cube_shear": 0.08,
    "rod_aspect_ratio": 3.0,
    "rod_taper": 0.10,
    "octahedron_aspect_ratio": 1.0,
    "octahedron_asymmetry": 0.10,
}
MORPHOLOGY_PARAMETER_KEYS = {
    "tetrahedron": ("tetra_height_ratio", "tetra_apex_offset"),
    "sphere": ("sphere_aspect_ratio", "sphere_roughness"),
    "polymer_blob": ("polymer_aspect_ratio", "polymer_irregularity", "polymer_flatness"),
    "triangular_plate": ("plate_asymmetry", "plate_thickness_ratio"),
    "cube": ("cube_aspect_ratio", "cube_shear"),
    "rod": ("rod_aspect_ratio", "rod_taper"),
    "octahedron": ("octahedron_aspect_ratio", "octahedron_asymmetry"),
}
ARRANGEMENTS = (
    "uniform_random",
    "hexagonal_domains",
    "parallel_bands",
    "radial_aggregate",
    "density_gradient",
    "branched_chains",
    "compact_clusters",
)
DETECTOR_MODES = ("profile", "se", "bse", "se_bse")

# These are physics-inspired acquisition presets, not calibrated digital twins of
# a particular commercial instrument.  The parameter ranges reflect the detector
# families advertised by each manufacturer and deliberately overlap.
INSTRUMENT_PROFILES = {
    "zeiss_gemini_inlens": {
        "manufacturer": "ZEISS",
        "model_family": "GeminiSEM 560",
        "detector": "InLens SE",
        "voltage_choices_kv": (0.5, 1.0, 2.0, 3.0, 5.0),
        "working_distance_mm": (3.0, 7.0),
        "detector_elevation_deg": (76.0, 86.0),
        "detector_azimuth_deg": (0.0, 360.0),
        "directionality": 0.16,
        "visibility_floor": 0.78,
        "se_weight": 1.14,
        "bse_weight": 0.55,
        "beam_sigma_px": (0.48, 0.95),
        "line_jitter_sigma_px": (0.12, 0.58),
        "read_noise_sigma": (0.0025, 0.0080),
        "gamma": (0.90, 1.06),
        "footer_style": "zeiss_inline_bar",
        "scale_style_source": "ZEISS GeminiSEM public application micrographs",
    },
    "thermofisher_apreo_etd": {
        "manufacturer": "Thermo Fisher Scientific",
        "model_family": "Apreo 2",
        "detector": "T2 SE",
        "voltage_choices_kv": (1.0, 2.0, 3.0, 5.0, 10.0),
        "working_distance_mm": (4.0, 10.0),
        "detector_elevation_deg": (45.0, 61.0),
        "detector_azimuth_deg": (132.0, 158.0),
        "directionality": 0.46,
        "visibility_floor": 0.53,
        "se_weight": 1.08,
        "bse_weight": 0.68,
        "beam_sigma_px": (0.62, 1.20),
        "line_jitter_sigma_px": (0.18, 0.78),
        "read_noise_sigma": (0.0035, 0.0105),
        "gamma": (0.86, 1.10),
        "footer_style": "thermofisher_inline_bar",
        "scale_style_source": "Thermo Scientific Apreo 2 public application micrographs",
    },
    "hitachi_su8700_ud": {
        "manufacturer": "Hitachi High-Tech",
        "model_family": "SU8700",
        "detector": "Upper/Lower SE mix",
        "voltage_choices_kv": (0.5, 1.0, 2.0, 3.0, 5.0, 15.0),
        "working_distance_mm": (4.0, 9.0),
        "detector_elevation_deg": (64.0, 78.0),
        "detector_azimuth_deg": (112.0, 155.0),
        "directionality": 0.28,
        "visibility_floor": 0.67,
        "se_weight": 1.10,
        "bse_weight": 0.62,
        "beam_sigma_px": (0.52, 1.04),
        "line_jitter_sigma_px": (0.14, 0.66),
        "read_noise_sigma": (0.0030, 0.0090),
        "gamma": (0.89, 1.08),
        "footer_style": "dark_footer_bar",
        "scale_style_source": "Hitachi SU8700/SU7000 acquisition-style footer",
    },
    "hitachi_su8200_ul_overlay": {
        "manufacturer": "Hitachi High-Tech",
        "model_family": "SU8200",
        "detector": "SE(UL)",
        "voltage_choices_kv": (1.0, 2.0, 3.0, 5.0, 10.0, 15.0),
        "working_distance_mm": (8.0, 15.0),
        "detector_elevation_deg": (62.0, 76.0),
        "detector_azimuth_deg": (115.0, 155.0),
        "directionality": 0.30,
        "visibility_floor": 0.65,
        "se_weight": 1.10,
        "bse_weight": 0.62,
        "beam_sigma_px": (0.62, 1.20),
        "line_jitter_sigma_px": (0.14, 0.68),
        "read_noise_sigma": (0.0030, 0.0095),
        "gamma": (0.90, 1.08),
        "footer_style": "hitachi_su8200_overlay_ticks",
        "scale_style_source": "Hitachi SU8200 SE(UL) direct overlay with graduated ticks",
    },
    "hitachi_su9000_upper": {
        "manufacturer": "Hitachi High-Tech",
        "model_family": "SU9000II",
        "detector": "SE(U)",
        "voltage_choices_kv": (0.5, 0.8, 1.0, 2.0, 3.0, 5.0),
        "working_distance_mm": (1.5, 5.0),
        "detector_elevation_deg": (68.0, 82.0),
        "detector_azimuth_deg": (105.0, 155.0),
        "directionality": 0.25,
        "visibility_floor": 0.70,
        "se_weight": 1.13,
        "bse_weight": 0.54,
        "beam_sigma_px": (0.46, 0.92),
        "line_jitter_sigma_px": (0.10, 0.54),
        "read_noise_sigma": (0.0025, 0.0085),
        "gamma": (0.90, 1.06),
        "footer_style": "hitachi_compact_overlay_bar",
        "scale_style_source": "Hitachi SU9000II public technical micrographs",
    },
    "tescan_clara_axial": {
        "manufacturer": "TESCAN",
        "model_family": "CLARA",
        "detector": "Axial SE + BSE",
        "voltage_choices_kv": (0.5, 1.0, 2.0, 5.0, 10.0),
        "working_distance_mm": (3.0, 9.0),
        "detector_elevation_deg": (70.0, 83.0),
        "detector_azimuth_deg": (0.0, 360.0),
        "directionality": 0.22,
        "visibility_floor": 0.72,
        "se_weight": 1.02,
        "bse_weight": 0.82,
        "beam_sigma_px": (0.56, 1.10),
        "line_jitter_sigma_px": (0.16, 0.72),
        "read_noise_sigma": (0.0032, 0.0098),
        "gamma": (0.88, 1.09),
        "footer_style": "tescan_inline_bar",
        "scale_style_source": "TESCAN CLARA public technical/application micrographs",
    },
    "jeol_jsm_it810_ued": {
        "manufacturer": "JEOL",
        "model_family": "JSM-IT810",
        "detector": "UED",
        "voltage_choices_kv": (0.5, 0.8, 1.0, 2.0, 5.0, 15.0),
        "working_distance_mm": (1.0, 8.0),
        "detector_elevation_deg": (66.0, 82.0),
        "detector_azimuth_deg": (0.0, 360.0),
        "directionality": 0.24,
        "visibility_floor": 0.70,
        "se_weight": 1.08,
        "bse_weight": 0.67,
        "beam_sigma_px": (0.48, 1.02),
        "line_jitter_sigma_px": (0.12, 0.62),
        "read_noise_sigma": (0.0028, 0.0090),
        "gamma": (0.89, 1.08),
        "footer_style": "jeol_inline_bar",
        "scale_style_source": "JEOL JSM-IT810 detector-comparison application micrographs",
    },
    "jeol_jsm_7900f_usd": {
        "manufacturer": "JEOL",
        "model_family": "JSM-7900F",
        "detector": "USD SE",
        "voltage_choices_kv": (0.5, 0.7, 1.0, 2.0, 5.0, 15.0),
        "working_distance_mm": (2.0, 8.0),
        "detector_elevation_deg": (65.0, 80.0),
        "detector_azimuth_deg": (0.0, 360.0),
        "directionality": 0.28,
        "visibility_floor": 0.68,
        "se_weight": 1.12,
        "bse_weight": 0.58,
        "beam_sigma_px": (0.50, 1.06),
        "line_jitter_sigma_px": (0.14, 0.66),
        "read_noise_sigma": (0.0030, 0.0094),
        "gamma": (0.89, 1.08),
        "footer_style": "jeol_voltage_footer",
        "scale_style_source": "JEOL JSM-7900F public battery application micrographs",
    },
}


@dataclass
class Particle:
    instance_id: int
    morphology: str
    size_definition: str
    aspect_ratio: float
    shape_parameters: dict[str, float]
    center_x: float
    center_y: float
    nominal_edge_px: float
    nominal_edge_um: float
    nominal_edge_nm: float
    yaw: float
    tilt_x: float
    tilt_y: float
    depth: float
    vertices_2d: np.ndarray
    vertices_3d: np.ndarray
    visible_faces: list[tuple[int, int, int]]


@dataclass
class ScanParameters:
    beam_current_pa: float
    dwell_time_us: float
    frame_average: int
    estimated_scan_time_s: float
    detector_efficiency: float
    image_clarity: float
    quality_tier: str
    surface_normal_smoothing_px: float
    beam_blur_factor: float
    motion_factor: float
    base_beam_sigma_px: float
    beam_sigma_px: float
    primary_electrons_per_pixel: float
    line_jitter_sigma_px: float
    frame_drift_x_px: float
    frame_drift_y_px: float
    line_gain_sigma: float
    read_noise_sigma: float
    detector_mode: str
    accelerating_voltage_kv: float
    charging_effect: float
    charging_strength: float
    charging_polarity: float
    gamma: float
    instrument_profile: str


def resolve_detector_mode(requested_mode: str, profile_detector: str) -> tuple[str, str]:
    """Resolve an explicit detector mode, or infer one from the instrument preset."""
    if requested_mode not in DETECTOR_MODES:
        raise ValueError(f"unknown detector mode: {requested_mode}")
    if requested_mode == "profile":
        detector_upper = profile_detector.upper()
        effective_mode = "se_bse" if "BSE" in detector_upper and "SE" in detector_upper else (
            "bse" if "BSE" in detector_upper else "se"
        )
        return effective_mode, profile_detector
    labels = {"se": "SE", "bse": "BSE", "se_bse": "SE+BSE"}
    return requested_mode, labels[requested_mode]


def clarity_acquisition_preset(image_clarity: float) -> dict[str, float | int | str]:
    """Map one user-facing clarity value to a coherent acquisition recipe."""
    clarity = float(np.clip(image_clarity, 0.0, 1.0))
    if clarity >= 0.90:
        quality_tier, frame_average = "ultra", 16
    elif clarity >= 0.72:
        quality_tier, frame_average = "high", 8
    elif clarity >= 0.48:
        quality_tier, frame_average = "standard", 4
    elif clarity >= 0.25:
        quality_tier, frame_average = "fast", 2
    else:
        quality_tier, frame_average = "survey", 1
    return {
        "quality_tier": quality_tier,
        "frame_average": frame_average,
        # High-quality acquisition preserves sharper height gradients and uses a
        # smaller effective probe. Low-quality survey scans trade both for speed.
        "surface_normal_smoothing_px": 0.45 + 1.55 * (1.0 - clarity) ** 1.35,
        "beam_blur_factor": 0.28 + 2.72 * (1.0 - clarity) ** 1.45,
        # Better acquisition includes alignment / frame registration, reducing
        # effective drift even though the total exposure is longer.
        "motion_factor": 0.22 + 1.28 * (1.0 - clarity) ** 1.25,
        "target_dwell_time_us": 0.30 + 7.70 * clarity**2.0,
        # A smaller high-resolution probe usually carries less current; longer
        # dwell and frame averaging recover its counting statistics.
        "target_beam_current_pa": 120.0 - 82.0 * clarity,
    }


def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)), dtype=float)
    rot_y = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), dtype=float)
    rot_z = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)), dtype=float)
    return rot_z @ rot_y @ rot_x


def tetrahedron_vertices() -> np.ndarray:
    """Regular tetrahedron with one vertex initially facing the detector."""
    radius = 0.95
    base_z = -1.0 / 3.0
    return np.array(
        [
            (0.0, 0.0, 1.0),
            (radius, 0.0, base_z),
            (radius * math.cos(2 * math.pi / 3), radius * math.sin(2 * math.pi / 3), base_z),
            (radius * math.cos(4 * math.pi / 3), radius * math.sin(4 * math.pi / 3), base_z),
        ],
        dtype=float,
    )


def polyhedron_geometry(
    morphology: str,
    shape_parameters: dict[str, float],
) -> tuple[np.ndarray, tuple[tuple[int, int, int], ...], float]:
    """Return centered vertices, triangulated faces and size divisor."""
    if morphology == "tetrahedron":
        vertices = tetrahedron_vertices()
        vertices[0, 0] += 0.72 * shape_parameters["tetra_apex_offset"]
        vertices[0, 2] *= shape_parameters["tetra_height_ratio"]
        return vertices, FACES, 1.64
    if morphology in {"sphere", "polymer_blob"}:
        # Cardinal points are stored for metadata; the renderer uses an analytic
        # smooth height field for SEM shading.
        vertices = np.array(
            ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)),
            dtype=float,
        )
        return vertices, (), 2.0
    if morphology == "cube":
        aspect = shape_parameters["cube_aspect_ratio"]
        x_scale, y_scale = math.sqrt(aspect), 1.0 / math.sqrt(aspect)
        shear = shape_parameters["cube_shear"]
        vertices = np.array(
            [
                (x * x_scale + (z + 0.5) * shear, y * y_scale + (z + 0.5) * shear * 0.45, z)
                for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)
            ],
            dtype=float,
        )
        faces = (
            (0, 1, 3), (0, 3, 2), (4, 7, 5), (4, 6, 7),
            (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
            (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
        )
        return vertices, faces, 1.0
    if morphology == "triangular_plate":
        root_three = math.sqrt(3.0)
        asymmetry = shape_parameters["plate_asymmetry"]
        triangle = (
            (0.30 * asymmetry, 1.0 / root_three),
            (-0.5, -0.5 / root_three * (1.0 + 0.28 * asymmetry)),
            (0.5 * (1.0 - 0.32 * asymmetry), -0.5 / root_three),
        )
        half_thickness = shape_parameters["plate_thickness_ratio"] * 0.5
        vertices = np.array(
            [(x, y, -half_thickness) for x, y in triangle]
            + [(x, y, half_thickness) for x, y in triangle],
            dtype=float,
        )
        faces = (
            (0, 2, 1), (3, 4, 5),
            (0, 1, 4), (0, 4, 3),
            (1, 2, 5), (1, 5, 4),
            (2, 0, 3), (2, 3, 5),
        )
        return vertices, faces, 1.0
    if morphology == "octahedron":
        axial = shape_parameters["octahedron_aspect_ratio"]
        asymmetry = shape_parameters["octahedron_asymmetry"]
        vertices = np.array(
            (
                (1 + 0.35 * asymmetry, 0, 0), (-1, 0, 0),
                (0, 1 - 0.25 * asymmetry, 0), (0, -1, 0),
                (0.20 * asymmetry, 0, axial), (0, 0, -axial),
            ),
            dtype=float,
        )
        faces = (
            (4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0),
            (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3),
        )
        return vertices, faces, math.sqrt(2.0)
    if morphology == "rod":
        ring_count = 8
        half_length = max(1.0, float(shape_parameters["rod_aspect_ratio"]))
        taper = shape_parameters["rod_taper"]
        vertices = []
        for end_index, x in enumerate((-half_length, half_length)):
            end_radius = 1.0 + (end_index * 2 - 1) * taper * 0.5
            for index in range(ring_count):
                angle = 2 * math.pi * index / ring_count
                vertices.append((x, end_radius * math.cos(angle), end_radius * math.sin(angle)))
        faces: list[tuple[int, int, int]] = []
        for index in range(1, ring_count - 1):
            faces.append((0, index + 1, index))
            faces.append((ring_count, ring_count + index, ring_count + index + 1))
        for index in range(ring_count):
            following = (index + 1) % ring_count
            faces.append((index, following, ring_count + following))
            faces.append((index, ring_count + following, ring_count + index))
        return np.asarray(vertices, dtype=float), tuple(faces), 2.0
    raise ValueError(f"unknown morphology: {morphology}")


def outward_normal(vertices: np.ndarray, face: tuple[int, int, int]) -> np.ndarray:
    tri = vertices[list(face)]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    if np.dot(normal, tri.mean(axis=0)) < 0:
        normal = -normal
    norm = np.linalg.norm(normal)
    return normal / max(norm, 1e-8)


def low_frequency_noise(rng: np.random.Generator, height: int, width: int, scale: int) -> np.ndarray:
    small_h = max(2, height // scale)
    small_w = max(2, width // scale)
    small = rng.normal(0, 1, (small_h, small_w)).astype(np.float32)
    lo, hi = float(small.min()), float(small.max())
    normalized = (small - lo) / max(hi - lo, 1e-8)
    image = Image.fromarray(np.uint8(normalized * 255))
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0 * 2.0 - 1.0


def gaussian_blur_float(array: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur for float maps using a normalized Pillow working image."""
    minimum = float(array.min())
    maximum = float(array.max())
    span = maximum - minimum
    if span < 1e-8:
        return array.astype(np.float32, copy=True)
    encoded = np.uint8(np.clip((array - minimum) / span * 255.0, 0, 255))
    blurred = Image.fromarray(encoded).filter(ImageFilter.GaussianBlur(radius))
    return (np.asarray(blurred, dtype=np.float32) / 255.0 * span + minimum).astype(np.float32)


def make_background(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    coarse = low_frequency_noise(rng, height, width, 55)
    medium = low_frequency_noise(rng, height, width, 15)
    fine = rng.normal(0, 1, (height, width)).astype(np.float32)
    background = 39.0 + 9.0 * coarse + 3.5 * medium + 2.0 * fine

    # Sparse, subtle substrate fissures.
    crack_layer = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(crack_layer)
    for _ in range(int(rng.integers(7, 14))):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        points = [(x, y)]
        for _ in range(int(rng.integers(3, 8))):
            x += int(rng.normal(0, 22))
            y += int(rng.normal(0, 12))
            points.append((x, y))
        draw.line(points, fill=int(rng.integers(30, 70)), width=1)
    cracks = np.asarray(crack_layer.filter(ImageFilter.GaussianBlur(0.7)), dtype=np.float32)
    background -= cracks * 0.12
    return background


def normalize_shape_parameters(shape_parameters: dict[str, float] | None) -> dict[str, float]:
    """Fill defaults and enforce physically usable parameter bounds."""
    values = dict(DEFAULT_SHAPE_PARAMETERS)
    if shape_parameters:
        for name, value in shape_parameters.items():
            if name in SHAPE_PARAMETER_LIMITS:
                values[name] = float(value)
    for name, (minimum, maximum) in SHAPE_PARAMETER_LIMITS.items():
        values[name] = float(np.clip(values[name], minimum, maximum))
    return values


def vary_particle_shape_parameters(
    rng: np.random.Generator,
    morphology: str,
    configured: dict[str, float],
) -> dict[str, float]:
    """Sample small within-batch deviations around the configured shape."""
    variation = configured["shape_variation"]
    effective: dict[str, float] = {}
    for name in MORPHOLOGY_PARAMETER_KEYS[morphology]:
        minimum, maximum = SHAPE_PARAMETER_LIMITS[name]
        sigma = (maximum - minimum) * 0.075 * variation
        effective[name] = float(np.clip(rng.normal(configured[name], sigma), minimum, maximum))
    return effective


def make_particle(
    rng: np.random.Generator,
    instance_id: int,
    morphology: str,
    center: tuple[float, float],
    edge_px: float,
    pixel_size_um: float,
    depth: float,
    shape_parameters: dict[str, float],
    yaw_hint: float | None = None,
    orientation_order: float = 0.0,
) -> Particle:
    if yaw_hint is None:
        yaw = float(rng.uniform(0, 2 * math.pi))
    else:
        yaw_sigma = 0.07 + 1.25 * (1.0 - float(np.clip(orientation_order, 0.0, 1.0)))
        yaw = float((yaw_hint + rng.normal(0, yaw_sigma)) % (2 * math.pi))
    tilt_x = float(rng.normal(0, 0.28))
    tilt_y = float(rng.normal(0, 0.28))
    effective_shape_parameters = vary_particle_shape_parameters(rng, morphology, shape_parameters)
    base_vertices, faces, size_divisor = polyhedron_geometry(morphology, effective_shape_parameters)
    rotated = base_vertices @ rotation_matrix(tilt_x, tilt_y, yaw).T

    scale = edge_px / size_divisor
    vertices_3d = rotated * scale
    vertices_2d = vertices_3d[:, :2].copy()
    vertices_2d[:, 0] += center[0]
    vertices_2d[:, 1] = center[1] - vertices_2d[:, 1]

    visible_faces = [face for face in faces if outward_normal(rotated, face)[2] > 0.015]
    if faces and not visible_faces:
        visible_faces = [max(faces, key=lambda f: outward_normal(rotated, f)[2])]

    return Particle(
        instance_id=instance_id,
        morphology=morphology,
        size_definition=MORPHOLOGY_SIZE_DEFINITIONS[morphology],
        aspect_ratio=(
            effective_shape_parameters["rod_aspect_ratio"]
            if morphology == "rod"
            else effective_shape_parameters["polymer_aspect_ratio"]
            if morphology == "polymer_blob"
            else 1.0
        ),
        shape_parameters=effective_shape_parameters,
        center_x=center[0],
        center_y=center[1],
        nominal_edge_px=edge_px,
        nominal_edge_um=edge_px * pixel_size_um,
        nominal_edge_nm=edge_px * pixel_size_um * 1000.0,
        yaw=yaw,
        tilt_x=tilt_x,
        tilt_y=tilt_y,
        depth=depth,
        vertices_2d=vertices_2d,
        vertices_3d=vertices_3d,
        visible_faces=visible_faces,
    )


def sample_particle_sizes_nm(
    rng: np.random.Generator,
    count: int,
    minimum_nm: float,
    maximum_nm: float,
    consistency: float,
) -> np.ndarray:
    """Sample a bounded 30--50 nm-style population.

    ``consistency`` is intentionally intuitive: 1 produces a nearly
    monodisperse batch, while 0 uses almost the full permitted interval.
    """
    consistency = float(np.clip(consistency, 0.0, 1.0))
    span = maximum_nm - minimum_nm
    center_margin = span * (0.16 + 0.20 * consistency)
    population_mean = float(rng.uniform(minimum_nm + center_margin, maximum_nm - center_margin))
    if consistency < 0.08:
        sizes = rng.uniform(minimum_nm, maximum_nm, count)
    else:
        sigma_nm = span * (0.035 + 0.255 * (1.0 - consistency) ** 1.35)
        sizes = rng.normal(population_mean, sigma_nm, count)
    return np.clip(sizes, minimum_nm, maximum_nm).astype(np.float32)


def normalize_morphology_weights(
    requested_morphology: str,
    morphology_weights: dict[str, float] | None,
) -> dict[str, float]:
    """Return a complete normalized distribution over supported shapes."""
    if requested_morphology in MORPHOLOGIES:
        return {name: float(name == requested_morphology) for name in MORPHOLOGIES}
    if requested_morphology != "mixed":
        raise ValueError(f"unknown morphology mode: {requested_morphology}")
    supplied = morphology_weights or {name: 1.0 for name in MORPHOLOGIES}
    clipped = {name: max(0.0, float(supplied.get(name, 0.0))) for name in MORPHOLOGIES}
    total = sum(clipped.values())
    if total <= 0:
        raise ValueError("mixed morphology weights must contain a positive value")
    return {name: value / total for name, value in clipped.items()}


def projected_area_factor(morphology_weights: dict[str, float], rod_aspect_ratio: float) -> float:
    """Estimate average projected-area factor for scale-matched counting."""
    factors = dict(MORPHOLOGY_PROJECTED_AREA_FACTORS)
    # A randomly tilted spherocylinder has an average footprint dominated by
    # diameter * length, with smaller end-cap and foreshortening terms.
    factors["rod"] = 0.23 + 0.62 * float(rod_aspect_ratio)
    return float(sum(morphology_weights[name] * factors[name] for name in MORPHOLOGIES))


def sample_particle_morphologies(
    rng: np.random.Generator,
    count: int,
    morphology_weights: dict[str, float],
) -> list[str]:
    probabilities = np.array([morphology_weights[name] for name in MORPHOLOGIES], dtype=float)
    sampled = rng.choice(np.array(MORPHOLOGIES, dtype=object), size=count, p=probabilities)
    return [str(value) for value in sampled]


def particle_dimensions_nm(particle: Particle) -> dict[str, float]:
    """Expose morphology-aware dimensions derived from each sampled geometry."""
    size = particle.nominal_edge_nm
    parameters = particle.shape_parameters
    if particle.morphology == "sphere":
        aspect = parameters["sphere_aspect_ratio"]
        return {
            "major_axis": round(size * math.sqrt(aspect), 4),
            "minor_axis": round(size / math.sqrt(aspect), 4),
        }
    if particle.morphology == "polymer_blob":
        aspect = parameters["polymer_aspect_ratio"]
        return {
            "equivalent_diameter": round(size, 4),
            "major_axis": round(size * math.sqrt(aspect), 4),
            "minor_axis": round(size / math.sqrt(aspect), 4),
            "approximate_height": round(size * 0.5 * parameters["polymer_flatness"], 4),
        }
    if particle.morphology == "triangular_plate":
        return {
            "nominal_edge_length": round(size, 4),
            "thickness": round(size * parameters["plate_thickness_ratio"], 4),
        }
    if particle.morphology == "cube":
        aspect = parameters["cube_aspect_ratio"]
        return {
            "width": round(size * math.sqrt(aspect), 4),
            "depth": round(size / math.sqrt(aspect), 4),
            "height": round(size, 4),
        }
    if particle.morphology == "rod":
        taper = parameters["rod_taper"]
        return {
            "diameter": round(size, 4),
            "length": round(size * parameters["rod_aspect_ratio"], 4),
            "end_diameter_1": round(size * (1.0 - taper * 0.5), 4),
            "end_diameter_2": round(size * (1.0 + taper * 0.5), 4),
        }
    if particle.morphology == "octahedron":
        return {
            "nominal_edge_length": round(size, 4),
            "tip_to_tip": round(
                size * math.sqrt(2.0) * parameters["octahedron_aspect_ratio"], 4
            ),
        }
    return {
        "nominal_edge_length": round(size, 4),
        "height_ratio": round(parameters["tetra_height_ratio"], 4),
    }


def sample_scale_matched_count(
    rng: np.random.Generator,
    field_width_um: float,
    field_height_um: float,
    mean_edge_nm: float,
    arrangement: str,
    minimum_count: int,
    maximum_count: int,
    projected_area_factor_value: float = 0.36,
) -> tuple[int, float, float]:
    """Derive population size from physical field area and target coverage."""
    coverage_ranges = {
        "uniform_random": (0.045, 0.24),
        "hexagonal_domains": (0.08, 0.27),
        "parallel_bands": (0.06, 0.22),
        "radial_aggregate": (0.07, 0.24),
        "density_gradient": (0.045, 0.19),
        "branched_chains": (0.035, 0.15),
        "compact_clusters": (0.10, 0.34),
    }
    target_coverage = float(rng.uniform(*coverage_ranges[arrangement]))
    edge_um = mean_edge_nm / 1000.0
    mean_projected_area_um2 = projected_area_factor_value * edge_um**2
    raw_count = target_coverage * field_width_um * field_height_um / max(mean_projected_area_um2, 1e-12)
    # Poisson variation preserves the scale relationship without making each
    # magnification map to a single deterministic particle count.
    sampled_count = int(rng.poisson(max(raw_count, 1.0)))
    count = int(np.clip(sampled_count, minimum_count, maximum_count))
    achieved_nominal_coverage = count * mean_projected_area_um2 / (field_width_um * field_height_um)
    return count, target_coverage, float(achieved_nominal_coverage)


def sample_particle_centers(
    rng: np.random.Generator,
    count: int,
    width: int,
    height: int,
    arrangement: str,
    order_strength: float,
    edge_band_px: float = 0.0,
) -> np.ndarray:
    """Sample spatially uniform or structured deposition patterns."""
    margin_x, margin_y = width * 0.065, height * 0.070
    edge_band_px = float(np.clip(edge_band_px, 0.0, min(width, height) * 0.12))
    order_strength = float(np.clip(order_strength, 0.0, 1.0))
    disorder = 1.0 - order_strength
    if arrangement == "uniform_random":
        # A homogeneous spatial Poisson process: every valid position has the
        # same probability and points are independent. Natural overlaps remain
        # possible and order_strength is intentionally ignored.
        centers = np.column_stack(
            (
                rng.uniform(0.0, width, count),
                rng.uniform(0.0, height, count),
            )
        )
    elif arrangement == "hexagonal_domains":
        columns = max(2, int(math.ceil(math.sqrt(count * width / height))))
        rows = int(math.ceil(count / columns))
        xs = np.linspace(width * 0.10, width * 0.90, columns)
        ys = np.linspace(height * 0.11, height * 0.89, rows)
        spacing_x = float(xs[1] - xs[0]) if len(xs) > 1 else width * 0.5
        grid = []
        for row, y in enumerate(ys):
            offset = 0.5 * spacing_x if row % 2 else 0.0
            grid.extend((x + offset, y) for x in xs)
        centers = np.asarray(grid[:count], dtype=np.float32)
        jitter = min(spacing_x, height / max(rows, 1)) * (0.035 + 0.28 * disorder)
        centers += rng.normal(0, jitter, centers.shape)
        # Break one perfect crystal into a few locally ordered domains with
        # small relative rotations and grain-boundary disorder.
        domain_count = int(np.clip(round(math.sqrt(count) / 7), 2, 7))
        domain_seeds = np.column_stack(
            (
                rng.uniform(width * 0.18, width * 0.82, domain_count),
                rng.uniform(height * 0.18, height * 0.82, domain_count),
            )
        )
        distances = ((centers[:, None, :] - domain_seeds[None, :, :]) ** 2).sum(axis=2)
        domain_ids = distances.argmin(axis=1)
        for domain in range(domain_count):
            members = domain_ids == domain
            angle = float(rng.normal(0, 0.08 + 0.24 * disorder))
            cosine, sine = math.cos(angle), math.sin(angle)
            rotation = np.array(((cosine, -sine), (sine, cosine)))
            centers[members] = domain_seeds[domain] + (centers[members] - domain_seeds[domain]) @ rotation.T
    elif arrangement == "parallel_bands":
        bands = int(np.clip(round(math.sqrt(count) / 2), 2, 9))
        band_y = np.linspace(height * 0.15, height * 0.85, bands)
        assignments = np.arange(count) % bands
        rng.shuffle(assignments)
        centers = np.empty((count, 2), dtype=np.float32)
        for band in range(bands):
            indices = np.where(assignments == band)[0]
            phase = float(rng.uniform(0, 2 * math.pi))
            xs = np.linspace(width * 0.08, width * 0.92, len(indices) + 2)[1:-1]
            centers[indices, 0] = xs
            centers[indices, 1] = band_y[band] + height * 0.035 * np.sin(xs / width * 2 * math.pi + phase)
        centers += rng.normal(0, min(width, height) * (0.006 + 0.022 * disorder), centers.shape)
    elif arrangement == "radial_aggregate":
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        order = np.arange(count, dtype=np.float32)
        radius = np.sqrt((order + 0.5) / count)
        angle = order * golden_angle + rng.uniform(0, 2 * math.pi)
        centers = np.column_stack(
            (
                width * 0.5 + width * 0.39 * radius * np.cos(angle),
                height * 0.5 + height * 0.39 * radius * np.sin(angle),
            )
        )
        centers += rng.normal(0, min(width, height) * (0.004 + 0.030 * disorder), centers.shape)
    elif arrangement == "density_gradient":
        # Beta-distributed x gives a coating/deposition gradient, while a
        # shuffled low-discrepancy y coordinate avoids independent white noise.
        reverse = bool(rng.integers(0, 2))
        normalized_x = rng.beta(1.2 + order_strength, 3.8, count)
        if reverse:
            normalized_x = 1.0 - normalized_x
        normalized_y = (np.arange(count) + rng.random(count)) / count
        rng.shuffle(normalized_y)
        centers = np.column_stack(
            (
                margin_x + normalized_x * (width - 2 * margin_x),
                margin_y + normalized_y * (height - 2 * margin_y),
            )
        )
    elif arrangement == "branched_chains":
        chain_count = int(np.clip(round(math.sqrt(count) / 2.5), 2, 8))
        assignments = np.arange(count) % chain_count
        rng.shuffle(assignments)
        centers = np.empty((count, 2), dtype=np.float32)
        for chain in range(chain_count):
            indices = np.where(assignments == chain)[0]
            start = np.array((rng.uniform(width * 0.12, width * 0.34), rng.uniform(height * 0.12, height * 0.88)))
            end = np.array((rng.uniform(width * 0.66, width * 0.90), rng.uniform(height * 0.12, height * 0.88)))
            t = np.linspace(0, 1, len(indices))
            bend = rng.uniform(-0.18, 0.18) * np.sin(math.pi * t)
            direction = end - start
            perpendicular = np.array((-direction[1], direction[0])) / max(float(np.linalg.norm(direction)), 1e-8)
            centers[indices] = start + t[:, None] * direction + bend[:, None] * height * perpendicular
        centers += rng.normal(0, min(width, height) * (0.006 + 0.028 * disorder), centers.shape)
    elif arrangement == "compact_clusters":
        cluster_count = int(np.clip(round(math.sqrt(count) / 3), 2, 10))
        cluster_centers = np.column_stack(
            (
                rng.uniform(width * 0.16, width * 0.84, cluster_count),
                rng.uniform(height * 0.16, height * 0.84, cluster_count),
            )
        )
        assignments = np.arange(count) % cluster_count
        rng.shuffle(assignments)
        centers = np.empty((count, 2), dtype=np.float32)
        for cluster in range(cluster_count):
            indices = np.where(assignments == cluster)[0]
            local_order = np.arange(len(indices), dtype=np.float32)
            angle = local_order * (math.pi * (3.0 - math.sqrt(5.0)))
            radius = np.sqrt(local_order + 0.3) * min(width, height) * 0.018
            centers[indices] = cluster_centers[cluster] + np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
        centers += rng.normal(0, min(width, height) * (0.004 + 0.020 * disorder), centers.shape)
    else:
        raise ValueError(f"unknown arrangement: {arrangement}")

    # Real deposition retains a diffuse population outside the dominant
    # structure.  This prevents the procedural rule from becoming a perfect
    # graphic symbol while retaining a measurable arrangement label.
    if arrangement not in {"uniform_random", "density_gradient"} and count >= 8:
        background_fraction = 0.035 + 0.16 * disorder
        background_count = int(round(count * background_fraction))
        if background_count:
            background_indices = rng.choice(count, background_count, replace=False)
            centers[background_indices, 0] = rng.uniform(
                0.0, width, background_count
            )
            centers[background_indices, 1] = rng.uniform(
                0.0, height, background_count
            )

    # A microscope frame is a crop through the deposited specimen. Structured
    # modes retain a small population in a boundary band so the crop naturally
    # intersects particles rather than leaving an artificial empty margin.
    if arrangement != "uniform_random" and count >= 6 and edge_band_px > 0:
        boundary_count = max(1, int(round(count * (0.04 + 0.08 * disorder))))
        boundary_indices = rng.choice(count, min(boundary_count, count), replace=False)
        sides = rng.integers(0, 4, len(boundary_indices))
        for particle_index, side in zip(boundary_indices, sides):
            if side == 0:
                centers[particle_index] = (
                    rng.uniform(0.0, edge_band_px * 0.45),
                    rng.uniform(0.0, height),
                )
            elif side == 1:
                centers[particle_index] = (
                    rng.uniform(width - edge_band_px * 0.45, width),
                    rng.uniform(0.0, height),
                )
            elif side == 2:
                centers[particle_index] = (
                    rng.uniform(0.0, width),
                    rng.uniform(0.0, edge_band_px * 0.45),
                )
            else:
                centers[particle_index] = (
                    rng.uniform(0.0, width),
                    rng.uniform(height - edge_band_px * 0.45, height),
                )

    centers[:, 0] = np.clip(centers[:, 0], 0.0, width)
    centers[:, 1] = np.clip(centers[:, 1], 0.0, height)
    return centers.astype(np.float32)


def polygon_mask(size: tuple[int, int], points: np.ndarray) -> np.ndarray:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon([tuple(map(float, point)) for point in points], fill=255)
    return np.asarray(mask) > 0


def render_sphere(
    height_map: np.ndarray,
    material_map: np.ndarray,
    texture_map: np.ndarray,
    instance_map: np.ndarray,
    particle: Particle,
    rng: np.random.Generator,
) -> None:
    """Rasterize a slightly imperfect spherical nanoparticle analytically."""
    height, width = height_map.shape
    radius = max(1.2, particle.nominal_edge_px * 0.5)
    aspect = particle.shape_parameters["sphere_aspect_ratio"]
    radius_x = radius * math.sqrt(aspect)
    radius_y = radius / math.sqrt(aspect)
    roughness = particle.shape_parameters["sphere_roughness"]
    pad = int(math.ceil(max(radius_x, radius_y) * (1.12 + roughness))) + 2
    x0 = max(0, int(math.floor(particle.center_x)) - pad)
    x1 = min(width, int(math.ceil(particle.center_x)) + pad + 1)
    y0 = max(0, int(math.floor(particle.center_y)) - pad)
    y1 = min(height, int(math.ceil(particle.center_y)) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.indices((y1 - y0, x1 - x0), dtype=np.float32)
    local_x = xx + x0 - particle.center_x
    local_y = yy + y0 - particle.center_y
    cos_yaw, sin_yaw = math.cos(particle.yaw), math.sin(particle.yaw)
    rotated_x = cos_yaw * local_x + sin_yaw * local_y
    rotated_y = -sin_yaw * local_x + cos_yaw * local_y
    radial = np.sqrt((rotated_x / radius_x) ** 2 + (rotated_y / radius_y) ** 2)
    contour_noise = low_frequency_noise(rng, y1 - y0, x1 - x0, max(3, int(radius * 0.35)))
    mask = radial <= (1.0 + roughness * contour_noise)
    if not np.any(mask):
        return
    sphere_height = radius * np.sqrt(np.clip(1.0 - radial**2, 0.0, 1.0)) * float(rng.uniform(0.92, 1.08))
    global_y, global_x = np.where(mask)
    global_y += y0
    global_x += x0
    height_map[global_y, global_x] = sphere_height[mask]
    material_yield = float(rng.uniform(0.92, 1.08))
    material_map[global_y, global_x] = material_yield
    sphere_texture = (
        rng.normal(0, 0.010 + roughness * 0.035, mask.shape).astype(np.float32)
        + (0.018 + roughness * 0.08)
        * low_frequency_noise(rng, y1 - y0, x1 - x0, max(4, int(radius)))
    )
    texture_map[global_y, global_x] = sphere_texture[mask]
    instance_map[global_y, global_x] = particle.instance_id


def render_polymer_blob(
    height_map: np.ndarray,
    material_map: np.ndarray,
    texture_map: np.ndarray,
    instance_map: np.ndarray,
    particle: Particle,
    rng: np.random.Generator,
) -> None:
    """Rasterize a smooth, non-faceted irregular particle like a polymer domain."""
    height, width = height_map.shape
    radius = max(1.5, particle.nominal_edge_px * 0.5)
    aspect = particle.shape_parameters["polymer_aspect_ratio"]
    irregularity = particle.shape_parameters["polymer_irregularity"]
    flatness = particle.shape_parameters["polymer_flatness"]
    radius_x = radius * math.sqrt(aspect)
    radius_y = radius / math.sqrt(aspect)
    pad = int(math.ceil(max(radius_x, radius_y) * (1.35 + irregularity))) + 3
    x0 = max(0, int(math.floor(particle.center_x)) - pad)
    x1 = min(width, int(math.ceil(particle.center_x)) + pad + 1)
    y0 = max(0, int(math.floor(particle.center_y)) - pad)
    y1 = min(height, int(math.ceil(particle.center_y)) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.indices((y1 - y0, x1 - x0), dtype=np.float32)
    local_x = xx + x0 - particle.center_x
    local_y = yy + y0 - particle.center_y
    cos_yaw, sin_yaw = math.cos(particle.yaw), math.sin(particle.yaw)
    rotated_x = cos_yaw * local_x + sin_yaw * local_y
    rotated_y = -sin_yaw * local_x + cos_yaw * local_y
    normalized_x = rotated_x / radius_x
    normalized_y = rotated_y / radius_y
    radial = np.sqrt(normalized_x**2 + normalized_y**2)
    angle = np.arctan2(normalized_y, normalized_x)

    # A few low angular harmonics make smoothly lobed outlines.  There are no
    # polygon vertices, so even strongly irregular particles remain rounded.
    boundary_wave = np.zeros_like(radial)
    for harmonic in range(2, 7):
        coefficient = float(rng.normal(0, 1.0 / harmonic**1.25))
        phase = float(rng.uniform(0, 2 * math.pi))
        boundary_wave += coefficient * np.cos(harmonic * angle + phase)
    boundary_wave /= max(float(np.max(np.abs(boundary_wave))), 1e-6)
    boundary_radius = np.clip(1.0 + irregularity * 0.48 * boundary_wave, 0.48, 1.52)
    normalized_radial = radial / boundary_radius
    mask = normalized_radial <= 1.0
    if not np.any(mask):
        return

    dome = np.power(np.clip(1.0 - normalized_radial**2, 0.0, 1.0), 0.62)
    surface_wave = low_frequency_noise(
        rng, y1 - y0, x1 - x0, max(4, int(round(radius * 0.32)))
    )
    blob_height = radius * flatness * dome * np.clip(
        1.0 + irregularity * 0.16 * surface_wave, 0.72, 1.28
    )
    global_y, global_x = np.where(mask)
    global_y += y0
    global_x += x0
    height_map[global_y, global_x] = blob_height[mask]
    material_yield = float(rng.uniform(0.88, 1.05))
    material_map[global_y, global_x] = material_yield
    blob_texture = (
        rng.normal(0, 0.012, mask.shape).astype(np.float32)
        + (0.025 + 0.035 * irregularity) * surface_wave
    )
    texture_map[global_y, global_x] = blob_texture[mask]
    instance_map[global_y, global_x] = particle.instance_id


def render_particle(
    height_map: np.ndarray,
    material_map: np.ndarray,
    texture_map: np.ndarray,
    instance_map: np.ndarray,
    particle: Particle,
    rng: np.random.Generator,
) -> None:
    """Rasterize one rounded faceted particle into physical specimen maps."""
    if particle.morphology == "sphere":
        render_sphere(height_map, material_map, texture_map, instance_map, particle, rng)
        return
    if particle.morphology == "polymer_blob":
        render_polymer_blob(height_map, material_map, texture_map, instance_map, particle, rng)
        return
    height, width = height_map.shape
    pad = max(4, int(math.ceil(particle.nominal_edge_px * 0.10)))
    x0 = max(0, int(math.floor(float(particle.vertices_2d[:, 0].min()))) - pad)
    x1 = min(width, int(math.ceil(float(particle.vertices_2d[:, 0].max()))) + pad + 1)
    y0 = max(0, int(math.floor(float(particle.vertices_2d[:, 1].min()))) - pad)
    y1 = min(height, int(math.ceil(float(particle.vertices_2d[:, 1].max()))) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    local_height, local_width = y1 - y0, x1 - x0
    local_vertices = particle.vertices_2d - np.array((x0, y0), dtype=np.float32)
    canvas_size = (local_width, local_height)
    raw_silhouette = np.zeros((local_height, local_width), dtype=bool)
    for face in particle.visible_faces:
        raw_silhouette |= polygon_mask(canvas_size, local_vertices[list(face)])

    # Real crystallites have rounded/chipped corners rather than ideal CAD edges.
    # A soft morphological contour plus low-frequency threshold perturbation keeps
    # the label exact while introducing a few pixels of edge wear and waviness.
    raw_mask_image = Image.fromarray(np.uint8(raw_silhouette) * 255)
    rounding_radius = float(particle.nominal_edge_px * rng.uniform(0.025, 0.045))
    soft_contour = np.asarray(
        raw_mask_image.filter(ImageFilter.GaussianBlur(rounding_radius)), dtype=np.float32
    ) / 255.0
    contour_noise = low_frequency_noise(
        rng, local_height, local_width, max(4, int(round(particle.nominal_edge_px * 0.04)))
    )
    silhouette = raw_silhouette & (soft_contour > (0.54 + 0.075 * contour_noise))

    particle_texture = (
        rng.normal(0, 0.012, (local_height, local_width)).astype(np.float32)
        + 0.024 * low_frequency_noise(rng, local_height, local_width, 22)
    )
    material_yield = float(rng.uniform(0.92, 1.08))
    min_vertex_height = float(particle.vertices_3d[:, 2].min())

    # Farther faces are rasterized first. Each triangle contributes a continuous
    # planar height, so facet contrast can later be derived from the height-field
    # normal rather than assigned as an arbitrary gray value.
    faces = sorted(particle.visible_faces, key=lambda face: particle.vertices_3d[list(face), 2].mean())
    for face in faces:
        points = particle.vertices_2d[list(face)]
        local_points = local_vertices[list(face)]
        mask = polygon_mask(canvas_size, local_points) & silhouette
        ys, xs = np.where(mask)
        if not len(xs):
            continue

        p0, p1, p2 = points
        denominator = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(float(denominator)) < 1e-8:
            continue
        px = xs.astype(np.float32) + x0
        py = ys.astype(np.float32) + y0
        w0 = ((p1[1] - p2[1]) * (px - p2[0]) + (p2[0] - p1[0]) * (py - p2[1])) / denominator
        w1 = ((p2[1] - p0[1]) * (px - p2[0]) + (p0[0] - p2[0]) * (py - p2[1])) / denominator
        w2 = 1.0 - w0 - w1
        face_heights = particle.vertices_3d[list(face), 2] - min_vertex_height
        interpolated_height = w0 * face_heights[0] + w1 * face_heights[1] + w2 * face_heights[2]

        global_y = ys + y0
        global_x = xs + x0
        height_map[global_y, global_x] = np.maximum(interpolated_height.astype(np.float32), 0.0)
        material_map[global_y, global_x] = material_yield
        texture_map[global_y, global_x] = particle_texture[ys, xs]
        instance_map[global_y, global_x] = particle.instance_id

    # Sparse surface deposits change emission yield but do not overwrite geometry.
    ys, xs = np.where(silhouette)
    if len(xs):
        for _ in range(int(rng.poisson(max(2, particle.nominal_edge_px / 16)))):
            idx = int(rng.integers(0, len(xs)))
            x, y = int(xs[idx]), int(ys[idx])
            radius = int(rng.integers(1, 4))
            patch_y0, patch_y1 = max(0, y - radius), min(local_height, y + radius + 1)
            patch_x0, patch_x1 = max(0, x - radius), min(local_width, x + radius + 1)
            yy, xx = np.ogrid[patch_y0:patch_y1, patch_x0:patch_x1]
            spot = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
            local_mask = silhouette[patch_y0:patch_y1, patch_x0:patch_x1] & spot
            patch = texture_map[y0 + patch_y0:y0 + patch_y1, x0 + patch_x0:x0 + patch_x1]
            patch[local_mask] += float(rng.uniform(0.04, 0.11))


def apply_particle_surface_roughness(
    height_map: np.ndarray,
    texture_map: np.ndarray,
    instance_map: np.ndarray,
    rng: np.random.Generator,
    roughness: float,
    typical_particle_size_px: float,
) -> None:
    """Add multi-scale topography and emission variation without altering labels."""
    roughness = float(np.clip(roughness, 0.0, 1.0))
    if roughness <= 0:
        return
    height, width = height_map.shape
    particle_mask = instance_map > 0
    if not np.any(particle_mask):
        return
    feature_scale = max(4, int(round(max(typical_particle_size_px, 4.0) * 0.22)))
    medium = low_frequency_noise(rng, height, width, feature_scale)
    fine_source = rng.normal(0, 1, (height, width)).astype(np.float32)
    fine = gaussian_blur_float(fine_source, 0.55)
    fine /= max(float(np.std(fine)), 1e-6)
    relief = typical_particle_size_px * roughness * (0.022 * medium + 0.007 * fine)
    height_map[particle_mask] = np.maximum(height_map[particle_mask] + relief[particle_mask], 0.0)
    texture_delta = roughness * (0.080 * medium + 0.022 * fine)
    texture_map[particle_mask] += texture_delta[particle_mask]


def render_contaminants(
    height_map: np.ndarray,
    material_map: np.ndarray,
    texture_map: np.ndarray,
    tetrahedron_instance_map: np.ndarray,
    rng: np.random.Generator,
    pixel_size_um: float,
    coverage_fraction: float,
    minimum_size_nm: float,
    maximum_size_nm: float,
    attachment_fraction: float,
    agglomeration: float,
    contrast: float,
) -> tuple[np.ndarray, list[dict]]:
    """Add small irregular debris while retaining a separate contamination label."""
    height, width = height_map.shape
    contaminant_map = np.zeros((height, width), dtype=np.uint16)
    if coverage_fraction <= 0 or maximum_size_nm <= 0:
        return contaminant_map, []

    minimum_size_nm = max(minimum_size_nm, pixel_size_um * 1000.0 * 1.5)
    maximum_size_nm = max(maximum_size_nm, minimum_size_nm)
    mean_radius_px = ((minimum_size_nm + maximum_size_nm) * 0.25) / (pixel_size_um * 1000.0)
    target_area_px = coverage_fraction * height * width
    mean_blob_area_px = math.pi * mean_radius_px**2 * 0.72
    contaminant_count = int(np.clip(round(target_area_px / max(mean_blob_area_px, 1.0)), 1, 2500))

    centers = np.column_stack(
        (rng.uniform(0, width, contaminant_count), rng.uniform(0, height, contaminant_count))
    )
    agglomeration = float(np.clip(agglomeration, 0.0, 1.0))
    # Agglomeration is deliberately nonlinear: low slider values remain close
    # to an independent uniform process, while high values create multiple
    # small local groups instead of a few unrealistic, dominant dirty islands.
    clustered_count = int(round(contaminant_count * agglomeration**2))
    if clustered_count >= 4:
        clustered_indices = rng.choice(contaminant_count, clustered_count, replace=False)
        cluster_count = int(
            np.clip(round(clustered_count * (0.12 + 0.28 * (1.0 - agglomeration))), 2, 50)
        )
        cluster_seeds = np.column_stack(
            (rng.uniform(0, width, cluster_count), rng.uniform(0, height, cluster_count))
        )
        assignments = rng.integers(0, cluster_count, clustered_count)
        cluster_sigma = mean_radius_px * (2.5 + 6.0 * (1.0 - agglomeration))
        centers[clustered_indices] = cluster_seeds[assignments] + rng.normal(
            0, cluster_sigma, (clustered_count, 2)
        )

    attachment_fraction = float(np.clip(attachment_fraction, 0.0, 1.0))
    attached_count = int(round(contaminant_count * attachment_fraction))
    surface_y, surface_x = np.nonzero(tetrahedron_instance_map)
    if attached_count and len(surface_x):
        attached_indices = rng.choice(contaminant_count, attached_count, replace=False)
        # Choose particle instances uniformly first, then choose a pixel within
        # each instance. This prevents one large/overlapped aggregate from
        # receiving most of the attached contamination merely due to its area.
        surface_ids = tetrahedron_instance_map[surface_y, surface_x]
        sorting = np.argsort(surface_ids)
        sorted_ids = surface_ids[sorting]
        instance_ids, starts, lengths = np.unique(
            sorted_ids, return_index=True, return_counts=True
        )
        chosen_instances = rng.choice(instance_ids, attached_count, replace=True)
        index_lookup = {
            int(instance_id): (int(start), int(length))
            for instance_id, start, length in zip(instance_ids, starts, lengths)
        }
        selected_surface = np.empty(attached_count, dtype=np.int64)
        for index, instance_id in enumerate(chosen_instances):
            start, length = index_lookup[int(instance_id)]
            selected_surface[index] = sorting[start + int(rng.integers(0, length))]
        centers[attached_indices, 0] = surface_x[selected_surface]
        centers[attached_indices, 1] = surface_y[selected_surface]

    records: list[dict] = []
    for contaminant_id in range(1, contaminant_count + 1):
        diameter_nm = float(rng.uniform(minimum_size_nm, maximum_size_nm))
        radius_px = max(1.0, diameter_nm / (2.0 * pixel_size_um * 1000.0))
        center_x = float(np.clip(centers[contaminant_id - 1, 0], 0, width - 1))
        center_y = float(np.clip(centers[contaminant_id - 1, 1], 0, height - 1))
        vertex_count = int(rng.integers(6, 12))
        angles = np.linspace(0, 2 * math.pi, vertex_count, endpoint=False)
        angles += rng.normal(0, 0.11, vertex_count)
        radial_noise = np.clip(rng.normal(1.0, 0.24, vertex_count), 0.48, 1.48)
        x_points = center_x + np.cos(angles) * radius_px * radial_noise
        y_points = center_y + np.sin(angles) * radius_px * radial_noise

        pad = int(math.ceil(radius_px * 1.7)) + 2
        x0 = max(0, int(math.floor(center_x)) - pad)
        x1 = min(width, int(math.ceil(center_x)) + pad + 1)
        y0 = max(0, int(math.floor(center_y)) - pad)
        y1 = min(height, int(math.ceil(center_y)) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        points = np.column_stack((x_points - x0, y_points - y0))
        mask = polygon_mask((x1 - x0, y1 - y0), points)
        if radius_px >= 1.8:
            soft = Image.fromarray(np.uint8(mask) * 255).filter(
                ImageFilter.GaussianBlur(max(0.35, radius_px * 0.10))
            )
            soft_array = np.asarray(soft, dtype=np.float32) / 255.0
            irregularity = low_frequency_noise(rng, y1 - y0, x1 - x0, max(2, int(radius_px)))
            mask = soft_array > (0.46 + 0.13 * irregularity)
        if not np.any(mask):
            continue

        patch_height = height_map[y0:y1, x0:x1]
        patch_material = material_map[y0:y1, x0:x1]
        patch_texture = texture_map[y0:y1, x0:x1]
        patch_labels = contaminant_map[y0:y1, x0:x1]
        bump_height = radius_px * float(rng.uniform(0.35, 1.05))
        patch_height[mask] += bump_height
        yield_factor = float(np.clip(1.0 + 1.05 * contrast + rng.normal(0, 0.08), 0.25, 2.20))
        patch_material[mask] = yield_factor
        patch_texture[mask] += float(0.18 * contrast + rng.normal(0, 0.025))
        patch_labels[mask] = contaminant_id
        records.append(
            {
                "contaminant_id": contaminant_id,
                "center_px": [round(center_x, 3), round(center_y, 3)],
                "nominal_diameter_nm": round(diameter_nm, 4),
                "attached_to_tetrahedron": bool(tetrahedron_instance_map[int(center_y), int(center_x)] > 0),
                "attached_to_particle": bool(tetrahedron_instance_map[int(center_y), int(center_x)] > 0),
                "material_yield_factor": round(yield_factor, 4),
                "area_px2": int(np.count_nonzero(mask)),
            }
        )
    return contaminant_map, records


def detector_visibility_from_height(
    height_map: np.ndarray,
    detector_xy: tuple[float, float],
    detector_elevation_deg: float,
    visibility_floor: float,
) -> np.ndarray:
    """Approximate line-of-sight collection visibility toward a side detector."""
    height, width = height_map.shape
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    direction = np.asarray(detector_xy, dtype=np.float32)
    direction /= float(np.linalg.norm(direction) + 1e-8)
    ray_slope = math.tan(math.radians(detector_elevation_deg))
    maximum_obstruction = np.full_like(height_map, -np.inf, dtype=np.float32)

    # Coarse ray marching is sufficient for a soft collection-shadow estimate.
    for distance in np.linspace(3.0, 150.0, 38, dtype=np.float32):
        source_x = grid_x + direction[0] * distance
        source_y = grid_y + direction[1] * distance
        sampled_height = bilinear_sample(height_map, source_x, source_y, 0.0)
        ray_height = height_map + distance * ray_slope
        maximum_obstruction = np.maximum(maximum_obstruction, sampled_height - ray_height)

    obstruction = np.maximum(maximum_obstruction, 0.0)
    # Even a geometrically shadowed point contributes through wide-angle SE and
    # the less-directional BSE channel, so collection never falls to optical black.
    return (
        visibility_floor + (1.0 - visibility_floor) * np.exp(-obstruction / 10.0)
    ).astype(np.float32)


def compute_ideal_sem_signal(
    height_map: np.ndarray,
    material_map: np.ndarray,
    texture_map: np.ndarray,
    instance_map: np.ndarray,
    detector_direction: np.ndarray,
    detector_elevation_deg: float,
    instrument_profile: dict,
    detector_mode: str,
    accelerating_voltage_kv: float,
    image_clarity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a selectable, physics-inspired SE/BSE response."""
    acquisition_preset = clarity_acquisition_preset(image_clarity)
    smoothed_height = gaussian_blur_float(
        height_map, float(acquisition_preset["surface_normal_smoothing_px"])
    )
    gradient_y_screen, gradient_x = np.gradient(smoothed_height)
    normal_x = -gradient_x
    normal_y = gradient_y_screen  # screen y is opposite to the specimen y-axis
    normal_z = np.ones_like(height_map, dtype=np.float32)
    normal_length = np.sqrt(normal_x**2 + normal_y**2 + normal_z**2)
    normal_x /= normal_length
    normal_y /= normal_length
    normal_z /= normal_length

    # Oblique incidence increases SE escape/yield. Limit the approximation near
    # grazing angles to avoid singular, unrealistically white facets.
    incidence_cosine = np.clip(normal_z, 0.18, 1.0)
    tilt_yield = np.clip(np.power(1.0 / incidence_cosine, 0.28), 1.0, 1.55)

    detector_direction = detector_direction / np.linalg.norm(detector_direction)
    detector_dot = (
        normal_x * detector_direction[0]
        + normal_y * detector_direction[1]
        + normal_z * detector_direction[2]
    )
    directionality = float(instrument_profile["directionality"])
    collection_angle = (1.0 - directionality) + directionality * np.clip(detector_dot, 0.0, 1.0)
    visibility = detector_visibility_from_height(
        smoothed_height,
        (float(detector_direction[0]), float(-detector_direction[1])),
        detector_elevation_deg,
        float(instrument_profile["visibility_floor"]),
    )

    is_particle = instance_map > 0
    # Material yield applies to contaminants on both particles and substrate.
    # Previously the substrate branch ignored material_map, making debris labels
    # geometrically correct but nearly invisible in the acquired image.
    base_se_yield = (np.where(is_particle, 0.68, 0.22) * material_map).astype(np.float32)
    secondary_electrons = (
        base_se_yield
        * tilt_yield
        * collection_angle
        * visibility
        * float(instrument_profile["se_weight"])
    )

    # A small, less-directional BSE contribution prevents detector-facing rules
    # from dominating the entire image.
    backscatter = (np.where(is_particle, 0.20, 0.070) * material_map).astype(np.float32)
    backscatter *= float(instrument_profile["bse_weight"])

    # Landing voltage changes the relative detector response.  This is an
    # empirical domain-randomization approximation, not a Monte-Carlo electron
    # transport calculation: low-kV frames emphasize surface-sensitive SE,
    # while BSE contrast strengthens modestly with voltage.
    voltage_kv = float(np.clip(accelerating_voltage_kv, 0.2, 30.0))
    se_voltage_factor = float(np.clip((3.0 / voltage_kv) ** 0.12, 0.78, 1.25))
    bse_voltage_factor = float(
        np.clip(0.78 + 0.22 * math.log1p(voltage_kv) / math.log1p(30.0), 0.78, 1.0)
    )
    secondary_electrons *= se_voltage_factor
    backscatter *= bse_voltage_factor

    if detector_mode == "se":
        signal = secondary_electrons + 0.06 * backscatter
        texture_strength = 1.0
        relief_strength = 0.35
    elif detector_mode == "bse":
        signal = 0.10 * secondary_electrons + 1.90 * backscatter
        texture_strength = 0.22
        relief_strength = 0.045
    elif detector_mode == "se_bse":
        signal = 0.72 * secondary_electrons + 0.92 * backscatter
        texture_strength = 0.68
        relief_strength = 0.22
    else:
        raise ValueError(f"unknown effective detector mode: {detector_mode}")
    signal *= np.clip(1.0 + texture_strength * texture_map, 0.72, 1.30)

    # Substrate height texture has a weak topographic response.
    substrate_relief = np.hypot(gradient_x, gradient_y_screen)
    signal += np.where(
        is_particle,
        0.0,
        np.clip(substrate_relief, 0, 0.08) * relief_strength,
    )
    return signal.astype(np.float32), visibility, np.stack((normal_x, normal_y, normal_z), axis=-1)


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Robustly map an ideal detector response to [0, 1]."""
    low, high = np.percentile(signal, (0.3, 99.7))
    return np.clip((signal.astype(np.float32) - low) / max(float(high - low), 1e-6), 0.0, 1.0)


def bilinear_sample(image: np.ndarray, source_x: np.ndarray, source_y: np.ndarray, fill: float) -> np.ndarray:
    """Sample a 2-D image at distorted beam landing coordinates."""
    height, width = image.shape
    valid = (
        (source_x >= 0)
        & (source_x <= width - 1)
        & (source_y >= 0)
        & (source_y <= height - 1)
    )
    x0 = np.floor(source_x).astype(np.int32)
    y0 = np.floor(source_y).astype(np.int32)
    x0 = np.clip(x0, 0, width - 1)
    y0 = np.clip(y0, 0, height - 1)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    wx = source_x - x0
    wy = source_y - y0
    sampled = (
        image[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + image[y0, x1] * wx * (1.0 - wy)
        + image[y1, x0] * (1.0 - wx) * wy
        + image[y1, x1] * wx * wy
    )
    return np.where(valid, sampled, fill).astype(np.float32)


def nearest_sample_labels(labels: np.ndarray, source_x: np.ndarray, source_y: np.ndarray) -> np.ndarray:
    """Warp discrete labels with the same scan geometry, without interpolation."""
    height, width = labels.shape
    nearest_x = np.rint(source_x).astype(np.int32)
    nearest_y = np.rint(source_y).astype(np.int32)
    valid = (
        (nearest_x >= 0)
        & (nearest_x < width)
        & (nearest_y >= 0)
        & (nearest_y < height)
    )
    nearest_x = np.clip(nearest_x, 0, width - 1)
    nearest_y = np.clip(nearest_y, 0, height - 1)
    result = labels[nearest_y, nearest_x].copy()
    result[~valid] = 0
    return result


def simulate_raster_scan(
    ideal_signal: np.ndarray,
    ideal_instance_map: np.ndarray,
    ideal_contaminant_map: np.ndarray,
    rng: np.random.Generator,
    instrument_profile_name: str,
    instrument_profile: dict,
    noise_strength: float,
    image_clarity: float,
    detector_mode: str,
    accelerating_voltage_kv: float,
    charging_effect: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ScanParameters]:
    """Acquire an SEM frame from a fixed specimen response.

    Geometry is sampled in raster order. Beam position drift is applied to both
    intensity and labels; electron counting and detector noise affect intensity
    only. The implementation is vectorized but follows the same time ordering as
    a left-to-right, top-to-bottom raster scan.
    """
    height, width = ideal_signal.shape
    noise_strength = float(np.clip(noise_strength, 0.0, 2.0))
    image_clarity = float(np.clip(image_clarity, 0.0, 1.0))
    charging_effect = float(np.clip(charging_effect, 0.0, 1.0))
    accelerating_voltage_kv = float(np.clip(accelerating_voltage_kv, 0.2, 30.0))
    acquisition_preset = clarity_acquisition_preset(image_clarity)
    quality_tier = str(acquisition_preset["quality_tier"])
    frame_average = int(acquisition_preset["frame_average"])
    motion_factor = float(acquisition_preset["motion_factor"])
    ideal_normalized = normalize_signal(ideal_signal)

    base_beam_sigma_px = float(rng.uniform(*instrument_profile["beam_sigma_px"]))
    # The single clarity control represents a coherent acquisition recipe,
    # including probe diameter, dwell, averaging and effective motion.
    beam_blur_factor = float(acquisition_preset["beam_blur_factor"])
    beam_sigma_px = base_beam_sigma_px * beam_blur_factor
    blurred = Image.fromarray(np.uint8(ideal_normalized * 255)).filter(
        ImageFilter.GaussianBlur(beam_sigma_px)
    )
    beam_response = np.asarray(blurred, dtype=np.float32) / 255.0

    # Beam landing coordinates include slow frame drift, line-to-line random walk,
    # periodic vibration and small vertical deflection error.
    line_jitter_sigma_px = (
        float(rng.uniform(*instrument_profile["line_jitter_sigma_px"]))
        * noise_strength
        * motion_factor
    )
    line_walk = np.cumsum(rng.normal(0, 0.16, height)).astype(np.float32)
    line_walk -= np.linspace(line_walk[0], line_walk[-1], height, dtype=np.float32)
    line_walk /= float(line_walk.std() + 1e-6)
    line_walk *= line_jitter_sigma_px
    vibration_period = float(rng.uniform(28, 95))
    vibration = noise_strength * motion_factor * rng.uniform(0.08, 0.48) * np.sin(
        2 * np.pi * np.arange(height, dtype=np.float32) / vibration_period + rng.uniform(0, 2 * np.pi)
    )
    frame_drift_x_px = float(rng.uniform(-2.8, 2.8)) * noise_strength * motion_factor
    frame_drift_y_px = float(rng.uniform(-1.4, 1.4)) * noise_strength * motion_factor
    progress_y = np.linspace(0, 1, height, dtype=np.float32)
    shift_x = line_walk + vibration + progress_y * frame_drift_x_px
    shift_y = progress_y * frame_drift_y_px

    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    source_x = grid_x + shift_x[:, None]
    source_y = grid_y + shift_y[:, None]
    background_fill = float(np.percentile(beam_response, 5))
    clean_scanned = bilinear_sample(beam_response, source_x, source_y, background_fill)
    scanned_instances = nearest_sample_labels(ideal_instance_map, source_x, source_y)
    scanned_contaminants = nearest_sample_labels(ideal_contaminant_map, source_x, source_y)

    # Electron statistics. Primary electron count is determined by beam current
    # and dwell time; detected secondary electrons are sampled with Poisson noise.
    beam_current_pa = float(acquisition_preset["target_beam_current_pa"]) * float(
        rng.uniform(0.86, 1.14)
    )
    dwell_time_us = float(acquisition_preset["target_dwell_time_us"]) * float(
        rng.uniform(0.88, 1.12)
    )
    detector_efficiency = float(rng.uniform(0.16, 0.34))
    electron_charge_c = 1.602176634e-19
    primary_electrons_per_frame = (
        beam_current_pa * 1e-12 * dwell_time_us * 1e-6 / electron_charge_c
    )
    primary_electrons = primary_electrons_per_frame * frame_average
    estimated_scan_time_s = width * height * dwell_time_us * 1e-6 * frame_average
    relative_yield = 0.08 + 1.12 * clean_scanned
    expected_counts = np.clip(primary_electrons * detector_efficiency * relative_yield, 0.01, None)
    detected_counts = rng.poisson(expected_counts).astype(np.float32)
    counted = detected_counts / max(primary_electrons * detector_efficiency * 1.20, 1e-6)
    noiseless_counted = expected_counts / max(primary_electrons * detector_efficiency * 1.20, 1e-6)
    measured = noiseless_counted + noise_strength * (counted - noiseless_counted)

    # Detector electronics and raster-time artifacts.
    line_gain_sigma = float(rng.uniform(0.006, 0.024)) * noise_strength * motion_factor
    gain_walk = np.cumsum(rng.normal(0, 1, height)).astype(np.float32)
    gain_walk = (gain_walk - gain_walk.mean()) / float(gain_walk.std() + 1e-6)
    line_gain = 1.0 + line_gain_sigma * gain_walk
    line_offset = rng.normal(
        0,
        rng.uniform(0.0015, 0.006) * noise_strength * motion_factor,
        (height, 1),
    ).astype(np.float32)
    measured = measured * line_gain[:, None] + line_offset

    # Flyback settling at the beginning of scan lines.
    flyback_amplitude = float(rng.uniform(-0.018, 0.020)) * noise_strength * motion_factor
    flyback_tau = float(rng.uniform(5.0, 22.0))
    flyback = flyback_amplitude * np.exp(-np.arange(width, dtype=np.float32) / flyback_tau)
    measured += flyback[None, :]

    # Charging is separate from generic scan noise. It creates a specimen-local
    # brightness offset/halo that accumulates during the raster frame, plus weak
    # horizontal memory. Lower landing voltage modestly increases the effect.
    voltage_charge_factor = float(
        np.clip((3.0 / accelerating_voltage_kv) ** 0.16, 0.72, 1.38)
    )
    charging_strength = charging_effect * voltage_charge_factor * float(rng.uniform(0.040, 0.140))
    sampled_charging_polarity = float(rng.choice((-1.0, 1.0), p=(0.25, 0.75)))
    charging_polarity = sampled_charging_polarity if charging_effect > 0 else 0.0
    specimen_binary = (scanned_instances > 0) | (scanned_contaminants > 0)
    specimen_image = Image.fromarray(np.uint8(specimen_binary) * 255)
    near_field = np.asarray(
        specimen_image.filter(ImageFilter.GaussianBlur(float(rng.uniform(5, 13)))),
        dtype=np.float32,
    ) / 255.0
    halo_field = np.asarray(
        specimen_image.filter(ImageFilter.GaussianBlur(float(rng.uniform(16, 34)))),
        dtype=np.float32,
    ) / 255.0
    charge_texture = low_frequency_noise(rng, height, width, int(rng.integers(22, 36)))
    edge_halo = np.clip(halo_field - 0.30 * near_field, 0.0, 1.0)
    charging_map = np.clip(0.48 * near_field + 0.52 * edge_halo, 0.0, 1.0)
    charging_map *= np.clip(0.86 + 0.14 * charge_texture, 0.68, 1.12)
    frame_buildup = 0.18 + 0.82 * progress_y[:, None]
    measured += charging_polarity * charging_strength * charging_map * frame_buildup

    line_memory = np.cumsum(rng.normal(0, 1, height)).astype(np.float32)
    line_memory = (line_memory - line_memory.mean()) / float(line_memory.std() + 1e-6)
    measured += (
        charging_polarity
        * charging_strength
        * 0.10
        * line_memory[:, None]
        * progress_y[:, None]
    )

    correlated_noise = low_frequency_noise(rng, height, width, int(rng.integers(14, 28)))
    measured += correlated_noise * float(rng.uniform(0.002, 0.009)) * noise_strength
    read_noise_sigma = (
        float(rng.uniform(*instrument_profile["read_noise_sigma"]))
        * noise_strength
        * motion_factor
        / math.sqrt(frame_average)
    )
    measured += rng.normal(0, read_noise_sigma, (height, width)).astype(np.float32)

    # Rare line dropout or gain spike.
    for _ in range(int(rng.poisson(0.8 * noise_strength * motion_factor))):
        row = int(rng.integers(0, height))
        measured[row] *= float(rng.uniform(0.72, 1.18))

    low, high = np.percentile(measured, (0.25, 99.75))
    acquired = np.clip((measured - low) / max(float(high - low), 1e-6), 0, 1)
    sampled_gamma = float(rng.uniform(*instrument_profile["gamma"]))
    gamma = 1.0 + noise_strength * (sampled_gamma - 1.0)
    acquired = np.power(acquired, gamma)
    acquired_uint8 = np.uint8(np.clip(9.0 + acquired * 239.0, 0, 255))

    # Diagnostic noise/residual map relative to the clean, geometrically warped
    # signal. This is not a training label; it helps tune the acquisition model.
    clean_display = normalize_signal(clean_scanned)
    acquired_display = acquired_uint8.astype(np.float32) / 255.0
    residual = acquired_display - clean_display

    parameters = ScanParameters(
        beam_current_pa=beam_current_pa,
        dwell_time_us=dwell_time_us,
        frame_average=frame_average,
        estimated_scan_time_s=estimated_scan_time_s,
        detector_efficiency=detector_efficiency,
        image_clarity=image_clarity,
        quality_tier=quality_tier,
        surface_normal_smoothing_px=float(
            acquisition_preset["surface_normal_smoothing_px"]
        ),
        beam_blur_factor=beam_blur_factor,
        motion_factor=motion_factor,
        base_beam_sigma_px=base_beam_sigma_px,
        beam_sigma_px=beam_sigma_px,
        primary_electrons_per_pixel=float(primary_electrons),
        line_jitter_sigma_px=line_jitter_sigma_px,
        frame_drift_x_px=frame_drift_x_px,
        frame_drift_y_px=frame_drift_y_px,
        line_gain_sigma=line_gain_sigma,
        read_noise_sigma=read_noise_sigma,
        detector_mode=detector_mode,
        accelerating_voltage_kv=accelerating_voltage_kv,
        charging_effect=charging_effect,
        charging_strength=charging_strength,
        charging_polarity=charging_polarity,
        gamma=gamma,
        instrument_profile=instrument_profile_name,
    )
    return (
        acquired_uint8,
        scanned_instances,
        scanned_contaminants,
        np.uint8(ideal_normalized * 255),
        residual,
        parameters,
    )


def add_instrument_footer(
    image: np.ndarray,
    content_height: int,
    pixel_size_um: float,
    scale_um: float,
    accelerating_voltage_kv: float,
    working_distance_mm: float,
    magnification_kx: float,
    manufacturer: str,
    model_family: str,
    detector: str,
    footer_style: str,
) -> None:
    height, width = image.shape
    scale_px = min(int(round(scale_um / pixel_size_um)), int(width * 0.32))
    font_candidates = (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )

    def load_font(size: int):
        for font_path in font_candidates:
            try:
                return ImageFont.truetype(font_path, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def scale_label(*, compact: bool = False, prefer_nm_at_one_um: bool = False) -> str:
        separator = "" if compact else " "
        if scale_um < 1.0 or (prefer_nm_at_one_um and scale_um <= 1.0):
            return f"{int(round(scale_um * 1000))}{separator}nm"
        if scale_um >= 1000.0:
            return f"{scale_um / 1000.0:g}{separator}mm"
        return f"{scale_um:g}{separator}µm"

    def magnification_label() -> str:
        if magnification_kx < 1.0:
            return f"x{magnification_kx * 1000.0:.0f}"
        return f"x{magnification_kx:.1f}k"

    inline_styles = {
        "zeiss_inline_bar",
        "thermofisher_inline_bar",
        "tescan_inline_bar",
        "jeol_inline_bar",
        "hitachi_compact_overlay_bar",
    }
    if footer_style in inline_styles:
        # Public application images from these systems are commonly exported as
        # image-only frames with a high-contrast scale bar. Placement, caps and
        # unit spacing vary by software family, so keep the variants distinct.
        footer = Image.fromarray(np.uint8(np.clip(image, 0, 255)))
        draw = ImageDraw.Draw(footer)
        label_font = load_font(max(16, int(round(width * 0.021))))
        info_font = load_font(max(14, int(round(width * 0.018))))

        if footer_style == "zeiss_inline_bar":
            label = scale_label()
            x2 = width - 28
            x1 = x2 - scale_px
            bar_y = height - 22
            bbox = draw.textbbox((0, 0), label, font=label_font)
            label_x = x1 + (scale_px - (bbox[2] - bbox[0])) * 0.5
            draw.text((label_x, bar_y - 32), label, fill=255, font=label_font, stroke_width=1, stroke_fill=0)
            draw.line((x1, bar_y, x2, bar_y), fill=255, width=max(3, width // 300))
        elif footer_style == "thermofisher_inline_bar":
            label = scale_label(prefer_nm_at_one_um=True)
            x1 = 28
            x2 = x1 + scale_px
            bar_y = height - 23
            draw.line((x1, bar_y, x2, bar_y), fill=255, width=max(4, width // 250))
            draw.text((x1, bar_y - 34), label, fill=255, font=label_font, stroke_width=1, stroke_fill=0)
        elif footer_style == "tescan_inline_bar":
            label = scale_label()
            x2 = width - 26
            x1 = x2 - scale_px
            bar_y = height - 43
            draw.line((x1, bar_y, x2, bar_y), fill=255, width=max(3, width // 320))
            cap = max(5, width // 170)
            draw.line((x1, bar_y - cap, x1, bar_y + cap), fill=255, width=2)
            draw.line((x2, bar_y - cap, x2, bar_y + cap), fill=255, width=2)
            bbox = draw.textbbox((0, 0), label, font=label_font)
            draw.text((x2 - (bbox[2] - bbox[0]), bar_y + 6), label, fill=255, font=label_font, stroke_width=1, stroke_fill=0)
        elif footer_style == "jeol_inline_bar":
            label = scale_label()
            x1 = 24
            x2 = x1 + scale_px
            bar_y = height - 22
            draw.text((x1, bar_y - 33), label, fill=255, font=label_font, stroke_width=1, stroke_fill=0)
            draw.line((x1, bar_y, x2, bar_y), fill=255, width=max(3, width // 300))
        else:  # Hitachi SU9000II compact direct overlay.
            info_text = (
                f"{model_family} {accelerating_voltage_kv:.1f}kV "
                f"{magnification_label()} {detector}"
            )
            draw.text((8, height - 34), info_text, fill=248, font=info_font, stroke_width=1, stroke_fill=0)
            label = scale_label(compact=True)
            x2 = width - 25
            x1 = x2 - scale_px
            bar_y = height - 50
            draw.line((x1, bar_y, x2, bar_y), fill=255, width=max(3, width // 300))
            bbox = draw.textbbox((0, 0), label, font=label_font)
            draw.text((x2 - (bbox[2] - bbox[0]), bar_y + 5), label, fill=255, font=label_font, stroke_width=1, stroke_fill=0)
        image[:] = np.asarray(footer, dtype=np.float32)
        return

    if footer_style == "hitachi_su8200_overlay_ticks":
        # SU8200 exports place white acquisition text and scale ticks directly
        # on the micrograph, without a translucent or opaque footer backing.
        footer = Image.fromarray(np.uint8(np.clip(image, 0, 255)))
        draw = ImageDraw.Draw(footer)
        hitachi_font = None
        label_font = None
        for font_path in font_candidates:
            try:
                hitachi_font = ImageFont.truetype(font_path, max(18, int(round(width * 0.025))))
                label_font = ImageFont.truetype(font_path, max(18, int(round(width * 0.025))))
                break
            except OSError:
                continue
        if hitachi_font is None or label_font is None:
            hitachi_font = ImageFont.load_default()
            label_font = hitachi_font

        info_text = (
            f"{model_family} {accelerating_voltage_kv:.1f}kV {working_distance_mm:.1f}mm "
            f"{magnification_label()} {detector}"
        )
        text_y = height - 47
        draw.text((4, text_y), info_text, fill=248, font=hitachi_font)

        x2 = width - 32
        x1 = x2 - scale_px
        tick_top = height - 68
        tick_bottom = height - 54
        tick_count = 11
        for index, tick_x in enumerate(np.linspace(x1, x2, tick_count)):
            extra = 3 if index in (0, tick_count - 1) else 0
            draw.line(
                (int(round(tick_x)), tick_top - extra, int(round(tick_x)), tick_bottom),
                fill=255,
                width=max(2, int(round(width / 520))),
            )
        label = scale_label(compact=True)
        bbox = draw.textbbox((0, 0), label, font=label_font)
        draw.text((x2 - (bbox[2] - bbox[0]), height - 47), label, fill=255, font=label_font)
        image[:] = np.asarray(footer, dtype=np.float32)
        return

    image[content_height:height, :] = 3.0
    footer = Image.fromarray(np.uint8(np.clip(image, 0, 255)))
    draw = ImageDraw.Draw(footer)
    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    try:
        font = ImageFont.truetype(font_path, 24)
        small_font = ImageFont.truetype(font_path, 20)
    except OSError:
        font = ImageFont.load_default()
        small_font = font

    if footer_style == "jeol_voltage_footer":
        draw.text(
            (12, content_height + 10),
            f"{detector}   Landing voltage: {accelerating_voltage_kv:g} kV",
            fill=244,
            font=small_font,
        )
        draw.text(
            (12, content_height + 47),
            f"{model_family}   {detector}   WD {working_distance_mm:.1f} mm",
            fill=218,
            font=small_font,
        )
        label = scale_label()
        x2 = width - 28
        x1 = x2 - scale_px
        bar_y = content_height + 31
        draw.line((x1, bar_y, x2, bar_y), fill=255, width=4)
        bbox = draw.textbbox((0, 0), label, font=font)
        draw.text((x2 - (bbox[2] - bbox[0]), content_height + 47), label, fill=255, font=font)
        image[:] = np.asarray(footer, dtype=np.float32)
        return

    title_text = f"{manufacturer} {model_family} | {detector}"
    info_text = (
        f"{accelerating_voltage_kv:.1f} kV   WD {working_distance_mm:.1f} mm   "
        f"{magnification_label()}"
    )
    draw.text((12, content_height + 7), title_text, fill=242, font=small_font)
    draw.text((12, content_height + 44), info_text, fill=228, font=small_font)
    x2 = width - 28
    x1 = x2 - scale_px
    bar_y = content_height + 32
    draw.line((x1, bar_y, x2, bar_y), fill=255, width=5)
    draw.line((x1, bar_y - 7, x1, bar_y + 7), fill=255, width=3)
    draw.line((x2, bar_y - 7, x2, bar_y + 7), fill=255, width=3)
    label = scale_label()
    bbox = draw.textbbox((0, 0), label, font=font)
    draw.text((x2 - (bbox[2] - bbox[0]), content_height + 48), label, fill=255, font=font)
    image[:] = np.asarray(footer, dtype=np.float32)


def colorize_instances(instance_map: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    max_id = int(instance_map.max())
    colors = np.zeros((max_id + 1, 3), dtype=np.uint8)
    if max_id:
        colors[1:] = rng.integers(45, 245, (max_id, 3), dtype=np.uint8)
    return colors[instance_map]


def colorize_morphologies(morphology_map: np.ndarray) -> np.ndarray:
    """Apply a stable palette to morphology class IDs."""
    palette = np.array(
        (
            (0, 0, 0),
            (224, 78, 70),    # tetrahedron
            (55, 184, 232),   # sphere
            (236, 151, 58),   # polymer blob
            (242, 188, 55),   # triangular plate
            (109, 209, 105),  # cube
            (183, 91, 224),   # rod
            (238, 126, 190),  # octahedron
        ),
        dtype=np.uint8,
    )
    return palette[np.clip(morphology_map, 0, len(palette) - 1)]


def make_preview(
    ideal_signal: np.ndarray,
    sem_image: np.ndarray,
    semantic_mask: np.ndarray,
    instance_map: np.ndarray,
    scan_residual: np.ndarray,
    output_path: Path,
    seed: int,
) -> None:
    colors = colorize_instances(instance_map, seed)
    boundary = np.zeros_like(semantic_mask, dtype=bool)
    boundary[1:, :] |= instance_map[1:, :] != instance_map[:-1, :]
    boundary[:, 1:] |= instance_map[:, 1:] != instance_map[:, :-1]
    overlay = np.repeat(sem_image[:, :, None], 3, axis=2).astype(np.float32)
    overlay[boundary] = (255, 55, 40)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    axes[0, 0].imshow(ideal_signal, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Ideal specimen response")
    axes[0, 1].imshow(sem_image, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Raster-scanned SEM")
    residual_limit = max(0.08, float(np.percentile(np.abs(scan_residual), 99)))
    axes[0, 2].imshow(scan_residual, cmap="coolwarm", vmin=-residual_limit, vmax=residual_limit)
    axes[0, 2].set_title("Acquisition residual")
    axes[1, 0].imshow(semantic_mask, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("Scan-aligned semantic mask")
    axes[1, 1].imshow(colors)
    axes[1, 1].set_title("Scan-aligned instance IDs")
    axes[1, 2].imshow(np.uint8(np.clip(overlay, 0, 255)))
    axes[1, 2].set_title("Instance boundaries")
    for axis in axes.flat:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_sample(
    output_dir: Path,
    sample_index: int,
    seed: int,
    width: int,
    content_height: int,
    footer_height: int,
    min_particles: int,
    max_particles: int,
    save_preview: bool,
    minimum_size_nm: float,
    maximum_size_nm: float,
    fixed_size_consistency: float | None,
    fixed_arrangement_order: float | None,
    requested_instrument_profile: str,
    fixed_scale_um: float | None,
    manual_particle_count: int | None,
    noise_strength: float,
    contamination_coverage: float,
    contaminant_minimum_size_nm: float,
    contaminant_maximum_size_nm: float,
    contaminant_attachment_fraction: float,
    contaminant_agglomeration: float,
    contaminant_contrast: float,
    requested_arrangement: str | None = None,
    requested_morphology: str = "tetrahedron",
    morphology_weights: dict[str, float] | None = None,
    rod_aspect_ratio: float = 3.0,
    shape_parameters: dict[str, float] | None = None,
    particle_count_multiplier: float = 1.0,
    image_clarity: float = 0.78,
    surface_roughness: float = 0.18,
    requested_detector_mode: str = "profile",
    fixed_accelerating_voltage_kv: float | None = None,
    charging_effect: float = 0.12,
) -> dict:
    rng = np.random.default_rng(seed)
    total_height = content_height + footer_height
    # Cycle categorical modes with seed-dependent offsets so a large batch is
    # balanced while all continuous parameters remain random.
    scale_um = (
        float(SCALE_BAR_VALUES_UM[sample_index % len(SCALE_BAR_VALUES_UM)])
        if fixed_scale_um is None
        else float(fixed_scale_um)
    )
    target_scale_fraction = float(rng.uniform(0.18, 0.30))
    pixel_size_um = scale_um / (width * target_scale_fraction)
    if requested_instrument_profile == "mixed":
        profile_names = tuple(INSTRUMENT_PROFILES)
        profile_name = profile_names[sample_index % len(profile_names)]
    else:
        profile_name = requested_instrument_profile
    instrument_profile = INSTRUMENT_PROFILES[profile_name]
    footer_style = str(instrument_profile.get("footer_style", "dark_footer_bar"))
    if footer_style in {
        "hitachi_su8200_overlay_ticks",
        "hitachi_compact_overlay_bar",
        "zeiss_inline_bar",
        "thermofisher_inline_bar",
        "tescan_inline_bar",
        "jeol_inline_bar",
    }:
        footer_height = 0
        total_height = content_height
    accelerating_voltage_kv = (
        float(rng.choice(instrument_profile["voltage_choices_kv"]))
        if fixed_accelerating_voltage_kv is None
        else float(np.clip(fixed_accelerating_voltage_kv, 0.2, 30.0))
    )
    detector_mode, detector_label = resolve_detector_mode(
        requested_detector_mode, str(instrument_profile["detector"])
    )
    working_distance_mm = float(rng.uniform(*instrument_profile["working_distance_mm"]))
    magnification_kx = float(np.clip(35.0 * 0.004 / pixel_size_um, 0.02, 150.0))
    substrate_texture = make_background(rng, content_height, width)
    substrate_texture = (substrate_texture - np.median(substrate_texture)) / 115.0
    height_map = (
        0.55 * low_frequency_noise(rng, content_height, width, 18)
        + 0.12 * low_frequency_noise(rng, content_height, width, 6)
    ).astype(np.float32)
    material_map = np.ones((content_height, width), dtype=np.float32)
    texture_map = substrate_texture.astype(np.float32)
    instance_map = np.zeros((content_height, width), dtype=np.uint16)

    arrangement = (
        ARRANGEMENTS[sample_index % len(ARRANGEMENTS)]
        if requested_arrangement is None
        else requested_arrangement
    )
    size_consistency = (
        float(rng.uniform(0.0, 1.0))
        if fixed_size_consistency is None
        else float(fixed_size_consistency)
    )
    arrangement_order = (
        float(rng.uniform(0.25, 0.95))
        if fixed_arrangement_order is None
        else float(fixed_arrangement_order)
    )
    normalized_morphology_weights = normalize_morphology_weights(
        requested_morphology, morphology_weights
    )
    supplied_shape_parameters = dict(shape_parameters or {})
    supplied_shape_parameters.setdefault("rod_aspect_ratio", rod_aspect_ratio)
    configured_shape_parameters = normalize_shape_parameters(supplied_shape_parameters)
    mean_projected_area_factor = projected_area_factor(
        normalized_morphology_weights, configured_shape_parameters["rod_aspect_ratio"]
    )
    field_width_um = width * pixel_size_um
    field_height_um = content_height * pixel_size_um
    count, target_coverage, nominal_coverage = sample_scale_matched_count(
        rng,
        field_width_um,
        field_height_um,
        (minimum_size_nm + maximum_size_nm) * 0.5,
        arrangement,
        min_particles,
        max_particles,
        mean_projected_area_factor,
    )
    base_auto_particle_count = count
    particle_count_multiplier = float(np.clip(particle_count_multiplier, 0.1, 10.0))
    mean_size_um = (minimum_size_nm + maximum_size_nm) * 0.0005
    if manual_particle_count is not None:
        count = int(np.clip(manual_particle_count, min_particles, max_particles))
        count_control = "manual_exact_generated_count"
    else:
        count = int(np.clip(round(count * particle_count_multiplier), min_particles, max_particles))
        count_control = "scale_matched_count_times_multiplier"
    nominal_coverage = (
        count * mean_projected_area_factor * mean_size_um**2
        / (field_width_um * field_height_um)
    )
    particle_sizes_nm = sample_particle_sizes_nm(
        rng, count, minimum_size_nm, maximum_size_nm, size_consistency
    )
    particle_sizes = particle_sizes_nm / (pixel_size_um * 1000.0)
    particle_morphologies = sample_particle_morphologies(
        rng, count, normalized_morphology_weights
    )
    edge_band_px = float(
        np.clip(np.percentile(particle_sizes, 75) * 0.72, 3.0, min(width, content_height) * 0.09)
    )
    particle_centers = sample_particle_centers(
        rng, count, width, content_height, arrangement, arrangement_order, edge_band_px
    )
    population_yaw = float(rng.uniform(0, 2 * math.pi))
    particles: list[Particle] = []

    for instance_id in range(1, count + 1):
        center = particle_centers[instance_id - 1]
        edge_px = float(particle_sizes[instance_id - 1])
        depth = float(center[1] / content_height + rng.normal(0, 0.16))
        if arrangement == "radial_aggregate":
            yaw_hint = math.atan2(float(center[1]) - content_height * 0.5, float(center[0]) - width * 0.5)
        elif arrangement in {"hexagonal_domains", "parallel_bands", "density_gradient", "branched_chains"}:
            yaw_hint = population_yaw
        else:
            yaw_hint = None
        particles.append(
            make_particle(
                rng,
                instance_id,
                particle_morphologies[instance_id - 1],
                (float(center[0]), float(center[1])),
                edge_px,
                pixel_size_um,
                depth,
                configured_shape_parameters,
                yaw_hint,
                arrangement_order,
            )
        )

    for particle in sorted(particles, key=lambda item: item.depth):
        render_particle(height_map, material_map, texture_map, instance_map, particle, rng)

    surface_roughness = float(np.clip(surface_roughness, 0.0, 1.0))
    apply_particle_surface_roughness(
        height_map,
        texture_map,
        instance_map,
        rng,
        surface_roughness,
        float(np.median(particle_sizes)),
    )

    ideal_contaminant_content, contaminant_records = render_contaminants(
        height_map,
        material_map,
        texture_map,
        instance_map,
        rng,
        pixel_size_um,
        contamination_coverage,
        contaminant_minimum_size_nm,
        contaminant_maximum_size_nm,
        contaminant_attachment_fraction,
        contaminant_agglomeration,
        contaminant_contrast,
    )

    detector_elevation_deg = float(rng.uniform(*instrument_profile["detector_elevation_deg"]))
    detector_azimuth_deg = float(rng.uniform(*instrument_profile["detector_azimuth_deg"]))
    elevation_rad = math.radians(detector_elevation_deg)
    azimuth_rad = math.radians(detector_azimuth_deg)
    detector_direction = np.array(
        (
            math.cos(elevation_rad) * math.cos(azimuth_rad),
            math.cos(elevation_rad) * math.sin(azimuth_rad),
            math.sin(elevation_rad),
        ),
        dtype=np.float32,
    )
    ideal_signal, detector_visibility, _surface_normals = compute_ideal_sem_signal(
        height_map,
        material_map,
        texture_map,
        instance_map,
        detector_direction,
        detector_elevation_deg,
        instrument_profile,
        detector_mode,
        accelerating_voltage_kv,
        image_clarity,
    )

    # Freeze the specimen before acquisition. Everything below belongs to the
    # microscope/scanner rather than to particle generation.
    ideal_instance_content = instance_map.copy()
    (
        scanned_content,
        scanned_instance_content,
        scanned_contaminant_content,
        ideal_display,
        scan_residual,
        scan_parameters,
    ) = (
        simulate_raster_scan(
            ideal_signal,
            ideal_instance_content,
            ideal_contaminant_content,
            rng,
            profile_name,
            instrument_profile,
            noise_strength,
            image_clarity,
            detector_mode,
            accelerating_voltage_kv,
            charging_effect,
        )
    )

    image = np.vstack(
        (scanned_content.astype(np.float32), np.zeros((footer_height, width), dtype=np.float32))
    )
    add_instrument_footer(
        image,
        content_height,
        pixel_size_um,
        scale_um,
        accelerating_voltage_kv,
        working_distance_mm,
        magnification_kx,
        str(instrument_profile["manufacturer"]),
        str(instrument_profile["model_family"]),
        detector_label,
        footer_style,
    )
    sem_image = np.uint8(np.clip(image, 0, 255))
    instance_map = np.vstack(
        (scanned_instance_content, np.zeros((footer_height, width), dtype=np.uint16))
    )
    ideal_instance_map = np.vstack(
        (ideal_instance_content, np.zeros((footer_height, width), dtype=np.uint16))
    )
    contaminant_map = np.vstack(
        (scanned_contaminant_content, np.zeros((footer_height, width), dtype=np.uint16))
    )
    ideal_contaminant_map = np.vstack(
        (ideal_contaminant_content, np.zeros((footer_height, width), dtype=np.uint16))
    )
    semantic_mask = np.uint8(instance_map > 0) * 255
    morphology_class_ids = {name: index + 1 for index, name in enumerate(MORPHOLOGIES)}
    instance_to_morphology = np.zeros(count + 1, dtype=np.uint8)
    for particle in particles:
        instance_to_morphology[particle.instance_id] = morphology_class_ids[particle.morphology]
    morphology_map = instance_to_morphology[instance_map]
    ideal_morphology_map = instance_to_morphology[ideal_instance_map]
    prefix = f"tetra_{sample_index:05d}"
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sem_image).save(image_dir / f"{prefix}_image.png")
    Image.fromarray(ideal_display).save(output_dir / f"{prefix}_ideal_signal.png")
    Image.fromarray(semantic_mask).save(output_dir / f"{prefix}_semantic.png")
    Image.fromarray(instance_map).save(output_dir / f"{prefix}_instances.png")
    Image.fromarray(ideal_instance_map).save(output_dir / f"{prefix}_instances_ideal.png")
    Image.fromarray(morphology_map).save(output_dir / f"{prefix}_morphology.png")
    Image.fromarray(ideal_morphology_map).save(output_dir / f"{prefix}_morphology_ideal.png")
    Image.fromarray(colorize_morphologies(morphology_map)).save(
        output_dir / f"{prefix}_morphology_color.png"
    )
    Image.fromarray(contaminant_map).save(output_dir / f"{prefix}_contaminants.png")
    Image.fromarray(ideal_contaminant_map).save(output_dir / f"{prefix}_contaminants_ideal.png")
    Image.fromarray(colorize_instances(instance_map, seed)).save(
        output_dir / f"{prefix}_instances_color.png"
    )
    Image.fromarray(colorize_instances(contaminant_map, seed + 7919)).save(
        output_dir / f"{prefix}_contaminants_color.png"
    )
    residual_visualization = np.uint8(np.clip(128.0 + scan_residual * 420.0, 0, 255))
    Image.fromarray(residual_visualization).save(output_dir / f"{prefix}_scan_residual.png")
    height_visualization = np.uint8(normalize_signal(height_map) * 255)
    Image.fromarray(height_visualization).save(output_dir / f"{prefix}_height.png")
    Image.fromarray(np.uint8(np.clip(detector_visibility, 0, 1) * 255)).save(
        output_dir / f"{prefix}_detector_visibility.png"
    )

    visible_areas = np.bincount(instance_map.ravel(), minlength=count + 1)
    ideal_visible_areas = np.bincount(ideal_instance_map.ravel(), minlength=count + 1)
    bbox_min_x = np.full(count + 1, width, dtype=np.int32)
    bbox_min_y = np.full(count + 1, total_height, dtype=np.int32)
    bbox_max_x = np.full(count + 1, -1, dtype=np.int32)
    bbox_max_y = np.full(count + 1, -1, dtype=np.int32)
    foreground_y, foreground_x = np.nonzero(instance_map)
    foreground_ids = instance_map[foreground_y, foreground_x]
    np.minimum.at(bbox_min_x, foreground_ids, foreground_x)
    np.minimum.at(bbox_min_y, foreground_ids, foreground_y)
    np.maximum.at(bbox_max_x, foreground_ids, foreground_x)
    np.maximum.at(bbox_max_y, foreground_ids, foreground_y)

    particle_records = []
    for particle in particles:
        visible_area_px = int(visible_areas[particle.instance_id])
        ideal_visible_area_px = int(ideal_visible_areas[particle.instance_id])
        if visible_area_px:
            bbox = [
                int(bbox_min_x[particle.instance_id]),
                int(bbox_min_y[particle.instance_id]),
                int(bbox_max_x[particle.instance_id] + 1),
                int(bbox_max_y[particle.instance_id] + 1),
            ]
            equivalent_diameter_px = float(math.sqrt(4.0 * visible_area_px / math.pi))
        else:
            bbox = None
            equivalent_diameter_px = 0.0
        particle_records.append(
            {
                "instance_id": particle.instance_id,
                "morphology": particle.morphology,
                "size_definition": particle.size_definition,
                "aspect_ratio": round(particle.aspect_ratio, 4),
                "shape_parameters": {
                    name: round(value, 5) for name, value in particle.shape_parameters.items()
                },
                "center_px": [round(particle.center_x, 3), round(particle.center_y, 3)],
                "bbox_xyxy_px": bbox,
                "nominal_size_px": round(particle.nominal_edge_px, 4),
                "nominal_size_um": round(particle.nominal_edge_um, 6),
                "nominal_size_nm": round(particle.nominal_edge_nm, 4),
                "nominal_edge_px": round(particle.nominal_edge_px, 4),
                "nominal_edge_um": round(particle.nominal_edge_um, 6),
                "nominal_edge_nm": round(particle.nominal_edge_nm, 4),
                "dimensions_nm": particle_dimensions_nm(particle),
                "visible_area_px2": visible_area_px,
                "visible_area_um2": round(visible_area_px * pixel_size_um**2, 8),
                "ideal_visible_area_px2": ideal_visible_area_px,
                "visible_equivalent_diameter_px": round(equivalent_diameter_px, 4),
                "visible_equivalent_diameter_um": round(equivalent_diameter_px * pixel_size_um, 6),
                "orientation_rad": {
                    "yaw": round(particle.yaw, 6),
                    "tilt_x": round(particle.tilt_x, 6),
                    "tilt_y": round(particle.tilt_y, 6),
                },
                "visible": bool(visible_area_px),
                "touches_frame_boundary": bool(
                    bbox
                    and (
                        bbox[0] == 0
                        or bbox[1] == 0
                        or bbox[2] == width
                        or bbox[3] >= content_height
                    )
                ),
            }
        )

    metadata = {
        "schema_version": "0.9",
        "generator": "procedural_multi_morphology_sem_raster_scan",
        "seed": seed,
        "image": {
            "width_px": width,
            "height_px": total_height,
            "content_height_px": content_height,
            "footer_height_px": footer_height,
            "pixel_size_um": pixel_size_um,
            "scale_bar_um": scale_um,
            "scale_bar_px": int(round(scale_um / pixel_size_um)),
            "field_width_um": field_width_um,
            "field_height_um": field_height_um,
            "file": f"images/{prefix}_image.png",
        },
        "instrument": {
            "profile": profile_name,
            "profile_kind": "physics_inspired_not_calibrated",
            "manufacturer": instrument_profile["manufacturer"],
            "model_family": instrument_profile["model_family"],
            "detector": detector_label,
            "profile_detector": instrument_profile["detector"],
            "detector_mode_requested": requested_detector_mode,
            "detector_mode_effective": detector_mode,
            "footer_style": footer_style,
            "scale_style_source": instrument_profile.get(
                "scale_style_source", "generic acquisition footer"
            ),
            "accelerating_voltage_kv": accelerating_voltage_kv,
            "accelerating_voltage_control": (
                "profile_random" if fixed_accelerating_voltage_kv is None else "manual"
            ),
            "working_distance_mm": working_distance_mm,
            "magnification_kx": magnification_kx,
        },
        "population": {
            "size_definition": "morphology_dependent_nominal_size",
            "size_definition_by_morphology": MORPHOLOGY_SIZE_DEFINITIONS,
            "morphology_mode": requested_morphology,
            "morphology_weights": normalized_morphology_weights,
            "morphology_counts": {
                name: particle_morphologies.count(name) for name in MORPHOLOGIES
            },
            "shape_parameters_configured": configured_shape_parameters,
            "shape_parameter_limits": SHAPE_PARAMETER_LIMITS,
            "mean_projected_area_factor": mean_projected_area_factor,
            "size_range_nm": [minimum_size_nm, maximum_size_nm],
            "size_consistency": size_consistency,
            "arrangement": arrangement,
            "arrangement_order": arrangement_order,
            "requested_particle_count": count,
            "base_auto_particle_count": base_auto_particle_count,
            "particle_count_multiplier": particle_count_multiplier,
            "count_sampling": count_control,
            "edge_crop_band_px": edge_band_px,
            "edge_crop_band_um": edge_band_px * pixel_size_um,
            "boundary_intersecting_particle_count": sum(
                record["touches_frame_boundary"] for record in particle_records
            ),
            "target_nominal_coverage": target_coverage,
            "clipped_nominal_coverage": nominal_coverage,
            "surface_number_density_per_um2": count / (field_width_um * field_height_um),
            "nominal_edge_px_mean": float(np.mean(particle_sizes)),
            "nominal_edge_px_std": float(np.std(particle_sizes)),
            "nominal_edge_um_mean": float(np.mean(particle_sizes) * pixel_size_um),
            "nominal_edge_um_std": float(np.std(particle_sizes) * pixel_size_um),
            "nominal_edge_nm_mean": float(np.mean(particle_sizes_nm)),
            "nominal_edge_nm_std": float(np.std(particle_sizes_nm)),
            "nominal_edge_nm_cv": float(np.std(particle_sizes_nm) / np.mean(particle_sizes_nm)),
            "nominal_edge_nm_min": float(np.min(particle_sizes_nm)),
            "nominal_edge_nm_max": float(np.max(particle_sizes_nm)),
            "nominal_size_px_mean": float(np.mean(particle_sizes)),
            "nominal_size_px_std": float(np.std(particle_sizes)),
            "nominal_size_um_mean": float(np.mean(particle_sizes) * pixel_size_um),
            "nominal_size_um_std": float(np.std(particle_sizes) * pixel_size_um),
            "nominal_size_nm_mean": float(np.mean(particle_sizes_nm)),
            "nominal_size_nm_std": float(np.std(particle_sizes_nm)),
            "nominal_size_nm_cv": float(np.std(particle_sizes_nm) / np.mean(particle_sizes_nm)),
            "nominal_size_nm_min": float(np.min(particle_sizes_nm)),
            "nominal_size_nm_max": float(np.max(particle_sizes_nm)),
        },
        "contamination": {
            "coverage_fraction_requested": contamination_coverage,
            "spatial_distribution": (
                "uniform_independent" if contaminant_agglomeration <= 0 else "uniform_with_microclusters"
            ),
            "size_range_nm": [contaminant_minimum_size_nm, contaminant_maximum_size_nm],
            "attachment_fraction_requested": contaminant_attachment_fraction,
            "agglomeration": contaminant_agglomeration,
            "effective_clustered_fraction": contaminant_agglomeration**2,
            "contrast": contaminant_contrast,
            "generated_count": len(contaminant_records),
            "visible_area_px2": int(np.count_nonzero(contaminant_map)),
            "visible_coverage_fraction": float(
                np.count_nonzero(contaminant_map[:content_height]) / (content_height * width)
            ),
            "instance_mask": f"{prefix}_contaminants.png",
            "ideal_instance_mask": f"{prefix}_contaminants_ideal.png",
            "instances": contaminant_records,
        },
        "rendering": {
            "edge_model": "rounded_rough_contour",
            "corner_rounding_fraction_range": [0.025, 0.045],
            "contour_noise_amplitude": 0.075,
            "particle_surface_roughness": surface_roughness,
            "surface_roughness_model": "multiscale_height_and_emission_texture",
            "signal_model": "mode_selectable_surface_normal_se_bse_mixture",
            "shadow_model": "height_field_detector_ray_visibility",
            "detector_elevation_deg": detector_elevation_deg,
            "detector_azimuth_deg": detector_azimuth_deg,
            "detector_direction_xyz": detector_direction.tolist(),
        },
        "scan": {**asdict(scan_parameters), "noise_strength": noise_strength},
        "labels": {
            "semantic_mask": f"{prefix}_semantic.png",
            "instance_mask": f"{prefix}_instances.png",
            "ideal_instance_mask": f"{prefix}_instances_ideal.png",
            "instance_color_preview": f"{prefix}_instances_color.png",
            "morphology_mask": f"{prefix}_morphology.png",
            "ideal_morphology_mask": f"{prefix}_morphology_ideal.png",
            "morphology_color_preview": f"{prefix}_morphology_color.png",
            "morphology_class_ids": morphology_class_ids,
            "contaminant_color_preview": f"{prefix}_contaminants_color.png",
            "background_id": 0,
        },
        "diagnostics": {
            "ideal_signal": f"{prefix}_ideal_signal.png",
            "scan_residual": f"{prefix}_scan_residual.png",
            "height_map": f"{prefix}_height.png",
            "detector_visibility": f"{prefix}_detector_visibility.png",
        },
        "particle_count_generated": count,
        "particle_count_visible": sum(record["visible"] for record in particle_records),
        "particles": particle_records,
    }
    with (output_dir / f"{prefix}_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    if save_preview:
        make_preview(
            ideal_display,
            sem_image,
            semantic_mask,
            instance_map,
            scan_residual,
            output_dir / f"{prefix}_preview.png",
            seed,
        )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--content-height", type=int, default=700)
    parser.add_argument("--footer-height", type=int, default=84)
    parser.add_argument("--min-particles", type=int, default=3)
    parser.add_argument("--max-particles", type=int, default=1500)
    parser.add_argument("--min-size-nm", type=float, default=30.0)
    parser.add_argument("--max-size-nm", type=float, default=50.0)
    parser.add_argument(
        "--morphology",
        choices=("mixed", *MORPHOLOGIES),
        default="tetrahedron",
        help="particle shape; mixed uses a balanced distribution",
    )
    parser.add_argument(
        "--rod-aspect-ratio",
        type=float,
        default=3.0,
        help="rod length/diameter ratio, used for rod and mixed modes",
    )
    parser.add_argument("--shape-variation", type=float, default=DEFAULT_SHAPE_PARAMETERS["shape_variation"])
    parser.add_argument("--tetra-height-ratio", type=float, default=DEFAULT_SHAPE_PARAMETERS["tetra_height_ratio"])
    parser.add_argument("--tetra-apex-offset", type=float, default=DEFAULT_SHAPE_PARAMETERS["tetra_apex_offset"])
    parser.add_argument("--sphere-aspect-ratio", type=float, default=DEFAULT_SHAPE_PARAMETERS["sphere_aspect_ratio"])
    parser.add_argument("--sphere-roughness", type=float, default=DEFAULT_SHAPE_PARAMETERS["sphere_roughness"])
    parser.add_argument("--polymer-aspect-ratio", type=float, default=DEFAULT_SHAPE_PARAMETERS["polymer_aspect_ratio"])
    parser.add_argument("--polymer-irregularity", type=float, default=DEFAULT_SHAPE_PARAMETERS["polymer_irregularity"])
    parser.add_argument("--polymer-flatness", type=float, default=DEFAULT_SHAPE_PARAMETERS["polymer_flatness"])
    parser.add_argument("--plate-asymmetry", type=float, default=DEFAULT_SHAPE_PARAMETERS["plate_asymmetry"])
    parser.add_argument("--plate-thickness-ratio", type=float, default=DEFAULT_SHAPE_PARAMETERS["plate_thickness_ratio"])
    parser.add_argument("--cube-aspect-ratio", type=float, default=DEFAULT_SHAPE_PARAMETERS["cube_aspect_ratio"])
    parser.add_argument("--cube-shear", type=float, default=DEFAULT_SHAPE_PARAMETERS["cube_shear"])
    parser.add_argument("--rod-taper", type=float, default=DEFAULT_SHAPE_PARAMETERS["rod_taper"])
    parser.add_argument("--octahedron-aspect-ratio", type=float, default=DEFAULT_SHAPE_PARAMETERS["octahedron_aspect_ratio"])
    parser.add_argument("--octahedron-asymmetry", type=float, default=DEFAULT_SHAPE_PARAMETERS["octahedron_asymmetry"])
    parser.add_argument(
        "--size-consistency",
        type=float,
        default=None,
        help="fixed 0..1 size consistency; omit to randomize it for every image",
    )
    parser.add_argument(
        "--arrangement-order",
        type=float,
        default=None,
        help="fixed 0..1 spatial order; omit to randomize it for every image",
    )
    parser.add_argument(
        "--instrument-profile",
        choices=("mixed", *INSTRUMENT_PROFILES.keys()),
        default="mixed",
        help="acquisition preset; mixed balances all available presets",
    )
    parser.add_argument(
        "--detector-mode",
        choices=DETECTOR_MODES,
        default="profile",
        help="profile follows the instrument preset; otherwise force SE, BSE, or SE+BSE",
    )
    parser.add_argument(
        "--accelerating-voltage-kv",
        type=float,
        default=None,
        help="fixed 0.2..30 kV; omit to sample from the instrument preset",
    )
    parser.add_argument(
        "--charging-effect",
        type=float,
        default=0.12,
        help="0..1 empirical specimen charging strength",
    )
    parser.add_argument("--scale-um", type=float, choices=SCALE_BAR_VALUES_UM, default=None)
    parser.add_argument("--particle-count", type=int, default=None, help="manual count; omit for scale coupling")
    parser.add_argument(
        "--particle-count-multiplier",
        type=float,
        default=1.0,
        help="0.1..10 multiplier applied to the automatically scale-matched count",
    )
    parser.add_argument("--noise-strength", type=float, default=1.0, help="0..2 acquisition noise multiplier")
    parser.add_argument("--image-clarity", type=float, default=0.78, help="0..1 focus / probe sharpness")
    parser.add_argument("--surface-roughness", type=float, default=0.18, help="0..1 particle surface roughness")
    parser.add_argument("--contamination-coverage", type=float, default=0.005, help="target contamination area fraction")
    parser.add_argument("--contaminant-min-size-nm", type=float, default=3.0)
    parser.add_argument("--contaminant-max-size-nm", type=float, default=12.0)
    parser.add_argument("--contaminant-attachment", type=float, default=0.15, help="fraction centered on particles")
    parser.add_argument("--contaminant-agglomeration", type=float, default=0.0)
    parser.add_argument("--contaminant-contrast", type=float, default=0.55, help="-1 dark to +1 bright")
    parser.add_argument("--arrangement", choices=ARRANGEMENTS, default=None)
    parser.add_argument(
        "--preview-every",
        type=int,
        default=1,
        help="save one six-panel preview every N samples; use 0 to disable previews",
    )
    parser.add_argument("--seed", type=int, default=20260903)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_images < 1:
        raise ValueError("--num-images must be at least 1")
    if args.min_particles < 1 or args.max_particles < args.min_particles:
        raise ValueError("invalid particle count range")
    if args.min_size_nm <= 0 or args.max_size_nm <= args.min_size_nm:
        raise ValueError("invalid particle size range")
    configured_shape_parameters = {
        "shape_variation": args.shape_variation,
        "tetra_height_ratio": args.tetra_height_ratio,
        "tetra_apex_offset": args.tetra_apex_offset,
        "sphere_aspect_ratio": args.sphere_aspect_ratio,
        "sphere_roughness": args.sphere_roughness,
        "polymer_aspect_ratio": args.polymer_aspect_ratio,
        "polymer_irregularity": args.polymer_irregularity,
        "polymer_flatness": args.polymer_flatness,
        "plate_asymmetry": args.plate_asymmetry,
        "plate_thickness_ratio": args.plate_thickness_ratio,
        "cube_aspect_ratio": args.cube_aspect_ratio,
        "cube_shear": args.cube_shear,
        "rod_aspect_ratio": args.rod_aspect_ratio,
        "rod_taper": args.rod_taper,
        "octahedron_aspect_ratio": args.octahedron_aspect_ratio,
        "octahedron_asymmetry": args.octahedron_asymmetry,
    }
    for name, value in configured_shape_parameters.items():
        minimum, maximum = SHAPE_PARAMETER_LIMITS[name]
        if not minimum <= value <= maximum:
            raise ValueError(f"--{name.replace('_', '-')} must be within [{minimum}, {maximum}]")
    if args.size_consistency is not None and not 0.0 <= args.size_consistency <= 1.0:
        raise ValueError("--size-consistency must be within [0, 1]")
    if args.arrangement_order is not None and not 0.0 <= args.arrangement_order <= 1.0:
        raise ValueError("--arrangement-order must be within [0, 1]")
    if not 0.1 <= args.particle_count_multiplier <= 10.0:
        raise ValueError("--particle-count-multiplier must be within [0.1, 10]")
    if not 0.0 <= args.noise_strength <= 2.0:
        raise ValueError("--noise-strength must be within [0, 2]")
    if not 0.0 <= args.image_clarity <= 1.0:
        raise ValueError("--image-clarity must be within [0, 1]")
    if not 0.0 <= args.surface_roughness <= 1.0:
        raise ValueError("--surface-roughness must be within [0, 1]")
    if args.accelerating_voltage_kv is not None and not 0.2 <= args.accelerating_voltage_kv <= 30.0:
        raise ValueError("--accelerating-voltage-kv must be within [0.2, 30]")
    if not 0.0 <= args.charging_effect <= 1.0:
        raise ValueError("--charging-effect must be within [0, 1]")
    if not 0.0 <= args.contamination_coverage <= 0.10:
        raise ValueError("--contamination-coverage must be within [0, 0.10]")
    if args.contaminant_min_size_nm <= 0 or args.contaminant_max_size_nm < args.contaminant_min_size_nm:
        raise ValueError("invalid contaminant size range")
    for value, name in (
        (args.contaminant_attachment, "--contaminant-attachment"),
        (args.contaminant_agglomeration, "--contaminant-agglomeration"),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be within [0, 1]")
    if not -1.0 <= args.contaminant_contrast <= 1.0:
        raise ValueError("--contaminant-contrast must be within [-1, 1]")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for index in range(args.num_images):
        sample_seed = args.seed + index
        metadata = generate_sample(
            args.output_dir,
            index,
            sample_seed,
            args.width,
            args.content_height,
            args.footer_height,
            args.min_particles,
            args.max_particles,
            args.preview_every > 0 and index % args.preview_every == 0,
            args.min_size_nm,
            args.max_size_nm,
            args.size_consistency,
            args.arrangement_order,
            args.instrument_profile,
            args.scale_um,
            args.particle_count,
            args.noise_strength,
            args.contamination_coverage,
            args.contaminant_min_size_nm,
            args.contaminant_max_size_nm,
            args.contaminant_attachment,
            args.contaminant_agglomeration,
            args.contaminant_contrast,
            args.arrangement,
            args.morphology,
            None,
            args.rod_aspect_ratio,
            configured_shape_parameters,
            args.particle_count_multiplier,
            args.image_clarity,
            args.surface_roughness,
            args.detector_mode,
            args.accelerating_voltage_kv,
            args.charging_effect,
        )
        manifest.append(
            {
                "sample": f"tetra_{index:05d}",
                "seed": sample_seed,
                "generated_instances": metadata["particle_count_generated"],
                "visible_instances": metadata["particle_count_visible"],
                "scale_bar_um": metadata["image"]["scale_bar_um"],
                "pixel_size_um": metadata["image"]["pixel_size_um"],
                "size_consistency": metadata["population"]["size_consistency"],
                "arrangement": metadata["population"]["arrangement"],
                "arrangement_order": metadata["population"]["arrangement_order"],
                "morphology_mode": metadata["population"]["morphology_mode"],
                "morphology_counts": metadata["population"]["morphology_counts"],
                "particle_count_multiplier": metadata["population"]["particle_count_multiplier"],
                "boundary_intersecting_instances": metadata["population"]["boundary_intersecting_particle_count"],
                "instrument_profile": metadata["instrument"]["profile"],
                "detector_mode": metadata["instrument"]["detector_mode_effective"],
                "accelerating_voltage_kv": metadata["instrument"]["accelerating_voltage_kv"],
                "charging_effect": metadata["scan"]["charging_effect"],
            }
        )
        print(f"generated tetra_{index:05d} with {metadata['particle_count_visible']} visible instances")

    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
