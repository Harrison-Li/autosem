#!/usr/bin/env python3
"""Procedural material SEM appearance, with exact visible-instance masks.

Separate experimental appearance generator; generate_dataset.py stays unchanged.
This is NOT a calibrated SEM electron-transport model. Each scene shares a material
profile and detector direction. Topographic surfaces drive intensity and visibility;
acquisition effects modify image intensity only. No experimental image pixels are used.
Reference threshold statistics are diagnostics, never instance ground truth.

particle_count_range and median_diameter_px_range describe the baseline view.
size_multiplier_range enlarges diameters while dividing count by multiplier squared;
density_multiplier_range independently controls the amount of deposited material.
Shape profiles are balanced in shuffled cycles within each split. Legacy configs
without these optional controls retain one granular profile and unit multipliers.

Counting convention: every nonzero visible ID, including border-cut particles, is
one object. Tiny or strongly occluded objects are flagged. counts.json also reports
non-border objects; neither count is a count of connected foreground components.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import islice
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import signal
import tempfile

import numpy as np
import PIL
from PIL import Image, ImageDraw
import scipy
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.special import ndtr, ndtri
from scipy.spatial import ConvexHull, cKDTree

import generate_dataset as common
import rod_domains
import stacked_rods

HERE = Path(__file__).resolve().parent
PROFILES = ('granular', 'rounded_grains', 'spheres', 'rough_spheres', 'rounded_cubes')
OPTIONAL_CONFIG = dict(scene_profiles=['granular'], size_multiplier_range=[1, 1],
                       density_multiplier_range=[1, 1], electron_count_range=[700, 5000],
                       read_noise_range=[0.5, 2], rod_domains={}, stacked_rods={})


def image_statistics(image):
    """Thresholded appearance descriptors only; cannot estimate true object count."""
    values = np.asarray(image, dtype=np.uint8)
    hist = np.bincount(values.ravel(), minlength=256).astype(float)
    weight = np.cumsum(hist)
    moment = np.cumsum(hist * np.arange(256))
    variance = (moment[-1] * weight - moment * weight[-1]) ** 2 / np.maximum(weight * (weight[-1] - weight), 1)
    threshold = int(np.argmax(variance))
    binary = values > threshold
    local = [part.mean() for row in np.array_split(binary, 8, axis=0) for part in np.array_split(row, 8, axis=1)]
    return dict(otsu_threshold=threshold, threshold_foreground_fraction=float(binary.mean()),
                threshold_grid_occupancy_cv=float(np.std(local) / max(np.mean(local), 1e-8)),
                intensity_percentiles=np.percentile(values, [5, 25, 50, 75, 95]).tolist())


def field(rng, height, width, scale):
    small = rng.normal(size=(max(2, math.ceil(height/scale)), max(2, math.ceil(width/scale)))).astype(np.float32)
    array = np.asarray(Image.fromarray(small).resize((width, height), Image.Resampling.BICUBIC))
    return (array - array.mean()) / max(array.std(), 1e-6)


def place_particles(rng, diameters, width, height, mode, config):
    """Variable-size exclusion plus a diffuse/clustered deposition mixture.

    Proposals live outside the view as well as inside: edge truncation is a crop,
    not a post-hoc command to move some objects to the boundary. No grid/spiral.
    """
    padding = float(max(diameters))
    parents = rng.uniform([-padding, -padding], [width+padding, height+padding], (int(rng.integers(10, 23)), 2))
    cluster_sigma = rng.uniform(1.5, 5, (len(parents), 2)) * np.median(diameters)
    density = field(rng, height, width, min(width, height)/5)
    density = np.clip(0.65 + density * (0.08 if mode == 'dispersed' else 0.24), 0.08, 1)
    direction = rng.uniform(0, 2*np.pi)
    centers = np.zeros((len(diameters), 2), dtype=float)
    placed = []
    for index in np.argsort(-diameters * rng.lognormal(0, 0.2, len(diameters))):
        radius = diameters[index] / 2
        for _ in range(1000):
            if mode != 'dispersed' and placed and rng.random() < config['attachment_probability']:
                parent = int(rng.choice(placed))
                angle = rng.uniform(0, 2*np.pi)
                step = (radius + diameters[parent]/2) * rng.uniform(0.88, 1.12)
                point = centers[parent] + step * np.array([np.cos(angle), np.sin(angle)])
            elif mode != 'dispersed' and rng.random() > (0.2 if mode == 'clustered' else config['diffuse_fraction']):
                parent = int(rng.integers(len(parents)))
                point = parents[parent] + rng.normal(size=2) * cluster_sigma[parent]
            else:
                point = rng.uniform([-radius, -radius], [width+radius, height+radius])
            if not (-radius <= point[0] < width+radius and -radius <= point[1] < height+radius):
                continue
            x, y = np.clip(point.astype(int), [0, 0], [width-1, height-1])
            probability = density[y, x]
            if mode == 'gradient':
                coordinate = ((point - [width/2, height/2]) / [width, height]) @ [np.cos(direction), np.sin(direction)]
                probability *= np.clip(0.65 + coordinate, 0.15, 1)
            if rng.random() > probability:
                continue
            if placed:
                distances = np.linalg.norm(centers[placed] - point, axis=1)
                threshold = config['minimum_center_separation_ratio'] * (diameters[placed]/2 + radius)
                if np.any(distances < threshold):
                    continue
            centers[index] = point
            placed.append(int(index))
            break
        else:
            raise ValueError('Spatial packing is too dense for the requested sizes and spacing')
    return centers


def crystal_height(rng, xx, yy, radius):
    """Top surface of a rotated, bevelled cube from its convex half-spaces."""
    vertices = np.array([np.roll([a, b, sign*rng.uniform(0.45, 0.85)], shift) for shift in range(3)
                         for a in (-1, 1) for b in (-1, 1) for sign in (-1, 1)])
    vertices *= rng.uniform(0.85, 1.15, 3)
    ax, ay, az = rng.uniform(-0.65, 0.65), rng.uniform(-0.65, 0.65), rng.uniform(0, 2*np.pi)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    vertices = vertices @ (rz @ ry @ rx).T
    vertices *= radius / np.linalg.norm(vertices[:, :2], axis=1).max()
    upper = np.full(xx.shape, np.inf)
    lower = np.full(xx.shape, -np.inf)
    inside = np.ones(xx.shape, dtype=bool)
    for nx, ny, nz, offset in ConvexHull(vertices).equations:
        plane = nx*xx + ny*yy + offset
        if nz > 1e-8:
            upper = np.minimum(upper, -plane/nz)
        elif nz < -1e-8:
            lower = np.maximum(lower, -plane/nz)
        else:
            inside &= plane <= 0
    mask = inside & (upper >= lower)
    height = np.where(mask, upper - vertices[:, 2].min(), 0)
    return mask, height


def grain(rng, diameter, profile):
    """One particle's silhouette and rough 2.5-D surface; not painted facets."""
    radius = diameter/2
    side = int(math.ceil(diameter*1.7)) + 12
    yy, xx = np.indices((side, side), dtype=float)
    xx -= (side-1)/2 + rng.uniform(-0.5, 0.5)
    yy -= (side-1)/2 + rng.uniform(-0.5, 0.5)
    angle = rng.uniform(0, 2*np.pi)
    x, y = xx*np.cos(angle) + yy*np.sin(angle), -xx*np.sin(angle) + yy*np.cos(angle)
    if profile == 'rounded_cubes':
        mask, height = crystal_height(rng, x, y, radius)
        roughness = rng.uniform(0.001, 0.004)
    else:
        irregularity, aspect_spread, roughness = {
            'spheres': (0.008, 0.035, rng.uniform(0.0003, 0.0015)),
            'rough_spheres': (0.025, 0.07, rng.uniform(0.006, 0.016)),
            'rounded_grains': (0.055, 0.19, rng.uniform(0.002, 0.008)),
            'granular': (0.09, 0.22, rng.uniform(0.015, 0.035)),
        }[profile]
        aspect = rng.lognormal(0, aspect_spread)
        x, y = x/np.sqrt(aspect), y*np.sqrt(aspect)
        theta = np.arctan2(y, x)
        contour = np.ones_like(theta)
        for harmonic in range(2, 9):
            contour += irregularity * rng.uniform(0.6, 1.2)/harmonic**0.8 * np.cos(harmonic*theta + rng.uniform(0, 2*np.pi))
        radial = np.hypot(x, y) / (radius*contour)
        mask = radial < 1
        height = radius * rng.uniform(0.65, 1.1) * np.sqrt(np.maximum(0, 1-radial**2))
    distance = distance_transform_edt(mask)
    taper = np.clip(distance / max(1, radius*0.15), 0, 1)
    for scale, weight in ((max(0.45, radius*0.012), 0.3),
                          (max(0.8, radius*0.05), 0.6), (max(1.5, radius*0.17), 0.5)):
        texture = gaussian_filter(rng.normal(size=height.shape), scale)
        texture /= max(texture.std(), 1e-6)
        height += radius*roughness*weight*texture*taper
    if profile == 'granular':
        for _ in range(int(rng.integers(4, 12))):
            cx, cy = rng.uniform(-radius*0.65, radius*0.65, 2)
            width = rng.uniform(0.08, 0.2)*radius
            height -= radius*rng.uniform(0.04, 0.14)*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*width**2))*taper
    height = np.maximum(0, gaussian_filter(height, 0.45)) * mask
    return mask, height


def surface_response(height, mask, imaging):
    """Empirical SE-like inclination, detector collection and edge response."""
    gy, gx = np.gradient(gaussian_filter(height, 0.55))
    norm = np.sqrt(1 + gx*gx + gy*gy)
    nx, ny, nz = -gx/norm, -gy/norm, 1/norm
    angle = imaging['detector_azimuth']
    collection = nx*np.cos(angle) + ny*np.sin(angle)
    distance = distance_transform_edt(mask)
    signal = (0.86 + imaging['inclination_gain']*(1-nz)**0.7
              + imaging['directional_gain']*collection
              + imaging['edge_gain']*np.exp(-distance/imaging['edge_width']))
    return np.maximum(signal, 0.2)


def acquire(rng, image, imaging):
    """Image-only probe blur, focus variation, shot/read noise and scan-line noise."""
    h, w = image.shape
    blur = imaging['blur_sigma']
    near = gaussian_filter(image, (blur*imaging['astigmatism'], blur/imaging['astigmatism']))
    far = gaussian_filter(near, imaging['focus_spread'])
    focus = np.clip(0.35 + 0.2*field(rng, h, w, min(h, w)/2), 0, 0.8)
    image = near*(1-focus) + far*focus
    image *= 1 + imaging['gain_variation']*field(rng, h, w, min(h, w)/2)
    electrons = imaging['electron_count']
    image = rng.poisson(np.clip(image, 0, 255)/255*electrons)/electrons*255
    image += rng.normal(0, imaging['read_noise'], image.shape)
    row_noise = gaussian_filter(rng.normal(size=h), 0.8)
    image += imaging['line_noise']*row_noise[:, None]
    return np.clip(image, 0, 255).astype(np.uint8)


def distribution_statistics(labels, centers, diameters, objects):
    ids = np.array([o['instance_id']-1 for o in objects], dtype=int)
    foreground = labels > 0
    local = [tile.mean() for row in np.array_split(foreground, 8, axis=0) for tile in np.array_split(row, 8, axis=1)]
    pairs = []
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:])):
        selected = (a > 0) & (b > 0) & (a != b)
        pairs.extend(zip(a[selected].tolist(), b[selected].tolist()))
    touching = {ident for pair in pairs for ident in pair}
    if len(ids) > 1:
        dist, neighbor = cKDTree(centers[ids]).query(centers[ids], k=2)
        normalized = dist[:, 1] / ((diameters[ids] + diameters[ids[neighbor[:, 1]]])/2)
        nn = np.percentile(normalized, [10, 50, 90]).tolist()
    else:
        nn = None
    return dict(foreground_fraction=float(foreground.mean()), grid_occupancy_cv=float(np.std(local)/max(np.mean(local), 1e-8)),
                nearest_neighbor_distance_over_sum_radii_p10_p50_p90=nn,
                touching_instance_fraction=len(touching)/max(len(objects), 1),
                border_instance_fraction=sum(o['touches_border'] for o in objects)/max(len(objects), 1),
                visible_equivalent_diameter_px_p10_p50_p90=np.percentile([np.sqrt(4*o['area_px']/np.pi) for o in objects], [10, 50, 90]).tolist())


def render(config, seed, mode, profile=None):
    config = {**OPTIONAL_CONFIG, **config}
    rng = np.random.default_rng(seed)
    h, w = config['height'], config['width']
    profile = profile or str(rng.choice(config['scene_profiles']))
    if profile in stacked_rods.PROFILES:
        return stacked_rods.render(config, seed, mode, profile)
    if profile in rod_domains.PROFILES:
        return rod_domains.render(config, seed, mode, profile)
    if profile not in PROFILES:
        raise ValueError(f'Unknown surface profile: {profile}')
    multiplier = float(np.exp(rng.uniform(*np.log(config['size_multiplier_range']))))
    multiplier = min(multiplier, min(h, w)*0.32/config['median_diameter_px_range'][1])
    density = rng.uniform(*config['density_multiplier_range'])
    base_count = rng.integers(config['particle_count_range'][0], config['particle_count_range'][1]+1)
    count = int(np.clip(round(base_count*density/multiplier**2), 1, 1500))
    median = rng.uniform(*config['median_diameter_px_range'])*multiplier
    sigma = rng.uniform(*config['diameter_log_sigma_range'])
    if profile in ('spheres', 'rough_spheres', 'rounded_cubes'):
        sigma *= rng.uniform(0.35, 0.65)
    limits = np.array(config['diameter_px_limits'], dtype=float)*multiplier
    limits[1] = min(limits[1], min(h, w)*0.46)
    cdf = ndtr((np.log(limits)-np.log(median))/sigma)
    if cdf[1]-cdf[0] < 1e-12:
        raise ValueError('Particle size distribution has negligible probability inside the size limits')
    quantiles = rng.uniform(cdf[0], cdf[1], count)
    diameters = np.exp(np.log(median) + sigma*ndtri(np.clip(quantiles, 1e-15, 1-1e-15)))
    centers = place_particles(rng, diameters, w, h, mode, config)
    background = rng.uniform(*config['background_level_range'])
    particle_level = max(rng.uniform(*config['particle_level_range']), background+55)
    imaging = dict(detector_azimuth=float(rng.uniform(-np.pi, np.pi)),
                   inclination_gain=float(rng.uniform(0.18, 0.55)),
                   directional_gain=float(rng.uniform(0.08, 0.24)),
                   edge_gain=float(rng.uniform(0.025, 0.1)), edge_width=float(rng.uniform(0.7, 1.4)),
                   blur_sigma=float(rng.uniform(*config['blur_sigma_range'])),
                   astigmatism=float(rng.uniform(0.85, 1.2)), focus_spread=float(rng.uniform(0.2, 1.2)),
                   electron_count=float(np.exp(rng.uniform(*np.log(config['electron_count_range'])))),
                   read_noise=float(rng.uniform(*config['read_noise_range'])),
                   line_noise=float(rng.uniform(0.1, 1.4)), gain_variation=float(rng.uniform(0.01, 0.045)),
                   particle_level_log_sigma=float(rng.uniform(0.03, 0.1)),
                   background_level=float(background), particle_level=float(particle_level))
    image = background + rng.uniform(1, 4)*field(rng, h, w, 65) + rng.normal(0, 0.7, (h, w))
    labels = np.zeros((h, w), dtype=np.uint16)
    height = np.zeros((h, w))
    unoccluded_area = np.zeros(count, dtype=int)
    for index in rng.permutation(count):
        mask, surface = grain(rng, diameters[index], profile)
        signal = surface_response(surface, mask, imaging)
        surface += mask * diameters[index]*0.02
        x0, y0 = np.rint(centers[index] - np.array(mask.shape[::-1])/2).astype(int)
        x1, y1 = x0 + mask.shape[1], y0 + mask.shape[0]
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if xb <= xa or yb <= ya:
            continue
        crop = mask[ya-y0:yb-y0, xa-x0:xb-x0]
        surface = surface[ya-y0:yb-y0, xa-x0:xb-x0]
        signal = signal[ya-y0:yb-y0, xa-x0:xb-x0]
        unoccluded_area[index] = crop.sum()
        visible = crop & (surface > height[ya:yb, xa:xb])
        level = particle_level * rng.lognormal(0, imaging['particle_level_log_sigma'])
        patch = image[ya:yb, xa:xb]
        patch[visible] = level * signal[visible]
        labels[ya:yb, xa:xb][visible] = index + 1
        height[ya:yb, xa:xb][visible] = surface[visible]
    # Nearby high surfaces weakly suppress the signal from recesses and the support.
    recess = np.clip((gaussian_filter(height, 1.5)-height)/median, 0, 0.3)
    image = acquire(rng, image - 60*recess, imaging)
    objects = []
    for ident in np.unique(labels):
        if not ident:
            continue
        yy, xx = np.nonzero(labels == ident)
        fraction = len(xx)/max(int(unoccluded_area[ident-1]), 1)
        objects.append(dict(instance_id=int(ident), area_px=len(xx),
                            bbox_xyxy=[int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1],
                            center_xy=centers[ident-1].tolist(), nominal_diameter_px=float(diameters[ident-1]),
                            surface_profile=profile,
                            visible_fraction_of_in_frame_projection=fraction,
                            touches_border=bool(xx.min()==0 or yy.min()==0 or xx.max()==w-1 or yy.max()==h-1),
                            ambiguous=bool(len(xx)<9 or fraction<0.2)))
    if not objects:
        raise ValueError('No visible particles')
    stats = distribution_statistics(labels, centers, diameters, objects)
    low, high = config['foreground_fraction_range']
    if not low <= stats['foreground_fraction'] <= high:
        raise ValueError(f"Foreground coverage outside [{low}, {high}]: {stats['foreground_fraction']:.3f}")
    counts = dict(generated=count, visible_including_border=len(objects),
                  visible_excluding_border=sum(not o['touches_border'] for o in objects),
                  ambiguous_visible=sum(o['ambiguous'] for o in objects))
    return image, labels, objects, dict(counts=counts, distribution=stats, appearance=image_statistics(image),
                                      sampled=dict(surface_profile=profile, size_multiplier=multiplier,
                                                   density_multiplier=float(density), base_particle_count=int(base_count),
                                                   median_diameter_px=median, diameter_log_sigma=sigma,
                                                   diameter_limits_px=limits.tolist(), imaging=imaging))


def validate(c):
    expected = json.loads((HERE/'reference_config.json').read_text())
    required = set(expected) - set(OPTIONAL_CONFIG)
    if not required <= set(c) or set(c) - (set(expected) | set(OPTIONAL_CONFIG)):
        raise ValueError('Configuration keys differ from reference_config.json')
    c = {**OPTIONAL_CONFIG, **c}
    for key in ('num_images', 'seed', 'width', 'height', 'max_attempts'):
        if type(c[key]) is not int or c[key] < 0:
            raise ValueError(f'Invalid {key}')
    if c['num_images'] < 3 or not 1 <= c['max_attempts'] <= 30 or not all(128 <= c[k] <= 2048 for k in ('width', 'height')):
        raise ValueError('Invalid size, number of images, or attempts')
    for key, bounds in [('particle_count_range', (1, 1500)), ('median_diameter_px_range', (3, 500)),
                        ('diameter_log_sigma_range', (0.01, 1)), ('diameter_px_limits', (3, 500)),
                        ('foreground_fraction_range', (0, 1)), ('background_level_range', (0, 255)),
                        ('particle_level_range', (1, 255)), ('blur_sigma_range', (0, 4)),
                        ('size_multiplier_range', (0.25, 10)), ('density_multiplier_range', (0.05, 1.2)),
                        ('electron_count_range', (50, 100000)), ('read_noise_range', (0, 10))]:
        a = c[key]
        if len(a)!=2 or not all(np.isfinite(x) for x in a) or not bounds[0] <= a[0] <= a[1] <= bounds[1]:
            raise ValueError(f'Invalid {key}')
    if any(type(n) is not int for n in c['particle_count_range']):
        raise ValueError('Particle counts must be integers')
    if c['diameter_px_limits'][1] > min(c['width'], c['height'])/2:
        raise ValueError('Maximum diameter must be <= half the field width/height')
    for key in ('diffuse_fraction', 'attachment_probability', 'minimum_center_separation_ratio'):
        if not 0 <= c[key] <= 1:
            raise ValueError(f'Invalid {key}')
    if not c['distribution_modes'] or set(c['distribution_modes']) - {'hybrid', 'dispersed', 'clustered', 'gradient'}:
        raise ValueError('Unknown distribution mode')
    if not c['scene_profiles'] or set(c['scene_profiles']) - set(PROFILES + rod_domains.PROFILES + stacked_rods.PROFILES):
        raise ValueError('Unknown surface profile')
    rod_domains.validate(c['rod_domains'])
    stacked_rods.validate(c['stacked_rods'])
    if len(c['split_ratios'])!=3 or not all(np.isfinite(x) and x>0 for x in c['split_ratios']) or not np.isclose(sum(c['split_ratios']), 1):
        raise ValueError('Split ratios must be positive and sum to 1')


def generate_scene(c, scene, output, fingerprint):
    mode = scene['morphology']
    target = output/'samples'/scene['split']/scene['scene_id']
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        record = json.loads((target/'generation.json').read_text())
        if record['fingerprint'] != fingerprint:
            raise ValueError('Mismatched sample')
        for name, sha in record['files_sha256'].items():
            if common.digest(target/name)!=sha:
                raise ValueError(f'Corrupted file: {target/name}')
        entry = record['manifest_entry']
    else:
        failures=[]
        for attempt in range(c['max_attempts']):
            seed = common.stable_seed(c['seed'], scene['scene_id'], attempt, 'reference')
            try:
                image, labels, objects, stats = render(c, seed, mode, profile=scene['difficulty'])
                break
            except ValueError as exc:
                failures.append(str(exc))
        else:
            raise RuntimeError(f"{scene['scene_id']}: {failures}")
        with tempfile.TemporaryDirectory(prefix='.scene-', dir=target.parent) as temporary:
            ready = Path(temporary)/'ready'
            ready.mkdir()
            binary = (labels>0).astype(np.uint8)
            boundary = np.zeros_like(binary)
            boundary[:, 1:] |= ((labels[:, 1:]!=labels[:, :-1]) & (labels[:, 1:]>0))
            boundary[:, :-1] |= ((labels[:, 1:]!=labels[:, :-1]) & (labels[:, :-1]>0))
            boundary[1:] |= ((labels[1:]!=labels[:-1]) & (labels[1:]>0))
            boundary[:-1] |= ((labels[1:]!=labels[:-1]) & (labels[:-1]>0))
            for name, array in [('image', image), ('semantic', binary), ('instances', labels), ('boundaries', boundary)]:
                Image.fromarray(array).save(ready/f'{name}.png')
            common.write_json(ready/'annotations.json', objects)
            common.write_json(ready/'counts.json', stats['counts'])
            rng = np.random.default_rng(seed)
            palette = rng.integers(45, 245, (int(labels.max())+1, 3), dtype=np.uint8)
            palette[0]=0
            preview = Image.new('RGB', (3*c['width'], c['height']+24), '#181818')
            for i, (array, title) in enumerate([(image, 'Synthetic image'), (palette[labels], 'Instance IDs'), (binary*255, 'Foreground')]):
                preview.paste(Image.fromarray(array).convert('RGB'), (i*c['width'], 24))
                ImageDraw.Draw(preview).text((i*c['width']+5, 5), title, fill='white')
            preview.save(ready/'preview.png')
            relative = target.relative_to(output).as_posix()
            entry=dict(scene_id=scene['scene_id'], split=scene['split'], distribution_mode=mode, seed=seed,
                       directory=relative, image=f'{relative}/image.png', instances=f'{relative}/instances.png',
                       semantic=f'{relative}/semantic.png', boundaries=f'{relative}/boundaries.png',
                       annotations=f'{relative}/annotations.json', counts_file=f'{relative}/counts.json', **stats)
            common.write_json(ready/'generation.json', dict(fingerprint=fingerprint, manifest_entry=entry,
                              rejected_attempts=failures, attempt=attempt,
                              files_sha256={p.name: common.digest(p) for p in sorted(ready.iterdir())}))
            ready.rename(target)
    return entry


def initialize_worker():
    # The parent handles Ctrl-C and drains running scenes before releasing its lock.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def scene_entries(c, scenes, output, fingerprint, workers):
    if workers == 1:
        for scene in scenes:
            yield generate_scene(c, scene, output, fingerprint)
        return
    workers = min(workers, len(scenes))
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                               initializer=initialize_worker)
    pending = deque()
    remaining = iter(scenes)
    try:
        # Keep only a small queue, and consume in scene order for stable manifests.
        for scene in islice(remaining, 2*workers):
            pending.append(pool.submit(generate_scene, c, scene, output, fingerprint))
        while pending:
            yield pending.popleft().result()
            scene = next(remaining, None)
            if scene is not None:
                pending.append(pool.submit(generate_scene, c, scene, output, fingerprint))
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def run(c, output, reference=None, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    validate(c)
    c = {**OPTIONAL_CONFIG, **c}
    schedule_config = dict(c, morphology_modes=c['distribution_modes'], difficulties=c['scene_profiles'])
    scenes = list(common.schedule(schedule_config))
    contract = dict(schema_version=2, kind='empirical_SEM_surface_appearance_not_electron_transport_simulation', config=c,
                    source_sha256={Path(p).name: common.digest(p) for p in
                                   (__file__, common.__file__, rod_domains.__file__, stacked_rods.__file__)},
                    python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__, scipy=scipy.__version__,
                    semantic_values={'background':0, 'particle':1},
                    count_policy='nonzero visible IDs, including border fragments; ambiguous objects flagged',
                    geometry='upper surface of procedural particles; visibility resolved by height buffer',
                    limitations='empirical appearance only; interpenetrating projected surfaces are not a mechanical deposition simulation',
                    physical_calibration=None)
    if reference:
        ref = np.array(Image.open(reference).convert('L'))
        if min(ref.shape)<32:
            raise ValueError('Reference image is too small')
        contract['reference'] = dict(sha256=common.digest(reference), border_crop_px=6,
                                     statistics=image_statistics(ref[6:-6, 6:-6]),
                                     note='Single unlabelled reference: no measured particle count or fitted instance distribution.')
    fingerprint = common.hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        destination = output/'dataset.json'
        if destination.exists():
            if json.loads(destination.read_text()) != contract:
                raise ValueError('Different dataset config or code; use a new output directory')
        elif any(p.name!='.lock' for p in output.iterdir()):
            raise ValueError('Output directory is not empty')
        else:
            common.write_json(destination, contract)
        entries = []
        with closing(scene_entries(c, scenes, output, fingerprint, workers)) as generated:
            for entry in generated:
                entries.append(entry)
                print(f"{len(entries)}/{len(scenes)} {entry['scene_id']} {entry['distribution_mode']}: {entry['counts']['visible_including_border']} particles", flush=True)
        for split in common.SPLITS:
            temporary=output/f'.{split}.jsonl.tmp'
            temporary.write_text(''.join(json.dumps(e, sort_keys=True)+'\n' for e in entries if e['split']==split))
            temporary.replace(output/f'{split}.jsonl')
        common.write_json(output/'summary.json', dict(complete=True, images=len(entries), fingerprint=fingerprint,
                          visible_instances=sum(e['counts']['visible_including_border'] for e in entries),
                          split_counts={s:sum(e['split']==s for e in entries) for s in common.SPLITS},
                          mean_foreground_fraction=float(np.mean([e['distribution']['foreground_fraction'] for e in entries])),
                          mean_threshold_foreground_fraction=float(np.mean([e['appearance']['threshold_foreground_fraction'] for e in entries]))))
    return entries


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'reference_config.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Unlabelled appearance reference; only aggregate image statistics are used')
    parser.add_argument('--num-images', type=int)
    parser.add_argument('--workers', type=int, default=1, help='Number of CPU processes generating independent scenes')
    parser.add_argument('--export-cyto3', action='store_true', help='Export standard Cellpose image/mask pairs after generation')
    parser.add_argument('--cyto3-quality', choices=['strict', 'all'], default='strict',
                        help='strict screens whole scenes; all retains flagged instances without changing their footprints')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    if args.num_images is not None:
        config['num_images']=args.num_images
    # Spawned processes inherit these limits before importing NumPy/SciPy.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    def stop(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    print(f'CPU generation workers: {min(args.workers, config["num_images"])}', flush=True)
    run(config, args.output, args.reference, workers=args.workers)
    if args.export_cyto3:
        from export_cyto3_dataset import run as export_cyto3
        export_cyto3(args.output, quality=args.cyto3_quality)
