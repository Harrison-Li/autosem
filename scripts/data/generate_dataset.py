#!/usr/bin/env python3
"""Generate paired SEM training images and semantic/instance reference masks.

Run with the optional generator dependencies installed.
This CLI imports a private copy of the supplied procedural renderer, disables its
instrument annotations, and exports the scanned (not ideal) reference labels.
No web service, GPU, learned pseudo-labels, or model training is involved.

Each scene directory contains:
  image.png                 uint8 grayscale, H x W
  semantic.png              uint8 {0,1}; particle foreground = 1
  instances.png             uint16; background = 0, separate particle IDs
  morphology.png            uint8 {0..7}; shape classes, NOT material chemistry
  contaminants.png          uint16; separate nuisance objects, may overlap particles
  annotations.json          areas, boxes, classes, boundary/small-fragment flags
  generation.json           exact renderer kwargs + source metadata + checksums
  preview.png               image | colored instances | binary mask; not training data

Masks describe visible particle projections under the renderer's depth ordering.
Blur/charging halos are not foreground. Contaminants are excluded from the particle
target, but attached contamination does not erase the underlying particle footprint.
Fully hidden particles have no instance in the reference mask. Tiny visible pieces
are retained and flagged, not silently converted to background.

Splits are independent scenes. Any future crops/augmentations must inherit the
parent split. Synthetic validation measures simulator performance, not real-SEM
generalization; use an independently annotated real dataset for final evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import PIL
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "generate_tetra_sem.py"
SPLITS = ("train", "val", "test")
_RENDERER = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def stable_seed(master, *parts):
    raw = json.dumps([master, *parts]).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def renderer():
    global _RENDERER
    if _RENDERER is None:
        spec = importlib.util.spec_from_file_location("sem_training_renderer", SOURCE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses needs the registered module
        spec.loader.exec_module(module)
        # Private module only: the web app and supplied source file are untouched.
        module.add_instrument_footer = lambda *args, **kwargs: None
        _RENDERER = module
    return _RENDERER


def validate_config(c):
    defaults = json.loads((HERE / "dataset_config.json").read_text())
    if set(c) != set(defaults):
        raise ValueError(f"Config keys must match dataset_config.json: {set(c) ^ set(defaults)}")
    for key in ("num_images", "seed", "width", "height", "max_attempts", "minimum_visible_instances"):
        if type(c[key]) is not int or c[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if c['num_images'] < 3 or not 1 <= c['max_attempts'] <= 100:
        raise ValueError("Need >=3 images and 1..100 attempts")
    if not all(128 <= c[k] <= 2048 for k in ('width', 'height')):
        raise ValueError("Image dimensions must be 128..2048")
    for key in ('scale_um_range', 'nominal_size_px_range', 'particle_count_range'):
        pair = c[key]
        if len(pair) != 2 or not all(math.isfinite(x) and x > 0 for x in pair) or pair[0] > pair[1]:
            raise ValueError(f"Invalid {key}")
    lo, hi = c['particle_count_range']
    if type(lo) is not int or type(hi) is not int or hi > 1500:
        raise ValueError("Particle count bounds must be integers in 1..1500")
    if not 1 <= c['minimum_visible_instances'] <= hi:
        raise ValueError("Invalid minimum_visible_instances")
    lo, hi = c['scale_um_range']
    if lo < 0.05 or hi > 1000:
        raise ValueError("Scale range must lie within 0.05..1000 um")
    if c['nominal_size_px_range'][1] > min(c['width'], c['height']) / 2:
        raise ValueError("Nominal size upper bound must be <= half the shorter image dimension")
    ratios = c['split_ratios']
    if len(ratios) != 3 or not all(math.isfinite(x) and x > 0 for x in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("Three positive split ratios must sum to 1")
    if not 0 <= c['minimum_foreground_fraction'] < c['maximum_foreground_fraction'] <= 1:
        raise ValueError("Invalid foreground fraction bounds")
    if not c['morphology_modes'] or set(c['morphology_modes']) - set((*renderer().MORPHOLOGIES, 'mixed')):
        raise ValueError("Unknown or empty morphology_modes")
    if not c['difficulties'] or set(c['difficulties']) - {'easy', 'medium', 'hard'}:
        raise ValueError("Unknown or empty difficulties")


def schedule(c):
    # Largest remainder allocation; reject tiny configurations with empty splits.
    exact = np.asarray(c['split_ratios']) * c['num_images']
    counts = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - counts), kind='stable')[:c['num_images'] - counts.sum()]:
        counts[i] += 1
    if min(counts) == 0:
        raise ValueError("Too few images for the requested split ratios")
    for split, n in zip(SPLITS, counts):
        rng = np.random.default_rng(stable_seed(c['seed'], split, 'schedule'))
        columns = {}
        for key in ('morphology_modes', 'difficulties'):
            # Shuffle each complete cycle independently to avoid shape/difficulty coupling.
            values = []
            while len(values) < n:
                values.extend(rng.permutation(c[key]).tolist())
            columns[key] = values[:n]
        for index in range(n):
            yield dict(split=split, scene_id=f'{split}_{index:06d}',
                       morphology=columns['morphology_modes'][index],
                       difficulty=columns['difficulties'][index])


def sample_parameters(c, scene, attempt):
    seed = stable_seed(c['seed'], scene['scene_id'], attempt, 'render')
    rng = np.random.default_rng(stable_seed(c['seed'], scene['scene_id'], attempt, 'params'))
    r = renderer()
    difficulty = scene['difficulty']
    # Match the renderer's first RNG draw so nm/px and requested pixel sizes agree.
    scale_fraction = np.random.default_rng(seed).uniform(0.18, 0.30)
    scale = float(np.exp(rng.uniform(*np.log(c['scale_um_range']))))
    nm_per_px = scale * 1000 / (c['width'] * scale_fraction)
    size = float(np.exp(rng.uniform(*np.log(c['nominal_size_px_range']))))
    spread = float(rng.uniform(0.12, 0.35))
    noise, clarity, coverage, charge = {
        'easy': ((0.1, 0.4), (0.85, 1), (0, 0.002), (0, 0.08)),
        'medium': ((0.4, 1), (0.6, 0.9), (0, 0.01), (0.05, 0.25)),
        'hard': ((0.9, 1.7), (0.4, 0.75), (0.005, 0.025), (0.15, 0.5)),
    }[difficulty]
    arrangements = ('uniform_random', 'hexagonal_domains') if difficulty == 'easy' else r.ARRANGEMENTS
    count_lo, count_hi = c['particle_count_range']
    shape = {name: float(rng.uniform(lo, hi)) for name, (lo, hi) in r.SHAPE_PARAMETER_LIMITS.items()}
    return dict(
        sample_index=0, seed=seed, width=c['width'], content_height=c['height'],
        footer_height=0, min_particles=count_lo, max_particles=count_hi, save_preview=False,
        minimum_size_nm=size * (1 - spread) * nm_per_px,
        maximum_size_nm=size * (1 + spread) * nm_per_px,
        fixed_size_consistency=float(rng.uniform(0.25, 0.95)),
        fixed_arrangement_order=float(rng.uniform(0.2, 0.95)),
        requested_instrument_profile=str(rng.choice(list(r.INSTRUMENT_PROFILES))),
        fixed_scale_um=scale, manual_particle_count=int(rng.integers(count_lo, count_hi + 1)),
        noise_strength=float(rng.uniform(*noise)), contamination_coverage=float(rng.uniform(*coverage)),
        contaminant_minimum_size_nm=1.5 * nm_per_px,
        contaminant_maximum_size_nm=min(8, size * 0.25) * nm_per_px,
        contaminant_attachment_fraction=float(rng.uniform(0, 0.4)),
        contaminant_agglomeration=float(rng.uniform(0, 0.4)),
        contaminant_contrast=float(rng.uniform(-0.7, 0.8)),
        requested_arrangement=str(rng.choice(arrangements)), requested_morphology=scene['morphology'],
        morphology_weights=dict(zip(r.MORPHOLOGIES, rng.dirichlet(np.ones(7) * 2).tolist())),
        rod_aspect_ratio=shape['rod_aspect_ratio'], shape_parameters=shape,
        image_clarity=float(rng.uniform(*clarity)), surface_roughness=float(rng.uniform(0, 0.6)),
        requested_detector_mode=str(rng.choice(('se', 'bse', 'se_bse'))),
        fixed_accelerating_voltage_kv=float(rng.choice((0.5, 1, 2, 5, 10, 15))),
        charging_effect=float(rng.uniform(*charge)),
    )


def annotations(labels, morphology, metadata):
    records = {p['instance_id']: p for p in metadata['particles']}
    result = []
    for ident in np.unique(labels):
        if ident == 0:
            continue
        y, x = np.nonzero(labels == ident)
        classes = np.unique(morphology[y, x])
        if len(classes) != 1 or classes[0] == 0:
            raise ValueError('Inconsistent instance-to-class mapping')
        record = records[int(ident)]
        if len(x) != record['visible_area_px2']:
            raise ValueError('Reference area does not match exported mask')
        result.append(dict(instance_id=int(ident), class_id=int(classes[0]),
                           morphology=record['morphology'], area_px=len(x),
                           bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
                           touches_border=bool(x.min() == 0 or y.min() == 0 or x.max() == labels.shape[1]-1 or y.max() == labels.shape[0]-1),
                           small_fragment=bool(len(x) < 9)))
    return result


def generate_scene(output, c, scene, fingerprint):
    target = output / 'samples' / scene['split'] / scene['scene_id']
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        record = json.loads((target / 'generation.json').read_text())
        if record['dataset_fingerprint'] != fingerprint or record['scene'] != scene:
            raise ValueError(f'Cannot resume mismatched sample: {target}')
        for name, expected in record['files_sha256'].items():
            if digest(target / name) != expected:
                raise ValueError(f'Corrupted sample: {target / name}')
        return record['manifest_entry']
    rejected = []
    for attempt in range(c['max_attempts']):
        kwargs = sample_parameters(c, scene, attempt)
        with tempfile.TemporaryDirectory(prefix='.scene-', dir=target.parent) as temp:
            staging = Path(temp)
            raw = staging / 'raw'
            raw.mkdir()
            metadata = renderer().generate_sample(output_dir=raw, **kwargs)
            prefix = raw / 'tetra_00000'
            image = np.array(Image.open(raw / 'images/tetra_00000_image.png'))
            labels = np.array(Image.open(str(prefix) + '_instances.png'), dtype=np.uint16)
            morphology = np.array(Image.open(str(prefix) + '_morphology.png'), dtype=np.uint8)
            contaminants = np.array(Image.open(str(prefix) + '_contaminants.png'), dtype=np.uint16)
            if any(a.shape != (c['height'], c['width']) for a in (image, labels, morphology, contaminants)):
                raise ValueError('Image/mask dimensions differ')
            semantic = (labels > 0).astype(np.uint8)
            if not np.array_equal(morphology > 0, semantic > 0):
                raise ValueError('Shape and instance foreground differ')
            objects = annotations(labels, morphology, metadata)
            fraction = float(semantic.mean())
            if len(objects) < c['minimum_visible_instances'] or not c['minimum_foreground_fraction'] <= fraction <= c['maximum_foreground_fraction'] or image.std() < 1:
                rejected.append(dict(seed=kwargs['seed'], visible=len(objects), foreground_fraction=fraction))
                continue
            ready = staging / 'ready'
            ready.mkdir()
            for name, arr in [('image', image), ('semantic', semantic), ('instances', labels),
                              ('morphology', morphology), ('contaminants', contaminants)]:
                Image.fromarray(arr).save(ready / f'{name}.png')
            write_json(ready / 'annotations.json', objects)
            colors = renderer().colorize_instances(labels, kwargs['seed'])
            panel = Image.new('RGB', (c['width'] * 3, c['height'] + 24), '#161616')
            for index, (arr, title) in enumerate([(image, 'SEM image'), (colors, 'Instance IDs (colored)'), (semantic * 255, 'Particle foreground')]):
                panel.paste(Image.fromarray(arr).convert('RGB'), (index * c['width'], 24))
                ImageDraw.Draw(panel).text((index * c['width'] + 5, 5), title, fill='white')
            panel.save(ready / 'preview.png')
            relative = target.relative_to(output).as_posix()
            entry = dict(**scene, seed=kwargs['seed'], directory=relative,
                         image=f'{relative}/image.png', semantic=f'{relative}/semantic.png',
                         instances=f'{relative}/instances.png', morphology_mask=f'{relative}/morphology.png',
                         annotations=f'{relative}/annotations.json', visible_instances=len(objects),
                         foreground_fraction=fraction, pixel_size_nm=metadata['image']['pixel_size_um'] * 1000)
            write_json(ready / 'generation.json', dict(
                dataset_fingerprint=fingerprint, scene=scene, attempt=attempt, rejected_attempts=rejected,
                renderer_parameters=kwargs, renderer_metadata=metadata,
                renderer_paths_note='Paths inside renderer_metadata refer to temporary diagnostics, not exported training files.',
                instrument_annotations=False, manifest_entry=entry,
                files_sha256={p.name: digest(p) for p in sorted(ready.iterdir())}))
            ready.rename(target)  # expose only complete image/mask pairs
            return entry
    raise RuntimeError(f"Quality checks failed for {scene['scene_id']}: {rejected}")


def run(config, output):
    validate_config(config)
    contract = dict(schema_version=1, config=config, source_sha256=digest(SOURCE),
                    script_sha256=digest(__file__), python=platform.python_version(),
                    numpy=np.__version__, pillow=PIL.__version__,
                    morphology_class_ids={name: i + 1 for i, name in enumerate(renderer().MORPHOLOGIES)},
                    semantic_values={'background': 0, 'particle': 1}, instance_background=0,
                    instrument_annotations=False)
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive process lock avoids concurrent writers to the same dataset.
    import fcntl
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = output / 'dataset.json'
        if config_path.exists():
            if json.loads(config_path.read_text()) != contract:
                raise ValueError('Existing dataset has a different config, source, or environment; use a new output directory')
        else:
            if any(p.name != '.lock' for p in output.iterdir()):
                raise ValueError('Output directory is not an empty or recognized dataset')
            write_json(config_path, contract)
        entries = []
        for scene in schedule(config):
            entries.append(generate_scene(output, config, scene, fingerprint))
            print(f"{len(entries)}/{config['num_images']} {scene['scene_id']}", flush=True)
        seeds = [e['seed'] for e in entries]
        if len(set(seeds)) != len(seeds):
            raise ValueError('Seed collision across scenes')
        for split in SPLITS:
            temporary = output / f'.{split}.jsonl.tmp'
            temporary.write_text(''.join(json.dumps(e, sort_keys=True) + '\n' for e in entries if e['split'] == split))
            temporary.replace(output / f'{split}.jsonl')
        write_json(output / 'summary.json', dict(
            complete=True, fingerprint=fingerprint, images=len(entries),
            split_counts={s: sum(e['split'] == s for e in entries) for s in SPLITS},
            visible_instances=sum(e['visible_instances'] for e in entries),
            note='Synthetic QA only. Use real annotated images to evaluate deployment accuracy.'))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=HERE / 'dataset_config.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-images', type=int, help='Override config size; use a new output directory when changing it')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for name in ('num_images', 'seed'):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    run(config, args.output)


if __name__ == '__main__':
    main()
