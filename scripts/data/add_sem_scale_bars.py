#!/usr/bin/env python3
"""Export SEM-style figures with synthetic calibration, keeping training pairs intact."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import generate_dataset as common


def calibration(seed, scene_id, width, pixel_size):
    rng = np.random.default_rng(common.stable_seed(seed, scene_id, 'scale_bar'))
    if pixel_size == 'random':
        # Truncated log-normal sampling avoids accumulating probability at the limits.
        while True:
            nm_per_px = float(rng.lognormal(np.log(2), 0.45))
            if 0.5 <= nm_per_px <= 5:
                break
    else:
        nm_per_px = float(pixel_size)
        if not math.isfinite(nm_per_px) or nm_per_px <= 0:
            raise ValueError('Pixel size must be random or a finite positive number')
    target = width * 0.22 * nm_per_px
    exponent = math.floor(math.log10(target))
    choices = [factor * 10.0**power for power in range(exponent-1, exponent+2) for factor in (1, 2, 5)]
    length_nm = min(choices, key=lambda x: abs(math.log(x/target)))
    length_px = length_nm / nm_per_px
    return dict(nm_per_pixel=nm_per_px, field_width_nm=width*nm_per_px,
                scale_bar_nm=length_nm, scale_bar_pixels=length_px,
                scale_bar_label=f'{length_nm/1000:g} μm' if length_nm >= 1000 else f'{length_nm:g} nm',
                calibration_origin='synthetic_assumption_not_measured',
                note='Particle lengths in pixels multiply by nm_per_pixel; no instrument calibration is inferred.')


def figure(image, scale):
    # Supersampling lets the bar represent a fractional pixel length accurately.
    width, height = image.size
    factor = 8
    footer = Image.new('L', (width*factor, 56*factor), 16)
    draw = ImageDraw.Draw(footer)
    font = ImageFont.load_default(size=14*factor)
    right = (width-24)*factor
    left = round(right-scale['scale_bar_pixels']*factor)
    draw.rectangle((left, 33*factor, right-1, 37*factor-1), fill=245)
    draw.text(((left+right)/2, 8*factor), scale['scale_bar_label'], font=font, fill=245, anchor='mt')
    draw.text((18*factor, 20*factor), 'Synthetic SEM', font=font, fill=180)
    output = Image.new('L', (width, height+56))
    output.paste(image, (0, 0))
    output.paste(footer.resize((width, 56), Image.Resampling.LANCZOS), (0, height))
    scale['rasterized_bar_pixels'] = (right-left)/factor
    return output


def run(output, seed, pixel_size):
    output = Path(output).resolve()
    summary = json.loads((output/'summary.json').read_text())
    if not summary['complete']:
        raise ValueError('Finish the paired dataset before exporting scale bars')
    contract = dict(version=1, dataset_fingerprint=summary['fingerprint'], seed=seed,
                    pixel_size_nm=pixel_size, source_sha256=common.digest(__file__),
                    random_distribution=dict(kind='truncated_lognormal', median_nm_per_px=2,
                                             log_sigma=0.45, limits_nm_per_px=[0.5, 5]),
                    footer_height_px=56, training_images='image.png (no footer)',
                    figure_images='image_with_scale.png (56-pixel footer)',
                    calibration_origin='synthetic_assumption_not_measured')
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    with (output/'.scale.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output/'scale_contract.json'
        if path.exists() and json.loads(path.read_text()) != contract:
            raise ValueError('Different scale settings/code; use a new output directory')
        if not path.exists():
            common.write_json(path, contract)
        count = 0
        for split in common.SPLITS:
            manifest = output/f'.{split}_with_scale.jsonl.tmp'
            with manifest.open('w') as writer, (output/f'{split}.jsonl').open() as reader:
                for line in reader:
                    entry = json.loads(line)
                    folder = output/entry['directory']
                    destination = folder/'image_with_scale.png'
                    metadata = folder/'scale_bar.json'
                    if metadata.exists():
                        scale = json.loads(metadata.read_text())
                        if scale['fingerprint'] != fingerprint or common.digest(destination) != scale['figure_sha256']:
                            raise ValueError(f'Scale figure mismatch or corruption: {destination}')
                        if common.digest(folder/'image.png') != scale['source_image_sha256']:
                            raise ValueError(f'Source image changed: {folder}')
                    else:
                        with Image.open(folder/'image.png') as image:
                            scale = calibration(seed, entry['scene_id'], image.width, pixel_size)
                            canvas = figure(image, scale)
                            scale.update(training_image_size=list(image.size), figure_size=list(canvas.size))
                        with tempfile.TemporaryDirectory(prefix='.scale-', dir=folder) as temporary:
                            ready = Path(temporary)
                            canvas.save(ready/'figure.png')
                            scale.update(fingerprint=fingerprint, figure_sha256=common.digest(ready/'figure.png'),
                                         source_image_sha256=common.digest(folder/'image.png'))
                            common.write_json(ready/'scale.json', scale)
                            (ready/'figure.png').replace(destination)
                            (ready/'scale.json').replace(metadata)
                    entry.update(figure=f"{entry['directory']}/image_with_scale.png",
                                 scale_metadata=f"{entry['directory']}/scale_bar.json",
                                 nm_per_pixel=scale['nm_per_pixel'])
                    writer.write(json.dumps(entry, sort_keys=True)+'\n')
                    count += 1
                    if count % 100 == 0 or count == summary['images']:
                        print(f'Scale figures: {count}/{summary["images"]}', flush=True)
            manifest.replace(output/f'{split}_with_scale.jsonl')
        if count != summary['images']:
            raise ValueError('Manifest count differs from dataset summary')
        common.write_json(output/'sem_export_summary.json', dict(complete=True, images=count,
                          scale_fingerprint=fingerprint, dataset_fingerprint=summary['fingerprint']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261113)
    parser.add_argument('--pixel-size-nm', default='random')
    args = parser.parse_args()
    # Validate settings before writing any output, including on resume.
    calibration(args.seed, 'validation', 640, args.pixel_size_nm)
    run(args.output, args.seed, args.pixel_size_nm)
