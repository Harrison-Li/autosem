#!/usr/bin/env python3
"""Export paired SEM scenes for Cellpose 3, with scene-level quality screening."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

import generate_dataset as common


def inspect_sample(dataset, entry, fingerprint):
    folder = dataset/entry['directory']
    generation = json.loads((folder/'generation.json').read_text())
    if generation['fingerprint'] != fingerprint or generation['manifest_entry'] != entry:
        raise ValueError(f'Source manifest differs from generation record: {folder}')
    if entry['image'] != f"{entry['directory']}/image.png" or entry['instances'] != f"{entry['directory']}/instances.png":
        raise ValueError(f'Unexpected source image/mask paths: {folder}')
    sources = {}
    for name in ('image.png', 'instances.png', 'annotations.json', 'counts.json'):
        sources[name] = common.digest(folder/name)
        if sources[name] != generation['files_sha256'][name]:
            raise ValueError(f'Corrupted source: {folder/name}')
    with Image.open(folder/'image.png') as image:
        pixels = np.array(image)
    with Image.open(folder/'instances.png') as image:
        masks = np.array(image)
    if pixels.ndim != 2 or pixels.dtype != np.uint8 or masks.shape != pixels.shape:
        raise ValueError(f'Expected aligned 2D grayscale image and masks: {folder}')
    if not np.issubdtype(masks.dtype, np.integer) or masks.min() < 0 or masks.max() > 65535:
        raise ValueError(f'Expected nonnegative 16-bit instance IDs: {folder}')
    ids = np.unique(masks)
    ids = ids[ids > 0]
    objects = json.loads((folder/'annotations.json').read_text())
    counts = json.loads((folder/'counts.json').read_text())
    if (len(ids) != counts['visible_including_border'] or counts != entry['counts']
            or len(objects) != len(ids) or {o['instance_id'] for o in objects} != set(ids)):
        raise ValueError(f'Annotations/counts disagree with mask IDs: {folder}')
    areas = np.bincount(masks.ravel().astype(np.int64))
    if any(areas[o['instance_id']] != o['area_px'] for o in objects):
        raise ValueError(f'Annotation areas disagree with masks: {folder}')
    disconnected = []
    for index, region in enumerate(find_objects(masks)):
        if region is not None and label(masks[region] == index+1, np.ones((3, 3)))[1] > 1:
            disconnected.append(index+1)
    small = [int(i) for i in ids if areas[i] < 9]
    ambiguous = [o['instance_id'] for o in objects if o['ambiguous']]
    reasons = []
    for name, values in (('disconnected_instances', disconnected), ('small_instances', small),
                         ('ambiguous_instances', ambiguous)):
        if values:
            reasons.append(name)
    if not len(ids):
        reasons.append('empty_scene')
    # A lookup changes IDs only; particle footprints and the object count stay intact.
    lookup = np.zeros(int(masks.max())+1, dtype=np.uint16)
    lookup[ids] = np.arange(1, len(ids)+1, dtype=np.uint16)
    audit = dict(scene_id=entry['scene_id'], split=entry['split'], source_directory=entry['directory'],
                 source_sha256=sources, instances=len(ids), shape=list(masks.shape),
                 surface_profile=entry.get('sampled', {}).get('surface_profile', 'legacy'),
                 sampled=entry.get('sampled', {}), reasons=reasons,
                 disconnected_ids=disconnected, small_ids=small, ambiguous_ids=ambiguous,
                 original_ids_in_export_order=ids.tolist())
    return lookup[masks], audit


def run(dataset, output=None, quality='strict'):
    dataset = Path(dataset).resolve()
    output = Path(output).resolve() if output else dataset/'cyto3'
    if quality not in ('strict', 'all'):
        raise ValueError('Quality must be strict or all')
    source_summary = json.loads((dataset/'summary.json').read_text())
    source_contract = json.loads((dataset/'dataset.json').read_text())
    source_fingerprint = hashlib.sha256(json.dumps(source_contract, sort_keys=True).encode()).hexdigest()
    if not source_summary['complete'] or source_summary['fingerprint'] != source_fingerprint:
        raise ValueError('Source dataset is incomplete or its contract has changed')
    entries = []
    for split in common.SPLITS:
        rows = [json.loads(line) for line in (dataset/f'{split}.jsonl').read_text().splitlines()]
        if any(e['split'] != split for e in rows) or len(rows) != source_summary['split_counts'][split]:
            raise ValueError(f'Invalid {split} manifest')
        entries.extend(rows)
    if len(entries) != source_summary['images'] or len({e['scene_id'] for e in entries}) != len(entries):
        raise ValueError('Duplicate or missing scene IDs')
    contract = dict(schema_version=1, source_fingerprint=source_fingerprint,
                    exporter_sha256=common.digest(__file__), quality=quality,
                    image_filter='_img', mask_filter='_masks', channels=[0, 0],
                    min_train_masks=1, instance_policy='all visible instances, including border fragments',
                    quality_policy='strict rejects whole scenes with disconnected, <9 px or ambiguous instances; all retains them',
                    id_policy='consecutive positive uint16 IDs; footprints and counts unchanged')
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output/'dataset.json'
        if path.exists():
            if json.loads(path.read_text()) != contract:
                raise ValueError('Different cyto3 export settings/code; choose a new output directory')
        elif any(p.name != '.lock' for p in output.iterdir()):
            raise ValueError('Export directory is not empty')
        else:
            common.write_json(path, contract)
        (output/'records').mkdir(exist_ok=True)
        for split in common.SPLITS:
            (output/split).mkdir(exist_ok=True)
        audits = []
        for entry in entries:
            masks, audit = inspect_sample(dataset, entry, source_fingerprint)
            audit['accepted'] = bool(audit['instances'] and (quality == 'all' or not audit['reasons']))
            audit['fingerprint'] = fingerprint
            record_path = output/'records'/f"{entry['scene_id']}.json"
            if record_path.exists():
                previous = json.loads(record_path.read_text())
                if {k: v for k, v in previous.items() if k != 'files_sha256'} != audit:
                    raise ValueError(f'Export source changed: {entry["scene_id"]}')
                for name, expected in previous['files_sha256'].items():
                    if common.digest(output/name) != expected:
                        raise ValueError(f'Corrupted export: {output/name}')
                audit = previous
            else:
                with tempfile.TemporaryDirectory(prefix='.export-', dir=output) as temporary:
                    ready = Path(temporary)
                    checksums = {}
                    if audit['accepted']:
                        names = [f"{entry['scene_id']}_img.png", f"{entry['scene_id']}_masks.png"]
                        shutil.copyfile(dataset/entry['image'], ready/names[0])
                        Image.fromarray(masks).save(ready/names[1])
                        for name in names:
                            relative = f"{entry['split']}/{name}"
                            checksums[relative] = common.digest(ready/name)
                            (ready/name).replace(output/relative)
                    audit['files_sha256'] = checksums
                    common.write_json(ready/'record.json', audit)
                    (ready/'record.json').replace(record_path)
            audits.append(audit)
            if len(audits) % 100 == 0 or len(audits) == len(entries):
                print(f'cyto3 export: {len(audits)}/{len(entries)} scenes checked', flush=True)
        for split in common.SPLITS:
            rows = [dict(scene_id=a['scene_id'], image=f"{split}/{a['scene_id']}_img.png",
                         masks=f"{split}/{a['scene_id']}_masks.png", instances=a['instances'],
                         source_directory=a['source_directory'], surface_profile=a['surface_profile'],
                         record=f"records/{a['scene_id']}.json")
                    for a in audits if a['split'] == split and a['accepted']]
            path = output/f'.{split}.jsonl.tmp'
            path.write_text(''.join(json.dumps(row, sort_keys=True)+'\n' for row in rows))
            path.replace(output/f'{split}.jsonl')
        counts = {s: sum(a['accepted'] and a['split'] == s for a in audits) for s in common.SPLITS}
        summary = dict(complete=True, all_splits_nonempty=all(counts.values()), fingerprint=fingerprint,
                       source_images=len(audits), exported_images=sum(counts.values()),
                       excluded_images=len(audits)-sum(counts.values()), split_counts=counts,
                       exported_instances=sum(a['instances'] for a in audits if a['accepted']),
                       flagged_scene_counts=dict(Counter(reason for a in audits for reason in a['reasons'])),
                       exported_profiles=dict(Counter(a['surface_profile'] for a in audits if a['accepted'])))
        common.write_json(output/'.summary.json.tmp', summary)
        (output/'.summary.json.tmp').replace(output/'summary.json')
    print(f"cyto3: {summary['exported_images']}/{len(audits)} scenes exported to {output}; splits={counts}", flush=True)
    if not summary['all_splits_nonempty']:
        print('WARNING: a split is empty after screening; generate more scenes before training/evaluation.', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quality', choices=['strict', 'all'], default='strict')
    args = parser.parse_args()
    run(args.dataset, args.output, args.quality)
