#!/usr/bin/env python3
"""Generate 5k short-rod scenes (60% pure, 40% mixed), export and optionally merge."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'rod_config.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-images', type=int)
    parser.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument('--merge-with', type=Path, help='Existing strict cyto3 export; split assignments are preserved')
    parser.add_argument('--merge-output', type=Path, help='New merged export directory, separate from both inputs')
    args = parser.parse_args()
    if bool(args.merge_with) != bool(args.merge_output):
        parser.error('--merge-with and --merge-output must be provided together')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    def stop(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    import generate_reference_dataset as generator
    from export_cyto3_dataset import run as export

    config = json.loads(args.config.read_text())
    if args.num_images is not None:
        config['num_images'] = args.num_images
    generator.run(config, args.output, workers=args.workers)
    summary = export(args.output, quality='strict')
    if summary['exported_images'] != config['num_images']:
        raise RuntimeError('Some rod scenes failed strict screening; inspect export records before merging')
    if args.merge_with:
        merger = HERE.parent / 'merge_cyto3_datasets.py'
        subprocess.run([sys.executable, str(merger), '--inputs', str(args.merge_with),
                        str(args.output/'cyto3'), '--output', str(args.merge_output),
                        '--workers', str(args.workers)], check=True)


if __name__ == '__main__':
    main()
