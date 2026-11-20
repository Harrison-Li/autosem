#!/usr/bin/env bash
set -Eeuo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export SEM_DATASET=${SEM_DATASET:-"$root/data/processed/cyto3"}
exec bash "$root/scripts/finetune_2gpu.sh" "$@"
