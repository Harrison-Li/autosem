#!/usr/bin/env bash
# Four-GPU preset for the shared DDP training entry point.
set -Eeuo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export SEM_GPUS=4
export SEM_TRAIN_OUTPUT=${SEM_TRAIN_OUTPUT:-"$root/runtime/finetune_sem_cyto3_26000_${SEM_TRAIN_SCOPE:-decoder}_4gpu"}
exec bash "$root/scripts/finetune_2gpu.sh" "$@"
