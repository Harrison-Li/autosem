#!/usr/bin/env bash
# Foreground entry point for SSH or a remote job platform; no dependency installation.
set -Eeuo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
python=${SEM_TRAIN_PYTHON:-"$root/.venv/bin/python"}
dataset=${SEM_DATASET:-"$root/data/processed/cyto3"}
scope=${SEM_TRAIN_SCOPE:-decoder}
output=${SEM_TRAIN_OUTPUT:-"$root/runtime/finetune_sem_cyto3_26000_$scope"}
gpus=${SEM_GPUS:-2}
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
if [[ ! -x "$python" ]]; then
    echo "Python not executable: $python. Set SEM_TRAIN_PYTHON to your existing training environment." >&2
    exit 1
fi
exec "$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$gpus" \
    "$root/scripts/train.py" --dataset "$dataset" --output "$output" \
    --train-scope "$scope" \
    --epochs "${SEM_EPOCHS:-100}" --batch-size "${SEM_BATCH_SIZE:-8}" \
    --workers "${SEM_LOADER_WORKERS:-4}" --learning-rate "${SEM_LEARNING_RATE:-0.0001}" "$@"
