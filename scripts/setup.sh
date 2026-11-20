#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
interpreter=${SEM_SETUP_PYTHON:-python3}
if [[ ! -x .venv/bin/python ]]; then
    if "$interpreter" -c 'import ensurepip' >/dev/null 2>&1; then
        "$interpreter" -m venv .venv
    else
        uv venv --python "$interpreter" .venv
    fi
fi
.venv/bin/python -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 11), "Use Python 3.10 or 3.11"'
if .venv/bin/python -m pip --version >/dev/null 2>&1; then
    install=(.venv/bin/python -m pip install)
else
    install=(uv pip install --python .venv/bin/python)
fi
"${install[@]}" 'torch==2.5.1' --index-url "${SEM_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
"${install[@]}" -e .
# RapidOCR declares GUI OpenCV. Install headless last so cv2 can run without libGL.
"${install[@]}" --force-reinstall --no-deps opencv-python-headless==4.10.0.84
.venv/bin/python - <<'PYTHON'
from autosem.utils.checkpoints import checkpoint_manifest
from autosem.utils.paths import DEFAULT_CHECKPOINT

if not DEFAULT_CHECKPOINT.is_file():
    raise SystemExit(f"Copy the deployment checkpoint to {DEFAULT_CHECKPOINT}, then rerun setup.")
checkpoint_manifest(DEFAULT_CHECKPOINT)
print(f"Verified {DEFAULT_CHECKPOINT.name}")
PYTHON
printf '%s\n' 'Ready: .venv/bin/python scripts/serve.py --port 8787'
