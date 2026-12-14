#!/usr/bin/env bash
set -euo pipefail
# Install the package first: python -m pip install -e '.[test]'
# Usage: WORKERS=2 bash scripts/launch.sh --steps 20
python -m torch.distributed.run --standalone --nproc-per-node="${WORKERS:-2}" examples/train_mlp.py "$@"
