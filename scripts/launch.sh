#!/usr/bin/env bash
set -euo pipefail
GPUS=${GPUS:-2}
TORCH_CPP_LOG_LEVEL=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL \
 torchrun --nproc_per_node=$GPUS --standalone examples/train_gpt_tiny.py
