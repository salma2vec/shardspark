"""Small CPU/Gloo helpers for the examples."""

from datetime import timedelta
import os

import torch.distributed as dist


def init_distributed():
    """Initialize from torchrun; a direct python invocation uses one rank."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized():
        dist.init_process_group("gloo", timeout=timedelta(seconds=60))


def get_rank():
    return dist.get_rank() if dist.is_initialized() else 0


def shutdown_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()
