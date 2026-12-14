"""Blocking reference collectives. No replicated optimizer or DDP wrapper.

The reduce-scatter is expressed as one SUM reduction to each shard's owner.
This is intentionally slower than a native reduce-scatter, but works with Gloo
without depending on its version-specific native reduce-scatter support.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def all_gather_shards(shard: torch.Tensor, world_size: int, group) -> torch.Tensor:
    result = shard.new_empty(world_size * shard.numel())
    if world_size == 1:
        result.copy_(shard)
    else:
        dist.all_gather(list(result.chunk(world_size)), shard.contiguous(), group=group)
    return result


def reduce_scatter_mean(full_gradient: torch.Tensor, rank: int, world_size: int,
                        group) -> torch.Tensor:
    """Return this rank's chunk of SUM(all full gradients) / world_size.

    Only the owned chunk is retained. Each temporary chunk is cloned because
    reduce() may modify its argument on non-destination ranks as well.
    """
    if full_gradient.ndim != 1 or full_gradient.numel() % world_size:
        raise ValueError("reduce-scatter requires a padded flat gradient")
    if world_size == 1:
        return full_gradient.clone()
    result = full_gradient.new_empty(full_gradient.numel() // world_size)
    for owner, chunk in enumerate(full_gradient.chunk(world_size)):
        reduced = chunk.contiguous().clone()
        dist.reduce(reduced, dst=owner, op=dist.ReduceOp.SUM, group=group)
        if rank == owner:
            result.copy_(reduced).div_(world_size)
    return result
