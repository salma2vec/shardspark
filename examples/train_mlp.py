"""Synthetic regression: python or torchrun; no downloaded data required."""

import argparse
from pathlib import Path

import torch
from torch import nn
import torch.distributed as dist

from shardspark import FSDP
from shardspark.utils import get_rank, init_distributed, shutdown_distributed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.accumulation < 1:
        parser.error("steps and accumulation must be positive")

    torch.set_num_threads(1)
    init_distributed()
    try:
        rank = get_rank()
        torch.manual_seed(7 + rank)
        # Rank 0 initializes the weights for all ranks. Each rank trains on
        # different examples but has the same number of examples per microbatch.
        model = FSDP(nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        data = torch.Generator().manual_seed(1234 + rank)
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            local_loss = torch.zeros(())
            for _ in range(args.accumulation):
                x = torch.randn(16, 4, generator=data)
                y = 0.5 * x[:, :1] - x[:, 1:2] + 0.2
                loss = (model(x) - y).square().mean()
                (loss / args.accumulation).backward()
                local_loss += loss.detach() / args.accumulation
            model.clip_grad_norm_(1.0)
            optimizer.step()
            if dist.is_initialized():
                dist.all_reduce(local_loss)
                local_loss /= dist.get_world_size()
            if rank == 0 and (step == 0 or (step + 1) % 5 == 0 or step == args.steps - 1):
                print(f"step={step + 1} mean_loss={local_loss.item():.6f}")

        optimizer.zero_grad(set_to_none=True)
        if args.checkpoint_dir:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.local_checkpoint(optimizer), args.checkpoint_dir / f"rank{rank}.pt")
            # Export is collective even though only rank 0 receives the result.
            full_state = model.full_state_dict()
            if rank == 0:
                torch.save(full_state, args.checkpoint_dir / "full_model.pt")
        if rank == 0:
            print(f"parameters={model.numel} shard_elements={model.shard_size} "
                  f"world_size={model.world_size} collectives={model.collective_counts}")
    finally:
        shutdown_distributed()


if __name__ == "__main__":
    main()
