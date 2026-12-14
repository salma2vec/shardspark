"""Real multiprocess correctness tests; never substitute a mock collective.

Run with `pytest -m distributed`. They intentionally fail, rather than skip, if
Gloo cannot open local sockets. Sandboxes without sockets can run the separate
single-process suite, but only a full CI run validates distributed behavior.
"""

from datetime import timedelta
from pathlib import Path
import copy

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp

from shardspark import FSDP


def _model():
    return nn.Sequential(nn.Linear(3, 2), nn.Tanh(), nn.Linear(2, 1)).double()


def _flat(model, gradient=False):
    return torch.cat([(p.grad if gradient else p.detach()).reshape(-1) for p in model.parameters()])


def _local_chunk(full, rank, shard_size):
    padded = torch.zeros(shard_size * 2, dtype=full.dtype)
    padded[:full.numel()] = full
    return padded.chunk(2)[rank]


def _assert_matches(wrapped, reference, gradient=False):
    actual = wrapped.flat_shard.grad if gradient else wrapped.flat_shard
    torch.testing.assert_close(
        actual, _local_chunk(_flat(reference, gradient), wrapped.rank, wrapped.shard_size),
        rtol=1e-10, atol=1e-11,
    )


def _training_worker(rank, rendezvous, export_path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        # Different seeds prove that construction synchronizes rank 0's weights.
        torch.manual_seed(100 + rank)
        wrapped = FSDP(_model())
        reference = _model()
        reference.load_state_dict(wrapped.full_state_dict(rank0_only=False))
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=0.015, weight_decay=0.02)
        baseline_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.015, weight_decay=0.02)
        assert wrapped.numel == 11 and wrapped.shard_size == 6
        assert wrapped.local_numel == (6 if rank == 0 else 5)
        assert len(list(wrapped.parameters())) == 1
        assert all(p.device.type == "meta" for p in wrapped._template.parameters())

        generator = torch.Generator().manual_seed(321)
        for step in range(3):
            # Each rank has four examples; split into two equal microbatches.
            x = torch.randn(8, 3, generator=generator, dtype=torch.float64)
            y = torch.randn(8, 1, generator=generator, dtype=torch.float64)
            local_x, local_y = x.chunk(2)[rank], y.chunk(2)[rank]
            for micro_x, micro_y in zip(local_x.chunk(2), local_y.chunk(2)):
                actual = wrapped(micro_x)
                torch.testing.assert_close(actual, reference(micro_x), rtol=1e-10, atol=1e-11)
                ((actual - micro_y).square().mean() / 2).backward()
            (reference(x) - y).square().mean().backward()
            _assert_matches(wrapped, reference, gradient=True)
            actual_norm = wrapped.clip_grad_norm_(0.2)
            expected_norm = nn.utils.clip_grad_norm_(reference.parameters(), 0.2)
            torch.testing.assert_close(actual_norm, expected_norm, rtol=1e-10, atol=1e-11)
            _assert_matches(wrapped, reference, gradient=True)
            optimizer.step()
            baseline_optimizer.step()
            _assert_matches(wrapped, reference)
            optimizer.zero_grad(set_to_none=True)
            baseline_optimizer.zero_grad(set_to_none=True)
            # Adam moments have local-shard length, not full-model length.
            state = optimizer.state[wrapped.flat_shard]
            assert state["exp_avg"].numel() == 6
            assert state["exp_avg_sq"].numel() == 6
            expected_avg = torch.cat([baseline_optimizer.state[p]["exp_avg"].reshape(-1)
                                      for p in reference.parameters()])
            torch.testing.assert_close(state["exp_avg"], _local_chunk(expected_avg, rank, 6),
                                       rtol=1e-10, atol=1e-11)
            assert wrapped.collective_counts == {
                "all_gathers": 4 * (step + 1), "reduce_scatters": 2 * (step + 1)
            }
        if rank == 1:
            assert wrapped.flat_shard[-1].item() == 0.0
            assert optimizer.state[wrapped.flat_shard]["exp_avg"][-1].item() == 0.0

        # Full state removes padding; rank 0 alone receives it by default.
        full_state = wrapped.full_state_dict()
        if rank == 0:
            for name, parameter in reference.state_dict().items():
                torch.testing.assert_close(full_state[name], parameter)
            torch.save(full_state, export_path)
        else:
            assert full_state == {}

        # Resume local model + optimizer state and check the next exact update.
        snapshot = wrapped.local_checkpoint(optimizer)
        resumed = FSDP(_model())
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.9)
        resumed.load_local_checkpoint(snapshot, resumed_optimizer)
        local_x, local_y = x.chunk(2)[rank], y.chunk(2)[rank]
        for candidate, opt in [(wrapped, optimizer), (resumed, resumed_optimizer)]:
            (candidate(local_x) - local_y).square().mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.testing.assert_close(resumed.flat_shard, wrapped.flat_shard, rtol=0, atol=0)
        torch.testing.assert_close(resumed_optimizer.state[resumed.flat_shard]["exp_avg"],
                                   optimizer.state[wrapped.flat_shard]["exp_avg"], rtol=0, atol=0)

        # Ordinary full-model import broadcasts from rank 0, independent of the
        # rank-local optimizer checkpoint (which must keep the same world size).
        replacement = {key: value + 0.1 for key, value in reference.state_dict().items()}
        resumed.load_full_state_dict(replacement if rank == 0 else None)
        for name, value in resumed.full_state_dict(rank0_only=False).items():
            torch.testing.assert_close(value, replacement[name])
    finally:
        dist.destroy_process_group()


class _Scalar(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))

    def forward(self, x):
        return x + self.value


def _boundary_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        # A rank may own only padding: the real parameter still trains correctly.
        scalar = FSDP(_Scalar())
        optimizer = torch.optim.SGD(scalar.parameters(), lr=0.1)
        scalar(torch.ones(3, dtype=torch.float64) * rank).sum().backward()
        torch.testing.assert_close(scalar.flat_shard.grad,
                                   torch.tensor([3.0 if rank == 0 else 0.0], dtype=torch.float64))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        assert scalar.collective_counts == {"all_gathers": 2, "reduce_scatters": 1}
        torch.testing.assert_close(scalar.full_state_dict(rank0_only=False)["value"],
                                   torch.tensor([1.7], dtype=torch.float64))

        # The invalid rank reports its error to both ranks before tensor collectives.
        bad = _model()
        if rank == 1:
            next(bad.parameters()).requires_grad_(False)
        with pytest.raises(ValueError, match="rank 1.*frozen"):
            FSDP(bad)
        mismatch = nn.Linear(3, 2 if rank == 0 else 4).double()
        with pytest.raises(ValueError, match="disagree.*construct"):
            FSDP(mismatch)

        wrapped = FSDP(_model())
        with pytest.raises(ValueError, match="disagree.*forward"):
            wrapped(torch.ones(2 + rank, 3).double())
        # Conflicting *operations* are detected before the following gather.
        with pytest.raises(RuntimeError, match="different collective operations"):
            if rank == 0:
                wrapped.full_state_dict()
            else:
                wrapped(torch.ones(2, 3).double())
        # Both errors leave the wrapper usable.
        wrapped(torch.ones(2, 3).double()).sum().backward()
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
def test_two_rank_matches_unsharded_adamw_with_accumulation_and_resume(tmp_path):
    rendezvous = (tmp_path / "train_rendezvous").as_uri()
    exported = tmp_path / "full_model.pt"
    mp.spawn(_training_worker, args=(rendezvous, str(exported)), nprocs=2, join=True)
    # A full-model checkpoint from two ranks loads in a one-rank wrapper.
    full = torch.load(exported, weights_only=True)
    one_rank = FSDP(_model())
    one_rank.load_full_state_dict(full)
    for name, value in one_rank.full_state_dict().items():
        torch.testing.assert_close(value, full[name])


@pytest.mark.distributed
def test_two_rank_uneven_shards_and_synchronized_contract_errors(tmp_path):
    mp.spawn(_boundary_worker, args=((tmp_path / "boundary_rendezvous").as_uri(),),
             nprocs=2, join=True)
