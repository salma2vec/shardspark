"""Actual Gloo execution; failure to create sockets is a failure, not a skip."""
from datetime import timedelta
import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from shardspark import FSDP


class TiedStructured(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(7, 3)
        self.head = nn.Linear(3, 7, bias=False)
        self.head.weight = self.embedding.weight

    def forward(self, batch, *, scale=1.):
        assert self.embedding.weight is self.head.weight
        hidden = self.embedding(batch['tokens'])
        return {'logits': self.head(hidden) * scale, 'aux': (hidden.mean(-1),)}


def loss(output):
    return output['logits'].square().mean() + .2 * output['aux'][0].square().mean()


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(51 + rank)
        wrapped = FSDP(TiedStructured().double(), record_communication=True)
        reference = TiedStructured().double()
        reference.load_state_dict(wrapped.full_state_dict(rank0_only=False))
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=.01)
        baseline = torch.optim.AdamW(reference.parameters(), lr=.01)
        generator = torch.Generator().manual_seed(91)
        for _ in range(3):
            tokens = torch.randint(0, 7, (8, 4), generator=generator)
            for micro in tokens.chunk(2)[rank].chunk(2):
                actual = wrapped({'tokens': micro}, scale=.7)
                torch.testing.assert_close(actual['logits'], reference({'tokens': micro}, scale=.7)['logits'], rtol=1e-11, atol=1e-12)
                (loss(actual) / 2).backward()
            loss(reference({'tokens': tokens}, scale=.7)).backward()
            padded = torch.zeros(22, dtype=torch.float64)
            padded[:21] = reference.embedding.weight.grad.flatten()
            torch.testing.assert_close(wrapped.flat_shard.grad, padded.chunk(2)[rank], rtol=1e-10, atol=1e-11)
            optimizer.step(); baseline.step()
            optimizer.zero_grad(set_to_none=True); baseline.zero_grad(set_to_none=True)
            exported = wrapped.full_state_dict(rank0_only=False)
            torch.testing.assert_close(exported['embedding.weight'], reference.embedding.weight, rtol=1e-10, atol=1e-11)
            assert exported['embedding.weight'] is exported['head.weight']
        events = wrapped.communication_report['events']
        gathers = [e for e in events if e['phase'] in ('forward', 'recompute') and e['operation'] == 'all_gather']
        reductions = [e for e in events if e['phase'] == 'backward' and e['operation'] == 'reduce']
        assert len(gathers) == 12 and len(reductions) == 6
        assert sum(e['submitted_tensor_bytes'] for e in gathers) == 12 * 11 * 8
        assert sum(e['submitted_tensor_bytes'] for e in reductions) == 6 * 22 * 8
        assert all(e['backend_calls'] == 2 for e in reductions)
        assert wrapped.storage_report(optimizer)['parameter_bytes'] == 88
        saved = wrapped.local_checkpoint(optimizer)
        if rank == 1:
            import copy
            bad = copy.deepcopy(saved)
            bad['optimizer']['state'][0]['exp_avg'][-1] = 1
            with pytest.raises(ValueError, match='padding'):
                wrapped.load_local_checkpoint(bad, optimizer)
        with pytest.raises(ValueError, match='rank 1.*record_communication'):
            FSDP(TiedStructured().double(), record_communication=True if rank == 0 else 'invalid')
        resumed = FSDP(TiedStructured().double())
        resumed_opt = torch.optim.AdamW(resumed.parameters(), lr=.9)
        resumed.load_local_checkpoint(saved, resumed_opt)
        local = tokens.chunk(2)[rank]
        for candidate, opt in ((wrapped, optimizer), (resumed, resumed_opt)):
            loss(candidate({'tokens': local}, scale=.7)).backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.testing.assert_close(wrapped.flat_shard, resumed.flat_shard, rtol=0, atol=0)
        with pytest.raises(ValueError, match='disagree.*forward'):
            wrapped({'tokens': local}, scale=float(rank + 1))
        # A disagreeing tie graph must fail synchronously before broadcast.
        candidate = TiedStructured().double()
        if rank:
            candidate.head.weight = nn.Parameter(candidate.head.weight.detach().clone())
        with pytest.raises(ValueError, match='disagree.*construct'):
            FSDP(candidate)
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
def test_two_rank_tied_structured_accumulation_resume_and_accounting(tmp_path):
    mp.spawn(worker, args=((tmp_path / 'structured').as_uri(),), nprocs=2, join=True)
