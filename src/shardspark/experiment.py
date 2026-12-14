"""Download-free tied-model parity and allocation experiment, one or two ranks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import torch
from torch import nn
import torch.distributed as dist
from .fsdp import FSDP


class AuditModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(7, 3)
        self.head = nn.Linear(3, 7, bias=False)
        self.head.weight = self.embedding.weight

    def forward(self, batch, *, scale=1.):
        hidden = self.embedding(batch['tokens'])
        return {'logits': self.head(hidden) * scale, 'aux': hidden.mean(-1)}


def objective(output):
    return output['logits'].square().mean() + .2 * output['aux'].square().mean()


def run(steps=3, seed=37):
    if type(steps) is not int or steps < 1 or type(seed) is not int or seed < 0:
        raise ValueError('steps must be positive and seed nonnegative')
    torch.set_num_threads(1)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    torch.manual_seed(seed + rank)
    wrapped = FSDP(AuditModel().double(), record_communication=True)
    reference = AuditModel().double()
    reference.load_state_dict(wrapped.full_state_dict(rank0_only=False))
    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=.01)
    baseline = torch.optim.AdamW(reference.parameters(), lr=.01)
    generator = torch.Generator().manual_seed(seed + 1000)
    rows = []
    digest = hashlib.sha256()
    for step in range(steps):
        tokens = torch.randint(0, 7, (4 * world, 5), generator=generator)
        digest.update(tokens.numpy().tobytes())
        local = tokens.chunk(world)[rank]
        start = time.perf_counter()
        for micro in local.chunk(2):
            (objective(wrapped({'tokens': micro}, scale=.7)) / 2).backward()
        training_seconds = time.perf_counter() - start
        objective(reference({'tokens': tokens}, scale=.7)).backward()
        gradient = torch.zeros(wrapped.padded_numel, dtype=torch.float64)
        gradient[:wrapped.numel] = reference.embedding.weight.grad.flatten()
        gradient_error = float((wrapped.flat_shard.grad - gradient.chunk(world)[rank]).abs().max())
        optimizer.step(); baseline.step()
        optimizer.zero_grad(set_to_none=True); baseline.zero_grad(set_to_none=True)
        exported = wrapped.full_state_dict(rank0_only=False)
        parameter_error = float((exported['embedding.weight'] - reference.embedding.weight.detach()).abs().max())
        if gradient_error > 1e-10 or parameter_error > 1e-10:
            raise RuntimeError('distributed/unsharded numerical parity failed')
        rows.append({'step': step + 1, 'gradient_max_abs_error': gradient_error,
                     'parameter_max_abs_error': parameter_error,
                     'wrapped_forward_backward_seconds': training_seconds,
                     'storage_after_zero_grad': wrapped.storage_report(optimizer)})
    local_report = {'rank': rank, 'steps': rows, 'communication': wrapped.communication_report}
    reports = [local_report]
    if world > 1:
        reports = [None] * world
        dist.all_gather_object(reports, local_report)
    return {'schema_version': 1, 'seed': seed, 'world_size': world, 'global_batch_size': world * 4,
            'data_sha256': digest.hexdigest(), 'unique_parameter_count': 21, 'ranks': reports,
            'environment': {'python': platform.python_version(), 'torch': str(torch.__version__),
                            'threads': 1, 'device': 'cpu', 'backend': 'gloo' if world > 1 else 'none'},
            'timing_scope': 'Wrapper forward/backward only; excludes optimizer, reference oracle, checkpoint exports and final report gathering. No speedup comparison.',
            'accounting_scope': 'Wrapper tensor operands/results and persistent allocations only. Report gathering, Python memory and peak/transient allocations are excluded.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--output', type=Path, default=Path('artifacts/audit.json'))
    args = parser.parse_args(argv)
    initialized = int(os.environ.get('WORLD_SIZE', '1')) > 1 and not dist.is_initialized()
    if initialized:
        dist.init_process_group('gloo')
    try:
        report = run(args.steps, args.seed)
        if not dist.is_initialized() or dist.get_rank() == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps({'output': str(args.output), 'world_size': report['world_size']}))
    finally:
        if initialized:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
