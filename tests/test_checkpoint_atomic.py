import copy
import pytest
import torch
from shardspark import FSDP


@pytest.mark.parametrize('kind', ['optimizer_shape', 'scalar_moment', 'optimizer_nan', 'second_moment', 'rng', 'mode', 'model_nan', 'metadata'])
def test_rejected_checkpoint_preserves_model_optimizer_rng_and_mode(kind):
    torch.manual_seed(21)
    wrapped = FSDP(torch.nn.Linear(3, 2).double())
    optimizer = torch.optim.AdamW(wrapped.parameters())
    wrapped(torch.ones(4, 3, dtype=torch.float64)).square().mean().backward()
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    before = wrapped.local_checkpoint(optimizer)
    bad = copy.deepcopy(before)
    bad['model']['flat_shard'].add_(10)
    state = bad['optimizer']['state'][0]
    if kind == 'optimizer_shape': state['exp_avg'] = torch.zeros(3, dtype=torch.float64)
    if kind == 'scalar_moment': state['exp_avg'] = torch.zeros(1, dtype=torch.float64)
    if kind == 'optimizer_nan': state['exp_avg'][0] = float('nan')
    if kind == 'second_moment': state['exp_avg_sq'][0] = -1
    if kind == 'rng': bad['torch_rng_state'] = torch.ones(4)
    if kind == 'mode': bad['training'] = 'yes'
    if kind == 'model_nan': bad['model']['flat_shard'][0] = float('nan')
    if kind == 'metadata': bad['model']['_extra_state']['rank'] = 99
    with pytest.raises((ValueError, RuntimeError)):
        wrapped.load_local_checkpoint(bad, optimizer)
    after = wrapped.local_checkpoint(optimizer)
    torch.testing.assert_close(after['model']['flat_shard'], before['model']['flat_shard'], rtol=0, atol=0)
    torch.testing.assert_close(after['optimizer']['state'][0]['exp_avg'], before['optimizer']['state'][0]['exp_avg'], rtol=0, atol=0)
    assert torch.equal(after['torch_rng_state'], before['torch_rng_state'])
    assert after['training'] == before['training']
