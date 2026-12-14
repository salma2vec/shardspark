import copy
import pytest
import torch
from torch import nn
from shardspark import FSDP
from shardspark._tree import tree_signature


class Structured(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2).double()

    def forward(self, batch, *, scale=1., mask=None):
        return self.linear(batch['features'][0] + batch['features'][1]) * mask * scale


def test_nested_keyword_inputs_and_input_gradients_match_reference():
    torch.manual_seed(14)
    plain = Structured()
    wrapped = FSDP(copy.deepcopy(plain))
    x, y = torch.randn(5, 3, dtype=torch.float64), torch.randn(5, 3, dtype=torch.float64)
    x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()
    mask = torch.randn(5, 2, dtype=torch.float64)
    expected = plain({'features': [x1, y]}, scale=.7, mask=mask)
    actual = wrapped({'features': [x2, y]}, scale=.7, mask=mask)
    expected.square().mean().backward(); actual.square().mean().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=0, atol=0)
    torch.testing.assert_close(wrapped.flat_shard.grad, torch.cat([p.grad.flatten() for p in plain.parameters()]), rtol=0, atol=0)


def test_tree_contract_rejects_objects_cycles_and_nonfinite_constants():
    cycle = []; cycle.append(cycle)
    for value in (object(), {3: torch.ones(1)}, float('nan'), cycle):
        with pytest.raises(ValueError):
            tree_signature(value)
    assert tree_signature([torch.ones(2)]) != tree_signature((torch.ones(2),))
    assert tree_signature({'scale': 1.}) != tree_signature({'scale': 2.})
