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


class MultiOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second = nn.Linear(3, 2).double(), nn.Linear(3, 1).double()

    def forward(self, x):
        return {'logits': self.first(x), 'aux': (self.second(x), None), 'kind': 'toy'}


def test_structured_output_combined_backward_matches_all_parameters():
    torch.manual_seed(6)
    plain = MultiOutput()
    wrapped = FSDP(copy.deepcopy(plain))
    x = torch.randn(4, 3, dtype=torch.float64)
    expected, actual = plain(x), wrapped(x)
    for result in (expected, actual):
        (result['logits'].square().mean() + result['aux'][0].square().sum()).backward()
    torch.testing.assert_close(wrapped.flat_shard.grad, torch.cat([p.grad.flatten() for p in plain.parameters()]), rtol=0, atol=0)
    assert actual['kind'] == 'toy' and actual['aux'][1] is None
    assert wrapped.collective_counts == {'all_gathers': 2, 'reduce_scatters': 1}


def test_structured_output_unused_parameter_detection_and_inference():
    wrapped = FSDP(MultiOutput())
    with torch.no_grad():
        output = wrapped(torch.ones(4, 3, dtype=torch.float64))
    assert output['logits'].shape == (4, 2)
    assert wrapped.collective_counts['all_gathers'] == 1
    candidate = MultiOutput()
    candidate.unused = nn.Parameter(torch.ones(1, dtype=torch.float64))
    with pytest.raises(ValueError, match='unused'):
        FSDP(candidate)(torch.ones(4, 3, dtype=torch.float64))
