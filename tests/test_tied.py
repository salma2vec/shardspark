import copy
import pytest
import torch
from torch import nn
from shardspark import FSDP


class TiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(7, 3)
        self.head = nn.Linear(3, 7, bias=False)
        self.head.weight = self.embedding.weight

    def forward(self, tokens):
        assert self.head.weight is self.embedding.weight
        return self.head(self.embedding(tokens)).tanh()


def test_tied_storage_is_unique_and_all_uses_accumulate_gradient():
    torch.manual_seed(19)
    plain = TiedModel().double()
    wrapped = FSDP(copy.deepcopy(plain))
    assert wrapped.numel == 21
    assert wrapped._aliases == (('head.weight', 'embedding.weight'),)
    assert wrapped._template.head.weight is wrapped._template.embedding.weight
    x = torch.tensor([[1, 2, 3], [4, 5, 1]])
    baseline_opt = torch.optim.AdamW(plain.parameters(), lr=.01)
    sharded_opt = torch.optim.AdamW(wrapped.parameters(), lr=.01)
    for _ in range(3):
        expected, actual = plain(x), wrapped(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected.square().mean().backward()
        actual.square().mean().backward()
        torch.testing.assert_close(wrapped.flat_shard.grad, plain.embedding.weight.grad.flatten(), rtol=0, atol=0)
        baseline_opt.step(); sharded_opt.step()
        baseline_opt.zero_grad(set_to_none=True); sharded_opt.zero_grad(set_to_none=True)
        torch.testing.assert_close(wrapped.flat_shard, plain.embedding.weight.flatten(), rtol=0, atol=0)


def test_tied_full_and_local_checkpoint_alias_contract():
    torch.manual_seed(4)
    plain = TiedModel().double()
    expected = copy.deepcopy(plain.state_dict())
    wrapped = FSDP(plain)
    wrapped.load_full_state_dict(expected)
    exported = wrapped.full_state_dict()
    assert set(exported) == {'embedding.weight', 'head.weight'}
    assert exported['embedding.weight'] is exported['head.weight']
    before = wrapped.flat_shard.detach().clone()
    bad = {name: value.clone() for name, value in expected.items()}
    bad['head.weight'].add_(1)
    with pytest.raises(ValueError, match='aliases disagree'):
        wrapped.load_full_state_dict(bad)
    torch.testing.assert_close(before, wrapped.flat_shard, rtol=0, atol=0)
    local = copy.deepcopy(wrapped.state_dict())
    assert local['_extra_state']['version'] == 2
    local['_extra_state']['aliases'] = ()
    with pytest.raises(ValueError, match='metadata'):
        wrapped.load_state_dict(local)
    untied = nn.Linear(3, 2).double()
    assert FSDP(untied).get_extra_state()['version'] == 1
