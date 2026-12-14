"""Numerical and contract checks that also work without socket access."""

import copy

import pytest
import torch
from torch import nn

from shardspark import FSDP


def model():
    # Eleven parameters: deliberately not divisible by the distributed size.
    return nn.Sequential(nn.Linear(3, 2), nn.Tanh(), nn.Linear(2, 1)).double()


def flat_parameters(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def flat_gradients(module):
    return torch.cat([p.grad.reshape(-1) for p in module.parameters()])


def test_forward_backward_adamw_and_collective_lifecycle():
    torch.manual_seed(123)
    plain = model()
    wrapped = FSDP(copy.deepcopy(plain))
    baseline_optimizer = torch.optim.AdamW(plain.parameters(), lr=0.015)
    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=0.015)
    assert list(dict(wrapped.named_parameters())) == ["flat_shard"]
    assert all(p.device.type == "meta" for p in wrapped._template.parameters())
    assert set(wrapped.state_dict()) == {"flat_shard", "_extra_state"}

    for step in range(3):
        x, y = torch.randn(5, 3).double(), torch.randn(5, 1).double()
        output = wrapped(x)
        torch.testing.assert_close(output, plain(x), rtol=0, atol=0)
        (output - y).square().mean().backward()
        (plain(x) - y).square().mean().backward()
        torch.testing.assert_close(wrapped.flat_shard.grad, flat_gradients(plain), rtol=0, atol=0)
        optimizer.step()
        baseline_optimizer.step()
        torch.testing.assert_close(wrapped.flat_shard, flat_parameters(plain), rtol=0, atol=0)
        optimizer.zero_grad(set_to_none=True)
        baseline_optimizer.zero_grad(set_to_none=True)
        assert wrapped.collective_counts == {"all_gathers": 2 * (step + 1), "reduce_scatters": step + 1}


def test_accumulation_and_global_gradient_clipping():
    torch.manual_seed(99)
    plain = model()
    wrapped = FSDP(copy.deepcopy(plain))
    x, y = torch.randn(8, 3).double(), torch.randn(8, 1).double()
    for micro_x, micro_y in zip(x.chunk(2), y.chunk(2)):
        ((wrapped(micro_x) - micro_y).square().mean() / 2).backward()
    (plain(x) - y).square().mean().backward()
    torch.testing.assert_close(wrapped.flat_shard.grad, flat_gradients(plain))
    expected_norm = nn.utils.clip_grad_norm_(plain.parameters(), 0.03)
    actual_norm = wrapped.clip_grad_norm_(0.03)
    torch.testing.assert_close(actual_norm, expected_norm)
    torch.testing.assert_close(wrapped.flat_shard.grad, flat_gradients(plain))


def test_checkpoint_roundtrip_optimizer_rng_and_next_step(tmp_path):
    torch.manual_seed(22)
    wrapped = FSDP(model())
    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=0.02)
    x, y = torch.randn(4, 3).double(), torch.randn(4, 1).double()
    (wrapped(x) - y).square().mean().backward()
    with pytest.raises(RuntimeError, match="between steps"):
        wrapped.local_checkpoint(optimizer)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    snapshot = wrapped.local_checkpoint(optimizer)
    checkpoint_path = tmp_path / "rank0.pt"
    torch.save(snapshot, checkpoint_path)
    expected_random = torch.rand(3)

    restored = FSDP(model())
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.9)
    restored.load_local_checkpoint(torch.load(checkpoint_path, weights_only=True), restored_optimizer)
    torch.testing.assert_close(torch.rand(3), expected_random, rtol=0, atol=0)
    for candidate, opt in [(wrapped, optimizer), (restored, restored_optimizer)]:
        (candidate(x) - y).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.testing.assert_close(restored.flat_shard, wrapped.flat_shard, rtol=0, atol=0)
    torch.testing.assert_close(
        restored_optimizer.state[restored.flat_shard]["exp_avg"],
        optimizer.state[wrapped.flat_shard]["exp_avg"], rtol=0, atol=0,
    )
    # Checkpoint is a deep copy, not aliases of subsequently updated state.
    assert not torch.equal(snapshot["model"]["flat_shard"], wrapped.flat_shard)


def test_local_metadata_validation_precedes_parameter_copy():
    wrapped = FSDP(model())
    before = wrapped.flat_shard.detach().clone()
    bad = copy.deepcopy(wrapped.state_dict())
    bad["flat_shard"].fill_(111)
    bad["_extra_state"]["rank"] = 9
    with pytest.raises(ValueError, match="rank/world size"):
        wrapped.load_state_dict(bad)
    torch.testing.assert_close(wrapped.flat_shard, before, rtol=0, atol=0)


def test_full_model_state_import_export():
    original = model()
    reference = copy.deepcopy(original.state_dict())
    wrapped = FSDP(original)
    exported = wrapped.full_state_dict()
    for key in reference:
        torch.testing.assert_close(exported[key], reference[key])
    replacement = {key: value + 0.125 for key, value in exported.items()}
    wrapped.load_full_state_dict(replacement)
    for key, value in wrapped.full_state_dict().items():
        torch.testing.assert_close(value, replacement[key])


class AddOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([0.3], dtype=torch.float64))

    def forward(self, x):
        return x + self.bias


def test_add_only_graph_still_regathers_for_backward():
    wrapped = FSDP(AddOnly())
    wrapped(torch.ones(2, dtype=torch.float64)).sum().backward()
    torch.testing.assert_close(wrapped.flat_shard.grad, torch.tensor([2.0], dtype=torch.float64))
    assert wrapped.collective_counts == {"all_gathers": 2, "reduce_scatters": 1}


def test_dropout_recomputation_preserves_cpu_rng_and_gradient():
    torch.manual_seed(24)
    plain = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.4), nn.Linear(4, 1)).double()
    wrapped = FSDP(copy.deepcopy(plain))
    x = torch.randn(6, 3).double()
    rng = torch.get_rng_state()
    expected = plain(x)
    expected.sum().backward()
    expected_rng_after = torch.get_rng_state()
    torch.set_rng_state(rng)
    actual = wrapped(x)
    actual.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(wrapped.flat_shard.grad, flat_gradients(plain), rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), expected_rng_after)


def test_no_grad_inference_and_mode_propagation():
    torch.manual_seed(5)
    plain = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.5), nn.Linear(4, 1)).double().eval()
    wrapped = FSDP(copy.deepcopy(plain)).eval()
    x = torch.randn(4, 3).double()
    with torch.no_grad():
        torch.testing.assert_close(wrapped(x), plain(x), rtol=0, atol=0)
        torch.testing.assert_close(wrapped(x), plain(x), rtol=0, atol=0)
    assert wrapped.collective_counts == {"all_gathers": 2, "reduce_scatters": 0}


@pytest.mark.parametrize("kind, message", [
    ("tied", "tied parameters"),
    ("storage", "shared parameter storage"),
    ("frozen", "frozen parameter"),
    ("buffer", "buffers are unsupported"),
    ("mixed", "same dtype"),
    ("empty", "nonempty"),
    ("sparse", "sparse or max_norm"),
])
def test_constructor_rejects_unsupported_parameter_contract(kind, message):
    candidate = nn.Linear(3, 2).double()
    if kind == "tied":
        candidate.other = candidate.weight
    elif kind == "storage":
        candidate.other = nn.Parameter(candidate.weight.detach())
    elif kind == "frozen":
        candidate.bias.requires_grad_(False)
    elif kind == "buffer":
        candidate.register_buffer("running", torch.zeros(1))
    elif kind == "mixed":
        candidate.bias = nn.Parameter(candidate.bias.float())
    elif kind == "empty":
        candidate.other = nn.Parameter(torch.empty(0, dtype=torch.float64))
    elif kind == "sparse":
        candidate = nn.Embedding(5, 2, sparse=True)
    with pytest.raises(ValueError, match=message):
        FSDP(candidate)


def test_unused_parameter_is_rejected_without_hanging():
    candidate = nn.Linear(3, 2).double()
    candidate.unused = nn.Parameter(torch.ones(1, dtype=torch.float64))
    wrapped = FSDP(candidate)
    with pytest.raises(ValueError, match="unused"):
        wrapped(torch.ones(2, 3).double())


def test_training_call_order_and_autocast_contract():
    wrapped = FSDP(model())
    x = torch.ones(3, 3).double()
    result = wrapped(x)
    with pytest.raises(ValueError, match="finish backward"):
        wrapped(x)
    with pytest.raises(RuntimeError, match="training mode"):
        wrapped.eval()
    result.sum().backward()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="autocast"):
            wrapped(x)
    with pytest.raises(RuntimeError, match="move/cast"):
        wrapped.float()


def test_nested_wrapper_is_rejected():
    with pytest.raises(ValueError, match="unwrapped"):
        FSDP(FSDP(model()))
