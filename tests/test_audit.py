import torch
import pytest
from shardspark import FSDP
from shardspark.audit import CommunicationLedger, tensor_storage_bytes


def test_single_rank_materialization_is_not_reported_as_network_traffic():
    wrapped = FSDP(torch.nn.Linear(3, 2).double(), record_communication=True)
    wrapped(torch.ones(4, 3, dtype=torch.float64)).sum().backward()
    report = wrapped.communication_report
    assert [event['phase'] for event in report['events']] == ['forward', 'recompute', 'backward']
    assert report['totals']['backend_calls'] == 0
    assert report['totals']['submitted_tensor_bytes'] == 0
    assert report['totals']['result_tensor_bytes'] == 3 * 8 * 8
    report['events'].clear()
    assert len(wrapped.communication_report['events']) == 3


def test_opaque_control_and_tensor_payloads_are_separate():
    ledger = CommunicationLedger()
    ledger.record('object_preflight', 'forward', calls=1, opaque=True)
    ledger.record('all_gather', 'forward', calls=1, operand_bytes=80, result_bytes=160)
    report = ledger.report()
    assert report['totals']['backend_calls'] == 2
    assert report['totals']['opaque_object_calls'] == 1
    assert report['totals']['submitted_tensor_bytes'] == 80
    assert report['events'] == []


def test_storage_report_accounts_adam_state_and_gradient_lifecycle():
    wrapped = FSDP(torch.nn.Linear(3, 2).double())
    optimizer = torch.optim.AdamW(wrapped.parameters())
    assert wrapped.storage_report(optimizer)['optimizer_bytes'] == 0
    wrapped(torch.ones(4, 3, dtype=torch.float64)).square().mean().backward()
    before = wrapped.storage_report(optimizer)
    assert before['parameter_bytes'] == before['gradient_bytes'] == 64
    optimizer.step()
    state_bytes = sum(t.untyped_storage().nbytes() for t in optimizer.state[wrapped.flat_shard].values() if isinstance(t, torch.Tensor))
    after = wrapped.storage_report(optimizer)
    assert after['optimizer_bytes'] == state_bytes
    assert after['unique_total_bytes'] == 128 + state_bytes
    optimizer.zero_grad(set_to_none=True)
    assert wrapped.storage_report(optimizer)['gradient_bytes'] == 0


def test_storage_views_and_tied_names_are_not_double_counted():
    from test_tied import TiedModel
    data = torch.zeros(100)
    assert tensor_storage_bytes([data[:2], data[10:20], data]) == 400
    wrapped = FSDP(TiedModel().double())
    report = wrapped.storage_report()
    assert report['parameter_bytes'] == 21 * 8
    assert report['parameter_aliases'] == [('head.weight', 'embedding.weight')]


def test_invalid_trace_flag_uses_constructor_contract():
    with pytest.raises(ValueError, match='record_communication'):
        FSDP(torch.nn.Linear(3, 2), record_communication='invalid')
