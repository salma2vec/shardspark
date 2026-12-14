import torch
from shardspark import FSDP
from shardspark.audit import CommunicationLedger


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
