"""Exact local tensor accounting, not a network-throughput estimator."""
from collections import Counter
import copy


class CommunicationLedger:
    def __init__(self, trace=False):
        if type(trace) is not bool:
            raise ValueError("record_communication must be a boolean")
        self.trace = trace
        self.events = []
        self.totals = Counter()

    def record(self, operation, phase, *, calls, operand_bytes=0, result_bytes=0, opaque=False):
        event = dict(operation=operation, phase=phase, backend_calls=calls,
                     submitted_tensor_bytes=operand_bytes, result_tensor_bytes=result_bytes,
                     opaque_object_payload=opaque)
        self.totals[f'{operation}_events'] += 1
        self.totals['backend_calls'] += calls
        self.totals['submitted_tensor_bytes'] += operand_bytes
        self.totals['result_tensor_bytes'] += result_bytes
        self.totals['opaque_object_calls'] += calls if opaque else 0
        if self.trace:
            self.events.append(event)

    def report(self):
        return {'totals': dict(self.totals), 'events': copy.deepcopy(self.events),
                'scope': 'Local tensor operands/results submitted to backend APIs; not wire bytes. Object preflight payloads are counted as calls only. Single-rank copies have zero backend calls.'}


def tensor_storage_bytes(tensors):
    """Count unique live CPU allocations, including view backing/padding."""
    storages = {}
    for tensor in tensors:
        if tensor is None or tensor.device.type == 'meta':
            continue
        storage = tensor.untyped_storage()
        storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def state_tensors(value):
    """Inspect tensor-bearing optimizer state without counting Python overhead."""
    import torch
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        return [tensor for child in value.values() for tensor in state_tensors(child)]
    if isinstance(value, (tuple, list)):
        return [tensor for child in value for tensor in state_tensors(child)]
    return []
