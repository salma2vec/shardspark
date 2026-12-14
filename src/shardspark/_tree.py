"""Small explicit tree contract, without arbitrary object deserialization."""
import math
import torch


def map_tree(value, function, *, constants=True, depth=0):
    if depth > 32:
        raise ValueError("tensor trees may not exceed 32 container levels")
    recurse = lambda child: map_tree(child, function, constants=constants, depth=depth + 1)
    if isinstance(value, torch.Tensor):
        if value.device.type != 'cpu' or value.layout != torch.strided:
            raise ValueError("tree tensors must be dense CPU tensors")
        return function(value)
    if type(value) is tuple:
        return tuple(recurse(child) for child in value)
    if type(value) is list:
        return [recurse(child) for child in value]
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise ValueError("tensor-tree dictionary keys must be strings")
        return {key: recurse(child) for key, child in value.items()}
    if constants and (value is None or type(value) in (bool, int, str, float)):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("static float arguments must be finite")
        return value
    raise ValueError("expected tensors, plain tuple/list/dict containers, or scalar constants")


def tensor_leaves(value, *, constants=True):
    leaves = []
    map_tree(value, lambda tensor: leaves.append(tensor), constants=constants)
    return leaves


def tree_signature(value, *, constants=True):
    """Include container types/order and static values in the rank contract."""
    def describe(node, depth=0):
        if isinstance(node, torch.Tensor):
            return ('tensor', tuple(node.shape), str(node.dtype), node.requires_grad)
        if type(node) is dict:
            return ('dict', tuple((key, describe(child, depth + 1)) for key, child in node.items()))
        if type(node) in (list, tuple):
            return (type(node).__name__, tuple(describe(child, depth + 1) for child in node))
        return (type(node).__name__, node)
    map_tree(value, lambda tensor: tensor, constants=constants)
    return describe(value)
