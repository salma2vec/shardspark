"""One flat sharding group, first-order autograd, CPU/Gloo only.

Persistent parameters, parameter gradients, and elementwise optimizer state are
sharded. A functional call uses temporary full parameters. Non-reentrant
checkpointing releases saved full-weight tensors after forward and recomputes
them (including all-gather) for backward. This trades compute for a small,
auditable implementation; it is not a production performance implementation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Mapping
import weakref

import torch
from torch import nn
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from ._collectives import all_gather_shards, reduce_scatter_mean
from ._tree import map_tree, tensor_leaves, tree_signature
from .audit import CommunicationLedger, state_tensors, tensor_storage_bytes


@dataclass(frozen=True)
class _ParameterSpec:
    name: str
    shape: tuple[int, ...]
    offset: int
    numel: int


@dataclass
class _Call:
    parameter_version: int
    parameter_nodes: dict[str, Any] = field(default_factory=dict)
    gathers: int = 0
    finished: bool = False


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shard, owner, call):
        ctx.owner = weakref.ref(owner)
        ctx.call = call
        owner._stats["all_gathers"] += 1
        call.gathers += 1
        result = all_gather_shards(shard, owner.world_size, owner._group)
        owner._record_gather(shard, "forward" if call.gathers == 1 else "recompute")
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, full_gradient):
        owner = ctx.owner()
        if owner is None:
            raise RuntimeError("the FSDP wrapper must remain alive through backward")
        call = ctx.call
        error = None
        if call.finished or owner._pending is not call:
            error = "repeated backward/retain_graph is unsupported"
        elif owner.flat_shard._version != call.parameter_version:
            error = "parameters changed between forward and backward"
        elif full_gradient.layout != torch.strided:
            error = "sparse parameter gradients are unsupported"
        owner._contract("backward", error)
        local_gradient = reduce_scatter_mean(
            full_gradient.contiguous(), owner.rank, owner.world_size, owner._group
        )
        owner._stats["reduce_scatters"] += 1
        owner._ledger.record("reduce", "backward", calls=owner.world_size if owner.world_size > 1 else 0,
                             operand_bytes=full_gradient.numel() * full_gradient.element_size() if owner.world_size > 1 else 0,
                             result_bytes=local_gradient.numel() * local_gradient.element_size())
        call.finished = True
        owner._pending = None
        return local_gradient, None, None


class _RecomputeAnchor(torch.autograd.Function):
    """Force one regather on every backward, even for add-only model graphs.

    checkpoint intercepts save_for_backward, so this does not retain the full
    parameter allocation after forward. Accessing the saved value in backward
    causes the checkpointed function to recompute before the reduce-scatter.
    """

    @staticmethod
    def forward(ctx, output, full_parameters):
        ctx.save_for_backward(full_parameters)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        _ = ctx.saved_tensors
        return gradient, None


class FSDP(nn.Module):
    """Fully shard one CPU module over the default Gloo process group.

    Construct the optimizer *after* wrapping: ``AdamW(wrapped.parameters())``.
    The wrapped module is consumed: its original parameter storage is replaced
    with meta tensors, and only ``flat_shard`` is registered on this wrapper.

    Supported: dense, identity-tied or untied, trainable float32/float64 CPU parameters; no
    buffers; CPU tensor trees and scalar keyword arguments; tensor-tree outputs; all parameters
    participating in each forward. Gradient accumulation uses one backward per
    microbatch. The module's forward must be side-effect free and replayable.
    Torch CPU RNG (e.g. dropout) is preserved during recomputation.

    All ranks must call collective operations in the same order. Without an
    initialized process group, the wrapper operates as a one-rank reference.
    """

    def __init__(self, module: nn.Module, *, record_communication=False):
        super().__init__()
        self._group = dist.group.WORLD if dist.is_initialized() else None
        self.world_size = dist.get_world_size() if self._group is not None else 1
        self.rank = dist.get_rank() if self._group is not None else 0
        self._pending = None
        self._ledger = CommunicationLedger(record_communication is True)
        self._stats = {"all_gathers": 0, "reduce_scatters": 0}

        parameters = []
        specs = []
        aliases = []
        unique_parameters = []
        error = None
        try:
            if type(record_communication) is not bool:
                raise ValueError("record_communication must be a boolean")
            if self._group is not None and dist.get_backend(self._group) != "gloo":
                raise ValueError("only the default Gloo process group is supported")
            if not isinstance(module, nn.Module) or isinstance(module, FSDP):
                raise ValueError("expected an unwrapped torch.nn.Module")
            if any(isinstance(m, FSDP) for m in module.modules()):
                raise ValueError("nested FSDP wrappers are unsupported")
            if list(module.named_buffers(remove_duplicate=False)):
                raise ValueError("buffers are unsupported (including BatchNorm running statistics)")
            parameters = list(module.named_parameters(remove_duplicate=False))
            if not parameters:
                raise ValueError("the module has no parameters")
            identities, storage_pointers = {}, set()
            dtypes = set()
            offset = 0
            for name, parameter in parameters:
                if not parameter.requires_grad:
                    raise ValueError(f"frozen parameter is unsupported: {name}")
                if parameter.device.type != "cpu" or parameter.layout != torch.strided:
                    raise ValueError("parameters must be dense CPU tensors")
                if parameter.dtype not in (torch.float32, torch.float64):
                    raise ValueError("parameters must use float32 or float64")
                if not parameter.is_contiguous() or not parameter.numel():
                    raise ValueError("parameters must be nonempty and contiguous")
                pointer = parameter.untyped_storage().data_ptr()
                if id(parameter) in identities:
                    aliases.append((name, identities[id(parameter)]))
                    continue
                if pointer in storage_pointers:
                    raise ValueError("distinct parameters with shared parameter storage are unsupported")
                identities[id(parameter)] = name
                unique_parameters.append((name, parameter))
                storage_pointers.add(pointer)
                dtypes.add(parameter.dtype)
                specs.append(_ParameterSpec(name, tuple(parameter.shape), offset, parameter.numel()))
                offset += parameter.numel()
            if len(dtypes) != 1:
                raise ValueError("all parameters must have the same dtype")
            for child in module.modules():
                if hasattr(child, "parametrizations"):
                    raise ValueError("parameter parametrizations are unsupported")
                if isinstance(child, (nn.Embedding, nn.EmbeddingBag)):
                    if child.sparse or child.max_norm is not None:
                        raise ValueError("sparse or max_norm embeddings are unsupported")
        except (ValueError, TypeError, RuntimeError) as exc:
            error = str(exc)

        signature = [(s.name, s.shape, s.numel) for s in specs]
        dtype_name = str(parameters[0][1].dtype) if parameters else None
        self._contract("construct", error, (signature, dtype_name, aliases))
        self._specs = tuple(specs)
        self._aliases = tuple(aliases)
        self.numel = sum(s.numel for s in specs)
        self.shard_size = math.ceil(self.numel / self.world_size)
        self.padded_numel = self.shard_size * self.world_size
        self.local_numel = max(0, min(self.shard_size, self.numel - self.rank * self.shard_size))
        self._dtype = parameters[0][1].dtype
        flat = torch.zeros(self.padded_numel, dtype=self._dtype)
        flat[:self.numel].copy_(torch.cat([p.detach().reshape(-1) for _, p in unique_parameters]))
        if self.world_size > 1:
            dist.broadcast(flat, src=0, group=self._group)
            self._ledger.record("broadcast", "initialize", calls=1, operand_bytes=flat.numel() * flat.element_size())
        self.flat_shard = nn.Parameter(flat.chunk(self.world_size)[self.rank].clone())
        # Not registered as a child: optimizers/state_dict must see only the
        # local shard, not even the template's storage-free meta parameters.
        object.__setattr__(self, "_template", module.to(device="meta"))
        # Module._apply may replace a tied Parameter separately in child modules.
        # Rebind aliases so forward identity tests see the original tie graph.
        for alias, canonical in self._aliases:
            parent, _, leaf = alias.rpartition(".")
            target = self._template.get_submodule(parent) if parent else self._template
            target._parameters[leaf] = self._template.get_parameter(canonical)
        self.train(module.training)

    def _contract(self, operation, error=None, details=None):
        """Propagate preflight failures to all ranks before tensor collectives."""
        if self._group is not None and (
            not dist.is_initialized() or dist.group.WORLD is not self._group
        ):
            raise RuntimeError("the process group used to construct FSDP is no longer active")
        if self._group is None and dist.is_initialized():
            raise RuntimeError("initialize the process group before constructing FSDP")
        local = {"operation": operation, "error": error, "details": details}
        gathered = [local]
        if self.world_size > 1:
            gathered = [None] * self.world_size
            dist.all_gather_object(gathered, local, group=self._group)
            self._ledger.record("object_preflight", operation, calls=1, opaque=True)
        errors = [f"rank {i}: {x['error']}" for i, x in enumerate(gathered) if x["error"]]
        if errors:
            raise ValueError("; ".join(errors))
        if any(x["operation"] != operation for x in gathered):
            raise RuntimeError("ranks called different collective operations")
        if any(x["details"] != details for x in gathered):
            raise ValueError(f"ranks disagree on the {operation} contract")

    def _record_gather(self, shard, phase):
        self._ledger.record("all_gather", phase, calls=int(self.world_size > 1),
                            operand_bytes=shard.numel() * shard.element_size() if self.world_size > 1 else 0,
                            result_bytes=shard.numel() * shard.element_size() * self.world_size)

    @property
    def communication_report(self):
        return self._ledger.report()

    def storage_report(self, optimizer=None):
        """Snapshot persistent allocations; excludes saved activations/temporaries.

        This is neither peak memory nor a process RSS measurement. Category
        totals may overlap for unusual optimizer views; unique_total_bytes
        deduplicates storage across all reported categories.
        """
        if optimizer is not None:
            self._check_optimizer(optimizer)
        parameters = list(self.parameters())
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        state = state_tensors(optimizer.state) if optimizer is not None else []
        return {
            'rank': self.rank, 'world_size': self.world_size,
            'unique_model_elements': self.numel, 'local_owned_elements': self.local_numel,
            'local_padding_elements': self.shard_size - self.local_numel,
            'parameter_bytes': tensor_storage_bytes(parameters),
            'gradient_bytes': tensor_storage_bytes(gradients),
            'optimizer_bytes': tensor_storage_bytes(state),
            'unique_total_bytes': tensor_storage_bytes(parameters + gradients + state),
            'full_parameter_materialization_bytes': self.padded_numel * self.flat_shard.element_size(),
            'parameter_aliases': list(self._aliases),
            'scope': 'Persistent tensor allocations at call time; excludes Python state, backend buffers, activations and temporary full weights/gradients.',
        }

    @property
    def collective_counts(self):
        """Semantic forward/backward collectives; excludes initialization/checkpoints."""
        return dict(self._stats)

    def _apply(self, fn, recurse=True):
        raise RuntimeError("move/cast the original CPU model before wrapping it")

    def train(self, mode=True):
        if self._pending is not None and mode != self.training:
            raise RuntimeError("do not change training mode before backward finishes")
        super().train(mode)
        if hasattr(self, "_template"):
            self._template.train(mode)
        return self

    def _functional_forward(self, shard, call, inputs, kwargs):
        full = _Gather.apply(shard, self, call)
        parameters = {
            s.name: full.narrow(0, s.offset, s.numel).view(s.shape) for s in self._specs
        }
        if call.gathers == 1 and torch.is_grad_enabled():
            call.parameter_nodes = {name: p.grad_fn for name, p in parameters.items()}
        for alias, canonical in self._aliases:
            parameters[alias] = parameters[canonical]
        version = full._version
        output = functional_call(self._template, parameters,
                                 map_tree(inputs, lambda tensor: tensor),
                                 map_tree(kwargs, lambda tensor: tensor),
                                 tie_weights=False, strict=True)
        if full._version != version:
            raise ValueError("forward must not mutate parameters")
        leaves = tensor_leaves(output)
        if not leaves:
            raise ValueError("forward must return at least one tensor")
        for tensor in leaves:
            if tensor.untyped_storage().data_ptr() == full.untyped_storage().data_ptr():
                raise ValueError("the output must not alias parameter storage")
        if torch.is_grad_enabled():
            return map_tree(output, lambda tensor: _RecomputeAnchor.apply(tensor, full))
        return output

    @staticmethod
    def _unused_parameters(output, expected_nodes):
        reached = set()
        stack = [tensor.grad_fn for tensor in tensor_leaves(output)]
        while stack:
            node = stack.pop()
            if node is None or node in reached:
                continue
            reached.add(node)
            stack.extend(n for n, _ in node.next_functions)
        return [name for name, node in expected_nodes.items() if node not in reached]

    def forward(self, *inputs, **kwargs):
        error = None
        if self._pending is not None:
            error = "finish backward before the next forward (accumulate one microbatch at a time)"
        elif torch.is_autocast_enabled("cpu"):
            error = "autocast/mixed precision is unsupported"
        signature = None
        try:
            inputs, kwargs = map_tree((inputs, kwargs), lambda tensor: tensor)
            if not tensor_leaves((inputs, kwargs)):
                raise ValueError("at least one tensor input is required")
            signature = tree_signature((inputs, kwargs))
        except (ValueError, TypeError, RuntimeError) as exc:
            error = str(exc)
        tracking = torch.is_grad_enabled()
        self._contract("forward", error, (signature, tracking, self.training))
        call = _Call(self.flat_shard._version)
        self._pending = call if tracking else None
        output, error = None, None
        try:
            if tracking:
                with set_checkpoint_early_stop(False):
                    output = checkpoint(
                        self._functional_forward, self.flat_shard, call, inputs, kwargs,
                        use_reentrant=False, preserve_rng_state=True
                    )
                unused = self._unused_parameters(output, call.parameter_nodes)
                if unused:
                    raise ValueError("every parameter must participate in forward; unused: " + ", ".join(unused))
            else:
                output = self._functional_forward(self.flat_shard, call, inputs, kwargs)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            call.parameter_nodes.clear()
        try:
            output_signature = tree_signature(output) if output is not None else None
            self._contract("forward_result", error, output_signature)
        except Exception:
            self._pending = None
            raise
        return output

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float, error_if_nonfinite: bool = True):
        """Clip the global L2 norm of the already averaged, sharded gradient."""
        error = None
        if self._pending is not None:
            error = "finish backward before clipping gradients"
        elif self.flat_shard.grad is None:
            error = "no gradient is available"
        elif not math.isfinite(max_norm) or max_norm < 0:
            error = "max_norm must be finite and nonnegative"
        self._contract("clip_grad_norm", error, (max_norm, error_if_nonfinite))
        gradient = self.flat_shard.grad
        total = gradient[:self.local_numel].double().square().sum()
        if self.world_size > 1:
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self._group)
            self._ledger.record("all_reduce", "clip_grad_norm", calls=1, operand_bytes=total.element_size())
        norm = total.sqrt()
        if error_if_nonfinite and not torch.isfinite(norm):
            raise ValueError("the global gradient norm is non-finite")
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        gradient.mul_(scale.to(gradient.dtype))
        return norm

    def get_extra_state(self):
        state = {"version": 2 if self._aliases else 1, "rank": self.rank, "world_size": self.world_size,
                 "numel": self.numel, "shard_size": self.shard_size,
                 "dtype": str(self._dtype),
                 "parameters": [(s.name, s.shape, s.offset, s.numel) for s in self._specs]}
        if self._aliases:
            state["aliases"] = self._aliases
        return state

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("local checkpoint rank/world size/parameter metadata does not match")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self._pending is not None:
            raise RuntimeError("finish backward before loading state")
        if not strict or assign:
            raise ValueError("only strict=True, assign=False is supported")
        if set(state_dict) != {"flat_shard", "_extra_state"}:
            raise ValueError("expected a local FSDP state_dict with flat_shard and _extra_state")
        self.set_extra_state(state_dict["_extra_state"])
        shard = state_dict["flat_shard"]
        if (not isinstance(shard, torch.Tensor) or shard.shape != self.flat_shard.shape
                or shard.dtype != self._dtype or shard.device.type != "cpu"):
            raise ValueError("local checkpoint shard shape/dtype does not match")
        if not bool(torch.isfinite(shard).all()) or bool((shard[self.local_numel:] != 0).any()):
            raise ValueError("local checkpoint must be finite with zero padding")
        result = super().load_state_dict(state_dict, strict=True, assign=False)
        self.zero_grad(set_to_none=True)
        return result

    @torch.no_grad()
    def full_state_dict(self, rank0_only=True):
        """Collective: export ordinary unflattened weights, without padding."""
        self._contract("full_state_dict", "finish backward first" if self._pending else None, rank0_only)
        full = all_gather_shards(self.flat_shard, self.world_size, self._group)
        self._record_gather(self.flat_shard, "full_state_dict")
        if rank0_only and self.rank != 0:
            return {}
        state = {s.name: full.narrow(0, s.offset, s.numel).view(s.shape).clone() for s in self._specs}
        for alias, canonical in self._aliases:
            state[alias] = state[canonical]
        return state

    @torch.no_grad()
    def load_full_state_dict(self, state: Mapping[str, torch.Tensor] | None):
        """Collective: rank 0 supplies ordinary full weights; other ranks use None.

        Full *model* checkpoints can load with a different world size. Local
        optimizer checkpoints cannot; optimizer resharding is not implemented.
        """
        error = "finish backward first" if self._pending else None
        full = torch.zeros(self.padded_numel, dtype=self._dtype)
        if self.rank == 0 and error is None:
            try:
                names = {s.name for s in self._specs} | {alias for alias, _ in self._aliases}
                if state is None or set(state) != names:
                    raise ValueError("full checkpoint parameter names do not match")
                for alias, canonical in self._aliases:
                    left, right = state[alias], state[canonical]
                    if (not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor)
                            or left.dtype != right.dtype or left.shape != right.shape
                            or left.device != right.device or not torch.equal(left, right)):
                        raise ValueError(f"tied checkpoint aliases disagree: {alias}, {canonical}")
                for spec in self._specs:
                    tensor = state[spec.name]
                    if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != spec.shape
                            or tensor.dtype != self._dtype or tensor.device.type != "cpu"):
                        raise ValueError(f"full checkpoint shape/dtype/device mismatch: {spec.name}")
                    if not bool(torch.isfinite(tensor).all()):
                        raise ValueError(f"non-finite full checkpoint tensor: {spec.name}")
                    full.narrow(0, spec.offset, spec.numel).copy_(tensor.reshape(-1))
            except (ValueError, TypeError, RuntimeError) as exc:
                error = str(exc)
        self._contract("load_full_state_dict", error)
        if self.world_size > 1:
            dist.broadcast(full, src=0, group=self._group)
            self._ledger.record("broadcast", "load_full_state_dict", calls=1, operand_bytes=full.numel() * full.element_size())
        self.flat_shard.copy_(full.chunk(self.world_size)[self.rank])
        self.zero_grad(set_to_none=True)

    def _check_optimizer(self, optimizer):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        if len(optimizer.param_groups) != 1 or len(parameters) != 1 or parameters[0] is not self.flat_shard:
            raise ValueError("optimizer must have one group containing only wrapped.parameters()")

    def local_checkpoint(self, optimizer):
        """Noncollective, deep-copied model + optimizer + CPU RNG checkpoint.

        Save one file per rank after optimizer.step() and zero_grad(). Partial
        gradient-accumulation windows are rejected rather than silently lost.
        """
        if self._pending is not None or self.flat_shard.grad is not None:
            raise RuntimeError("checkpoint between steps, after zero_grad(set_to_none=True)")
        self._check_optimizer(optimizer)
        return copy.deepcopy({
            "model": self.state_dict(), "optimizer": optimizer.state_dict(),
            "optimizer_type": type(optimizer).__module__ + "." + type(optimizer).__qualname__,
            "torch_rng_state": torch.get_rng_state(), "training": self.training,
        })

    def load_local_checkpoint(self, checkpoint_state, optimizer):
        """Validate all components before replacing live state; rollback on errors."""
        self._check_optimizer(optimizer)
        if self._pending is not None or self.flat_shard.grad is not None:
            raise RuntimeError("restore between steps, after zero_grad(set_to_none=True)")
        if not isinstance(checkpoint_state, dict) or set(checkpoint_state) != {
                "model", "optimizer", "optimizer_type", "torch_rng_state", "training"}:
            raise ValueError("invalid checkpoint fields")
        expected = type(optimizer).__module__ + "." + type(optimizer).__qualname__
        if checkpoint_state["optimizer_type"] != expected:
            raise ValueError("checkpoint optimizer type does not match")
        if type(checkpoint_state["training"]) is not bool:
            raise ValueError("checkpoint training mode must be boolean")
        rng = checkpoint_state["torch_rng_state"]
        try:
            torch.Generator().set_state(rng)
        except (TypeError, RuntimeError) as exc:
            raise ValueError("invalid CPU RNG state") from exc
        # Optimizer loaders may defer bad tensor shapes until step(). Check an
        # isolated copy and inspect elementwise state before touching live data.
        trial = copy.deepcopy(optimizer)
        trial.load_state_dict(copy.deepcopy(checkpoint_state["optimizer"]))
        for state in trial.state.values():
            for key, tensor in state.items():
                if not isinstance(tensor, torch.Tensor):
                    continue
                if tensor.device.type != "cpu" or not bool(torch.isfinite(tensor).all()):
                    raise ValueError("optimizer checkpoint tensors must be finite CPU tensors")
                if key == "step":
                    if tensor.numel() != 1 or float(tensor) < 0:
                        raise ValueError("optimizer step must be a nonnegative scalar")
                elif tensor.shape != self.flat_shard.shape or tensor.dtype != self._dtype:
                    raise ValueError("optimizer checkpoint elementwise tensor shape/dtype does not match shard")
                elif bool((tensor[self.local_numel:] != 0).any()):
                    raise ValueError("optimizer checkpoint padding must be zero")
                if key in ("exp_avg_sq", "max_exp_avg_sq") and bool((tensor < 0).any()):
                    raise ValueError("optimizer second moments must be nonnegative")
        before = self.local_checkpoint(optimizer)
        try:
            self.load_state_dict(checkpoint_state["model"])
            optimizer.load_state_dict(copy.deepcopy(checkpoint_state["optimizer"]))
            torch.set_rng_state(rng)
            self.train(checkpoint_state["training"])
        except Exception:
            self.load_state_dict(before["model"])
            optimizer.load_state_dict(before["optimizer"])
            torch.set_rng_state(before["torch_rng_state"])
            self.train(before["training"])
            raise
