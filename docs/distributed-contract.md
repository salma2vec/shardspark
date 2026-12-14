# Execution and evidence contract

ShardSpark implements one fully sharded group for dense, trainable float32/64
CPU parameters over Gloo. Persistent model parameters, parameter gradients and
elementwise optimizer state use one padded local shard. Forward reconstructs
full weights for `torch.func.functional_call`; non-reentrant checkpointing
regathers them during backward. Full local gradients are transient. The
reduce-scatter reference uses one blocking SUM reduction per shard owner.

## Identity ties and structured calls

Two names referring to the same `Parameter` share one canonical flat interval.
Every functional alias receives the same view object, so all uses accumulate
into one gradient and optimizer slot. Distinct Parameters sharing storage are
rejected: their optimizer semantics are not identity tying. Full checkpoints
include aliases and reject inconsistent values. Local tied checkpoints include
the alias graph; historical untied version-1 metadata remains unchanged.

Arguments and outputs may be plain tuple/list/string-keyed-dict trees containing
dense CPU tensors and immutable scalar constants. Container types, insertion
order, shapes, dtypes, gradient flags and static values are compared across ranks.
Inputs are structurally copied for each recomputation. At least one tensor input
and output is required. All parameters must occur in the returned autograd graph.
Use one combined backward per microbatch; repeated backward, simultaneous live
forwards, parameter mutation and higher-order differentiation remain unsupported.

## State and measurement

Restore model, elementwise optimizer and CPU RNG state between updates after
`zero_grad(set_to_none=True)`. Restoration validates metadata, finite tensors,
zero shard padding, moment shapes and RNG state before committing. A rejected
restore preserves model, optimizer, mode and RNG. Full model checkpoints may
change world size; local optimizer checkpoints may not.

`communication_report` records semantic events and actual backend API-call
counts. Submitted tensor bytes count local operand sizes, including every
owner-directed reduction. They are not wire traffic: Gloo algorithms, packet
headers, replication and object-preflight serialization are not inferred.
Object preflights have call counts only. Single-rank tensor copies have zero
backend calls. Traces are opt-in; default aggregate accounting stays bounded.

`storage_report` measures unique tensor allocations at the time of the call.
Views/aliases are deduplicated; shard padding is included. It excludes Python
objects, backend buffers, activations and temporary full tensors. It is not
process RSS or peak-memory evidence. The parity oracle in the experiment also
holds a full reference model, outside the wrapper's reported allocations.

## Validation and scope

The suite compares float64 outputs, gradients, AdamW updates, accumulation,
clipping and checkpoint continuation against an unsharded reference. Real
two-rank tests add uneven padding, tie-graph mismatch, keyword-contract mismatch
and exact communication-operand counts. They fail rather than skip when sockets
are unavailable. A successful single-rank run alone is not distributed evidence.

Buffers, frozen/sparse parameters, GPU/NCCL, mixed precision, nested wrappers,
parametrizations, optimizer resharding and communication overlap remain outside
this implementation. Forward must be replayable and side-effect free.

## Research context

[SimpleFSDP (Zhang et al., 2024)](https://arxiv.org/html/2411.00284v2) exposes
communication and recomputation to a compiler and optimizes overlap/bucketing.
It motivates making execution visible. ShardSpark adds an inspectable eager
reference and correctness tests; it does not implement SimpleFSDP, DTensor,
compiler scheduling or the paper's GPU speedups.

[PyTorch 2.15 functional_call](https://docs.pytorch.org/docs/2.15/generated/torch.func.functional_call.html)
defines tied-weight substitution. ShardSpark explicitly maps every alias to one
view with `tie_weights=False`, after restoring the template's identity graph.
[FSDP2](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html) is the
production comparison point, not a claimed performance target achieved here.
Future overlap or bucket scheduling work must compare real backend behavior
under equal models, batching and memory scope before making efficiency claims.
