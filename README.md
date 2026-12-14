# ShardSpark

An educational implementation of **fully sharded data-parallel training** in
PyTorch. Parameters, parameter gradients and elementwise optimizer state are
partitioned across ranks. A small CPU/Gloo implementation makes the mathematics,
parameter lifecycle and checkpoint behavior inspectable.

This is a reference implementation with one whole-model sharding group. It is
intended for learning and small correctness experiments. It has no GPU throughput
or peak-memory benchmark, and does not claim production FSDP performance.

## Install and run

Requires Python 3.10+, PyTorch 2.5+ and NumPy 1.26+ (used internally by PyTorch's
object-collective metadata exchange). CI pins Python 3.11, CPU PyTorch 2.15.0,
NumPy 2.2.6 and pytest 9.2.0; other versions are not covered by that configuration.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'

# Single-process reference run, including on machines without Gloo socket access.
python examples/train_mlp.py --steps 20

# Actual two-process CPU/Gloo training.
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/train_mlp.py --steps 20

# Small synthetic transformer examples; no downloaded model or dataset.
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/train_gpt_tiny.py --steps 3
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/train_bert_tiny.py --steps 3
```

The language-model examples are small transformer demonstrations: causal
next-token prediction and bidirectional masked-token prediction. They are not
pretrained GPT/BERT implementations or model-quality benchmarks. Their token and
output embeddings are untied. Causal attention masks future positions.

## Minimal training loop

Initialize the default Gloo process group before wrapping. When no group exists,
the same wrapper runs as a single-rank reference.

```python
import torch
from torch import nn
from shardspark import FSDP
from shardspark.utils import init_distributed, shutdown_distributed

init_distributed()  # reads torchrun's environment; direct python uses one rank
model = FSDP(nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1)))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

optimizer.zero_grad(set_to_none=True)
for _ in range(2):
    x = torch.randn(16, 4)          # each rank supplies its own equal-sized batch
    y = x[:, :1]
    loss = (model(x) - y).square().mean()
    (loss / 2).backward()          # one backward per microbatch
model.clip_grad_norm_(1.0)         # global norm over the disjoint gradient shards
optimizer.step()
optimizer.zero_grad(set_to_none=True)
shutdown_distributed()
```

Create the optimizer **after** wrapping. The wrapper consumes the original
module: original parameters become storage-free meta tensors, retained as a
functional template. Do not reuse the original module or an optimizer created
for it. The wrapper exposes one registered parameter, `flat_shard`.

Use one optimizer group and the same hyperparameters on every rank. SGD, Adam
and AdamW are suitable elementwise optimizers. Per-parameter learning rates,
per-parameter decay exclusions and optimizers that couple different coordinates
are outside the supported contract. Flattening would change those semantics.

## What is sharded

Let a model contain `N` scalar parameters and a group contain `P` ranks. The
implementation pads the flattened model to `P * ceil(N / P)` elements. Rank `r`
owns one contiguous shard of length `ceil(N / P)`. Parameters may cross shard
boundaries; model size does not need to divide evenly by the world size. A rank
can own only padding when `N < P`.

1. **Initialization:** broadcast rank 0's weights, retain the owned shard and
   replace the template's parameters with meta tensors.
2. **Forward:** all-gather the parameter shards, construct shaped views, then
   call the template using `torch.func.functional_call`.
3. **After forward:** non-reentrant activation checkpointing releases saved
   intermediate and full-parameter tensors. Only the local parameter shard
   persists as model state. Inputs and the output remain available to autograd.
4. **Backward:** re-gather the current parameter shards and replay the module's
   forward; compute full local gradients; reduce-scatter their mean so each rank
   retains only its owned parameter-gradient shard.
5. **Optimizer step:** update the local parameter shard. Adam's moment tensors
   also have local-shard size; no full optimizer-state replica is created.

The gradient on rank `r` is

```text
gradient_shard[r] = (1 / P) * sum(local_full_gradient[q][shard r] for q in ranks)
```

For equal-size local batches and a local **mean** loss, this equals the gradient
of the combined global mean loss. Accumulating `K` equal microbatches requires
dividing each local loss by `K`. Unequal rank batch sizes and uneven accumulation
windows require different weighting and are unsupported.

Gloo's native reduce-scatter support varies by PyTorch version. This reference
implements the same reduction-and-distribution operation as one blocking SUM
reduction per owner, followed by division by `P`. Only the owned result is kept.
This is deliberately slower than an optimized native reduce-scatter. See
[`_collectives.py`](src/shardspark/_collectives.py) for the exact operation.

`model.collective_counts` reports semantic parameter gathers and gradient
reduce-scatters performed by forward/backward. One training forward/backward
uses two gathers and one reduce-scatter; inference uses one gather. Initialization
and checkpoint collectives are excluded. Each semantic reduce-scatter contains
`P` owner reductions in this implementation.

### Memory boundaries

Persistent parameter, gradient and Adam moment tensors scale with the shard
size. Full parameters are still materialized while the whole module computes,
and full local gradients exist transiently during backward. Initialization and
full-model checkpoint export also materialize the model. Saved activations are
recomputed to release full weights after forward. This design does **not** make
the peak training memory `1 / P` of an unsharded model; it has one group and no
layer-level communication/computation overlap.

## Supported contract

| Area | Supported |
| --- | --- |
| Runtime | CPU; default Gloo process group; identical program and collective order on every rank |
| Parameters | Dense, contiguous, nonempty, untied, trainable float32 or float64; one common dtype |
| Module | No registered buffers; no parameter parametrizations; side-effect-free, replayable forward |
| Inputs/output | One or more positional CPU tensors with matching shapes/dtypes across ranks; one tensor output |
| Gradients | First-order backward; every parameter participates; one forward then backward per microbatch |
| Accumulation | Equal-size microbatches; every rank participates in every backward |
| Randomness | PyTorch CPU RNG is preserved across checkpoint recomputation, including dropout |
| Optimizer | Created after wrapping; one group; elementwise SGD/Adam/AdamW semantics |
| Checkpoints | Rank-local model + optimizer + CPU RNG; ordinary full-model import/export |

Tied parameters, shared parameter storage, frozen parameters, registered buffers
(including BatchNorm statistics), sparse gradients, mixed precision/autocast,
GPU/NCCL, custom subgroups, nested wrapping, higher-order gradients,
`retain_graph`/repeated backward, parameter mutation during forward, output views
of parameter storage, kwargs/nested inputs and multiple outputs are unsupported.
Constructor and call-boundary checks reject common violations. The code cannot
prove arbitrary Python forwards are replayable: do not mutate input tensors,
Python state or external state in forward, and do not use non-Torch randomness
there. Parameters must not be updated between forward and backward.

Contract errors are exchanged before tensor collectives so mismatched parameter
layouts, input signatures or API operations fail on all ranks. This is not a
general distributed fault-tolerance mechanism: a crashed rank, rank-dependent
control flow inside backward, missing collective call or changed replay behavior
can still fail or time out. All ranks must finish the same sequence.

## Checkpoints

Save one rank-local checkpoint per rank **between steps**, after
`optimizer.zero_grad(set_to_none=True)`. Partial gradient-accumulation windows
are rejected because gradients are not part of this checkpoint format.

```python
torch.save(model.local_checkpoint(optimizer), f"rank{model.rank}.pt")

# Construct the same architecture, world size, rank mapping and optimizer type.
checkpoint = torch.load(f"rank{model.rank}.pt", weights_only=True)
model.load_local_checkpoint(checkpoint, optimizer)
```

Local checkpoint metadata validates parameter names, shapes, dtype, rank and
world size. It includes optimizer state, training/evaluation mode and the Torch
CPU RNG state. It does not include the data loader, sampler position, Python or
NumPy RNG, learning-rate scheduler or separate `torch.Generator` objects. Save
those separately if exact application-level resumption requires them.

For ordinary unflattened model weights, every rank calls export/import; only
rank 0 supplies the input dictionary:

```python
state = model.full_state_dict()     # dictionary on rank 0; {} on other ranks
if model.rank == 0:
    torch.save(state, "full_model.pt")

state = torch.load("full_model.pt", weights_only=True) if model.rank == 0 else None
model.load_full_state_dict(state)
```

Full-model weights can load at a different world size and into the original
ordinary module. Local optimizer state cannot be resharded; recreate the
optimizer when loading full model weights for a new run. `state_dict()` itself
is rank-local and includes only `flat_shard` plus its metadata; it is not an
ordinary unsharded module's state dictionary.

## Tests

```bash
python -m pytest -q                      # includes real two-process tests
python -m pytest -q -m 'not distributed' # single-process subset for socket-restricted sandboxes
python -m pytest -q -m distributed      # actual two-rank Gloo gates
python -m build --wheel
```

The two-rank suite compares a padded eleven-parameter model against an unsharded
float64 reference over multiple AdamW steps. It checks forward values, averaged
gradients, microbatch accumulation, global gradient clipping, local Adam state,
padding, full-model checkpoints across world sizes and the next update after
rank-local model/optimizer restoration. It also exercises a rank owning only
padding and mismatched rank contracts. Single-process tests cover dropout RNG
replay and unsupported parameter layouts. CI runs the complete suite, all three
examples with two ranks and an installed-wheel smoke test outside the checkout.

Distributed tests do not auto-skip when sockets are unavailable. Passing only
the single-process subset does not establish distributed correctness. No
performance or multi-node result is implied by the correctness suite.

## Implementation references

- [PyTorch distributed collectives](https://docs.pytorch.org/docs/stable/distributed.html)
- [Functional module calls](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html)
- [Non-reentrant activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)
- [PyTorch's production FSDP implementation](https://docs.pytorch.org/docs/stable/fsdp.html)

MIT licensed. The implementation is independent educational code, not a wrapper
around PyTorch FSDP or DDP.
