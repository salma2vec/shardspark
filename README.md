# ShardSpark

Fully sharded data-parallel training, implemented from the collectives up in PyTorch.

ShardSpark partitions parameters, gradients, and elementwise optimizer state across CPU/Gloo ranks. Each rank owns a padded flat shard. Forward gathers the weights and calls the model functionally; backward replays the forward, then averages and distributes gradients through owner-wise SUM reductions. Only the owned parameter and gradient shards persist between steps.

The implementation includes microbatch accumulation, global gradient clipping, rank-local model/optimizer/RNG checkpoints, and full-model import/export. It is independent code, not a wrapper around PyTorch FSDP.

## Run

Python 3.11 is covered by CI. Run from the repository root:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/train_mlp.py --steps 20
python -m pytest -q
```

A direct `python examples/train_mlp.py --steps 20` runs the single-process reference. Tiny causal and masked-token Transformer examples are also included.

## Verified behavior

[CI passed all 20 tests](https://github.com/salma2vec/shardspark/actions/runs/49376175972), including real two-rank comparisons against an unsharded float64 model across AdamW updates, accumulation, clipping, padding, and checkpoint restoration. All three examples passed with two ranks; an installed-wheel smoke test passed outside the checkout.

Use equal-sized rank batches, untied dense trainable float32/64 parameters, a replayable forward without registered buffers, and one tensor output. Create one optimizer group after wrapping. Full parameters and local gradients still exist transiently; this whole-model CPU reference measures correctness, with no GPU throughput or peak-memory result.

Implementation: [FSDP lifecycle](src/shardspark/fsdp.py) / [collectives](src/shardspark/_collectives.py). References: [PyTorch collectives](https://docs.pytorch.org/docs/stable/distributed.html), [functional calls](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html), [checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html), and [FSDP](https://docs.pytorch.org/docs/stable/fsdp.html). [MIT license](LICENSE).
