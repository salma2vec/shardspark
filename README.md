# ShardSpark

An inspectable CPU implementation of fully sharded training, with tied weights, structured model calls and explicit communication accounting.

ShardSpark stores one unique parameter shard per rank. A functional forward gathers temporary full weights; checkpoint recomputation regathers them for backward, then owner-directed reductions average and shard the gradients. Identity-tied parameters share one flat interval and optimizer state. Nested tensor inputs, keyword arguments and tensor-tree outputs retain their structure through recomputation.

The implementation checks cross-rank contracts before tensor collectives. Local model/optimizer/RNG checkpoints validate before restoration; portable full-model checkpoints retain and check tied aliases. Communication reports distinguish backend calls from local operand bytes. Storage reports deduplicate actual persistent allocations and include padding.

## Run

Python 3.10+ / CPU PyTorch 2.5+ / Gloo. The recorded environment uses PyTorch 2.15.0.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m shardspark.experiment --output artifacts/one-rank.json
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module shardspark.experiment --output artifacts/two-rank.json
```

Retain the wrapper for forward calls and create the optimizer afterward: `wrapped = FSDP(model)`; `optimizer = torch.optim.AdamW(wrapped.parameters())`.

## Evidence and scope

Tests compare outputs, gradients, AdamW updates and checkpoint continuation against an unsharded float64 reference. Three real two-rank tests cover accumulation, uneven shards, tied models, structured calls and synchronized failures. CI also records the complete distributed audit. The [single-rank reference](examples/results/single-rank-audit.json) is retained separately.

This is one blocking sharding group for dense trainable CPU parameters. It does not support buffers, GPU/NCCL, mixed precision or optimizer resharding. Operand bytes are not network traffic; persistent allocation counts are not peak memory. Read the [execution contract and research context](docs/distributed-contract.md). [MIT license](LICENSE).
