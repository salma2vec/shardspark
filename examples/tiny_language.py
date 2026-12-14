"""Small transformer demonstrations, not pretrained BERT/GPT reproductions."""

import argparse
import math

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from shardspark import FSDP
from shardspark.utils import get_rank, init_distributed, shutdown_distributed


class AttentionBlock(nn.Module):
    def __init__(self, width=16, heads=2, causal=False):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = [t.view(batch, length, self.heads, width // self.heads).transpose(1, 2)
                   for t in (q, k, v)]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(width // self.heads)
        if self.causal:
            mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        attention = scores.softmax(-1) @ v
        x = x + self.projection(attention.transpose(1, 2).contiguous().view(batch, length, width))
        return x + self.mlp(self.norm2(x))


class TinyLanguageModel(nn.Module):
    def __init__(self, causal, vocabulary=32, sequence_length=8, width=16):
        super().__init__()
        self.tokens = nn.Embedding(vocabulary, width)
        self.positions = nn.Embedding(sequence_length, width)
        self.block = AttentionBlock(width=width, causal=causal)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocabulary, bias=False)
        # Token and output weights are deliberately untied, as required by FSDP.

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.tokens(tokens) + self.positions(positions)
        return self.output(self.norm(self.block(hidden)))


def train(causal):
    parser = argparse.ArgumentParser(description="Tiny causal or masked language-model demo")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(1)
    init_distributed()
    try:
        rank = get_rank()
        torch.manual_seed(13 + rank)
        model = FSDP(TinyLanguageModel(causal=causal))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        generator = torch.Generator().manual_seed(200 + rank)
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            # The sequences follow a predictable cyclic pattern. Token 31 is
            # reserved for masking in the bidirectional demonstration.
            start = torch.randint(0, 30, (4, 1), generator=generator)
            sequence = (start + torch.arange(9)) % 30
            if causal:
                logits = model(sequence[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, 32), sequence[:, 1:].reshape(-1))
            else:
                targets = sequence[:, :8]
                masked = targets.clone()
                masked[:, ::3] = 31
                logits = model(masked)
                loss = F.cross_entropy(logits[:, ::3, :].reshape(-1, 32), targets[:, ::3].reshape(-1))
            loss.backward()
            model.clip_grad_norm_(1.0)
            optimizer.step()
            mean_loss = loss.detach().clone()
            if dist.is_initialized():
                dist.all_reduce(mean_loss)
                mean_loss /= dist.get_world_size()
            if rank == 0:
                print(f"step={step + 1} mean_loss={mean_loss.item():.6f}")
    finally:
        shutdown_distributed()
