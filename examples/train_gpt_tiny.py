import math, os
import torch
import torch.nn as nn
from torch.optim import AdamW
from shardspark import FSDP, FSDPConfig
from shardspark.utils import init_distributed, get_rank

class TinyGPT(nn.Module):
    def __init__(self, vocab=50257, d=256, n=4, h=4, max_len=256):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d, nhead=h, batch_first=True)
            for _ in range(n)
        ])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        return self.head(x)

def main():
    init_distributed()
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu"

    model = TinyGPT().to(device)
    model = FSDP(model, FSDPConfig(fp16=True))

    opt = AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    torch.manual_seed(0)
    for step in range(100):
        idx = torch.randint(0, 50257, (8, 64), device=device)
        logits = model(idx)
        loss = loss_fn(logits[:, :-1].reshape(-1, logits.size(-1)), idx[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        model.clip_grad_norm_(1.0)
        opt.step()
        if get_rank() == 0 and step % 10 == 0:
            print(f"step {step} loss {loss.item():.4f}")

if __name__ == "__main__":
    main()
