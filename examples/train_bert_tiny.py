import os
import torch
import torch.nn as nn
from shardspark import FSDP, FSDPConfig
from shardspark.utils import init_distributed, get_rank

class TinyBERT(nn.Module):
    def __init__(self, vocab=30522, d=256, n=4, h=4, max_len=128):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        encoder_layer = nn.TransformerEncoderLayer(d, h, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n)
        self.cls = nn.Linear(d, 2)

    def forward(self, x):
        B, T = x.shape
        x = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        x = self.encoder(x)
        return self.cls(x[:, 0])

def main():
    init_distributed()
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu"
    model = TinyBERT().to(device)
    model = FSDP(model, FSDPConfig(fp16=True))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(50):
        x = torch.randint(0, 30522, (16, 64), device=device)
        y = torch.randint(0, 2, (16,), device=device)
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if get_rank() == 0 and step % 10 == 0:
            print("step", step, "loss", float(loss))

if __name__ == "__main__":
    main()
