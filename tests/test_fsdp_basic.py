import torch
import torch.nn as nn
from shardspark import FSDP

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(16, 16)
    def forward(self, x):
        return self.l(x)

def test_forward_backward():
    m = FSDP(M())
    x = torch.randn(2, 16)
    y = m(x).sum()
    y.backward()
    for p in m.parameters():
        assert p.grad is not None
