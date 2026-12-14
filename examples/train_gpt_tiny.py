"""A tiny causal transformer trained on synthetic next-token prediction."""

from tiny_language import train

if __name__ == "__main__":
    train(causal=True)
