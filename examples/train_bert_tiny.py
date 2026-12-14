"""A tiny bidirectional transformer trained on synthetic masked tokens."""

from tiny_language import train

if __name__ == "__main__":
    train(causal=False)
