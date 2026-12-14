"""A small, deliberately CPU-only fully sharded data-parallel implementation."""

from .fsdp import FSDP

__all__ = ["FSDP"]
__version__ = "0.2.0"
