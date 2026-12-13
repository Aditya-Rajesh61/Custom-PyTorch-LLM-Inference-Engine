"""Custom KV-Cache manager wrapping Hugging Face's DynamicCache."""

from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache


class KVCacheManager:
    """Manages a per-generation KV-Cache with inspection and rollback support.

    Wraps ``transformers.cache_utils.DynamicCache`` so it plugs cleanly into
    Qwen3 (and other Hugging Face causal LMs) while exposing explicit lifecycle,
    memory accounting, and truncation primitives (used on Day 4 for speculative
    decoding KV-cache rollback).
    """

    def __init__(self) -> None:
        self.cache: DynamicCache = DynamicCache()

    def reset(self) -> None:
        """Initialize a fresh, empty DynamicCache."""
        self.cache = DynamicCache()

    def get_seq_length(self) -> int:
        """Return the current number of cached sequence tokens."""
        return int(self.cache.get_seq_length())

    def truncate(self, new_length: int) -> None:
        """Truncate cached Key and Value tensors down to ``new_length`` tokens.

        Supports both Transformers v5 (``DynamicCache.layers`` where ``crop``
        takes a negative ``tokens_to_remove`` delta) and Transformers v4
        (``key_cache`` / ``value_cache`` where ``crop`` takes ``max_length``).

        Args:
            new_length: Target sequence length to keep (``>= 0``).
        """
        if new_length < 0:
            raise ValueError(f"new_length must be >= 0, got {new_length}.")

        current_length = self.get_seq_length()
        if new_length >= current_length:
            return

        if new_length == 0:
            self.reset()
            return

        if hasattr(self.cache, "layers"):
            # Transformers v5+: crop expects a negative number of tokens to remove.
            tokens_to_remove = current_length - new_length
            self.cache.crop(-tokens_to_remove)
        elif hasattr(self.cache, "crop"):
            # Transformers v4: crop expects the absolute target max_length.
            self.cache.crop(new_length)
        else:
            # Fallback: slice legacy key_cache / value_cache tensors directly.
            for idx in range(len(self.cache.key_cache)):
                self.cache.key_cache[idx] = self.cache.key_cache[idx][..., :new_length, :]
                self.cache.value_cache[idx] = self.cache.value_cache[idx][..., :new_length, :]

    def memory_mb(self) -> float:
        """Return the exact memory footprint (in MB) of all cached Key/Value tensors."""
        total_bytes = 0

        if hasattr(self.cache, "layers"):
            for layer in self.cache.layers:
                keys = getattr(layer, "keys", None)
                values = getattr(layer, "values", None)
                if isinstance(keys, torch.Tensor):
                    total_bytes += keys.numel() * keys.element_size()
                if isinstance(values, torch.Tensor):
                    total_bytes += values.numel() * values.element_size()
        else:
            for tensor in getattr(self.cache, "key_cache", []):
                if isinstance(tensor, torch.Tensor):
                    total_bytes += tensor.numel() * tensor.element_size()
            for tensor in getattr(self.cache, "value_cache", []):
                if isinstance(tensor, torch.Tensor):
                    total_bytes += tensor.numel() * tensor.element_size()

        return total_bytes / (1024.0 * 1024.0)
