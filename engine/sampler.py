"""Manual token sampling strategies implemented in pure PyTorch."""

from __future__ import annotations

import torch


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> torch.Tensor:
    """Sample the next token ID from raw next-token logits.

    Args:
        logits: Unnormalized next-token logits of shape ``(batch_size, vocab_size)``.
            Converted to ``float32`` internally for numerical stability.
        temperature: Sampling temperature. Values ``<= 0.0`` select greedy decoding
            (argmax). Positive values scale logits before softmax.
        top_p: Cumulative probability threshold for nucleus (top-p) sampling in
            ``(0.0, 1.0]``. Ignored during greedy decoding.

    Returns:
        Tensor of sampled token IDs with shape ``(batch_size, 1)`` and dtype ``torch.long``.
    """
    if logits.ndim != 2:
        raise ValueError(
            f"Expected logits of shape (batch_size, vocab_size), got {tuple(logits.shape)}."
        )

    # Compute sampling in float32 for numerical stability (e.g., when model runs in fp16).
    logits = logits.float()

    # Greedy decoding when temperature <= 0.0.
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}.")

    # Apply temperature scaling and convert logits into a probability distribution.
    scaled_logits = logits / temperature
    probs = torch.softmax(scaled_logits, dim=-1)

    if top_p < 1.0:
        # Sort probabilities in descending order to form the smallest nucleus >= top_p.
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Shift the mask right by one so we keep the first token that crosses top_p,
        # and always keep the top-1 token (index 0) even if its probability > top_p.
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        filtered_probs = sorted_probs.masked_fill(sorted_mask, 0.0)
        # Renormalize the truncated distribution before multinomial sampling.
        filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)

        sampled_sorted_idx = torch.multinomial(filtered_probs, num_samples=1)
        return torch.gather(sorted_indices, dim=-1, index=sampled_sorted_idx)

    return torch.multinomial(probs, num_samples=1)
