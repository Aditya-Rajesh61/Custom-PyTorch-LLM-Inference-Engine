"""KV-cached autoregressive LLM generation with explicit Prefill and Decode phases."""

from __future__ import annotations

import time
from typing import Tuple

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from engine.kv_cache import KVCacheManager
from engine.metrics import (
    GenerationMetrics,
    get_peak_vram_mb,
    reset_peak_vram,
    sync_device,
)
from engine.sampler import sample_next_token


def generate_kv_cached(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
    mode: str = "kv_cache",
) -> Tuple[str, GenerationMetrics]:
    """Generate text using an explicit Prefill + Decode split and KVCacheManager.

    - **Phase 1 (Prefill):** Runs a single forward pass over the entire prompt to
      populate the KV-cache and sample the first output token (measures TTFT).
    - **Phase 2 (Decode):** Runs one forward pass per subsequent token using only
      the newest `(1, 1)` token ID and the cached Key/Value states, eliminating
      the $O(N^2)$ recomputation penalty of the naive baseline.

    Args:
        model: Loaded causal language model in eval mode.
        tokenizer: Matching Hugging Face tokenizer.
        prompt: Input text prompt.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature (``<= 0.0`` for greedy decoding).
        top_p: Nucleus sampling probability threshold in ``(0.0, 1.0]``.

    Returns:
        Tuple of ``(generated_text, metrics)`` where ``generated_text`` contains only
        the newly generated tokens (excluding the input prompt).
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")

    device = model.device
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    prompt_tokens = int(input_ids.shape[1])

    eos_token_id = tokenizer.eos_token_id
    cache_manager = KVCacheManager()
    cache_manager.reset()

    generated_token_ids: list[int] = []
    first_token_time: float | None = None

    reset_peak_vram(device)
    sync_device(device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        if max_new_tokens > 0:
            # Phase 1 — Prefill: process full prompt once and populate KV-cache.
            outputs = model(
                input_ids=input_ids,
                past_key_values=cache_manager.cache,
                use_cache=True,
            )
            logits = outputs.logits[:, -1, :].float()
            next_token = sample_next_token(
                logits=logits,
                temperature=temperature,
                top_p=top_p,
            )

            sync_device(device)
            first_token_time = time.perf_counter()

            token_id = int(next_token.item())
            generated_token_ids.append(token_id)

            # Phase 2 — Decode: feed only the newest (1, 1) token with cached K/V states.
            if eos_token_id is None or token_id != eos_token_id:
                for _ in range(max_new_tokens - 1):
                    outputs = model(
                        input_ids=next_token,
                        past_key_values=cache_manager.cache,
                        use_cache=True,
                    )
                    logits = outputs.logits[:, -1, :].float()
                    next_token = sample_next_token(
                        logits=logits,
                        temperature=temperature,
                        top_p=top_p,
                    )

                    token_id = int(next_token.item())
                    generated_token_ids.append(token_id)

                    if eos_token_id is not None and token_id == eos_token_id:
                        break

    sync_device(device)
    end_time = time.perf_counter()

    generated_tokens = len(generated_token_ids)
    total_ms = (end_time - start_time) * 1000.0
    ttft_ms = (
        (first_token_time - start_time) * 1000.0
        if first_token_time is not None
        else 0.0
    )
    if generated_tokens > 1 and first_token_time is not None:
        tpot_ms = ((end_time - first_token_time) * 1000.0) / (generated_tokens - 1)
    else:
        tpot_ms = 0.0

    total_sec = total_ms / 1000.0
    tokens_per_sec = (
        (generated_tokens / total_sec)
        if (total_sec > 0.0 and generated_tokens > 0)
        else 0.0
    )
    peak_vram_mb = get_peak_vram_mb(device)
    kv_cache_mb = cache_manager.memory_mb()

    generated_text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)

    model_name = (
        getattr(getattr(model, "config", None), "_name_or_path", None)
        or getattr(model, "name_or_path", "unknown")
    )
    metrics = GenerationMetrics(
        mode=mode,
        model_name=str(model_name),
        device=str(device),
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_ms=total_ms,
        tokens_per_sec=tokens_per_sec,
        peak_vram_mb=peak_vram_mb,
        kv_cache_mb=kv_cache_mb,
    )
    return generated_text, metrics
