"""Naive autoregressive LLM generation loop (no KV-cache, no model.generate)."""

from __future__ import annotations

import time
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from engine.metrics import (
    GenerationMetrics,
    get_peak_vram_mb,
    reset_peak_vram,
    sync_device,
)
from engine.sampler import sample_next_token


def load_model_and_tokenizer(
    model_name: str,
    device: str | None = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LM and its tokenizer with automatic device and dtype selection.

    Uses ``torch.float16`` on CUDA GPUs and ``torch.float32`` on CPU.

    Args:
        model_name: Hugging Face model identifier or local path.
        device: Optional target device string (e.g. ``"cuda"`` or ``"cpu"``).
            Auto-detects CUDA if omitted.

    Returns:
        Tuple of ``(model, tokenizer)`` ready for inference in ``eval()`` mode.
    """
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    target_device = torch.device(resolved_device)
    dtype = torch.float16 if target_device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(target_device)
    model.eval()

    return model, tokenizer


def generate_naive(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> Tuple[str, GenerationMetrics]:
    """Generate text autoregressively by recomputing the full sequence on every step.

    This serves as the Day 1 baseline: ``use_cache=False`` and no ``model.generate()``
    call, so every decode step runs a full forward pass over ``prompt + generated_so_far``.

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
    generated_tokens = 0
    first_token_time: float | None = None

    reset_peak_vram(device)
    sync_device(device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            # Naive baseline: pass the entire growing sequence with KV-caching disabled.
            outputs = model(input_ids=input_ids, use_cache=False)

            # Extract logits for the last sequence position in float32 for sampling.
            logits = outputs.logits[:, -1, :].float()
            next_token = sample_next_token(
                logits=logits,
                temperature=temperature,
                top_p=top_p,
            )

            if first_token_time is None:
                sync_device(device)
                first_token_time = time.perf_counter()

            input_ids = torch.cat([input_ids, next_token], dim=-1)
            generated_tokens += 1

            if eos_token_id is not None and int(next_token.item()) == eos_token_id:
                break

    sync_device(device)
    end_time = time.perf_counter()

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
    tokens_per_sec = (generated_tokens / total_sec) if (total_sec > 0.0 and generated_tokens > 0) else 0.0
    peak_vram_mb = get_peak_vram_mb(device)

    # Decode only the newly generated tokens, excluding the prompt prefix.
    new_token_ids = input_ids[0, prompt_tokens:]
    generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)

    model_name = (
        getattr(getattr(model, "config", None), "_name_or_path", None)
        or getattr(model, "name_or_path", "unknown")
    )
    metrics = GenerationMetrics(
        mode="naive",
        model_name=str(model_name),
        device=str(device),
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_ms=total_ms,
        tokens_per_sec=tokens_per_sec,
        peak_vram_mb=peak_vram_mb,
    )
    return generated_text, metrics
