"""Speculative Decoding with rejection sampling and synchronized KV-cache rollback."""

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


def _logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    """Convert raw float32 logits ``(batch, vocab)`` to a temperature + top-p distribution."""
    scaled_logits = logits.float() / temperature
    probs = torch.softmax(scaled_logits, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        filtered_sorted_probs = sorted_probs.masked_fill(sorted_mask, 0.0)
        filtered_probs = torch.zeros_like(probs)
        filtered_probs.scatter_(dim=-1, index=sorted_indices, src=filtered_sorted_probs)
        probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)

    return probs


def generate_speculative(
    target_model: PreTrainedModel,
    draft_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int = 128,
    gamma: int = 4,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> Tuple[str, GenerationMetrics]:
    """Generate text using Speculative Decoding (draft-and-verify) with KV-cache rollback.

    Uses a small ``draft_model`` to speculate ``gamma`` tokens ahead and verifies
    all ``gamma`` tokens in a single parallel forward pass of ``target_model``.
    Exact rejection sampling guarantees that the output distribution matches
    ``target_model`` identically (and produces 100% identical tokens in greedy mode).

    Args:
        target_model: Larger, accurate causal LM in eval mode.
        draft_model: Smaller, fast causal LM sharing the same tokenizer, in eval mode.
        tokenizer: Shared Hugging Face tokenizer.
        prompt: Input text prompt.
        max_new_tokens: Maximum number of new tokens to generate.
        gamma: Number of speculative draft tokens proposed per target verification pass.
        temperature: Sampling temperature (``<= 0.0`` for greedy decoding).
        top_p: Nucleus sampling probability threshold in ``(0.0, 1.0]``.

    Returns:
        Tuple of ``(generated_text, metrics)`` including acceptance rate, mean
        accepted tokens per target pass, and total target forward passes.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
    if gamma < 1:
        raise ValueError(f"gamma must be >= 1, got {gamma}.")
    if temperature > 0.0 and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}.")

    device = target_model.device
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    prompt_tokens = int(input_ids.shape[1])

    eos_token_id = tokenizer.eos_token_id
    target_cache = KVCacheManager()
    draft_cache = KVCacheManager()
    target_cache.reset()
    draft_cache.reset()

    generated_token_ids: list[int] = []
    first_token_time: float | None = None
    target_forward_passes = 0
    total_drafted = 0
    total_accepted = 0

    reset_peak_vram(device)
    sync_device(device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        if max_new_tokens > 0:
            # Step 1 — Prefill both models on the prompt.
            draft_model(
                input_ids=input_ids,
                past_key_values=draft_cache.cache,
                use_cache=True,
            )
            target_out = target_model(
                input_ids=input_ids,
                past_key_values=target_cache.cache,
                use_cache=True,
            )
            target_forward_passes += 1

            first_logits = target_out.logits[:, -1, :].float()
            last_accepted_token = sample_next_token(
                logits=first_logits,
                temperature=temperature,
                top_p=top_p,
            )

            sync_device(device)
            first_token_time = time.perf_counter()

            first_token_id = int(last_accepted_token.item())
            generated_token_ids.append(first_token_id)

            hit_eos = eos_token_id is not None and first_token_id == eos_token_id

            # Invariant at the start of every speculative loop iteration:
            #   committed_len = prompt_tokens + len(generated_token_ids)
            #   last_accepted_token is the token at index (committed_len - 1)
            #   target_cache.get_seq_length() == draft_cache.get_seq_length() == committed_len - 1
            while not hit_eos and len(generated_token_ids) < max_new_tokens:
                remaining = max_new_tokens - len(generated_token_ids)
                committed_len = prompt_tokens + len(generated_token_ids)

                # If only 1 token remains, run a single target step directly without drafting.
                if remaining == 1:
                    target_out = target_model(
                        input_ids=last_accepted_token,
                        past_key_values=target_cache.cache,
                        use_cache=True,
                    )
                    target_forward_passes += 1
                    final_token = sample_next_token(
                        logits=target_out.logits[:, -1, :].float(),
                        temperature=temperature,
                        top_p=top_p,
                    )
                    generated_token_ids.append(int(final_token.item()))
                    break

                # Choose K <= gamma such that K + 1 <= remaining (never draft an unusable bonus).
                k_steps = min(gamma, remaining - 1)

                # Step 2a — Drafting: autoregressively propose K tokens with draft_model.
                draft_tokens: list[torch.Tensor] = []
                draft_probs: list[torch.Tensor] = []
                cur_draft_input = last_accepted_token

                for _ in range(k_steps):
                    draft_out = draft_model(
                        input_ids=cur_draft_input,
                        past_key_values=draft_cache.cache,
                        use_cache=True,
                    )
                    draft_logits = draft_out.logits[:, -1, :].float()

                    if temperature <= 0.0:
                        draft_tok = torch.argmax(draft_logits, dim=-1, keepdim=True)
                    else:
                        q_probs = _logits_to_probs(draft_logits, temperature, top_p)
                        draft_tok = torch.multinomial(q_probs, num_samples=1)
                        draft_probs.append(q_probs)

                    draft_tokens.append(draft_tok)
                    cur_draft_input = draft_tok

                total_drafted += k_steps

                # Step 2b — Parallel Verification: 1 target forward pass over [last_accepted, d_1..d_K].
                verify_input = torch.cat([last_accepted_token, *draft_tokens], dim=-1)
                target_out = target_model(
                    input_ids=verify_input,
                    past_key_values=target_cache.cache,
                    use_cache=True,
                )
                target_forward_passes += 1
                verify_logits = target_out.logits.float()  # shape: (1, K + 1, vocab_size)

                # Step 2c — Rejection Sampling.
                n_accepted = 0
                final_token: torch.Tensor | None = None

                if temperature <= 0.0:
                    # Greedy verification: accept while draft_i == argmax(p_i).
                    for i in range(k_steps):
                        target_tok_i = torch.argmax(verify_logits[:, i, :], dim=-1, keepdim=True)
                        if int(target_tok_i.item()) == int(draft_tokens[i].item()):
                            n_accepted += 1
                        else:
                            final_token = target_tok_i
                            break
                    if final_token is None:
                        # All K draft tokens accepted; take bonus token from position K.
                        final_token = torch.argmax(verify_logits[:, k_steps, :], dim=-1, keepdim=True)
                else:
                    # Exact stochastic rejection sampling.
                    for i in range(k_steps):
                        p_i = _logits_to_probs(verify_logits[:, i, :], temperature, top_p)
                        q_i = draft_probs[i]
                        draft_id = int(draft_tokens[i].item())

                        p_val = p_i[0, draft_id].item()
                        q_val = q_i[0, draft_id].item()
                        accept_prob = min(1.0, p_val / q_val) if q_val > 0.0 else 1.0

                        if torch.rand(1, device=device).item() < accept_prob:
                            n_accepted += 1
                        else:
                            # Sample corrected token from normalized residual clamp(p_i - q_i, 0).
                            residual = torch.clamp(p_i - q_i, min=0.0)
                            res_sum = residual.sum(dim=-1, keepdim=True)
                            if res_sum.item() > 0.0:
                                residual = residual / res_sum
                                final_token = torch.multinomial(residual, num_samples=1)
                            else:
                                final_token = torch.multinomial(p_i, num_samples=1)
                            break

                    if final_token is None:
                        # All K draft tokens accepted; sample bonus token from p_{K+1}.
                        p_bonus = _logits_to_probs(verify_logits[:, k_steps, :], temperature, top_p)
                        final_token = torch.multinomial(p_bonus, num_samples=1)

                total_accepted += n_accepted

                # Commit accepted draft tokens + 1 corrected/bonus token, respecting EOS.
                committed_step_tokens = [
                    int(draft_tokens[i].item()) for i in range(n_accepted)
                ] + [int(final_token.item())]

                for tok_id in committed_step_tokens:
                    generated_token_ids.append(tok_id)
                    if eos_token_id is not None and tok_id == eos_token_id:
                        hit_eos = True
                        break
                    if len(generated_token_ids) >= max_new_tokens:
                        break

                last_accepted_token = final_token

                # Step 2d — KV-Cache Rollback & Synchronization.
                # Both caches must hold all tokens strictly BEFORE last_accepted_token:
                # valid_seq_len = committed_len + n_accepted.
                if not hit_eos and len(generated_token_ids) < max_new_tokens:
                    valid_seq_len = committed_len + n_accepted
                    target_cache.truncate(valid_seq_len)

                    if n_accepted == k_steps:
                        # draft_cache holds (committed_len - 1 + k_steps) = valid_seq_len - 1,
                        # because draft_tokens[-1] has not been fed into draft_model yet.
                        draft_model(
                            input_ids=draft_tokens[-1],
                            past_key_values=draft_cache.cache,
                            use_cache=True,
                        )
                    else:
                        draft_cache.truncate(valid_seq_len)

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
    kv_cache_mb = target_cache.memory_mb() + draft_cache.memory_mb()

    acceptance_rate = (
        (total_accepted / total_drafted) if total_drafted > 0 else 0.0
    )
    mean_accepted_tokens = (
        (generated_tokens / target_forward_passes)
        if target_forward_passes > 0
        else 0.0
    )

    generated_text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)

    target_name = (
        getattr(getattr(target_model, "config", None), "_name_or_path", None)
        or getattr(target_model, "name_or_path", "unknown")
    )
    draft_name = (
        getattr(getattr(draft_model, "config", None), "_name_or_path", None)
        or getattr(draft_model, "name_or_path", "unknown")
    )

    metrics = GenerationMetrics(
        mode="speculative",
        model_name=f"{target_name} (draft: {draft_name})",
        device=str(device),
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_ms=total_ms,
        tokens_per_sec=tokens_per_sec,
        peak_vram_mb=peak_vram_mb,
        kv_cache_mb=kv_cache_mb,
        acceptance_rate=acceptance_rate,
        mean_accepted_tokens=mean_accepted_tokens,
        target_forward_passes=target_forward_passes,
    )
    return generated_text, metrics
