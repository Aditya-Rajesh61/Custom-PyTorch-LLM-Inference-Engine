"""Unified token-streaming generator across naive, KV-cache, INT8, and speculative modes."""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any, Iterator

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
from engine.speculative import _logits_to_probs


VALID_MODES = ("naive", "kv_cache", "kv_cache_int8", "speculative")


class _IncrementalDecoder:
    """Decodes growing token ID lists without emitting broken multi-byte UTF-8 fragments."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self._tokenizer = tokenizer
        self._token_ids: list[int] = []
        self._emitted_text: str = ""

    @property
    def count(self) -> int:
        return len(self._token_ids)

    def push(self, token_ids: list[int]) -> str:
        """Append new token IDs and return the newly decodable UTF-8 text chunk."""
        self._token_ids.extend(token_ids)
        full_text = self._tokenizer.decode(self._token_ids, skip_special_tokens=True)
        # Hold back incomplete multi-byte UTF-8 replacement characters until completed.
        if full_text.endswith("\ufffd"):
            return ""
        delta = full_text[len(self._emitted_text) :]
        self._emitted_text = full_text
        return delta

    def flush(self) -> str:
        """Flush any remaining buffered text at the end of generation."""
        full_text = self._tokenizer.decode(self._token_ids, skip_special_tokens=True)
        delta = full_text[len(self._emitted_text) :]
        self._emitted_text = full_text
        return delta


def _token_event(text: str, count: int, start_time: float) -> dict[str, Any]:
    elapsed_sec = max(time.perf_counter() - start_time, 1e-9)
    return {
        "event": "token",
        "text": text,
        "tokens_generated": count,
        "elapsed_ms": round(elapsed_sec * 1000.0, 2),
        "live_tps": round(count / elapsed_sec, 2),
    }


def _model_name(model: PreTrainedModel) -> str:
    return str(
        getattr(getattr(model, "config", None), "_name_or_path", None)
        or getattr(model, "name_or_path", "unknown")
    )


def _finalize_metrics(
    *,
    mode: str,
    model_name: str,
    device: torch.device,
    prompt_tokens: int,
    generated_tokens: int,
    start_time: float,
    first_token_time: float | None,
    kv_cache_mb: float,
    acceptance_rate: float | None = None,
    mean_accepted_tokens: float | None = None,
    target_forward_passes: int | None = None,
) -> GenerationMetrics:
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
    tokens_per_sec = (
        (generated_tokens / total_sec)
        if (total_sec > 0.0 and generated_tokens > 0)
        else 0.0
    )
    peak_vram_mb = get_peak_vram_mb(device)

    return GenerationMetrics(
        mode=mode,
        model_name=model_name,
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


def stream_generate(
    mode: str,
    target_model: PreTrainedModel,
    draft_model: PreTrainedModel | None,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 0.9,
    gamma: int = 4,
) -> Iterator[dict[str, Any]]:
    """Stream tokens and final GenerationMetrics across all 4 custom inference modes.

    Strictly avoids ``model.generate()``. Yields:
      - ``{"event": "token", "text", "tokens_generated", "elapsed_ms", "live_tps"}``
      - ``{"event": "done", "metrics": asdict(GenerationMetrics)}``
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
    if mode == "speculative":
        if draft_model is None:
            raise ValueError("draft_model must be provided for speculative mode.")
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}.")

    device = target_model.device
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    prompt_tokens = int(input_ids.shape[1])
    eos_token_id = tokenizer.eos_token_id
    decoder = _IncrementalDecoder(tokenizer)

    first_token_time: float | None = None
    kv_cache_mb = 0.0
    acceptance_rate: float | None = None
    mean_accepted_tokens: float | None = None
    target_forward_passes: int | None = None
    model_label = _model_name(target_model)

    reset_peak_vram(device)
    sync_device(device)
    start_time = time.perf_counter()

    # Note: Do NOT hold torch.inference_mode() across `yield` statements, because
    # async servers (asyncio.to_thread) may resume a generator on different worker
    # threads where thread-local inference_mode state is not active. Enter
    # torch.no_grad() around each forward step instead.
    if mode == "naive":
        for _ in range(max_new_tokens):
            with torch.no_grad():
                outputs = target_model(input_ids=input_ids, use_cache=False)
                logits = outputs.logits[:, -1, :].float()
                next_token = sample_next_token(logits, temperature=temperature, top_p=top_p)

                if first_token_time is None:
                    sync_device(device)
                    first_token_time = time.perf_counter()

                input_ids = torch.cat([input_ids, next_token], dim=-1)
                tok_id = int(next_token.item())

            chunk = decoder.push([tok_id])
            yield _token_event(chunk, decoder.count, start_time)

            if eos_token_id is not None and tok_id == eos_token_id:
                break

    elif mode in ("kv_cache", "kv_cache_int8"):
        cache_manager = KVCacheManager()
        cache_manager.reset()

        if max_new_tokens > 0:
            # Phase 1 — Prefill
            with torch.no_grad():
                outputs = target_model(
                    input_ids=input_ids,
                    past_key_values=cache_manager.cache,
                    use_cache=True,
                )
                logits = outputs.logits[:, -1, :].float()
                next_token = sample_next_token(logits, temperature=temperature, top_p=top_p)

                sync_device(device)
                first_token_time = time.perf_counter()
                tok_id = int(next_token.item())

            chunk = decoder.push([tok_id])
            yield _token_event(chunk, decoder.count, start_time)

            # Phase 2 — Decode
            if eos_token_id is None or tok_id != eos_token_id:
                for _ in range(max_new_tokens - 1):
                    with torch.no_grad():
                        outputs = target_model(
                            input_ids=next_token,
                            past_key_values=cache_manager.cache,
                            use_cache=True,
                        )
                        logits = outputs.logits[:, -1, :].float()
                        next_token = sample_next_token(
                            logits, temperature=temperature, top_p=top_p
                        )
                        tok_id = int(next_token.item())

                    chunk = decoder.push([tok_id])
                    yield _token_event(chunk, decoder.count, start_time)

                    if eos_token_id is not None and tok_id == eos_token_id:
                        break

        kv_cache_mb = cache_manager.memory_mb()

    elif mode == "speculative":
        assert draft_model is not None
        model_label = f"{_model_name(target_model)} (draft: {_model_name(draft_model)})"

        target_cache = KVCacheManager()
        draft_cache = KVCacheManager()
        target_cache.reset()
        draft_cache.reset()

        passes = 0
        total_drafted = 0
        total_accepted = 0

        if max_new_tokens > 0:
            # Step 1 — Prefill both models
            with torch.no_grad():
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
                passes += 1

                last_accepted_token = sample_next_token(
                    target_out.logits[:, -1, :].float(),
                    temperature=temperature,
                    top_p=top_p,
                )
                sync_device(device)
                first_token_time = time.perf_counter()
                first_tok_id = int(last_accepted_token.item())

            chunk = decoder.push([first_tok_id])
            yield _token_event(chunk, decoder.count, start_time)

            hit_eos = eos_token_id is not None and first_tok_id == eos_token_id

            # Step 2 — Speculative Draft + Verify + Rollback Loop
            while not hit_eos and decoder.count < max_new_tokens:
                remaining = max_new_tokens - decoder.count
                committed_len = prompt_tokens + decoder.count

                if remaining == 1:
                    with torch.no_grad():
                        target_out = target_model(
                            input_ids=last_accepted_token,
                            past_key_values=target_cache.cache,
                            use_cache=True,
                        )
                        passes += 1
                        final_token = sample_next_token(
                            target_out.logits[:, -1, :].float(),
                            temperature=temperature,
                            top_p=top_p,
                        )
                        tok_id = int(final_token.item())

                    chunk = decoder.push([tok_id])
                    yield _token_event(chunk, decoder.count, start_time)
                    break

                k_steps = min(gamma, remaining - 1)
                with torch.no_grad():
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

                    verify_input = torch.cat([last_accepted_token, *draft_tokens], dim=-1)
                    target_out = target_model(
                        input_ids=verify_input,
                        past_key_values=target_cache.cache,
                        use_cache=True,
                    )
                    passes += 1
                    verify_logits = target_out.logits.float()

                    n_accepted = 0
                    final_token = None

                    if temperature <= 0.0:
                        for i in range(k_steps):
                            target_tok_i = torch.argmax(
                                verify_logits[:, i, :], dim=-1, keepdim=True
                            )
                            if int(target_tok_i.item()) == int(draft_tokens[i].item()):
                                n_accepted += 1
                            else:
                                final_token = target_tok_i
                                break
                        if final_token is None:
                            final_token = torch.argmax(
                                verify_logits[:, k_steps, :], dim=-1, keepdim=True
                            )
                    else:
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
                                residual = torch.clamp(p_i - q_i, min=0.0)
                                res_sum = residual.sum(dim=-1, keepdim=True)
                                if res_sum.item() > 0.0:
                                    residual = residual / res_sum
                                    final_token = torch.multinomial(residual, num_samples=1)
                                else:
                                    final_token = torch.multinomial(p_i, num_samples=1)
                                break

                        if final_token is None:
                            p_bonus = _logits_to_probs(
                                verify_logits[:, k_steps, :], temperature, top_p
                            )
                            final_token = torch.multinomial(p_bonus, num_samples=1)

                    total_accepted += n_accepted

                    step_ids: list[int] = []
                    candidate_ids = [
                        int(draft_tokens[i].item()) for i in range(n_accepted)
                    ] + [int(final_token.item())]

                    for tok_id in candidate_ids:
                        step_ids.append(tok_id)
                        if eos_token_id is not None and tok_id == eos_token_id:
                            hit_eos = True
                            break
                        if decoder.count + len(step_ids) >= max_new_tokens:
                            break

                    last_accepted_token = final_token

                    if not hit_eos and decoder.count + len(step_ids) < max_new_tokens:
                        valid_seq_len = committed_len + n_accepted
                        target_cache.truncate(valid_seq_len)
                        if n_accepted == k_steps:
                            draft_model(
                                input_ids=draft_tokens[-1],
                                past_key_values=draft_cache.cache,
                                use_cache=True,
                            )
                        else:
                            draft_cache.truncate(valid_seq_len)

                chunk = decoder.push(step_ids)
                yield _token_event(chunk, decoder.count, start_time)

        kv_cache_mb = target_cache.memory_mb() + draft_cache.memory_mb()
        acceptance_rate = (total_accepted / total_drafted) if total_drafted > 0 else 0.0
        mean_accepted_tokens = (decoder.count / passes) if passes > 0 else 0.0
        target_forward_passes = passes

    # Flush any trailing multi-byte UTF-8 fragment if generation ended mid-sequence.
    tail = decoder.flush()
    if tail:
        yield _token_event(tail, decoder.count, start_time)

    metrics = _finalize_metrics(
        mode=mode,
        model_name=model_label,
        device=device,
        prompt_tokens=prompt_tokens,
        generated_tokens=decoder.count,
        start_time=start_time,
        first_token_time=first_token_time,
        kv_cache_mb=kv_cache_mb,
        acceptance_rate=acceptance_rate,
        mean_accepted_tokens=mean_accepted_tokens,
        target_forward_passes=target_forward_passes,
    )
    yield {"event": "done", "metrics": asdict(metrics)}
