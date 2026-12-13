"""Day 5 automated benchmarking suite comparing all 5 inference modes."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is on sys.path when invoked as `python benchmarks/run_bench.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import transformers

from benchmarks.plot_report import MODE_ORDER, generate_report_and_charts
from engine.cached import generate_kv_cached
from engine.metrics import (
    GenerationMetrics,
    get_peak_vram_mb,
    is_cuda_device,
    reset_peak_vram,
    sync_device,
)
from engine.naive import generate_naive, load_model_and_tokenizer
from engine.quantize import get_model_size_mb, quantize_model_int8
from engine.speculative import generate_speculative


BENCHMARK_PROMPTS: list[tuple[str, str]] = [
    (
        "code",
        "Write a Python function to perform binary search on a sorted list and return the target index or -1.",
    ),
    (
        "technical",
        "Explain how a KV-cache speeds up transformer inference in three sentences.",
    ),
    (
        "creative",
        "Write a short opening paragraph for a sci-fi story about a lighthouse keeper on an ocean moon.",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 5-mode LLM inference benchmark suite and generate benchmarks/REPORT.md."
    )
    parser.add_argument(
        "--target-model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Target Hugging Face model (default: Qwen/Qwen3-4B).",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Draft Hugging Face model for speculative decoding (default: Qwen/Qwen3-0.6B).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum number of new tokens to generate per prompt (default: 128).",
    )
    parser.add_argument(
        "--gamma",
        type=int,
        default=4,
        help="Draft horizon gamma for speculative decoding (default: 4).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of untimed warmup runs per mode (default: 1).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast local CPU sanity check: uses Qwen/Qwen3-0.6B, max_new_tokens=32, 1 prompt.",
    )
    return parser.parse_args()


def _cleanup_memory(device: torch.device | str) -> None:
    """Release unused Python/CUDA memory and reset CUDA peak VRAM stats."""
    gc.collect()
    if is_cuda_device(device):
        torch.cuda.empty_cache()
        reset_peak_vram(device)


def _hardware_label(device: torch.device) -> str:
    if is_cuda_device(device):
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine() or "CPU"


def _run_hf_generate(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int,
) -> tuple[str, GenerationMetrics]:
    """Run Hugging Face's built-in model.generate() as an external reference baseline."""
    device = model.device
    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_tokens = int(encoded["input_ids"].shape[1])

    reset_peak_vram(device)
    sync_device(device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    sync_device(device)
    end_time = time.perf_counter()

    new_token_ids = output_ids[0, prompt_tokens:]
    generated_tokens = int(new_token_ids.shape[0])
    total_ms = (end_time - start_time) * 1000.0
    tpot_ms = (total_ms / generated_tokens) if generated_tokens > 0 else 0.0
    total_sec = total_ms / 1000.0
    tokens_per_sec = (
        (generated_tokens / total_sec)
        if (total_sec > 0.0 and generated_tokens > 0)
        else 0.0
    )
    peak_vram_mb = get_peak_vram_mb(device)

    generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    model_name = (
        getattr(getattr(model, "config", None), "_name_or_path", None)
        or getattr(model, "name_or_path", "unknown")
    )

    metrics = GenerationMetrics(
        mode="hf_generate",
        model_name=str(model_name),
        device=str(device),
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        ttft_ms=0.0,
        tpot_ms=tpot_ms,
        total_ms=total_ms,
        tokens_per_sec=tokens_per_sec,
        peak_vram_mb=peak_vram_mb,
        kv_cache_mb=0.0,
    )
    return generated_text, metrics


def _benchmark_mode(
    mode: str,
    device: torch.device,
    prompts: list[tuple[str, str]],
    warmup: int,
    runner: Callable[[str], tuple[str, GenerationMetrics]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Run optional warmup(s), then time `runner` across all prompts with clean memory resets."""
    print(f"\n=== Benchmarking mode: {mode} ===")

    if warmup > 0:
        warmup_prompt = prompts[0][1]
        for w in range(warmup):
            print(f"  [warmup {w + 1}/{warmup}] ...")
            _cleanup_memory(device)
            runner(warmup_prompt)

    records: list[dict[str, Any]] = []
    outputs_by_category: dict[str, str] = {}

    for category, prompt in prompts:
        _cleanup_memory(device)
        text, metrics = runner(prompt)
        outputs_by_category[category] = text

        rec = asdict(metrics)
        rec["prompt_category"] = category
        rec["prompt"] = prompt
        rec["generated_text"] = text
        records.append(rec)

        print(
            f"  [{category:9s}] {metrics.generated_tokens:3d} tok | "
            f"TTFT={metrics.ttft_ms:7.1f} ms | TPOT={metrics.tpot_ms:6.1f} ms/tok | "
            f"{metrics.tokens_per_sec:6.2f} tok/s | VRAM={metrics.peak_vram_mb:7.1f} MB"
        )

    return records, outputs_by_category


def _aggregate_results(
    runs: list[dict[str, Any]],
    outputs_by_mode: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Compute per-mode averages, speedups, and greedy exact-match statuses."""
    ref_outputs = outputs_by_mode.get("kv_cache", {})
    exact_modes = {"naive", "kv_cache", "speculative", "hf_generate"}

    # Annotate each individual run with its exact_match boolean against kv_cache.
    for run in runs:
        mode = run["mode"]
        cat = run["prompt_category"]
        if mode in exact_modes and cat in ref_outputs:
            run["exact_match"] = run["generated_text"] == ref_outputs[cat]
        else:
            run["exact_match"] = None

    by_mode: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_mode.setdefault(run["mode"], []).append(run)

    raw_summary: dict[str, dict[str, Any]] = {}
    for mode in MODE_ORDER:
        mode_runs = by_mode.get(mode, [])
        if not mode_runs:
            continue

        n = len(mode_runs)
        avg_ttft = sum(r["ttft_ms"] for r in mode_runs) / n
        avg_tpot = sum(r["tpot_ms"] for r in mode_runs) / n
        avg_total = sum(r["total_ms"] for r in mode_runs) / n
        avg_tps = sum(r["tokens_per_sec"] for r in mode_runs) / n
        max_vram = max(r["peak_vram_mb"] for r in mode_runs)
        avg_kv = sum(r["kv_cache_mb"] for r in mode_runs) / n

        if mode in exact_modes:
            all_match = all(bool(r["exact_match"]) for r in mode_runs)
            exact_status = "PASS" if all_match else "FAIL"
        else:
            exact_status = "N/A (quantized)"

        raw_summary[mode] = {
            "num_prompts": n,
            "avg_ttft_ms": avg_ttft,
            "avg_tpot_ms": avg_tpot,
            "avg_total_ms": avg_total,
            "avg_tokens_per_sec": avg_tps,
            "max_peak_vram_mb": max_vram,
            "avg_kv_cache_mb": avg_kv,
            "exact_match_status": exact_status,
        }

    naive_tps = raw_summary.get("naive", {}).get("avg_tokens_per_sec", 0.0)
    kv_tps = raw_summary.get("kv_cache", {}).get("avg_tokens_per_sec", 0.0)

    for mode, stats in raw_summary.items():
        tps = stats["avg_tokens_per_sec"]
        stats["speedup_vs_naive"] = (tps / naive_tps) if naive_tps > 0.0 else 0.0
        stats["speedup_vs_kv_cache"] = (tps / kv_tps) if kv_tps > 0.0 else 0.0

    return raw_summary


def main() -> None:
    args = parse_args()

    target_model_name = "Qwen/Qwen3-0.6B" if args.quick else args.target_model
    draft_model_name = "Qwen/Qwen3-0.6B" if args.quick else args.draft_model
    max_new_tokens = 32 if args.quick else args.max_new_tokens
    prompts = BENCHMARK_PROMPTS[:1] if args.quick else BENCHMARK_PROMPTS
    warmup = args.warmup

    print(f"Benchmark config: target={target_model_name}, draft={draft_model_name}, "
          f"max_new_tokens={max_new_tokens}, gamma={args.gamma}, warmup={warmup}, "
          f"prompts={[p[0] for p in prompts]}")

    print(f"\nLoading target model: {target_model_name} ...")
    target_model, tokenizer = load_model_and_tokenizer(target_model_name)
    device = target_model.device
    fp_model_size_mb = get_model_size_mb(target_model)
    print(f"Device: {device} ({_hardware_label(device)}) | Target FP size: {fp_model_size_mb:.2f} MB")

    all_runs: list[dict[str, Any]] = []
    outputs_by_mode: dict[str, dict[str, str]] = {}

    # 1. Naive (Day 1)
    runs, outs = _benchmark_mode(
        mode="naive",
        device=device,
        prompts=prompts,
        warmup=warmup,
        runner=lambda p: generate_naive(
            model=target_model,
            tokenizer=tokenizer,
            prompt=p,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        ),
    )
    all_runs.extend(runs)
    outputs_by_mode["naive"] = outs

    # 2. KV-Cache (Day 2)
    runs, outs = _benchmark_mode(
        mode="kv_cache",
        device=device,
        prompts=prompts,
        warmup=warmup,
        runner=lambda p: generate_kv_cached(
            model=target_model,
            tokenizer=tokenizer,
            prompt=p,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            mode="kv_cache",
        ),
    )
    all_runs.extend(runs)
    outputs_by_mode["kv_cache"] = outs

    # 3. Hugging Face model.generate() reference baseline
    runs, outs = _benchmark_mode(
        mode="hf_generate",
        device=device,
        prompts=prompts,
        warmup=warmup,
        runner=lambda p: _run_hf_generate(
            model=target_model,
            tokenizer=tokenizer,
            prompt=p,
            max_new_tokens=max_new_tokens,
        ),
    )
    all_runs.extend(runs)
    outputs_by_mode["hf_generate"] = outs

    # 4. Speculative Decoding (Day 4) — runs before in-place INT8 quantization of target_model.
    if draft_model_name == target_model_name:
        print("\nDraft model matches target model — reusing loaded instance.")
        draft_model = target_model
    else:
        print(f"\nLoading draft model: {draft_model_name} ...")
        draft_model, _ = load_model_and_tokenizer(draft_model_name, device=str(device))

    runs, outs = _benchmark_mode(
        mode="speculative",
        device=device,
        prompts=prompts,
        warmup=warmup,
        runner=lambda p: generate_speculative(
            target_model=target_model,
            draft_model=draft_model,
            tokenizer=tokenizer,
            prompt=p,
            max_new_tokens=max_new_tokens,
            gamma=args.gamma,
            temperature=0.0,
        ),
    )
    all_runs.extend(runs)
    outputs_by_mode["speculative"] = outs

    # Free draft model before measuring INT8 target VRAM.
    if draft_model is not target_model:
        del draft_model
    _cleanup_memory(device)

    # 5. Custom INT8 Weight-Only Quantization (Day 3) — quantize target_model in-place last.
    print("\nQuantizing target model in-place to per-channel INT8 (W8A16) ...")
    quantize_model_int8(target_model)
    int8_model_size_mb = get_model_size_mb(target_model)
    print(f"Target INT8 size: {int8_model_size_mb:.2f} MB "
          f"({(1.0 - int8_model_size_mb / fp_model_size_mb) * 100.0:.2f}% reduction)")

    runs, outs = _benchmark_mode(
        mode="kv_cache_int8",
        device=device,
        prompts=prompts,
        warmup=warmup,
        runner=lambda p: generate_kv_cached(
            model=target_model,
            tokenizer=tokenizer,
            prompt=p,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            mode="kv_cache_int8",
        ),
    )
    all_runs.extend(runs)
    outputs_by_mode["kv_cache_int8"] = outs

    summary = _aggregate_results(all_runs, outputs_by_mode)

    results = {
        "metadata": {
            "target_model": target_model_name,
            "draft_model": draft_model_name,
            "device": str(device),
            "hardware_label": _hardware_label(device),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "max_new_tokens": max_new_tokens,
            "gamma": args.gamma,
            "warmup": warmup,
            "quick": args.quick,
            "prompt_categories": [cat for cat, _ in prompts],
            "fp_model_size_mb": fp_model_size_mb,
            "int8_model_size_mb": int8_model_size_mb,
        },
        "summary": summary,
        "runs": all_runs,
    }

    bench_dir = Path(__file__).resolve().parent
    results_path = bench_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    generate_report_and_charts(results, bench_dir)

    print("\n=== Exact Equivalence Verification (vs kv_cache) ===")
    for mode in ["naive", "kv_cache", "speculative", "hf_generate"]:
        status = summary[mode]["exact_match_status"]
        print(f"  {mode:14s}: {status}")

    print(f"\nSaved raw results : {results_path}")
    print(f"Saved report      : {bench_dir / 'REPORT.md'}")
    print(f"Saved charts      : {bench_dir / 'charts'}")


if __name__ == "__main__":
    main()
