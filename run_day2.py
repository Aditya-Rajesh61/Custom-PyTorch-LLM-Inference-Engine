"""Day 2 CLI runner comparing naive vs KV-cached autoregressive inference."""

from __future__ import annotations

import argparse

from engine.cached import generate_kv_cached
from engine.metrics import GenerationMetrics, is_cuda_device
from engine.naive import generate_naive, load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Day 1 naive inference vs Day 2 manual Prefill/Decode KV-cache."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Hugging Face model name or local path (default: Qwen/Qwen3-0.6B).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain how a KV-cache speeds up transformer inference in three sentences.",
        help="Input prompt to generate from.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum number of new tokens to generate (default: 128).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature; <= 0.0 uses greedy decoding (default: 0.0).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling top-p threshold in (0.0, 1.0] (default: 0.9).",
    )
    return parser.parse_args()


def format_comparison_table(
    naive_metrics: GenerationMetrics,
    cached_metrics: GenerationMetrics,
) -> str:
    """Format a side-by-side comparison table of naive vs kv_cache metrics."""
    overall_speedup = (
        naive_metrics.total_ms / cached_metrics.total_ms
        if cached_metrics.total_ms > 0.0
        else 0.0
    )
    tpot_speedup = (
        naive_metrics.tpot_ms / cached_metrics.tpot_ms
        if cached_metrics.tpot_ms > 0.0
        else 0.0
    )

    rows = [
        ("Prompt Tokens", str(naive_metrics.prompt_tokens), str(cached_metrics.prompt_tokens)),
        ("Generated Tokens", str(naive_metrics.generated_tokens), str(cached_metrics.generated_tokens)),
        ("TTFT (ms)", f"{naive_metrics.ttft_ms:.2f}", f"{cached_metrics.ttft_ms:.2f}"),
        ("TPOT (ms/tok)", f"{naive_metrics.tpot_ms:.2f}", f"{cached_metrics.tpot_ms:.2f}"),
        ("Total Latency (ms)", f"{naive_metrics.total_ms:.2f}", f"{cached_metrics.total_ms:.2f}"),
        ("Throughput (tok/s)", f"{naive_metrics.tokens_per_sec:.2f}", f"{cached_metrics.tokens_per_sec:.2f}"),
        ("Peak VRAM (MB)", f"{naive_metrics.peak_vram_mb:.2f}", f"{cached_metrics.peak_vram_mb:.2f}"),
        ("KV-Cache (MB)", f"{naive_metrics.kv_cache_mb:.2f}", f"{cached_metrics.kv_cache_mb:.2f}"),
        ("TPOT Speedup", "1.00x", f"{tpot_speedup:.2f}x"),
        ("Overall Speedup", "1.00x", f"{overall_speedup:.2f}x"),
    ]

    col0 = max(len("Metric"), *(len(r[0]) for r in rows))
    col1 = max(len("naive"), *(len(r[1]) for r in rows))
    col2 = max(len("kv_cache"), *(len(r[2]) for r in rows))
    border = f"+-{'-' * col0}-+-{'-' * col1}-+-{'-' * col2}-+"

    lines = [
        border,
        f"| {'Metric'.ljust(col0)} | {'naive'.rjust(col1)} | {'kv_cache'.rjust(col2)} |",
        border,
    ]
    for label, v_naive, v_cached in rows:
        lines.append(f"| {label.ljust(col0)} | {v_naive.rjust(col1)} | {v_cached.rjust(col2)} |")
    lines.append(border)
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    print(f"Loading model: {args.model} ...")
    model, tokenizer = load_model_and_tokenizer(args.model)
    print(f"Running on device: {model.device}")

    # Perform a 1-step CUDA warmup to stabilize kernel launch and allocator timings.
    if is_cuda_device(model.device):
        print("Running 1-step CUDA warmup ...")
        generate_kv_cached(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=1,
            temperature=0.0,
        )

    print("\n[1/2] Running Day 1 naive baseline (use_cache=False) ...")
    naive_text, naive_metrics = generate_naive(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print("[2/2] Running Day 2 KV-cached engine (Prefill + Decode) ...")
    cached_text, cached_metrics = generate_kv_cached(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print("\n=== Prompt ===")
    print(args.prompt)

    print("\n=== Generated Output (kv_cache) ===")
    print(cached_text)

    print("\n=== Equivalence Check ===")
    if args.temperature <= 0.0:
        is_exact_match = naive_text == cached_text
        if is_exact_match:
            print("PASS: naive and kv_cache outputs are a 100% exact match (greedy).")
        else:
            print("FAIL: naive and kv_cache outputs diverged!")
            print(f"  naive   : {naive_text!r}")
            print(f"  kv_cache: {cached_text!r}")
            raise AssertionError("Greedy outputs from naive and kv_cache did not match.")
    else:
        print(
            f"SKIPPED: temperature={args.temperature} > 0.0 (stochastic sampling; "
            "run with --temperature 0.0 for deterministic equivalence check)."
        )

    print("\n=== Naive vs KV-Cache Comparison ===")
    print(format_comparison_table(naive_metrics, cached_metrics))


if __name__ == "__main__":
    main()
