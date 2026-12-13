"""Day 4 CLI runner comparing standard KV-cached decoding vs Speculative Decoding."""

from __future__ import annotations

import argparse

from engine.cached import generate_kv_cached
from engine.metrics import GenerationMetrics, is_cuda_device
from engine.naive import load_model_and_tokenizer
from engine.speculative import generate_speculative


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Day 2 target KV-cache vs Day 4 Speculative Decoding."
    )
    parser.add_argument(
        "--target-model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Larger target Hugging Face model (default: Qwen/Qwen3-4B).",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Smaller draft Hugging Face model (default: Qwen/Qwen3-0.6B).",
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
        "--gamma",
        type=int,
        default=4,
        help="Number of draft tokens proposed per target verification pass (default: 4).",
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
    base_metrics: GenerationMetrics,
    spec_metrics: GenerationMetrics,
) -> str:
    """Format a side-by-side comparison table of kv_cache vs speculative decoding."""
    overall_speedup = (
        base_metrics.total_ms / spec_metrics.total_ms
        if spec_metrics.total_ms > 0.0
        else 0.0
    )
    tpot_speedup = (
        base_metrics.tpot_ms / spec_metrics.tpot_ms
        if spec_metrics.tpot_ms > 0.0
        else 0.0
    )

    acc_str = (
        f"{spec_metrics.acceptance_rate * 100.0:.2f}%"
        if spec_metrics.acceptance_rate is not None
        else "N/A"
    )
    tau_str = (
        f"{spec_metrics.mean_accepted_tokens:.2f}"
        if spec_metrics.mean_accepted_tokens is not None
        else "N/A"
    )
    passes_str = (
        str(spec_metrics.target_forward_passes)
        if spec_metrics.target_forward_passes is not None
        else "N/A"
    )

    rows = [
        ("Prompt Tokens", str(base_metrics.prompt_tokens), str(spec_metrics.prompt_tokens)),
        ("Generated Tokens", str(base_metrics.generated_tokens), str(spec_metrics.generated_tokens)),
        ("TTFT (ms)", f"{base_metrics.ttft_ms:.2f}", f"{spec_metrics.ttft_ms:.2f}"),
        ("TPOT (ms/tok)", f"{base_metrics.tpot_ms:.2f}", f"{spec_metrics.tpot_ms:.2f}"),
        ("Total Latency (ms)", f"{base_metrics.total_ms:.2f}", f"{spec_metrics.total_ms:.2f}"),
        ("Throughput (tok/s)", f"{base_metrics.tokens_per_sec:.2f}", f"{spec_metrics.tokens_per_sec:.2f}"),
        ("Acceptance Rate", "-", acc_str),
        ("Mean Accepted (tok/pass)", "1.00", tau_str),
        ("Target Forward Passes", str(base_metrics.generated_tokens), passes_str),
        ("Peak VRAM (MB)", f"{base_metrics.peak_vram_mb:.2f}", f"{spec_metrics.peak_vram_mb:.2f}"),
        ("KV-Cache (MB)", f"{base_metrics.kv_cache_mb:.2f}", f"{spec_metrics.kv_cache_mb:.2f}"),
        ("TPOT Speedup", "1.00x", f"{tpot_speedup:.2f}x"),
        ("Overall Speedup", "1.00x", f"{overall_speedup:.2f}x"),
    ]

    c0 = max(len("Metric"), *(len(r[0]) for r in rows))
    c1 = max(len("kv_cache"), *(len(r[1]) for r in rows))
    c2 = max(len("speculative"), *(len(r[2]) for r in rows))
    border = f"+-{'-' * c0}-+-{'-' * c1}-+-{'-' * c2}-+"

    lines = [
        border,
        f"| {'Metric'.ljust(c0)} | {'kv_cache'.rjust(c1)} | {'speculative'.rjust(c2)} |",
        border,
    ]
    for label, v_base, v_spec in rows:
        lines.append(f"| {label.ljust(c0)} | {v_base.rjust(c1)} | {v_spec.rjust(c2)} |")
    lines.append(border)
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    print(f"Loading target model: {args.target_model} ...")
    target_model, tokenizer = load_model_and_tokenizer(args.target_model)

    if args.draft_model == args.target_model:
        print("Draft model matches target model — reusing loaded instance for sanity test.")
        draft_model = target_model
    else:
        print(f"Loading draft model : {args.draft_model} ...")
        draft_model, _ = load_model_and_tokenizer(
            args.draft_model,
            device=str(target_model.device),
        )

    print(f"Running on device: {target_model.device} (gamma={args.gamma})")

    if is_cuda_device(target_model.device):
        print("Running 1-step CUDA warmup ...")
        generate_kv_cached(
            model=target_model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=1,
            temperature=0.0,
        )

    print("\n[1/2] Running Day 2 baseline: target kv_cache ...")
    base_text, base_metrics = generate_kv_cached(
        model=target_model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        mode="kv_cache",
    )

    print("[2/2] Running Day 4 Speculative Decoding ...")
    spec_text, spec_metrics = generate_speculative(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        gamma=args.gamma,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print("\n=== Prompt ===")
    print(args.prompt)

    print("\n=== Generated Output (speculative) ===")
    print(spec_text)

    print("\n=== Exact Equivalence Check ===")
    if args.temperature <= 0.0:
        if base_text == spec_text:
            print("PASS: kv_cache and speculative outputs are a 100% exact match (greedy).")
        else:
            print("FAIL: kv_cache and speculative outputs diverged!")
            print(f"  kv_cache   : {base_text!r}")
            print(f"  speculative: {spec_text!r}")
            raise AssertionError(
                "Greedy outputs from kv_cache and speculative decoding did not match."
            )
    else:
        print(
            f"SKIPPED: temperature={args.temperature} > 0.0 (stochastic rejection sampling; "
            "run with --temperature 0.0 for deterministic exact-match check)."
        )

    print("\n=== KV-Cache vs Speculative Decoding Comparison ===")
    print(format_comparison_table(base_metrics, spec_metrics))


if __name__ == "__main__":
    main()
