"""Day 3 CLI runner comparing FP KV-cache vs custom per-channel INT8 weight-only quantization."""

from __future__ import annotations

import argparse

from engine.cached import generate_kv_cached
from engine.metrics import GenerationMetrics, is_cuda_device
from engine.naive import load_model_and_tokenizer
from engine.quantize import get_model_size_mb, quantize_model_int8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Day 2 FP KV-cache vs Day 3 per-channel INT8 weight-only quantization."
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


def format_size_table(fp_size_mb: float, int8_size_mb: float) -> str:
    """Format model weight memory footprint before and after INT8 quantization."""
    saved_mb = fp_size_mb - int8_size_mb
    reduction_pct = (saved_mb / fp_size_mb * 100.0) if fp_size_mb > 0.0 else 0.0
    compression = (fp_size_mb / int8_size_mb) if int8_size_mb > 0.0 else 0.0

    rows = [
        ("FP Model Size (MB)", f"{fp_size_mb:.2f}"),
        ("INT8 Model Size (MB)", f"{int8_size_mb:.2f}"),
        ("Memory Saved (MB)", f"{saved_mb:.2f}"),
        ("Size Reduction (%)", f"{reduction_pct:.2f}%"),
        ("Compression Ratio", f"{compression:.2f}x"),
    ]

    c0 = max(len("Metric"), *(len(k) for k, _ in rows))
    c1 = max(len("Value"), *(len(v) for _, v in rows))
    border = f"+-{'-' * c0}-+-{'-' * c1}-+"

    lines = [
        border,
        f"| {'Metric'.ljust(c0)} | {'Value'.rjust(c1)} |",
        border,
    ]
    for key, val in rows:
        lines.append(f"| {key.ljust(c0)} | {val.rjust(c1)} |")
    lines.append(border)
    return "\n".join(lines)


def format_perf_table(
    fp_metrics: GenerationMetrics,
    int8_metrics: GenerationMetrics,
) -> str:
    """Format a side-by-side comparison table of kv_cache (FP) vs kv_cache_int8."""
    rows = [
        ("Prompt Tokens", str(fp_metrics.prompt_tokens), str(int8_metrics.prompt_tokens)),
        ("Generated Tokens", str(fp_metrics.generated_tokens), str(int8_metrics.generated_tokens)),
        ("TTFT (ms)", f"{fp_metrics.ttft_ms:.2f}", f"{int8_metrics.ttft_ms:.2f}"),
        ("TPOT (ms/tok)", f"{fp_metrics.tpot_ms:.2f}", f"{int8_metrics.tpot_ms:.2f}"),
        ("Total Latency (ms)", f"{fp_metrics.total_ms:.2f}", f"{int8_metrics.total_ms:.2f}"),
        ("Throughput (tok/s)", f"{fp_metrics.tokens_per_sec:.2f}", f"{int8_metrics.tokens_per_sec:.2f}"),
        ("Peak VRAM (MB)", f"{fp_metrics.peak_vram_mb:.2f}", f"{int8_metrics.peak_vram_mb:.2f}"),
        ("KV-Cache (MB)", f"{fp_metrics.kv_cache_mb:.2f}", f"{int8_metrics.kv_cache_mb:.2f}"),
    ]

    c0 = max(len("Metric"), *(len(r[0]) for r in rows))
    c1 = max(len("kv_cache (FP)"), *(len(r[1]) for r in rows))
    c2 = max(len("kv_cache_int8"), *(len(r[2]) for r in rows))
    border = f"+-{'-' * c0}-+-{'-' * c1}-+-{'-' * c2}-+"

    lines = [
        border,
        f"| {'Metric'.ljust(c0)} | {'kv_cache (FP)'.rjust(c1)} | {'kv_cache_int8'.rjust(c2)} |",
        border,
    ]
    for label, v_fp, v_int8 in rows:
        lines.append(f"| {label.ljust(c0)} | {v_fp.rjust(c1)} | {v_int8.rjust(c2)} |")
    lines.append(border)
    return "\n".join(lines)


def _preview(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


def main() -> None:
    args = parse_args()

    print(f"Loading model: {args.model} ...")
    model, tokenizer = load_model_and_tokenizer(args.model)
    print(f"Running on device: {model.device}")

    fp_size_mb = get_model_size_mb(model)

    if is_cuda_device(model.device):
        print("Running 1-step CUDA warmup (FP) ...")
        generate_kv_cached(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=1,
            temperature=0.0,
        )

    print("\n[1/2] Running Day 2 baseline: kv_cache (FP) ...")
    fp_text, fp_metrics = generate_kv_cached(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        mode="kv_cache",
    )

    print("[2/2] Quantizing model weights in-place to per-channel INT8 (W8A16) ...")
    quantize_model_int8(model)
    int8_size_mb = get_model_size_mb(model)

    if is_cuda_device(model.device):
        print("Running 1-step CUDA warmup (INT8) ...")
        generate_kv_cached(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=1,
            temperature=0.0,
            mode="kv_cache_int8",
        )

    print("Running Day 3 engine: kv_cache_int8 ...")
    int8_text, int8_metrics = generate_kv_cached(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        mode="kv_cache_int8",
    )

    print("\n=== Model Weight Size Reduction ===")
    print(format_size_table(fp_size_mb, int8_size_mb))

    print("\n=== Performance Comparison: kv_cache (FP) vs kv_cache_int8 ===")
    print(format_perf_table(fp_metrics, int8_metrics))

    print("\n=== Output Quality Check (first 300 chars) ===")
    print(f"[kv_cache (FP)]  {_preview(fp_text)}")
    print(f"[kv_cache_int8]  {_preview(int8_text)}")

    fp_tokens = tokenizer.encode(fp_text, add_special_tokens=False)
    int8_tokens = tokenizer.encode(int8_text, add_special_tokens=False)
    max_len = max(len(fp_tokens), len(int8_tokens), 1)
    min_len = min(len(fp_tokens), len(int8_tokens))

    positional_matches = sum(
        1 for a, b in zip(fp_tokens, int8_tokens) if a == b
    )
    prefix_matches = 0
    for a, b in zip(fp_tokens, int8_tokens):
        if a == b:
            prefix_matches += 1
        else:
            break

    fp_set, int8_set = set(fp_tokens), set(int8_tokens)
    jaccard = (
        len(fp_set & int8_set) / len(fp_set | int8_set)
        if (fp_set or int8_set)
        else 1.0
    )

    print("\nToken-Level Overlap:")
    print(f"  Exact string match : {'YES' if fp_text == int8_text else 'NO'}")
    print(f"  Matching prefix    : {prefix_matches}/{min_len} tokens")
    print(f"  Positional overlap : {positional_matches}/{max_len} ({positional_matches / max_len * 100.0:.1f}%)")
    print(f"  Vocabulary Jaccard : {jaccard * 100.0:.1f}%")


if __name__ == "__main__":
    main()
