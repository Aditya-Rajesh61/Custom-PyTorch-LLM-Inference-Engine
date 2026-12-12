"""Day 1 CLI runner for the naive (no KV-cache) PyTorch LLM inference baseline."""

from __future__ import annotations

import argparse

from engine.metrics import print_metrics
from engine.naive import generate_naive, load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Day 1 naive autoregressive LLM inference (no KV-cache, no model.generate)."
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
        default=64,
        help="Maximum number of new tokens to generate (default: 64).",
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


def main() -> None:
    args = parse_args()

    print(f"Loading model: {args.model} ...")
    model, tokenizer = load_model_and_tokenizer(args.model)

    print(f"Running naive generation on {model.device} ...\n")
    generated_text, metrics = generate_naive(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print("=== Prompt ===")
    print(args.prompt)
    print("\n=== Generated Output ===")
    print(generated_text)
    print("\n=== Generation Metrics ===")
    print_metrics(metrics)


if __name__ == "__main__":
    main()
