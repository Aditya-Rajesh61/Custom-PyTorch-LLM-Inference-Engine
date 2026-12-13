"""Chart and Markdown report generator for Day 5 benchmark results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODE_ORDER = ["naive", "kv_cache", "kv_cache_int8", "speculative", "hf_generate"]
MODE_LABELS = {
    "naive": "Naive\n(Day 1)",
    "kv_cache": "KV-Cache\n(Day 2)",
    "kv_cache_int8": "INT8 W8A16\n(Day 3)",
    "speculative": "Speculative\n(Day 4)",
    "hf_generate": "HF\ngenerate()",
}
MODE_COLORS = {
    "naive": "#94a3b8",
    "kv_cache": "#2563eb",
    "kv_cache_int8": "#7c3aed",
    "speculative": "#16a34a",
    "hf_generate": "#f59e0b",
}


def _ordered_modes(summary: dict[str, Any]) -> list[str]:
    return [m for m in MODE_ORDER if m in summary]


def _plot_throughput(results: dict[str, Any], out_path: Path) -> None:
    summary = results["summary"]
    meta = results["metadata"]
    modes = _ordered_modes(summary)
    labels = [MODE_LABELS.get(m, m) for m in modes]
    values = [summary[m]["avg_tokens_per_sec"] for m in modes]
    colors = [MODE_COLORS.get(m, "#3b82f6") for m in modes]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    bars = ax.bar(labels, values, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)

    ax.set_ylabel("Throughput (tokens / sec)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"LLM Inference Throughput Comparison\n"
        f"{meta['target_model']} (draft: {meta['draft_model']}) on {meta['hardware_label']}",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_val = max(values) if values else 1.0
    ax.set_ylim(0, max_val * 1.18 if max_val > 0 else 1.0)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (max_val * 0.025 if max_val > 0 else 0.02),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_memory_and_latency(results: dict[str, Any], out_path: Path) -> None:
    summary = results["summary"]
    meta = results["metadata"]
    modes = _ordered_modes(summary)
    labels = [MODE_LABELS.get(m, m) for m in modes]
    colors = [MODE_COLORS.get(m, "#3b82f6") for m in modes]

    tpot_vals = [summary[m]["avg_tpot_ms"] for m in modes]
    vram_vals = [summary[m]["max_peak_vram_mb"] for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # Left subplot: TPOT (ms/token) — lower is better.
    bars1 = ax1.bar(labels, tpot_vals, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
    ax1.set_title("Time Per Output Token — TPOT (Lower is Better)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("TPOT (ms / token)", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    max_tpot = max(tpot_vals) if tpot_vals else 1.0
    ax1.set_ylim(0, max_tpot * 1.18 if max_tpot > 0 else 1.0)
    for bar, val in zip(bars1, tpot_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (max_tpot * 0.025 if max_tpot > 0 else 0.02),
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )

    # Right subplot: Peak VRAM (MB) — lower is better.
    bars2 = ax2.bar(labels, vram_vals, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
    ax2.set_title("Peak GPU VRAM (Lower is Better)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Peak Allocated VRAM (MB)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    max_vram = max(vram_vals) if vram_vals else 0.0
    if max_vram > 0.0:
        ax2.set_ylim(0, max_vram * 1.18)
        for bar, val in zip(bars2, vram_vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_vram * 0.025,
                f"{val:.0f} MB",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0f172a",
            )
    else:
        ax2.set_ylim(0, 1.0)
        ax2.text(
            0.5,
            0.5,
            "CPU Run — Peak CUDA VRAM = 0.0 MB",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            style="italic",
            color="#64748b",
        )

    fig.suptitle(
        f"Latency & Memory Profile — {meta['target_model']} on {meta['hardware_label']}",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_markdown_report(results: dict[str, Any]) -> str:
    meta = results["metadata"]
    summary = results["summary"]
    modes = _ordered_modes(summary)
    spec_runs = [r for r in results["runs"] if r["mode"] == "speculative"]

    fp_mb = meta.get("fp_model_size_mb", 0.0)
    int8_mb = meta.get("int8_model_size_mb", 0.0)
    size_red_pct = ((fp_mb - int8_mb) / fp_mb * 100.0) if fp_mb > 0.0 else 0.0

    lines: list[str] = [
        "# Custom PyTorch LLM Inference Engine — Benchmark Report",
        "",
        "## Hardware & Configuration",
        "",
        f"- **Device:** `{meta['device']}` ({meta['hardware_label']})",
        f"- **PyTorch:** `{meta['torch_version']}` | **Transformers:** `{meta['transformers_version']}`",
        f"- **Target Model:** `{meta['target_model']}` (FP size: `{fp_mb:.2f} MB` → INT8 size: `{int8_mb:.2f} MB`, `{size_red_pct:.2f}%` reduction)",
        f"- **Draft Model:** `{meta['draft_model']}`",
        f"- **Decoding:** Greedy (`temperature=0.0`), `max_new_tokens={meta['max_new_tokens']}`, `gamma={meta['gamma']}`, `warmup={meta['warmup']}`",
        f"- **Prompts Evaluated:** {', '.join(meta['prompt_categories'])}",
        "",
        "## Aggregated Performance Comparison",
        "",
        "| Mode | Avg TTFT (ms) | Avg TPOT (ms/tok) | Avg Throughput (tok/s) | Peak VRAM (MB) | Avg KV-Cache (MB) | Speedup vs `naive` | Speedup vs `kv_cache` | Exact Match |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for m in modes:
        s = summary[m]
        ttft_str = "N/A" if m == "hf_generate" else f"{s['avg_ttft_ms']:.2f}"
        kv_str = "N/A" if m == "hf_generate" else f"{s['avg_kv_cache_mb']:.2f}"
        eq_status = s["exact_match_status"]
        lines.append(
            f"| `{m}` | {ttft_str} | {s['avg_tpot_ms']:.2f} | {s['avg_tokens_per_sec']:.2f} "
            f"| {s['max_peak_vram_mb']:.2f} | {kv_str} | {s['speedup_vs_naive']:.2f}x "
            f"| {s['speedup_vs_kv_cache']:.2f}x | {eq_status} |"
        )

    lines.extend(
        [
            "",
            "## Speculative Decoding Breakdown by Prompt Type",
            "",
            "| Prompt Type | Prompt Tokens | Generated Tokens | Acceptance Rate (α) | Mean Accepted (τ tok/pass) | Target Forward Passes | Throughput (tok/s) | Exact Match |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )

    for run in spec_runs:
        acc_str = (
            f"{run['acceptance_rate'] * 100.0:.2f}%"
            if run.get("acceptance_rate") is not None
            else "N/A"
        )
        tau_str = (
            f"{run['mean_accepted_tokens']:.2f}"
            if run.get("mean_accepted_tokens") is not None
            else "N/A"
        )
        passes_str = (
            str(run["target_forward_passes"])
            if run.get("target_forward_passes") is not None
            else "N/A"
        )
        eq_str = "PASS" if run.get("exact_match") else "FAIL"
        lines.append(
            f"| `{run['prompt_category']}` | {run['prompt_tokens']} | {run['generated_tokens']} "
            f"| {acc_str} | {tau_str} | {passes_str} | {run['tokens_per_sec']:.2f} | {eq_str} |"
        )

    lines.extend(
        [
            "",
            "## Visualizations",
            "",
            "### Throughput (Tokens / sec)",
            "![Throughput Comparison](charts/throughput_comparison.png)",
            "",
            "### Latency (TPOT) & Peak VRAM",
            "![Memory and Latency](charts/memory_and_latency.png)",
            "",
            "---",
            "*Generated automatically by `benchmarks/run_bench.py`.*",
            "",
        ]
    )

    return "\n".join(lines)


def generate_report_and_charts(results: dict[str, Any], output_dir: Path) -> None:
    """Generate PNG charts under ``output_dir/charts/`` and ``output_dir/REPORT.md``."""
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    _plot_throughput(results, charts_dir / "throughput_comparison.png")
    _plot_memory_and_latency(results, charts_dir / "memory_and_latency.png")

    report_md = _render_markdown_report(results)
    (output_dir / "REPORT.md").write_text(report_md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate benchmark PNG charts and REPORT.md from results.json."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).resolve().parent / "results.json",
        help="Path to benchmarks/results.json.",
    )
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    generate_report_and_charts(data, args.results.parent)
    print(f"Regenerated charts and REPORT.md in {args.results.parent}")


if __name__ == "__main__":
    main()
