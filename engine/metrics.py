"""Latency, throughput, and VRAM metrics for LLM inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GenerationMetrics:
    """Structured performance metrics recorded for a single generation run."""

    mode: str
    model_name: str
    device: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    tokens_per_sec: float
    peak_vram_mb: float
    kv_cache_mb: float = 0.0
    acceptance_rate: float | None = None
    mean_accepted_tokens: float | None = None
    target_forward_passes: int | None = None


def is_cuda_device(device: torch.device | str) -> bool:
    """Return True if the given device refers to a CUDA GPU and CUDA is available."""
    return torch.device(device).type == "cuda" and torch.cuda.is_available()


def sync_device(device: torch.device | str) -> None:
    """Synchronize CUDA kernels before taking wall-clock or memory readings."""
    if is_cuda_device(device):
        torch.cuda.synchronize(device)


def reset_peak_vram(device: torch.device | str) -> None:
    """Reset PyTorch's CUDA peak memory tracker prior to a benchmarked run."""
    if is_cuda_device(device):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_vram_mb(device: torch.device | str) -> float:
    """Return peak allocated CUDA VRAM in megabytes, or 0.0 on CPU."""
    if not is_cuda_device(device):
        return 0.0
    torch.cuda.synchronize(device)
    peak_bytes = torch.cuda.max_memory_allocated(device)
    return peak_bytes / (1024.0 * 1024.0)


def format_metrics_table(metrics: GenerationMetrics) -> str:
    """Format a GenerationMetrics instance as a clean ASCII summary table."""
    rows = [
        ("Mode", metrics.mode),
        ("Model", metrics.model_name),
        ("Device", metrics.device),
        ("Prompt Tokens", str(metrics.prompt_tokens)),
        ("Generated Tokens", str(metrics.generated_tokens)),
        ("TTFT (ms)", f"{metrics.ttft_ms:.2f}"),
        ("TPOT (ms/tok)", f"{metrics.tpot_ms:.2f}"),
        ("Total Latency (ms)", f"{metrics.total_ms:.2f}"),
        ("Throughput (tok/s)", f"{metrics.tokens_per_sec:.2f}"),
        ("Peak VRAM (MB)", f"{metrics.peak_vram_mb:.2f}"),
        ("KV-Cache (MB)", f"{metrics.kv_cache_mb:.2f}"),
    ]

    if metrics.acceptance_rate is not None:
        rows.append(("Acceptance Rate", f"{metrics.acceptance_rate * 100.0:.2f}%"))
    if metrics.mean_accepted_tokens is not None:
        rows.append(("Mean Accepted (tok/pass)", f"{metrics.mean_accepted_tokens:.2f}"))
    if metrics.target_forward_passes is not None:
        rows.append(("Target Forward Passes", str(metrics.target_forward_passes)))

    key_width = max(len("Metric"), *(len(k) for k, _ in rows))
    val_width = max(len("Value"), *(len(v) for _, v in rows))
    border = f"+-{'-' * key_width}-+-{'-' * val_width}-+"

    lines = [
        border,
        f"| {'Metric'.ljust(key_width)} | {'Value'.ljust(val_width)} |",
        border,
    ]
    for key, value in rows:
        lines.append(f"| {key.ljust(key_width)} | {value.rjust(val_width)} |")
    lines.append(border)
    return "\n".join(lines)


def print_metrics(metrics: GenerationMetrics) -> None:
    """Print the formatted GenerationMetrics table to stdout."""
    print(format_metrics_table(metrics))
