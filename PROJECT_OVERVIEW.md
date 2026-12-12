# Custom PyTorch LLM Inference Engine — Project Overview

A portfolio-grade LLM inference engine built from scratch in PyTorch **without** calling Hugging Face's `model.generate()`. The goal is to implement, measure, and compare the core systems optimizations that power modern LLM serving engines: custom sampling, prefill/decode KV-caching, weight-only INT8 quantization, speculative decoding, and streaming inference.

## Target Models
- **Local / Draft Model:** `Qwen/Qwen3-0.6B` (fast CPU/local iteration and speculative draft model)
- **GPU / Target Model:** `Qwen/Qwen3-4B` (GPU benchmarking on Colab/Kaggle and speculative target model)

## 7-Day Roadmap

| Day | Focus | Key Deliverables |
| --- | --- | --- |
| **Day 1** | Foundation & Naive Baseline | Repo setup, manual PyTorch sampler (greedy, temperature, top-p), naive autoregressive loop (no KV-cache), latency & VRAM metrics (`TTFT`, `TPOT`, `tokens/sec`, peak VRAM), and `run_day1.py` CLI. |
| **Day 2** | Prefill + Decode & Custom KV-Cache | Manual prefill vs. decode split with a custom KV-Cache manager to eliminate $O(N^2)$ redundant prompt/history recomputation. |
| **Day 3** | INT8 Weight-Only Quantization | Custom per-channel INT8 weight-only quantization in pure PyTorch to cut memory footprint and improve memory-bandwidth-bound decode speed. |
| **Day 4** | Speculative Decoding | Draft-and-verify decoding (`Qwen/Qwen3-0.6B` draft + `Qwen/Qwen3-4B` target) with exact rejection sampling and KV-cache rollback. |
| **Day 5** | Automated Benchmarking Suite | Head-to-head benchmark harness comparing `naive`, `kv_cache`, `quantized`, `speculative`, and HF `model.generate`, outputting `benchmarks/REPORT.md`. |
| **Day 6** | Streaming API & Comparison UI | FastAPI Server-Sent Events (SSE) streaming server + live side-by-side comparison UI. |
| **Day 7** | Polish & Portfolio Packaging | Profiling notes, bottleneck analysis, cleanup, and a portfolio-grade `README.md`. |

## Engineering Principles
- **Zero `model.generate()` shortcuts** in the custom engine: every forward pass, sampling step, cache update, and stopping condition is explicitly implemented in PyTorch.
- **Reproducible metrics:** synchronized CUDA timing (`torch.cuda.synchronize()`), explicit `TTFT` / `TPOT` / throughput separation, and peak VRAM tracking.
- **Clean, modular architecture:** each optimization builds cleanly inside `engine/` so every stage can be benchmarked in isolation on Day 5.
