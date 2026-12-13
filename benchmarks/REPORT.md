# Custom PyTorch LLM Inference Engine — Benchmark Report

## Hardware & Configuration

- **Device:** `cpu` (Intel64 Family 6 Model 186 Stepping 3, GenuineIntel)
- **PyTorch:** `2.15.0+cpu` | **Transformers:** `5.27.1`
- **Target Model:** `Qwen/Qwen3-0.6B` (FP size: `2273.75 MB` → INT8 size: `1015.06 MB`, `55.36%` reduction)
- **Draft Model:** `Qwen/Qwen3-0.6B`
- **Decoding:** Greedy (`temperature=0.0`), `max_new_tokens=32`, `gamma=4`, `warmup=0`
- **Prompts Evaluated:** code

## Aggregated Performance Comparison

| Mode | Avg TTFT (ms) | Avg TPOT (ms/tok) | Avg Throughput (tok/s) | Peak VRAM (MB) | Avg KV-Cache (MB) | Speedup vs `naive` | Speedup vs `kv_cache` | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `naive` | 1482.24 | 2407.34 | 0.42 | 0.00 | 0.00 | 1.00x | 0.17x | PASS |
| `kv_cache` | 762.51 | 397.79 | 2.44 | 0.00 | 11.38 | 5.81x | 1.00x | PASS |
| `kv_cache_int8` | 2402.85 | 982.93 | 0.97 | 0.00 | 11.38 | 2.32x | 0.40x | N/A (quantized) |
| `speculative` | 1543.84 | 509.26 | 1.85 | 0.00 | 22.53 | 4.39x | 0.76x | PASS |
| `hf_generate` | N/A | 472.64 | 2.12 | 0.00 | N/A | 5.03x | 0.87x | PASS |

## Speculative Decoding Breakdown by Prompt Type

| Prompt Type | Prompt Tokens | Generated Tokens | Acceptance Rate (α) | Mean Accepted (τ tok/pass) | Target Forward Passes | Throughput (tok/s) | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `code` | 21 | 32 | 100.00% | 4.00 | 8 | 1.85 | PASS |

## Visualizations

### Throughput (Tokens / sec)
![Throughput Comparison](charts/throughput_comparison.png)

### Latency (TPOT) & Peak VRAM
![Memory and Latency](charts/memory_and_latency.png)

---
*Generated automatically by `benchmarks/run_bench.py`.*
