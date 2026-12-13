# Custom PyTorch LLM Inference Engine — Benchmark Report

## Hardware & Configuration

- **Device:** `cuda:0` (Tesla T4)
- **PyTorch:** `2.14.1+cu130` | **Transformers:** `5.24.1`
- **Target Model:** `Qwen/Qwen3-4B` (FP size: `7672.25 MB` → INT8 size: `4209.36 MB`, `45.14%` reduction)
- **Draft Model:** `Qwen/Qwen3-0.6B`
- **Decoding:** Greedy (`temperature=0.0`), `max_new_tokens=128`, `gamma=4`, `warmup=1`
- **Prompts Evaluated:** code, technical, creative

## Aggregated Performance Comparison

| Mode | Avg TTFT (ms) | Avg TPOT (ms/tok) | Avg Throughput (tok/s) | Peak VRAM (MB) | Avg KV-Cache (MB) | Speedup vs `naive` | Speedup vs `kv_cache` | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `naive` | 81.43 | 66.45 | 15.04 | 7821.31 | 0.00 | 1.00x | 0.77x | PASS |
| `kv_cache` | 51.97 | 51.64 | 19.40 | 7756.78 | 20.44 | 1.29x | 1.00x | PASS |
| `kv_cache_int8` | 132.81 | 128.50 | 7.78 | 4312.37 | 20.44 | 0.52x | 0.40x | N/A (quantized) |
| `speculative` | 106.45 | 81.83 | 12.25 | 8917.84 | 36.22 | 0.81x | 0.63x | PASS |
| `hf_generate` | N/A | 52.29 | 19.13 | 7756.79 | N/A | 1.27x | 0.99x | PASS |

## Speculative Decoding Breakdown by Prompt Type

| Prompt Type | Prompt Tokens | Generated Tokens | Acceptance Rate (α) | Mean Accepted (τ tok/pass) | Target Forward Passes | Throughput (tok/s) | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `code` | 21 | 128 | 49.70% | 2.91 | 44 | 13.16 | PASS |
| `technical` | 14 | 128 | 46.07% | 2.78 | 46 | 12.45 | PASS |
| `creative` | 20 | 128 | 36.76% | 2.42 | 53 | 11.14 | PASS |

## Visualizations

### Throughput (Tokens / sec)
![Throughput Comparison](charts/throughput_comparison.png)

### Latency (TPOT) & Peak VRAM
![Memory and Latency](charts/memory_and_latency.png)

---
*Generated automatically by `benchmarks/run_bench.py`.*
