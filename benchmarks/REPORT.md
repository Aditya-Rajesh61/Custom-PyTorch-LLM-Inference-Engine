# Custom PyTorch LLM Inference Engine — Benchmark Report

## Hardware & Configuration

- **Device:** `cuda:0` (NVIDIA L4)
- **PyTorch:** `2.14.1+cu130` | **Transformers:** `5.24.1`
- **Target Model:** `Qwen/Qwen3-8B` (FP size: `15622.59 MB` → INT8 size: `9001.26 MB`, `42.38%` reduction)
- **Draft Model:** `Qwen/Qwen3-1.7B`
- **Decoding:** Greedy (`temperature=0.0`), `max_new_tokens=128`, `gamma=4`, `warmup=1`
- **Prompts Evaluated:** code, technical, creative

## Aggregated Performance Comparison

| Mode | Avg TTFT (ms) | Avg TPOT (ms/tok) | Avg Throughput (tok/s) | Peak VRAM (MB) | Avg KV-Cache (MB) | Speedup vs `naive` | Speedup vs `kv_cache` | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `naive` | 96.53 | 83.72 | 11.93 | 15719.96 | 0.00 | 1.00x | 0.79x | PASS |
| `kv_cache` | 73.61 | 66.16 | 15.10 | 15654.99 | 20.44 | 1.27x | 1.00x | PASS |
| `kv_cache_int8` | 154.33 | 140.29 | 7.12 | 9129.17 | 20.44 | 0.60x | 0.47x | N/A (quantized) |
| `speculative` | 115.81 | 81.99 | 12.18 | 18961.38 | 36.22 | 1.02x | 0.81x | PASS |
| `hf_generate` | N/A | 66.54 | 15.03 | 15655.00 | N/A | 1.26x | 1.00x | PASS |

## Speculative Decoding Breakdown by Prompt Type

| Prompt Type | Prompt Tokens | Generated Tokens | Acceptance Rate (α) | Mean Accepted (τ tok/pass) | Target Forward Passes | Throughput (tok/s) | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `code` | 21 | 128 | 52.15% | 2.98 | 43 | 12.75 | PASS |
| `technical` | 14 | 128 | 42.02% | 2.61 | 49 | 11.42 | PASS |
| `creative` | 20 | 128 | 47.16% | 2.84 | 45 | 12.38 | PASS |

## Visualizations

### Throughput (Tokens / sec)
![Throughput Comparison](charts/throughput_comparison.png)

### Latency (TPOT) & Peak VRAM
![Memory and Latency](charts/memory_and_latency.png)

---
*Generated automatically by `benchmarks/run_bench.py`.*
