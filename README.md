# SpecRoute

**When should a language model skip speculative decoding?** SpecRoute measures the cost of drafting and verifying tokens, then decides whether to draft or decode directly. It also tests whether the way a KV cache was built can change a later greedy token choice.

This is an independent PyTorch and Hugging Face Transformers experiment, not an upstream feature. It supports single-request greedy decoding with full-attention causal models. V3 is a research snapshot, not a production inference engine.

[Run V3](notebooks/SpecRoute_V3.ipynb) · [Architecture](docs/architecture.md) · [Cache replay](docs/numerical_divergence.md) · [Benchmark data](benchmarks/README.md)

## What the experiments found

- **High acceptance was not enough.** On [SmolLM-1.7B, L4 FP16](benchmarks/v2/smollm-l4-fp16/routing.csv), V1 accepted 249 of 288 draft tokens. It still delivered only 33.80 tokens/s versus 38.85 for HF greedy. V2 disabled drafting and reached 39.20 tokens/s.
- **A target-only step can still disagree with greedy.** In a [Qwen2.5-7B replay](docs/numerical_divergence.md), rebuilding earlier cache entries changed the next token from “the” to “one” at the same committed prefix. This does not establish a Transformers bug.
- **Recovery is expensive.** V3 Guard matched all 72 Qwen regression outputs, but on L4 BF16 it restarted 15 of 18 requests. On A100 it never drafted. The result is not a general guarantee or a demonstrated end-to-end speedup.

## Qwen2.5-7B regression results

Target: Qwen2.5-7B. Draft: Qwen2.5-0.5B. Six prompts × three repeats per configuration, batch size one, at most 64 new tokens. Each cell reports **median tokens/s · exact matches out of 18** against that run's HF greedy output. Rates exclude calibration but include restarts.

| GPU / dtype | HF greedy | HF assisted | V3 Route | V3 Guard | Guard restarts |
|---|---:|---:|---:|---:|---:|
| [L4 FP16](benchmarks/v3/qwen7-l4-fp16/summary.csv) | 16.63 · 18 | 16.75 · 15 | 16.71 · 15 | 16.44 · 18 | 6 |
| [L4 BF16](benchmarks/v3/qwen7-l4-bf16/summary.csv) | 16.62 · 18 | 16.18 · 9 | 16.62 · 9 | 14.16 · 18 | 15 |
| [A100 FP16](benchmarks/v3/qwen7-a100-fp16/summary.csv) | 32.28 · 18 | 20.75 · 15 | 32.61 · 18 | 32.67 · 18 | 0 |
| [A100 BF16](benchmarks/v3/qwen7-a100-bf16/summary.csv) | 32.32 · 18 | 21.15 · 15 | 32.59 · 18 | 32.61 · 18 | 0 |

![HF greedy completed each 18-request workload sooner than V3 Guard when charging setup once.](assets/timing.png)

The chart includes one fresh V3 calibration and excludes loading and warm-up. Different continuations can have different lengths, so a higher rate with mismatches is **not** a lossless speedup. Repeats measure timing variation, not independent prompts. These six short prompts are a regression suite, not a serving workload.

## Run in Colab

1. Download [the self-contained V3 notebook](notebooks/SpecRoute_V3.ipynb). In [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select a fresh GPU runtime.
2. Start with the default smoke preset on T4. For the L4 cache-history case use the settings below in the first cell. Keep the remaining defaults and run all cells.
3. Save the downloaded ZIP. Inspect `summary.csv`, `restarts.json` and `replay.json`. Check how many tokens were drafted before interpreting perfect agreement.

```python
preset = "qwen7"
precision = "fp16"
workload = "regression"
reuse_profile = False
```

Use L4 or A100 for Qwen7B. T4 users can run the smaller SmolLM pair in FP16. The notebook installs its pinned Transformers stack locally in a temporary directory. It downloads public model weights; none are included in this repository.

## Verify the evidence without a GPU

From the repository root with Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/verify.py
```

The core package has no mandatory ML dependencies. The optional tiny Llama test skips without PyTorch and Transformers. The verifier recomputes token agreement and median throughput for all 15 runs using the recorded IDs and durations. This checks the archive, not the accuracy of the original GPU timers.

For local model experiments use a dedicated environment with a compatible CUDA PyTorch installation, then run `python -m pip install -r requirements.txt`. To reproduce the single-token cache comparison, follow the [replay guide](docs/numerical_divergence.md). To regenerate the chart, run `python scripts/plot.py`.

## Versions

| Snapshot | Focus |
|---|---|
| [V1](notebooks/SpecRoute_V1.ipynb) | Adaptive lookahead, confidence stopping and periodic probes |
| [V2](notebooks/SpecRoute_V2.ipynb) | Measured cost gate, backoff ablations and block-size replay |
| [V3](notebooks/SpecRoute_V3.ipynb) | Profitability-based routing, guarded restart and cache-history replay |

**Legacy setup warning:** V1 uninstalls Gradio, gradio-client and Diffusers. Only run it in a disposable runtime. V2 and V3 avoid those uninstalls.

The [Python decoder](src/specroute/decoder.py) is extracted from V3 with explicit configuration arguments and input checks. The notebooks remain standalone snapshots; the archived runs were produced by the notebooks, not the extracted package.

## Open work

Reduce restart costs without trusting speculative KV entries, separate cold-start overhead from calibration, and test on independent prompts. V3.1 has not been benchmarked or included.
