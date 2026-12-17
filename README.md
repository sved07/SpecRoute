# SpecRoute

**When is speculative decoding worth its cost?** SpecRoute is a Python research package for single-request, greedy LLM inference. It uses measured GPU timings to decide whether to run a smaller draft model, reuse a matching token sequence, or continue with the target alone.

[Benchmark report](benchmarks/README.md) · [Colab notebook](notebooks/SpecRoute_V3_2.ipynb) · [Algorithm](docs/v3_2.md) · [Decoder source](src/specroute/budgeted.py)

## What the experiments show

On eight deliberately repetitive Qwen2.5-7B prompts, Hybrid took **12.20 s versus 21.62 s** for Hugging Face greedy on an L4 in FP16. That is **1.77× generation speedup**, or **37.4% less time** after charging Hybrid for calibration. On 24 held-out prompts in the same precision, Hybrid was **4.3% slower** including calibration.

| Qwen2.5-7B workload | GPU | Precision | Generation speedup | Time saved incl. calibration |
|---|---|---|---:|---:|
| Lookup | L4 | FP16 | 1.77× | 37.4% |
| Lookup | L4 | BF16 | 1.50× | 26.5% |
| Lookup | A100 | BF16 | 1.51× | 25.6% |
| Holdout | L4 | FP16 | 0.97× | −4.3% |
| Holdout | L4 | BF16 | 1.00× | −1.4% |

Hybrid matched all **171/171** greedy sequences recorded across 13 runs, including repeats, across **38 distinct prompt strings**. It bypassed speculation on 76 requests and rolled back on 76 more. Only 19 completed with speculative work retained. These observations do not guarantee exactness or a speedup on new inputs. Native HF lookup was faster on the lookup suites but did not always return the same sequence or length.

## Start without a GPU

Use Python 3.10+ in a fresh environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python examples/lookup.py
python -m unittest discover -s tests -v
python scripts/verify.py
```

The example uses a toy target and synthetic costs. The audit checks the original GPU exports, hashes and decoder parity without loading any model. Three optional tiny-Llama tests skip without PyTorch and Transformers.

## Reproduce a model run

**Colab:** Upload the [standalone notebook](notebooks/SpecRoute_V3_2.ipynb) into a fresh GPU session. Choose the preset, precision and workload in the first code cell, then run all cells. Start with T4 / smoke / FP16. Save the exported ZIP. The notebook installs its pinned Transformers stack into a temporary import directory rather than replacing shared packages.

**Local:** Install a compatible PyTorch build for your hardware, then run:

```bash
python -m pip install -r requirements.txt
python scripts/benchmark.py --preset smoke
python scripts/benchmark.py --preset qwen7 --precision fp16 --workload lookup
```

The runner downloads both models and writes results to `outputs/`. Qwen7 requires a CUDA GPU with at least 22 GiB total VRAM; choose an L4 or A100. Only smoke supports CPU fallback, which uses FP32. See [reproduction details](benchmarks/README.md#reproduction) before comparing hardware.

## How routing works

1. Measure target, draft, verification and lookup costs. Start with a clean greedy prefix.
2. Estimate the time to finish each candidate suffix, including possible rollback. Defer speculation if the estimated gain is too small or the work allowance is insufficient.
3. Verify proposals with the target and monitor logit gaps and elapsed work. On a trigger, crop the cache to the clean checkpoint and regenerate once, without a second attempt.

The [model-only and hybrid policies](src/specroute/budgeted.py) share a [cache backend](src/specroute/decoder.py). The [checkpoint baseline](src/specroute/checkpoint.py) is retained for controlled comparisons. See the [offline example](examples/lookup.py) for the backend contract. Use a fresh backend per request, pass model-specific EOS IDs and measured costs in milliseconds, and wrap real model calls in PyTorch inference mode.

## Scope and maintenance

This is a research implementation, not a drop-in replacement for `generate()`. It assumes batch size one, shared tokenizer IDs, append-only full-attention caches and greedy decoding without custom logits processors. It does not implement sampling, streaming or batched serving. The time allowance is a heuristic, not a deadline.

Package **1.0.0** identifies this repository snapshot; **V3.2** identifies the experimental policy. Edit the Python modules first. Mirror decoder changes in the notebook and run the audit before submitting changes. Frozen notebook results are not new measurements of the Python CLI. Keep new runs separate from the archived exports.
