# SpecRoute

[![PyPI](https://img.shields.io/pypi/v/specroute)](https://pypi.org/project/specroute/)
[![CPU checks](https://github.com/sved07/SpecRoute/actions/workflows/checks.yml/badge.svg)](https://github.com/sved07/SpecRoute/actions/workflows/checks.yml)
[![CLI smoke](https://github.com/sved07/SpecRoute/actions/workflows/cli-smoke.yml/badge.svg)](https://github.com/sved07/SpecRoute/actions/workflows/cli-smoke.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Release](https://img.shields.io/github/v/release/sved07/SpecRoute)](https://github.com/sved07/SpecRoute/releases/latest)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sved07/SpecRoute/blob/main/notebooks/SpecRoute_V3_2.ipynb)

**Hardware-aware adaptive speculative decoding for LLM inference.**

When is speculative decoding worth its cost? SpecRoute is a Python research package for single-request, greedy LLM inference. It uses measured GPU timings to decide whether to run a smaller draft model, reuse a matching token sequence, or continue with the target alone. Recovery-aware routing and numerical safeguards aim to limit the cost and output divergence of unsuccessful speculation.

[PyPI package](https://pypi.org/project/specroute/) · [Benchmark report](benchmarks/README.md) · [Colab notebook](notebooks/SpecRoute_V3_2.ipynb) · [Algorithm](docs/v3_2.md) · [Decoder source](src/specroute/decoder.py)

| Best observed generation speedup | Best calibration-inclusive time reduction | Exact sequence matches | Timed evaluations |
| :---: | :---: | :---: | :---: |
| **1.77×** | **37.38%** | **342/342** | **1,368** |

The best speedup is relative to Hugging Face greedy decoding on eight deliberately repetitive Qwen2.5-7B prompts on an NVIDIA L4 (FP16). Exact matches combine two SpecRoute policies, each evaluated on 171 requests, including repeated prompts. These are observed results, not universal guarantees.

## Installation

Python 3.10 or newer is required. Use a fresh virtual environment to avoid dependency conflicts.

Install the published package from [PyPI](https://pypi.org/project/specroute/):

```bash
python -m pip install specroute
```

To reproduce the v1.0.1 package specifically:

```bash
python -m pip install specroute==1.0.1
```

Check the installed version and public decoder imports:

```bash
python -c "from importlib.metadata import version; from specroute import RiskPolicy, decode_budgeted; print(version('specroute'))"
```

The base package does not require PyTorch or Transformers. For Hugging Face model integration, install a compatible PyTorch build for your hardware and then install the optional model dependencies:

```bash
python -m pip install "specroute[models]==1.0.1"
```

The model extra pins Transformers 4.57.3 and its companion libraries for reproducibility. Use a dedicated environment rather than changing the dependencies of an existing Colab installation. To run the benchmark CLI, examples, or archive verifier, clone the repository as described below; those scripts and the benchmark evidence are not part of the PyPI package API.

## Documentation

| I want to… | Guide |
|---|---|
| Run my first decoder call and interpret its trace | [Python API](docs/API.md) |
| Understand routing, checkpoints and recovery | [V3.2 algorithm](docs/v3_2.md) |
| Reproduce the results | [Benchmark report](benchmarks/README.md) · [CLI validation](benchmarks/validation/README.md) |
| Fix installation, CUDA or export errors | [Troubleshooting](docs/TROUBLESHOOTING.md) |
| Run tests or submit a change | [Contributing](CONTRIBUTING.md) |
| Publish a new package version | [Maintainer release guide](docs/RELEASING.md) |

## Architecture

```mermaid
flowchart TD
    A[Input prompt] --> B[Measure target, draft, verification and lookup costs]
    B --> C[Clean greedy prefix and checkpoint]
    C --> D{Recovery-aware profitability router}
    D -->|Model proposal| E[Draft model]
    D -->|Matching token sequence| F[Prompt lookup]
    D -->|Insufficient estimated gain or budget| G[Target-only decoding]
    E --> H[Target verification]
    F --> H
    H --> I{Numerical or work-budget trigger?}
    I -->|No| J[Commit verified tokens]
    I -->|Yes| K[Restore clean checkpoint]
    K --> L[Regenerate with target only]
    J --> M{Stopping condition met?}
    G --> M
    M -->|No| D
    M -->|Yes| N[Return output]
    L --> N
```

*Conceptual V3.2 control flow; not a complete implementation-level trace.*

SpecRoute combines:

- **Hardware-aware routing:** measures target, draft, verification and lookup costs rather than assuming speculation is always beneficial.
- **Recovery-aware cost estimation:** accounts for potential rollback when selecting candidate suffixes.
- **Bounded speculative work:** limits exposure to expensive failed speculation using a heuristic work allowance.
- **Hybrid proposals:** supports both draft-model proposals and matching token sequences from the prompt.
- **Checkpoint recovery:** restores a clean cache checkpoint and regenerates once when a guard triggers.
- **Numerical safeguards:** monitors logit gaps and elapsed work; does not claim universal numerical equivalence.

## Benchmark results

### Generation speedup

On eight deliberately repetitive Qwen2.5-7B prompts, Hybrid took **12.20 s versus 21.62 s** for Hugging Face greedy on an L4 in FP16. That is 1.77× generation speedup, or 37.4% less time after charging Hybrid for calibration. On 24 held-out prompts in the same precision, Hybrid was 4.3% slower including calibration.

| Qwen2.5-7B workload | GPU | Precision | Generation speedup | Time saved incl. calibration |
|---|---|---|---:|---:|
| Lookup | L4 | FP16 | 1.77× | 37.4% |
| Lookup | L4 | BF16 | 1.50× | 26.5% |
| Lookup | A100 | BF16 | 1.51× | 25.6% |
| Holdout | L4 | FP16 | 0.97× | −4.3% |
| Holdout | L4 | BF16 | 1.00× | −1.4% |

```mermaid
xychart-beta
    title "Generation speedup vs HF greedy (1x baseline)"
    x-axis ["L4 FP16 lookup", "L4 BF16 lookup", "A100 BF16 lookup", "L4 FP16 holdout", "L4 BF16 holdout"]
    y-axis "Speedup (x)" 0 --> 2
    bar [1.77, 1.50, 1.51, 0.97, 1.00]
    line [1, 1, 1, 1, 1]
```

Generation speedup excludes calibration. The table reports calibration-inclusive time savings separately; negative values indicate a slowdown. Native HF lookup was faster on the lookup suites but did not always return the same sequence or length.

### Exact sequence agreement

| Method | Exact matches | Agreement |
|---|---:|---:|
| SpecRoute Hybrid | 171/171 | 100% |
| SpecRoute Model-only | 171/171 | 100% |
| HF Dynamic | 137/171 | 80.1% |
| HF Prompt Lookup | 102/171 | 59.6% |

```mermaid
xychart-beta
    title "Exact sequence agreement (171 evaluations per method)"
    x-axis ["Hybrid", "Model-only", "HF Dynamic", "HF Lookup"]
    y-axis "Agreement (%)" 0 --> 100
    bar [100, 100, 80.1, 59.6]
```

Agreement is measured against the recorded HF greedy token sequences. HF Prompt Lookup mismatches include observed output-length violations on Transformers 4.57.3; they are not all numerical divergence. Current upstream behavior has not been verified. The 171 requests per method include repetitions across 38 distinct prompt strings, so the combined 342 matches are not independent trials.

### Hybrid routing outcomes

```mermaid
pie showData
    title Hybrid routing outcomes (171 requests)
    "Bypassed speculation" : 76
    "Recovered through rollback" : 76
    "Retained speculative work" : 19
```

Only 19 of 95 requests that attempted speculation completed with speculative work retained. This illustrates the cost of conservative recovery and why speedups are workload-dependent.

### Experimental coverage

- 13 archived runs; 1,368 timed evaluations across eight methods.
- NVIDIA T4, L4 and A100 GPUs.
- Qwen2.5-7B and SmolLM model configurations.
- FP16 and BF16 experiments, including smoke, regression, lookup and holdout workloads.
- Original benchmark exports, consolidated results and checksums in [`benchmarks/`](benchmarks/).

See the [benchmark report](benchmarks/README.md) for detailed results and methodology.

## Development quick start without a GPU

Use Python 3.10+ in a fresh environment. From the repository root:

```bash
git clone https://github.com/sved07/SpecRoute.git
cd SpecRoute
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/lookup.py
python -m unittest discover -s tests -v
python scripts/verify.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead.

The example uses a toy target and synthetic costs. The audit checks the original GPU exports, hashes and decoder parity without loading any model. Three optional tiny-Llama tests skip without PyTorch and Transformers.

## Reproduce a model run

### Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sved07/SpecRoute/blob/main/notebooks/SpecRoute_V3_2.ipynb)

Open the standalone notebook in a fresh GPU session. Choose the preset, precision and workload in the first code cell, then run all cells. Start with T4 / smoke / FP16. Save the exported ZIP. The notebook installs its pinned Transformers stack into a temporary import directory rather than replacing shared packages.

### Python CLI

Install a compatible PyTorch build for your hardware, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/benchmark.py --preset smoke
python scripts/benchmark.py --preset qwen7 --precision fp16 --workload lookup
```

The runner downloads both models and writes results to `outputs/`. Qwen7 requires a CUDA GPU with at least 22 GiB total VRAM; choose an L4 or A100. Only smoke supports CPU fallback, which uses FP32. See the [reproduction details](benchmarks/README.md) before comparing hardware.

The archived GPU measurements were generated with the notebook, not the packaged CLI. The packaged CLI has completed separate CPU (FP32) and Tesla T4 (FP16) smoke runs, each with 24/24 exact matches across eight methods (48/48 combined, including reference rows). Both raw CLI archives are available. See [CLI validation](benchmarks/validation/README.md). These short runs do not establish general speedup or exercise all speculative recovery paths.

## How routing works

1. Measure target, draft, verification and lookup costs. Start with a clean greedy prefix.
2. Estimate the time to finish each candidate suffix, including possible rollback. Defer speculation if the estimated gain is too small or the work allowance is insufficient.
3. Verify proposals with the target and monitor logit gaps and elapsed work. On a trigger, crop the cache to the clean checkpoint and regenerate once, without a second attempt.

The [model-only and hybrid policies](src/specroute/budgeted.py) share a [cache backend](src/specroute/decoder.py). The [checkpoint baseline](src/specroute/checkpoint.py) is retained for controlled comparisons. See the [offline example](examples/lookup.py) for the backend contract. Use a fresh backend per request, pass model-specific EOS IDs and measured costs in milliseconds, and wrap real model calls in PyTorch inference mode.

## Repository layout

```text
.github/workflows/     CPU checks, CLI smoke validation and PyPI publishing
benchmarks/            Original exports, results and verification hashes
docs/                  Algorithm documentation
examples/              Offline example
notebooks/             Standalone Colab reproduction notebook
scripts/               Benchmark runner and archive verifier
src/specroute/         Python implementation
tests/                 Functional and optional model integration tests
```

## Scope and limitations

This is a research implementation, not a drop-in replacement for `generate()`. It assumes batch size one, shared tokenizer IDs, append-only full-attention caches and greedy decoding without custom logits processors. It does not implement sampling, streaming or batched serving. The time allowance is a heuristic, not a deadline.

Performance depends on hardware, precision, model pairing and workload. Recovery can erase speculative gains. Observed exact agreement does not guarantee exactness on new inputs. The holdout results and routing outcomes above are included to make these limitations explicit.

## Development and reproducibility

Package 1.0.1 is the packaging and reproducibility update to the initial repository snapshot; V3.2 identifies the experimental policy. See the [changelog](CHANGELOG.md) for release changes. Distribution builds are checked before publication through the GitHub Actions PyPI publishing workflow. Edit the Python modules first. Mirror decoder changes in the notebook and run the audit before submitting changes. Frozen notebook results are not new measurements of the Python CLI. Keep new runs separate from the archived exports.

## Citation

If you use SpecRoute in research, please cite the version you used. See [CITATION.cff](CITATION.cff). The initial software release can be cited as:

```bibtex
@misc{vedula2026specroute,
  author = {Vedula, Swaroop},
  title = {SpecRoute: Hardware-Aware Adaptive Speculative Decoding for LLM Inference},
  year = {2026},
  howpublished = {GitHub software repository, version 1.0.0},
  url = {https://github.com/sved07/SpecRoute/releases/tag/v1.0.0}
}
```

## License

Released under the [Apache License 2.0](LICENSE). Third-party models and dependencies retain their respective licenses.
