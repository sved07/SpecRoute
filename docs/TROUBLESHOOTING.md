# Troubleshooting SpecRoute

[Home](../README.md) · [API](API.md) · [Contributing](../CONTRIBUTING.md)

## Start with the failing layer

Run these commands in the same environment as the failing script:

```bash
python -c "import sys; print(sys.executable, sys.version)"
python -m pip show specroute
python -m pip check
python -c "import specroute; print(specroute.__file__)"
```

If the import succeeds but the benchmark fails, run `python examples/lookup.py` from the checkout. This exercises the decoder without model downloads. For a model run, also check:

```bash
python -c "import torch, transformers; print(torch.__version__, transformers.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Installation and Colab

**No module named specroute or missing scripts.** Use Python 3.10+ and install with the interpreter shown above. From the checkout root, run `python -m pip install -e .`. A package-only install does not give you the repository's scripts, tests or notebook. If `scripts/benchmark.py` is missing, check your working directory before reinstalling.

**Gradio or Diffusers requires a newer huggingface-hub.** The model extra targets Transformers 4.57.3 and Hub 0.36.2. Installing it into a shared environment can break unrelated packages. For local CLI experiments, create a dedicated environment and install `requirements.txt` there. For Colab, start a fresh runtime and use the [standalone notebook](../notebooks/SpecRoute_V3_2.ipynb) with its isolated dependency setup. Save results before resetting. Do not force an upgrade of just one pinned dependency.

**ensurepip failed, followed by No module named pip.** The new environment was not fully created. Do not continue installing into it. On Colab use the standalone notebook instead. On a local system, install the venv support matching your Python distribution, create a fresh environment at a new path, activate it and verify `python -m pip --version` before proceeding.

**NameError: lookup_tokens.** Check that the benchmark script imports `lookup_tokens` from `specroute.budgeted`. The v1.0.1 CLI includes the fix. Updating the installed package alone does not replace an old local script. Update the checkout as well.

## GPU and memory

| Symptom | Next step |
|---|---|
| CPU fallback or no CUDA device | Check the PyTorch diagnostic above. In Colab select a GPU runtime and reconnect. Locally confirm a CUDA-capable PyTorch build. For intentional CPU use, select `smoke`; it runs in FP32. |
| BF16 rejected on a T4 | Select FP16. Use compatible hardware such as L4 or A100 for BF16. |
| Qwen7 rejected or out of memory | The CLI requires at least 22 GiB total CUDA memory for `qwen7`. Free memory still matters. Close unused sessions or switch to `qwen` or `smoke`. |
| Optional model tests skipped | Check the skip reason with `python -m unittest discover -s tests -v`. Install the model dependencies in an isolated environment to exercise model paths. |

## Missing result ZIP or IndexError

An empty file list makes `results[-1]` fail. First confirm the benchmark reached its **Saved** message. A partial JSONL file is not a completed archive. The CLI defaults to `outputs/` relative to the directory from which it was launched, unless you supplied `--output`.

In Colab, list matches first:

```python
from pathlib import Path

results = sorted(Path("/content").rglob("SpecRoute_V3_2_*.zip"))
for i, path in enumerate(results):
    print(i, path)
if not results:
    print("No complete ZIP found. Check the first benchmark error and output path.")
```

After checking the printed paths, set `index` to the desired run. Avoid downloading an older archive from a previous experiment.

```python
from google.colab import files

index = 0
if 0 <= index < len(results):
    files.download(str(results[index]))
else:
    print("Select an index from the list above.")
```

## Results look wrong

- **Missing/invalid calibration:** check that calibration keys `0`, `2`, `4`, `8` are integers, not JSON strings, and that `"draft"` is present. See the [cost contract](API.md#decode_budgeted). If an old profile is incompatible, retry without `--profile` in a new output directory.
- **No proposals:** inspect trace reasons. A cost bypass, short budget or missing repeated suffix may be expected. Exact agreement on a bypass does not test speculative verification.
- **Good throughput but slower total time:** compare generation and setup separately. Short workloads may not amortize calibration. Compare like-for-like prompts, precision and token counts.
- **Token mismatch:** compare sequence lengths and first differing token against a fresh greedy reference. Check EOS IDs, shared token mapping, model revisions and dtype. Preserve the unmodified outputs; do not silently truncate them.
- **Cache extends beyond verified prefix:** create fresh backends for every request and confirm that cache cropping retains only the verified prefix.

If the problem persists, [open an issue](https://github.com/sved07/SpecRoute/issues) with the commit, command, platform, package versions, device, precision, first traceback and a minimal non-sensitive prompt. Remove credentials and private model inputs.
