# Benchmark report · SpecRoute V3.2

[Repository](../README.md) · [All 104 method/run rows](results.csv) · [Original ZIP exports](runs/) · [SHA-256 manifest](SHA256SUMS) · [Audit code](../scripts/verify.py)

## Findings

Hybrid accelerated the three Qwen lookup runs and both SmolLM regressions after calibration. It did not outperform greedy on the two Qwen holdouts or the three Qwen regressions when calibration was included. The largest gain was on a workload designed to make copying useful. This is evidence for workload-specific routing, not universal acceleration.

## Full run matrix

Each link points to an unchanged notebook export. Times are seconds. Greedy is HF greedy; Hybrid is V3.2. **Gen** excludes calibration, **total** adds calibration once and **saved** compares total time with greedy. Negative values denote a slowdown. **Kept/attempted** counts requests that completed speculative decoding without rollback, not tokens. Repeated SmolLM runs are shown separately.

| Run | N | Greedy | Hybrid gen | Hybrid total | Gen speedup | Saved | Kept/attempted |
|---|---:|---:|---:|---:|---:|---:|---:|
| [qwen7 A100 bf16 lookup](runs/SpecRoute_V3_2_qwen7_NVIDIA_A100-SXM4-40GB_bf16_lookup_20261217_031302.zip) | 8 | 9.765 | 6.462 | 7.268 | 1.511× | +25.57% | 4/7 |
| [qwen7 A100 bf16 regression](runs/SpecRoute_V3_2_qwen7_NVIDIA_A100-SXM4-40GB_bf16_regression_20261217_031711.zip) | 18 | 34.326 | 34.286 | 35.086 | 1.001× | -2.21% | 0/9 |
| [qwen7 L4 bf16 holdout](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_bf16_holdout_20261217_011408.zip) | 24 | 83.375 | 83.179 | 84.519 | 1.002× | -1.37% | 0/4 |
| [qwen7 L4 bf16 lookup](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_bf16_lookup_20261216_202629.zip) | 8 | 18.917 | 12.574 | 13.910 | 1.504× | +26.47% | 4/7 |
| [qwen7 L4 bf16 quick](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_bf16_quick_20261216_183336.zip) | 3 | 11.517 | 11.499 | 12.847 | 1.002× | -11.55% | 0/1 |
| [qwen7 L4 bf16 regression](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_bf16_regression_20261216_201538.zip) | 18 | 65.998 | 66.183 | 67.531 | 0.997× | -2.32% | 0/9 |
| [qwen7 L4 fp16 holdout](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_fp16_holdout_20261217_012738.zip) | 24 | 83.229 | 85.471 | 86.805 | 0.974× | -4.30% | 0/18 |
| [qwen7 L4 fp16 lookup](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_fp16_lookup_20261216_203808.zip) | 8 | 21.616 | 12.198 | 13.537 | 1.772× | +37.38% | 5/8 |
| [qwen7 L4 fp16 quick](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_fp16_quick_20261216_183112.zip) | 3 | 10.602 | 10.669 | 11.993 | 0.994× | -13.12% | 0/2 |
| [qwen7 L4 fp16 regression](runs/SpecRoute_V3_2_qwen7_NVIDIA_L4_fp16_regression_20261216_200410.zip) | 18 | 63.501 | 63.888 | 65.209 | 0.994× | -2.69% | 0/12 |
| [smoke T4 fp16](runs/SpecRoute_V3_2_smoke_Tesla_T4_fp16_regression_20261216_182228.zip) | 3 | 1.278 | 1.407 | 3.579 | 0.908× | -180.06% | 0/0 |
| [smollm A100 fp16 regression #1](runs/SpecRoute_V3_2_smollm_NVIDIA_A100-SXM4-40GB_fp16_regression_20261217_032416.zip) | 18 | 29.985 | 25.600 | 26.342 | 1.171× | +12.15% | 3/9 |
| [smollm A100 fp16 regression #2](runs/SpecRoute_V3_2_smollm_NVIDIA_A100-SXM4-40GB_fp16_regression_20261217_033842.zip) | 18 | 29.939 | 25.586 | 26.324 | 1.170× | +12.07% | 3/9 |

## Sequence agreement and routing

There are 171 paired requests × 8 methods = 1,368 timed evaluations. The 38 distinct prompt strings recur across models, devices, precisions and repetitions. The two SmolLM exports have separate timings but use the same prompts and configuration. Neither the 171 requests nor the 342 combined V3.2 outputs are independent samples of general LLM behavior.

| Method | Exact sequences | Role |
|---|---:|---|
| HF greedy | 171/171 | Reference, compared with itself |
| Local greedy | 171/171 | Custom one-token backend |
| HF dynamic | 137/171 | Native assistant model |
| HF lookup | 102/171 | Native prompt lookup |
| V3.1 checkpoint | 171/171 | Clean-prefix rollback |
| V3.1 guard | 171/171 | Screened rollback |
| V3.2 Model | 171/171 | Model drafting; 34 attempts, 10 retained |
| V3.2 Hybrid | 171/171 | Model or lookup; 95 attempts, 19 retained |

Hybrid retained 13 trials across 24 lookup requests and six across 36 SmolLM regression requests. Both SmolLM runs showed about 12% lower total time, but the retained trials were repeats of one prompt per run. Across 48 holdout requests, all 22 Hybrid attempts ended in rollback. This is a limitation of the current routing policy, not evidence of faster decoding on unseen tasks.

On L4 BF16 regression, Hybrid reduced p95 from 6,534 ms for V3.1 Guard to 3,910 ms, compared with 3,870 ms for HF greedy. On FP16 holdout, the corresponding values were 6,690, 4,229 and 3,867 ms. The improvement is relative to the prior policy, not the greedy baseline. Small samples and repeated prompts make p95 descriptive only.

### What a mismatch means

Exact agreement requires identical full generated token lists, including EOS and length, within a prompt/repeat pair. It does not measure answer quality. HF lookup returned more than the requested token limit in 37 requests. In 34 cases, truncating to the limit would match greedy exactly; the reported score does **not** apply that correction. In the two SmolLM runs, 24 of 36 native lookup outputs exceeded the limit, with all 24 matching through the cap. This observation concerns the recorded Transformers 4.57.3 stack; it does not establish the cause or behavior of other versions.

Native lookup also ran faster than Hybrid on all three lookup suites (e.g. 6.21 s vs 12.20 s generation on L4 FP16), but only 6/8 sequences matched in that run. Different output lengths can distort timing comparisons. No claim of superiority over native lookup is intended.

## Reproduction

The archive was produced using the [standalone notebook](../notebooks/SpecRoute_V3_2.ipynb), not the later CLI. Each run records PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.3, SDPA, model revisions and hardware in `raw.json`. All 13 used fresh calibration. Exact GPU timings are not expected to reproduce bit-for-bit. The local requirements pin the Transformers stack, not a hardware-specific PyTorch wheel.

| Preset | Target / draft | Limit |
|---|---|---:|
| smoke | SmolLM-360M / SmolLM-135M | 12 |
| smollm | SmolLM-1.7B / SmolLM-135M | 64 |
| qwen7 | Qwen2.5-7B / Qwen2.5-0.5B | 64 |

Smoke uses three short prompts once regardless of workload name. Quick uses three previously challenging prompts once. Regression uses six prompts three times. Lookup uses eight authored overlap-heavy prompts once; holdout uses 24 separately authored prompts once. The optional extended workload and Qwen 1.5B preset are not in this release's results.

From the root, follow the [installation guide](../README.md#reproduce-a-model-run), then select a row from the matrix:

```bash
python scripts/benchmark.py --preset qwen7 --precision bf16 --workload holdout
python scripts/benchmark.py --preset smollm --precision fp16 --workload regression
```

Run each command in a separate process on the intended GPU. Keep all eight methods, seed 37 and fresh calibration for comparisons. For exploratory reruns only, `--profile path/to/profile.json` reuses matching calibration samples. Download times, model loading, tokenization, method warm-ups and untimed diagnostic replay are excluded. Both weights remain resident, including during greedy measurements.

### Timing and interpretation

- Methods are shuffled within each paired request. Synchronized wall time includes routing, proposal generation, verification, CPU lookup and any rollback. Do not add recovery time a second time.
- Generation speedup = summed greedy generation seconds / summed Hybrid generation seconds. Time saved = 100 × (1 − Hybrid total / greedy total). This differs from the original summary's median paired ratio and median tokens/s.
- Total charges base calibration to V3.1 and base plus incremental calibration to V3.2. Kernel priming is excluded; see `with_prime_s` in each original summary for the additional charge. Short runs exaggerate the relative cost of setup.
- Proposed and accepted counts include discarded speculative work. A completed trial means no rollback, not necessarily a faster request. Arithmetic acceptance rates do not establish numerical equivalence. The hazard and budget settings are heuristics, not performance guarantees.

## Audit and file guide

`python scripts/verify.py` reads ZIP members without extraction, checks CRCs and hashes, compares each saved sequence with its paired reference, recomputes throughput, setup-inclusive timing, p95 and trial counts, and checks Python decoder definitions against the notebook. It verifies recorded data, not the underlying hardware timers. The original exports are immutable inputs; use `--write` only when intentionally rebuilding the derived CSV and hash manifest after review.

- [results.csv](results.csv): one row per method and run. Times in seconds except p95 in ms. Blank trial fields indicate unavailable native traces. `length_only` counts over-limit outputs that match exactly after truncation.
- In each ZIP: `raw.json` holds model revisions, prompts, token IDs, timings and traces. `profile.json` contains calibration samples. `summary.csv`, `requests.csv` and `paired_latency.csv` support timing analysis.
- `budget_trials.json`, `restarts.json`, `by_source.csv`, `routing.csv`, `reasons.csv` and `pair_screen.csv` describe decisions and rollback. `differences.json` and `replay.json` record mismatches and eligible diagnostics. Replay is not proof of a specific kernel or library defect.
