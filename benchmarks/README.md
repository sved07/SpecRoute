# Reading the benchmark archive

The archive contains 1,598 timed requests across 15 runs. It is a record of experiments, not 1,598 unique prompts. Run the verifier from the repository root with Python assertions enabled.

| Version | Runs | Requests | Scope |
|---|---:|---:|---|
| [V1](v1) | 3 | 195 | A100 smoke and SmolLM; L4 Qwen7B |
| [V2](v2) | 6 | 864 | SmolLM FP16 and Qwen7B FP16/BF16 on both GPUs |
| [V3](v3) | 6 | 539 | T4 smoke, L4 quick and four Qwen7B regressions |

## Files per run

- **raw.json:** recorded runtime metadata, prompts, generated IDs, timings and local traces. Re-serialized with one line per request. V3 also stores profile measurements and the setup duration.
- **summary.csv:** original aggregate table. V1/V2 and V3 use different column names. A blank paired speedup indicates that a method or its baseline differed from the greedy reference.
- **routing.csv:** V2/V3 decisions including work later discarded on a restart.
- **replay.json:** V2 block-size probes or V3 cache-history experiments. Empty arrays mean no cases were recorded.
- **diagnostics.json:** V2/V3 differences, plus V3 profile, restart events and reason counts grouped from the original export. V1 had no separate replay files.

The default full regression covers six prompts repeated three times. V3 quick uses only sky and coffee, reindexed as prompts 0 and 1. Smoke uses shorter outputs and smaller weights. Neither counts towards the 72 full V3 Qwen regression requests per method. The extended workload has not been run.

## Measurement conventions

Method order is shuffled within each prompt/repeat after warm-up. Timing covers generation, routing and token transfers but not loading or prompt tokenization. Throughput is the median of per-request generated tokens divided by duration. A paired speedup is the median of baseline time divided by method time, not the ratio of median throughputs. V3 total time includes one method-specific setup charge. Guard restarts are already inside the recorded request times. Peak allocation includes both loaded models even for greedy runs.

Compare methods within the same run. Calibration, hardware load, output length and floating-point execution can all affect the result. Profiles are not portable across arbitrary machines. No weights or private credentials are needed to inspect saved results.
