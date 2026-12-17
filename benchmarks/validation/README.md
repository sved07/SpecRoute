# Packaged CLI validation

These two supplementary smoke runs are separate from the 13 frozen notebook archives (1,368 evaluations). Both use SmolLM-360M / SmolLM-135M, SDPA, Transformers 4.57.3, three prompts, eight methods and a 12-token generation limit.

| Runtime | Actual dtype | PyTorch | Exact matches | Archive |
|---|---|---|---:|---|
| CPU | torch.float32 | 2.14.1+cpu | 24/24 | [ZIP](SpecRoute_V3_2_smoke_CPU_fp16_regression_20261217_044819.zip) |
| Tesla T4 | torch.float16 | 2.14.1+cu130 | 24/24 | [ZIP](SpecRoute_V3_2_smoke_Tesla_T4_fp16_regression_20261217_043813.zip) |

Both ZIPs passed integrity checks. All 48 recorded token sequences were independently compared with their matching HF greedy reference, including the six reference rows.

| Runtime | HF greedy generation (s) | Hybrid generation (s) | Hybrid incl. calibration (s) |
|---|---:|---:|---:|
| CPU | 5.992 | 5.514 | 14.567 |
| Tesla T4 | 1.427 | 1.272 | 2.306 |

Model-only speculation was bypassed; hybrid lookup completed one trial per run. Checkpoint recovery was not exercised. These short runs do not establish general speedup; calibration outweighed generation savings. The CPU filename retains the legacy FP16 label, but the internal profile records FP32. The downloaded duplicate suffix `(1)` was removed without changing archive bytes.

Verify archive checksums with `sha256sum -c SHA256SUMS` from this directory.
