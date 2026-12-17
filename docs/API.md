# SpecRoute Python API

[Home](../README.md) · [Algorithm](v3_2.md) · [Troubleshooting](TROUBLESHOOTING.md)

Use `decode_budgeted` for the V3.2 policy. It generates one continuation at a time using greedy target predictions. It takes token IDs, not text. Sampling, batched serving and custom logits processors are outside this API.

## First call: no GPU or model download

Install the base package with `python -m pip install specroute==1.0.1` or use `python -m pip install -e .` in a checkout. This toy target predicts 1 after 6 and otherwise increments the token. The synthetic timings deliberately favor lookup; they are not benchmark results.

```python
from specroute import RiskPolicy, decode_budgeted, lookup_tokens

class PeriodicTarget:
    def __init__(self):
        self.cache = []

    def score(self, ids, n):
        assert ids[:len(self.cache)] == self.cache
        self.cache = list(ids)
        return [t % 6 + 1 for t in ids[-n:]]

    def checked(self, ids, n):
        return self.score(ids, n), [(5.0, 1.0)] * n

    def crop(self, length):
        del self.cache[length:]

pattern = [1, 2, 3, 4, 5, 6]
prompt = pattern * 4
assert lookup_tokens(prompt, 3) == [1, 2, 3]
costs = {0: 10., 2: 11., 4: 12., 8: 13., "draft": 20., "lookup": 0.1}
tokens, trace = decode_budgeted(
    PeriodicTarget(), None, prompt, 24, (), costs,
    mode="v32_hybrid", policy=RiskPolicy(waste_fraction=1., hazard=0.),
)
assert tokens == pattern * 4
print("Generated tokens:", len(tokens))
print("Lookup proposals:", sum(r["proposed"] for r in trace
                               if r.get("source") == "lookup"))
```

Expect 24 generated tokens. The proposal count depends on routing. The [offline example](../examples/lookup.py) implements the same target.

## decode_budgeted

```text
decode_budgeted(target, draft, prompt, limit, eos, costs, *,
                mode="v32_hybrid", policy=RiskPolicy(), clock=perf_counter)
    -> (generated_ids, trace)
```

| Argument | Contract |
|---|---|
| `target` | Fresh backend that implements `score`, `checked` and `crop`. |
| `draft` | Fresh backend with `step` and `crop`, or `None` to disable model proposals. |
| `prompt` | Nonempty list of integer token IDs in the shared vocabulary. |
| `limit` | Nonnegative integer maximum number of **new** tokens. |
| `eos` | Collection of stop token IDs. Use `()` only if EOS stopping is intentionally disabled. |
| `costs` | Calibration dictionary in milliseconds, described below. |
| `mode` | `v32_model` allows draft-model proposals only; `v32_hybrid` also searches the existing tokens. Both may choose target-only decoding. |
| `policy` | Immutable `RiskPolicy` parameters. |
| `clock` | Monotonic callable returning seconds. Leave unchanged except in controlled tests. |

**Calibration.** Required keys are integers `0` (one target step), `2`, `4`, `8` (verification costs for the corresponding proposal lengths), and the string `"draft"` (one draft step). All must be finite and positive, even with no draft model. Optional `"draft_prefill"`, `"lookup"` and `"guard_extra"` default to zero and must be finite and nonnegative. JSON converts integer keys to strings; restore the four numeric keys before calling the API. Measure on the actual device, model pair and precision with the [benchmark runner](../scripts/benchmark.py).

**Reading the result.** Decode `generated_ids` directly; the prompt is not included. The trace is a list of round dictionaries, not one entry per output token. Inspect `reason`, `source`, `proposed`, `accepted` and `emitted`. A `cost_bypass` means the decoder rejected speculation on cost grounds. A proposal is not necessarily retained: if the last row contains `recovery_reason`, the decoder rolled back and regenerated the suffix. Use the returned IDs, not concatenated trace entries, for correctness checks. Optional fields such as `predicted_gain` and `tentative_ms` vary by path.

## RiskPolicy

| Parameter | Default | Meaning |
|---|---:|---|
| `minimum_gain` | 0.05 | Minimum expected relative speedup above 1× for admission. |
| `hazard` | 0.006 | Assumed per-token recovery risk in the cost estimate. |
| `waste_fraction` | 0.30 | Tentative work allowance as a fraction of estimated greedy time. Zero disables trials. |
| `min_clean` | 6 | Minimum greedy prefix in generated tokens. |
| `screen_units` | 2.0 | Threshold for identifying close logits before speculation. |
| `guard_units` | 1.0 | Close-logit threshold during tentative work. |
| `model_prior` / `lookup_prior` | 0.80 / 0.85 | Initial acceptance estimates for the two proposal sources. |

Fractions and priors must be in [0, 1]. Thresholds are finite and nonnegative; `min_clean` is a positive integer. These are library defaults, not necessarily the benchmark's precision-specific settings. The work allowance is not a hard deadline.

## Hugging Face integration

Install the [model extra](../README.md#installation). Use a dense full-attention causal LM compatible with an append-only Transformers `DynamicCache`. Pass unpadded token IDs and a shared token mapping, not just equally sized vocabularies. This adapter expects already loaded models and measured costs:

```python
import torch
from specroute import HFBackend, decode_budgeted

@torch.inference_mode()
def generate(target_model, draft_model, tokenizer, text, eos_ids, costs):
    prompt = tokenizer.encode(text)
    target = HFBackend(target_model.eval())
    draft = HFBackend(draft_model.eval()) if draft_model is not None else None
    ids, trace = decode_budgeted(target, draft, prompt, 64, eos_ids, costs)
    return tokenizer.decode(ids, skip_special_tokens=True), trace
```

Create new backends for every request. `HFBackend(model, valid_ids=None)` optionally accepts a boolean mask on the draft logits' device for `step`. A custom target's `score(ids, n)` returns greedy predictions after the last n positions; `checked(ids, n)` returns predictions plus (top-two gap, numerical scale) pairs. Draft `step(ids)` returns (token ID, confidence). Both caches must support `crop(length)` without changing retained entries.

## Lookup, planning and baselines

- `lookup_tokens(ids, maximum, min_ngram=3, max_ngram=8, window=2048)` returns a list copied after the most recent non-overlapping match of the longest matching suffix, or an empty list.
- `estimate_plan(costs, policy, source, k, left, p, replay_tokens=None, catchup_ms=0.)` estimates a `"model"` or `"lookup"` plan. Use an integer proposal length from 1 to 8 smaller than the remaining token count `left` and an acceptance estimate `p` in [0, 1]. The returned plan includes `expected_tokens`, `step_ms`, `suffix_ms`, `recovery_probability`, `expected_ms` and `expected_gain`. Estimates are not measured throughput.
- [decode_checkpoint](../src/specroute/checkpoint.py) uses the same six positional inputs as `decode_budgeted` for `v31_guard` and `v31_checkpoint` comparisons.
- [decode](../src/specroute/decoder.py) supports `decode(target, None, prompt, limit, eos, mode="greedy")` as a target-only baseline. `Router`, `V2` and `V3` are earlier routing implementations for comparative experiments.

[Read the V3.2 implementation](../src/specroute/budgeted.py)
