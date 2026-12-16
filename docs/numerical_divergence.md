# Same prefix, different cache history

On Qwen2.5-7B / NVIDIA L4 / FP16, the unguarded V3 router first diverged from HF greedy at generated position 43 for “The capital of France is”. At that position the router proposed zero tokens. Running the same single-token prediction with two different prefix construction histories gave:

| Earlier cache | Next ID | Decoded token | Top-two logit gap |
|---|---:|---|---:|
| Incremental | 279 | “ the” | 0 |
| Previous proposal blocks and crops | 825 | “ one” | 0.015625 |

[Recorded replay](../benchmarks/v3/qwen7-l4-fp16/replay.json) · [Original traces](../benchmarks/v3/qwen7-l4-fp16/raw.json)

## Reproduce the comparison

Use the GPU, dtype, attention backend, model revision and software stack in the run signature when possible. The following script loads the target only. Draft tokens come from the saved trace. After installing the optional model dependencies, run from the repository root:

```bash
python scripts/replay.py benchmarks/v3/qwen7-l4-fp16 --method v3_route --prompt 0 --repeat 0
```

The script finds the first differing ID, then teacher-forces the identical prefix. One path fills the cache incrementally; the other reconstructs the earlier proposal blocks, including rejected suffixes, and crops at the archived boundaries. Both evaluate the selected position incrementally. The V3 notebook additionally varies the current block shape. The first replay is not a guarantee that another GPU or library version will produce the same values.

## Interpretation

The observation is sensitivity to execution history, not evidence that either word is semantically incorrect. It does not identify the responsible kernel, establish cache corruption, or demonstrate a defect in current Transformers. A clean incremental path can itself differ across precisions or devices. The reference is always the same run's Hugging Face greedy output.

In the [L4 BF16 replay](../benchmarks/v3/qwen7-l4-bf16/replay.json), the analogous V3 Route cases were positions 30 (France), 51 (sky), and 27 (coffee). The replay file uses zero-based prompt indices and one-based generated positions. Check reproduced before interpreting history_flip_single or block_flip_clean. Cases are selected from observed failures or guard events, not sampled to estimate population incidence.
