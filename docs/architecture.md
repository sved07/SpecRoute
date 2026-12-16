# Decoding and recovery

## One request

1. Start with empty target and draft caches. The router chooses how many draft tokens to request, reserving space for a target prediction.
2. The draft emits greedy tokens until the budget, EOS, or the adaptive confidence stop. A bypass requests zero proposals.
3. The target predicts the proposed block plus one position. Keep the matching prefix and emit a correction or bonus token. An accepted EOS terminates without a bonus.
4. Crop the caches to at most the committed length minus one. A backend processes any missing prefix the next time it runs. Cropping rejected entries does not recompute retained ones.
5. Update the routing statistics. In guarded mode, check the top-two gap for positions actually emitted once drafting has occurred, including subsequent target-only calls.

## Policy differences

V1 estimates draft acceptance from recent matches and confidence. It tries a small probe after five bypasses. V2 adds per-shape measurements and an optional cooldown of up to 32 rounds.

V3 starts with a match estimate of 0.80. It scores eligible lengths 2, 4 and 8 using this ratio:

```text
estimated gain = greedy_ms × (1 + p + ... + p^k) / (verify_ms[k] + k × draft_ms)
```

It requires a ratio of at least 1.08 by default. After a draft round it blends the acceptance fraction into the previous estimate with weight 0.35. Two consecutive expensive speculative rounds retire drafting. A low score can also prevent further attempts because bypasses produce no new acceptance evidence. The estimate ignores correlations, recovery probability and variation with context length.

V3 Guard restarts from the original prompt if an emitted top-two raw logit gap is at most:

```text
guard_units × dtype_epsilon × max(1, absolute_top_logit)
```

This is a heuristic, not a proof of equivalence. It discards the tentative output and uses a new target-only generation. It cannot retract streamed tokens. A restart before any observed mismatch is not proof that a mismatch was prevented.

## Python interface

Use fresh backends per request. The target supplies score(ids, n), crop(length) and, for guarded decoding, checked(ids, n). The draft supplies step(ids) and crop(length). The packaged HFBackend uses DynamicCache. Pass costs with integer keys 0, 2, 4, 8 plus "draft", in milliseconds. Guarded decoding requires a zero-argument restart callback returning new token IDs only. It must not reuse speculative caches or a saved reference. Call under torch.inference_mode() for real models.

The notebooks handle checkpoint loading, tokenizer compatibility checks, padded draft IDs, calibration and the independent restart callback. They are the recommended end-to-end entry point.
