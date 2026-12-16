"""Offline recovery and optional real DynamicCache checks."""
import importlib.util
import random
import unittest
from specroute.checkpoint import V31_MODES, decode_checkpoint
from specroute import HFBackend

FAST31 = {0: 1., 2: 1., 4: 1., 8: 1., 'draft': .001}


class FakeCache:
    def __init__(self, sequence, trigger=None):
        self.sequence = sequence
        self.kv = []
        self.calls = []
        self.trigger = trigger

    def score(self, ids, n):
        assert self.kv == ids[:len(self.kv)] and len(self.kv) <= len(ids)-n
        self.calls.append((len(self.kv), n))
        self.kv = list(ids)
        return self.sequence[len(ids)-n:len(ids)]

    def checked(self, ids, n):
        guesses = self.score(ids, n)
        stats = [(1., 0.)]*n
        if len(ids)-n == self.trigger:
            guesses[0] = 999
            stats[0] = (0., 1.)
        return guesses, stats

    def step(self, ids):
        return self.score(ids, 1)[0], .95

    def crop(self, n):
        del self.kv[n:]


class CheckpointTests(unittest.TestCase):
    def test_random_rejections_and_eos(self):
        rng = random.Random(122)
        for _ in range(500):
            p = rng.randint(1, 7)
            limit = rng.randint(0, 48)
            seq = rng.choices(range(20), k=64)
            expected = seq[p-1:p-1+limit]
            if 0 in expected:
                expected = expected[:expected.index(0)+1]
            guesses = [x if rng.random()<.7 else 4 for x in seq]
            for mode in V31_MODES:
                got, _ = decode_checkpoint(FakeCache(seq), FakeCache(guesses),
                    [7]*p, limit, {0}, FAST31, mode=mode)
                self.assertEqual(got, expected)

    def test_late_target_only_trigger(self):
        # 6 clean + 8 draft + 1 bonus + final single prediction
        b = FakeCache([2]*64, trigger=15)
        out, tr = decode_checkpoint(b, FakeCache([2]*64), [1], 16, (), FAST31)
        self.assertEqual(out, [2]*16)
        self.assertEqual(tr[-1]['trigger'], 16)
        self.assertEqual(tr[-1]['proposed'], 0)
        self.assertEqual(tr[-1]['tentative_ids'][-1], 999)
        self.assertEqual(b.calls[-10], (6, 1))
        self.assertEqual(tr[-1]['recovered_tokens'], 10)

    def test_block_trigger_multitoken_prompt(self):
        b = FakeCache([2]*64, trigger=8)
        out, tr = decode_checkpoint(b, FakeCache([2]*64), [4,5,6], 20, (), FAST31)
        self.assertEqual(out, [2]*20)
        self.assertEqual(tr[-1]['trigger'], 7)
        self.assertEqual(b.calls[-14], (8, 1))

    def test_recovery_can_end_early(self):
        b = FakeCache([2]*6+[0]+[2]*30, trigger=6)
        out, tr = decode_checkpoint(b, FakeCache([2]*40), [1], 16, {0}, FAST31)
        self.assertEqual(out, [2]*6+[0])
        self.assertEqual(tr[-1]['recovered_tokens'], 1)

    def test_screen_does_not_draft(self):
        class Close(FakeCache):
            def checked(self, ids, n):
                return self.score(ids, n), [(0., 1.)]*n
        d = FakeCache([2]*64)
        out, tr = decode_checkpoint(Close([2]*64), d, [1], 20, (), FAST31)
        self.assertEqual(out, [2]*20)
        self.assertFalse(d.calls)
        self.assertEqual(tr[0]['reason'], 'risk_signal')

    def test_cost_bypass(self):
        d = FakeCache([2]*64)
        out, tr = decode_checkpoint(FakeCache([3]*64), d, [1], 20, (),
                                    {**FAST31, 'draft': 2.})
        self.assertFalse(d.calls)
        self.assertEqual(out, [3]*20)
        self.assertTrue(all(t['reason']=='cost_bypass' for t in tr))

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                         'Requires torch and transformers')
    def test_real_crop_after_injected_ambiguity(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(123)
        m = LlamaForCausalLM(LlamaConfig(vocab_size=61, hidden_size=32,
                intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                eos_token_id=None, pad_token_id=0)).eval()
        class Inject(HFBackend):
            def checked(self, ids, n):
                pred, stats = super().checked(ids,n)
                stats[0] = (0.,1.)
                return pred, stats
        with torch.inference_mode():
            prompt = [1,7,11]
            ref = m.generate(torch.tensor([prompt]), do_sample=False,
                             max_new_tokens=18)[0,len(prompt):].tolist()
            out, trace = decode_checkpoint(Inject(m), HFBackend(m), prompt, 18,
                                          (), FAST31, mode='v31_checkpoint')
            self.assertEqual(out, ref)
            self.assertEqual(trace[-1]['checkpoint_tokens'], 6)
