import random
import unittest
import importlib.util
from specroute import Router, V2, V3, decode, HFBackend
from specroute.decoder import V2_MODES, V3_MODES, close_position



class Sim:
    def __init__(self, seq):
        self.seq, self.cache = seq, []

    def score(self, ids, n):
        assert ids[:len(self.cache)] == self.cache and len(self.cache) <= len(ids)-n
        self.cache = ids.copy()
        return self.seq[len(ids)-n:len(ids)]

    def checked(self,ids,n):
        return self.score(ids,n),[(1.,0.)]*n

    def step(self, ids):
        return self.score(ids, 1)[0], .9

    def crop(self, n):
        del self.cache[n:]


FAKE = {0:1.,2:1.1,4:1.2,8:1.4,"draft":.1}
FAST = {0:1.,2:1.,4:1.,8:1.,"draft":.001}

class Tests(unittest.TestCase):
    def test_randomized(self):
        rng = random.Random(37)
        for _ in range(500):
            target = rng.choices(range(15), k=45)
            draft = [x if rng.random() < .7 else rng.randrange(15) for x in target]
            limit = rng.randrange(41)
            expected = target[:limit]
            if 0 in expected:
                expected = expected[:expected.index(0)+1]
            for mode in ('greedy','fixed','adaptive') + V2_MODES + V3_MODES:
                out, log = decode(Sim(target), Sim(draft), [1], limit, {0}, mode, FAKE, lambda: self.fail("Unexpected restart"))
                self.assertEqual(out, expected)
                self.assertEqual(len(out), sum(x['emitted'] for x in log))

    def test_bypass_and_recovery(self):
        r = Router(target_ms=1, draft_ms=2)
        self.assertEqual(r.choose(30), 0)
        for _ in range(5):
            r.update(0,0,[],1,0)
        self.assertEqual(r.choose(30), 2)
        self.assertEqual(Router(target_ms=10, draft_ms=.01).choose(30), 8)

    def test_v2(self):
        self.assertEqual(V2(costs={**FAKE,'draft':2}).choose(30),0)
        r = V2(costs=FAKE)
        self.assertEqual(r.choose(30),2)
        for wait in (2,4,8,16,32,32):
            r.observe(2,1,3,False)
            self.assertEqual(r.cooldown,wait)
            for _ in range(wait):
                self.assertEqual(r.choose(40),0)
                r.observe(0,1,1,False)
            self.assertEqual(r.choose(40),2)
        r.observe(2,3,2,False)
        self.assertEqual((r.losses,r.cooldown),(0,0))

    def test_v3(self):
        slow = {**FAKE,'draft':1.1}
        self.assertEqual(V3(slow).choose(30),0)
        self.assertEqual(V3(FAKE).choose(2),0)
        self.assertIsNone(close_position([(2,0),(0,1)],1))
        class Unstable(Sim):
            def checked(self,ids,n):
                return self.score(ids,n),[(0.,.125)]*n
        out,tr = decode(Unstable([1]*20),Sim([1]*20),[1],12,(), 'v3_guard',FAST,lambda:[7,8])
        self.assertEqual(out,[7,8])
        self.assertEqual(tr[-1]['trigger'],1)

    def test_target_only_guard(self):
        class Late(Sim):
            def checked(self,ids,n):
                return self.score(ids,n),[(0.,1.) if n==1 else (1.,0.)]*n
        out,tr = decode(Late([1]*20),Sim([1]*20),[1],10,(), 'v3_guard',FAST,lambda:[7])
        self.assertEqual(out,[7])
        self.assertEqual(tr[-1]['proposed'],0)
        self.assertEqual(tr[-1]['trigger'],10)

    def test_guard_requires_callback(self):
        with self.assertRaisesRegex(ValueError, "restart"):
            decode(Sim([1]), Sim([1]), [1], 1, mode="v3_guard", costs=FAST)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Install the optional model dependencies for the tiny Llama test")
    def test_real_cache(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.set_num_threads(2)
        torch.manual_seed(43)
        cfg = LlamaConfig(vocab_size=43, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4,
                          eos_token_id=None, pad_token_id=0)
        model = LlamaForCausalLM(cfg).eval()
        other = LlamaForCausalLM(cfg).eval()
        with torch.inference_mode():
            for prompt in ([1], [4,7,3,2], [6,11,30]):
                ref = model.generate(torch.tensor([prompt]), max_new_tokens=23,
                                     do_sample=False)[0,len(prompt):].tolist()
                for m in (model, other):
                    for mode in ('adaptive','fixed') + V2_MODES + V3_MODES:
                        got, _ = decode(HFBackend(model), HFBackend(m), prompt, 23, mode=mode,costs=FAKE, restart=lambda: decode(HFBackend(model),None,prompt,23,mode="greedy")[0])
                        self.assertEqual(got, ref)

