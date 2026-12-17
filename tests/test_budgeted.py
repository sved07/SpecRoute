import random
import unittest
import importlib.util
from specroute.budgeted import (RiskPolicy, estimate_plan, lookup_tokens,
                                decode_budgeted, V32_MODES)
from specroute import HFBackend

FAST32 = {0:1.,2:1.,4:1.,8:1.,'draft':.05,'draft_prefill':0.}
ALL32 = RiskPolicy(minimum_gain=0.,hazard=0.,waste_fraction=1.,
                   min_clean=3,screen_units=1.,guard_units=1.)


class Clock32:
    def __init__(self): self.t=0.
    def __call__(self): return self.t
    def tick(self,ms): self.t+=ms/1000


class Seq32:
    def __init__(self,sequence,clock,ms=1.,fault=None,delay=None):
        self.seq=sequence
        self.clock=clock
        self.ms=ms
        self.kv=[]
        self.calls=[]
        self.fault=fault
        self.delay=delay
    def score(self,ids,n):
        assert ids[:len(self.kv)]==self.kv and len(self.kv)<=len(ids)-n
        self.calls.append((tuple(ids),n,len(self.kv)))
        self.kv=list(ids)
        self.clock.tick(self.ms+(self.delay or 0. if n>1 else 0.))
        return list(self.seq[len(ids)-n:len(ids)])
    def checked(self,ids,n):
        result=self.score(ids,n)
        stats=[(5.,1.)]*n
        if self.fault is not None and len(ids)-n<=self.fault<len(ids):
            i=self.fault-(len(ids)-n)
            result[i]=999
            stats[i]=(0.,1.)
        return result,stats
    def step(self,ids):
        return self.score(ids,1)[0],.99
    def crop(self,n):
        self.kv=self.kv[:n]


class BudgetTests(unittest.TestCase):
    def test_lookup_only_existing(self):
        a=[1,2,3,4,5,6,1,2,3]
        self.assertEqual(lookup_tokens(a,2),[4,5])
        self.assertEqual(lookup_tokens([1,2,3],8),[])
        self.assertEqual(lookup_tokens([1,2,3,1,2,3],0),[])

    def test_recovery_probability_and_cost(self):
        p=estimate_plan(FAST32,ALL32,'model',4,20,.8)
        q=estimate_plan(FAST32,RiskPolicy(hazard=.2),'model',4,20,.8)
        self.assertGreater(p.expected_gain,q.expected_gain)
        self.assertGreater(q.recovery_probability,0.)
        r=estimate_plan(FAST32,RiskPolicy(hazard=.2),'model',4,20,.8,replay_tokens=40)
        self.assertGreater(r.expected_ms,q.expected_ms)

    def test_cost_bypass_and_short_eos(self):
        c=Clock32()
        target,draft=Seq32([2]*100,c),Seq32([2]*100,c,.05)
        out,t=decode_budgeted(target,draft,[1],20,(),{**FAST32,'draft':3.},
                             policy=ALL32,mode='v32_model',clock=c)
        self.assertEqual(out,[2]*20)
        self.assertFalse(draft.calls)
        self.assertTrue(all(r['reason']=='cost_bypass' for r in t))
        b=Seq32([2]*100,c)
        out,t=decode_budgeted(b,draft,[1],20,(),{**FAST32,'draft':3.,'lookup':100.},
                              policy=ALL32,mode='v32_hybrid',clock=c)
        self.assertEqual(out,[2]*20)
        self.assertTrue(all(r['reason']=='cost_bypass' for r in t))
        b=Seq32([0]*100,c)
        out,t=decode_budgeted(b,draft,[1],1,{0},FAST32,policy=ALL32,clock=c)
        self.assertEqual(out,[0])

    def test_randomized(self):
        rng=random.Random(321)
        for _ in range(500):
            p,limit=rng.randint(1,8),rng.randint(0,48)
            seq=rng.choices(range(12),k=100)
            wanted=seq[p-1:p-1+limit]
            if 0 in wanted: wanted=wanted[:wanted.index(0)+1]
            guesses=[x if rng.random()<.7 else 3 for x in seq]
            for mode in V32_MODES:
                c=Clock32()
                out,t=decode_budgeted(Seq32(seq,c),Seq32(guesses,c,.05),
                    [8]*p,limit,{0},FAST32,mode=mode,policy=ALL32,clock=c)
                self.assertEqual(out,wanted)

    def test_ambiguous_block_recovers_clean_suffix(self):
        c=Clock32()
        b=Seq32([2]*100,c,fault=7)
        out,t=decode_budgeted(b,Seq32([2]*100,c,.05),[4,5,6],25,(),FAST32,
                              mode='v32_model',policy=ALL32,clock=c)
        self.assertEqual(out,[2]*25)
        self.assertEqual(t[-1]['recovery_reason'],'ambiguity')
        self.assertGreaterEqual(t[-1]['checkpoint_tokens'],3)
        self.assertEqual(t[-1]['trigger'],6)
        self.assertEqual(len(t[-1]['tentative_ids']),sum(x['emitted'] for x in t))
        start=b.calls[-t[-1]['recovered_tokens']]
        self.assertEqual(start[2],3+t[-1]['checkpoint_tokens']-1)
        self.assertEqual(start[1],1)

    def test_late_target_only_ambiguity(self):
        c=Clock32()
        b=Seq32([2]*100,c,fault=9)
        out,t=decode_budgeted(b,Seq32([2]*100,c,.05),[1],10,(),FAST32,
                              mode='v32_model',policy=ALL32,clock=c)
        self.assertEqual(out,[2]*10)
        self.assertEqual(t[-1]['trigger'],10)
        self.assertEqual(t[-1]['proposed'],0)
        self.assertEqual(t[-1]['recovery_reason'],'ambiguity')

    def test_early_screen(self):
        c=Clock32()
        d=Seq32([2]*100,c,.05)
        class Tie(Seq32):
            def checked(self, ids, n):
                return self.score(ids,n), [(0.,1.)]*n
        out,t=decode_budgeted(Tie([2]*100,c),d,[1],20,(),FAST32,
                            mode='v32_model',policy=ALL32,clock=c)
        self.assertEqual(out,[2]*20)
        self.assertFalse(d.calls)
        self.assertEqual(t[0]['reason'],'risk_signal')

    def test_budget_and_failed_source(self):
        c=Clock32()
        pol=RiskPolicy(hazard=0.,minimum_gain=0.,min_clean=3,waste_fraction=.15)
        b=Seq32([2]*100,c,delay=30.)
        out,t=decode_budgeted(b,Seq32([2]*100,c,.05),[1],40,(),FAST32,
                             mode='v32_model',policy=pol,clock=c)
        self.assertEqual(out,[2]*40)
        self.assertEqual(t[-1]['recovery_reason'],'work_budget')
        self.assertGreater(t[-1]['budget_overshoot_ms'],0.)
        self.assertGreater(t[-1]['checkpoint_tokens'],pol.min_clean)
        c=Clock32()
        out,t=decode_budgeted(Seq32([2]*100,c),Seq32([3]*100,c,1.5),
                             [1],30,(),FAST32,mode='v32_model',policy=ALL32,clock=c)
        self.assertEqual(out,[2]*30)
        self.assertEqual(t[-1]['recovery_reason'],'unprofitable_suffix')

    def test_lookup_without_draft(self):
        c=Clock32()
        prompt=[1,2,3,4,5,6]*4
        # Use a recurrent continuation; no need to instantiate a draft.
        seq=([1,2,3,4,5,6]*30)[1:]
        out,t=decode_budgeted(Seq32(seq,c),None,prompt,24,(),FAST32,
                             policy=ALL32,clock=c)
        self.assertEqual(out,seq[len(prompt)-1:len(prompt)+23])
        self.assertTrue(any(x['source']=='lookup' for x in t))

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                         'Requires torch and transformers')
    def test_real_cache_injected_guard(self):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM
        torch.manual_seed(321)
        torch.set_num_threads(2)
        m=LlamaForCausalLM(LlamaConfig(vocab_size=61,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,eos_token_id=None,pad_token_id=0)).eval()
        class Inject(HFBackend):
            def checked(self,ids,n):
                guess,stats=super().checked(ids,n)
                if n>1: stats[0]=(0.,1.)
                return guess,stats
        # Generous measured units to guarantee admission for the functional test.
        cost={k:v*1000 for k,v in FAST32.items()}
        with torch.inference_mode():
            prompt=[1,7,11]
            ref=m.generate(torch.tensor([prompt]),do_sample=False,max_new_tokens=24)[0,len(prompt):].tolist()
            out,t=decode_budgeted(Inject(m),HFBackend(m),prompt,24,(),cost,
                                 mode='v32_model',policy=ALL32)
            self.assertEqual(out,ref)
            self.assertEqual(t[-1]['recovery_reason'],'ambiguity')
