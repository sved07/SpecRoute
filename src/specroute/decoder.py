"""Single-request, greedy speculative decoding. No sampling or logit processors."""
from dataclasses import dataclass
from time import perf_counter


@dataclass
class Router:
    acceptance: float = .8
    confidence: float = .8
    target_ms: float = 0
    draft_ms: float = 0
    bypasses: int = 0

    def choose(self, remaining):
        if remaining < 2:
            return 0
        if not self.target_ms or self.bypasses >= 5:
            return min(2, remaining - 1)  # initial probe or recovery probe
        p = min(.995, .85 * self.acceptance + .15 * self.confidence)

        def rate(k):
            # Expected accepted prefix plus one target prediction.
            expected = sum(p**i for i in range(k + 1))
            return expected / (self.target_ms + k * self.draft_ms)

        return max({min(k, remaining - 1) for k in (0, 2, 4, 8)}, key=rate)

    def update(self, proposed, accepted, confidence, target_ms, draft_ms):
        self.target_ms = .75*self.target_ms + .25*target_ms if self.target_ms else target_ms
        if not proposed:
            self.bypasses += 1
            return
        self.bypasses = 0
        self.acceptance = .65*self.acceptance + .35*accepted/proposed
        self.confidence = sum(confidence)/proposed
        cost = draft_ms/proposed
        self.draft_ms = .75*self.draft_ms + .25*cost if self.draft_ms else cost
@dataclass
class V2(Router):
    costs: dict = None
    gate: bool = True
    backoff: bool = True
    cooldown: int = 0
    losses: int = 0
    reason: str = "initial"
    retry: bool = False

    def choose(self, remaining):
        if remaining < 2:
            self.reason = "budget"
            return 0
        if self.backoff and self.cooldown:
            self.reason = "cooldown"
            return 0
        if not self.gate:
            self.reason = "retry" if self.retry else "v1"
            return min(2,remaining-1) if self.retry else super().choose(remaining)
        c = self.costs
        candidates = sorted({min(k,remaining-1) for k in (2,4,8)})
        def estimate(k,p):
            verify = c[next(j for j in (2,4,8) if j >= k)]
            return c[0]*sum(p**i for i in range(k+1))/(verify+k*c['draft'])
        feasible = [k for k in candidates if estimate(k,1) >= 1.05]
        if not feasible:
            self.reason = "cost_gate"
            return 0
        if not self.target_ms or self.retry or self.bypasses >= 5:
            self.reason = "probe"
            return feasible[0]
        p = min(.995,.85*self.acceptance+.15*self.confidence)
        best = max(feasible,key=lambda k: estimate(k,p))
        if estimate(best,p) < 1.05:
            self.reason = "low_return"
            return 0
        self.reason = "draft"
        return best

    def observe(self,n,emitted,ms,first):
        if not self.backoff:
            return
        if not n:
            if self.cooldown:
                self.cooldown -= 1
                self.retry = self.cooldown == 0
            return
        self.retry = False
        if first:
            return
        if ms > emitted*self.costs[0]:
            self.losses = min(5,self.losses+1)
            self.cooldown = 2**self.losses
        else:
            self.cooldown = self.losses = 0

V2_MODES = ('gate_only','backoff_only','v2')


V3_MODES = ('v3_route','v3_guard')

@dataclass
class V3:
    costs: dict
    minimum_gain: float = .08
    p: float = .80
    losses: int = 0
    reason: str = 'initial'

    def choose(self, left):
        if left < 3 or self.losses >= 2:
            self.reason = 'budget' if left < 3 else 'retired'
            return 0
        c = self.costs
        gains = {k:c[0]*sum(self.p**i for i in range(k+1))/(c[k]+k*c['draft'])
                 for k in (2,4,8) if k<left}
        k = max(gains,key=gains.get)
        if gains[k] < 1+self.minimum_gain:
            self.reason = 'unprofitable'
            return 0
        self.reason = 'draft'
        return k

    def update(self,n,a,conf,verify_ms,draft_ms):
        if not n:
            return
        self.p = .65*self.p+.35*(a/n)
        if verify_ms+draft_ms > (1+a)*self.costs[0]:
            self.losses += 1
        else:
            self.losses = 0

def close_position(stats, emitted, guard_units=1.0):
    for i,(gap,scale) in enumerate(stats[:emitted]):
        if gap <= guard_units*scale:
            return i
    return None


def decode(target, draft, prompt, limit, eos=(), mode="adaptive", costs=None, restart=None,
           *, minimum_gain=.08, guard_units=1.0):
    """Both backends are fresh per call. score(prefix, n) predicts after
    each of the last n prefix positions. crop(n) keeps at most n KV slots.
    """
    if not prompt or limit < 0 or mode not in ("adaptive", "fixed", "greedy") + V2_MODES + V3_MODES:
        raise ValueError("Invalid prompt, limit or mode")
    ids = list(prompt)
    end = len(ids) + limit
    trace, router = [], Router()
    if mode in V2_MODES:
        if not costs:
            raise ValueError("Calibration required")
        router = V2(costs=costs, gate=mode!="backoff_only", backoff=mode!="gate_only")
    dirty = False
    if mode in V3_MODES:
        if not costs or not {0,2,4,8,'draft'} <= costs.keys():
            raise ValueError("Provide calibrated costs for 0, 2, 4, 8 and draft")
        if mode == 'v3_guard' and not callable(restart):
            raise ValueError("v3_guard requires a fresh greedy restart callback")
        if not 0 <= minimum_gain < 1 or not guard_units >= 0:
            raise ValueError("Invalid minimum_gain or guard_units")
        router = V3(costs, minimum_gain=minimum_gain)
    adaptive = mode=="adaptive" or mode in V2_MODES+V3_MODES
    while len(ids) < end:
        start = perf_counter()
        left = end - len(ids)
        k = router.choose(left) if adaptive else min(4, left-1) if mode == "fixed" else 0
        before = len(ids)
        confidence = []
        t0 = perf_counter()
        for _ in range(k):
            token, prob = draft.step(ids)
            ids.append(token)
            confidence.append(prob)
            if token in eos or (adaptive and prob < .35):
                break
        t1 = perf_counter()
        n = len(confidence)
        proposed_ids = ids[before:]
        dirty |= n>0
        stats = []
        if mode=='v3_guard' and dirty:
            guesses, stats = target.checked(ids,n+1)
        else:
            guesses = target.score(ids, n + 1)
        t2 = perf_counter()
        accepted = 0
        while accepted < n and ids[before + accepted] == guesses[accepted]:
            accepted += 1
        del ids[before + accepted:]
        # An accepted EOS ends generation without a bonus token.
        if not (accepted and ids[-1] in eos):
            ids.append(guesses[accepted])
        target.crop(len(ids)-1)
        if draft is not None:
            draft.crop(len(ids)-1)
        router.update(n, accepted, confidence, (t2-t1)*1000, (t1-t0)*1000)
        if mode in V2_MODES:
            router.observe(n,len(ids)-before,(perf_counter()-start)*1000,not trace)
        ambiguous = close_position(stats,len(ids)-before,guard_units)
        stop = perf_counter()
        trace.append(dict(proposal_ids=proposed_ids,margin_scale=stats[:len(ids)-before],
                          trigger=None if ambiguous is None else before-len(prompt)+ambiguous+1,
                          reason=getattr(router,"reason",mode), cooldown=getattr(router,"cooldown",0), requested=k, proposed=n, accepted=accepted, emitted=len(ids)-before,
                          draft_ms=(t1-t0)*1000, target_ms=(t2-t1)*1000,
                          policy_us=(t0-start+stop-t2)*1e6, round_ms=(stop-start)*1000))
        if ambiguous is not None:
            # Discard every speculative KV entry and all tentative output.
            t = perf_counter()
            clean = restart()
            trace[-1].update(restart_ms=(perf_counter()-t)*1000,
                             tentative_ids=ids[len(prompt):])
            return clean,trace
        if ids[-1] in eos:
            break
    return ids[len(prompt):], trace


class HFBackend:
    """DynamicCache for dense decoder-only models with full attention."""
    def __init__(self, model, valid_ids=None):
        import torch
        from transformers import DynamicCache
        self.model, self.torch, self.cache = model, torch, DynamicCache()
        self.valid_ids = valid_ids

    def crop(self, length):
        if self.cache.get_seq_length() > length:
            self.cache.crop(length)

    def _run(self, ids, n):
        tail = ids[self.cache.get_seq_length():]
        if len(tail) < n:
            raise RuntimeError("Cache extends beyond verified prefix")
        inputs = self.torch.tensor([tail], device=self.model.device)
        out = self.model(input_ids=inputs, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        return out.logits[0, -n:]

    def score(self, ids, n):
        return self._run(ids, n).argmax(-1).tolist()

    def checked(self,ids,n):
        logits = self._run(ids,n)
        # Keep argmax tie-breaking identical to the unguarded decoder.
        winners = logits.argmax(dim=-1)
        top = logits.topk(2,dim=-1).values.float()
        eps = self.torch.finfo(logits.dtype).eps
        scale = top[:,0].abs().clamp_min(1)*eps
        info = self.torch.stack((top[:,0]-top[:,1],scale),dim=-1).tolist()
        return winners.tolist(),info

    def step(self, ids):
        logits = self._run(ids, 1)[0].float()
        if self.valid_ids is not None:
            logits = logits.masked_fill(~self.valid_ids, float("-inf"))
        prob, token = logits.softmax(-1).max(0)
        return token.item(), prob.item()
