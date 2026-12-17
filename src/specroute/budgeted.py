"""V3.2: recovery-risk adjusted, budgeted speculative suffix.

Scope: batch one, greedy causal LM, append-only full-attention DynamicCache.
All costs are milliseconds. The budget is an observed/estimated work budget,
not a real-time deadline or a proof of greedy equivalence.
"""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from .decoder import decode, close_position

V32_MODES = ('v32_model', 'v32_hybrid')
SIZES = (2, 4, 8)


@dataclass(frozen=True)
class RiskPolicy:
    minimum_gain: float = .05
    hazard: float = .006
    waste_fraction: float = .30
    min_clean: int = 6
    screen_units: float = 2.
    guard_units: float = 1.
    model_prior: float = .80
    lookup_prior: float = .85

    def __post_init__(self):
        for name in ('minimum_gain','hazard','waste_fraction','model_prior','lookup_prior'):
            v = getattr(self, name)
            if not isfinite(v) or not 0 <= v <= 1:
                raise ValueError(name)
        if self.min_clean < 1 or not isinstance(self.min_clean, int):
            raise ValueError('min_clean')
        if not all(isfinite(v) and v >= 0 for v in (self.screen_units,self.guard_units)):
            raise ValueError('guard thresholds')


@dataclass(frozen=True)
class Plan:
    source: str
    k: int
    expected_tokens: float
    step_ms: float
    suffix_ms: float
    recovery_probability: float
    expected_ms: float
    expected_gain: float


def lookup_tokens(ids, maximum, min_ngram=3, max_ngram=8, window=2048):
    """Most recent non-overlapping match of the longest observed suffix.
    Copy only existing token IDs, never an oracle continuation.
    """
    if maximum <= 0:
        return []
    # Limit search cost on long prompts.
    for n in range(min(max_ngram,len(ids)//2), min_ngram-1, -1):
        key = ids[-n:]
        for i in range(len(ids)-2*n, max(-1,len(ids)-window-1), -1):
            if ids[i:i+n] == key:
                return list(ids[i+n:min(i+n+maximum,len(ids))])
    return []


def estimate_plan(costs, policy, source, k, left, p, replay_tokens=None, catchup_ms=0.):
    if not 0 < k < left:
        raise ValueError('Invalid draft length')
    # A truncated block uses the next larger measured verification shape.
    shape = next(s for s in SIZES if s>=k)
    expected_tokens = sum(p**j for j in range(k+1))
    step_ms = costs[shape] + costs.get('guard_extra',0.) + (k*costs['draft'] if source=='model' else costs.get('lookup',0.))
    suffix_ms = left*step_ms/expected_tokens + catchup_ms
    q = 1-(1-policy.hazard)**left
    greedy_ms = (left if replay_tokens is None else replay_tokens)*costs[0]
    # Admission estimate: trigger at halfway through nominal tentative work.
    # Recovery regenerates the whole suffix from the clean checkpoint.
    expected_ms = (1-q)*suffix_ms + q*(.5*suffix_ms+greedy_ms)
    return Plan(source,k,expected_tokens,step_ms,suffix_ms,q,expected_ms,greedy_ms/expected_ms-1)


def decode_budgeted(target, draft, prompt, limit, eos, costs, *,
                    mode='v32_hybrid', policy=RiskPolicy(), clock=perf_counter):
    """Return generated IDs and a trace; never read benchmark reference IDs.

    We preserve a clean KV length just before the first speculative call.
    No speculative entries become trusted. While dirty, either finish or
    crop back once and regenerate from the clean checkpoint. No new attempt
    follows recovery. The clock is injectable for deterministic CPU tests.
    """
    if not prompt or not isinstance(limit,int) or limit<0 or mode not in V32_MODES:
        raise ValueError('Invalid request')
    if not all(k in costs and isfinite(costs[k]) and costs[k]>0 for k in (0,2,4,8,'draft')):
        raise ValueError('Missing/invalid calibration')
    if not all(isfinite(costs.get(k,0.)) and costs.get(k,0.)>=0
               for k in ('draft_prefill','lookup','guard_extra')):
        raise ValueError('Invalid auxiliary calibration')
    ids = list(prompt)
    root = len(ids)
    trace = []
    budget_ms = limit*costs[0]*policy.waste_fraction
    checkpoint, keep, dirty_start = None, None, None
    probabilities = {'model':policy.model_prior,'lookup':policy.lookup_prior}
    # Early bad gaps are evidence of numerical sensitivity, not a guarantee.
    risk_seen = False
    # A source that cannot break even even before risk and catch-up
    # should not incur any per-token search or screening overhead.
    guard_cost = costs.get('guard_extra',0.)
    eligible = set()
    if draft is not None and any(
            costs[0]*sum(policy.model_prior**j for j in range(k+1)) >
            (1+policy.minimum_gain)*(costs[k]+k*costs['draft']+guard_cost)
            for k in SIZES):
        eligible.add('model')
    if mode=='v32_hybrid' and any(
            costs[0]*(k+1) >
            (1+policy.minimum_gain)*(costs[k]+costs.get('lookup',0.)+guard_cost)
            for k in SIZES):
        eligible.add('lookup')
    draft_length = 0
    disabled = set()

    def elapsed(t):
        return (clock()-t)*1000

    def direct(reason):
        out, log = decode(target,None,ids,limit-(len(ids)-root),eos,'greedy')
        for t in log:
            t.update(reason=reason,source='none',dirty=False)
        return ids[root:]+out, trace+log

    def recover(reason, position=None):
        # Use the last tentative step for audit, but do not call a budget
        # retirement ambiguity. 'trigger' remains reserved for actual guards.
        t = trace[-1]
        spent_before_recovery = elapsed(dirty_start)
        begin = clock()
        target.crop(keep)
        remaining = limit-(len(checkpoint)-root)
        out, _ = decode(target,None,checkpoint,remaining,eos,'greedy')
        t.update(recovery_reason=reason, trigger=position,
                 tentative_ids=ids[root:], checkpoint_tokens=len(checkpoint)-root,
                 recovered_tokens=len(out), restart_ms=elapsed(begin),
                 tentative_ms=spent_before_recovery, waste_budget_ms=budget_ms,
                 budget_overshoot_ms=max(0.,spent_before_recovery-budget_ms))
        return checkpoint[root:]+out, trace

    def plans(left):
        replay_tokens = limit-(len(checkpoint)-root) if checkpoint is not None else left
        out = []
        model_allowed = 'model' in eligible and 'model' not in disabled
        lookup = lookup_tokens(ids,min(8,left-1)) if 'lookup' in eligible and 'lookup' not in disabled else []
        # First draft call (or a long catch-up after lookup) processes missing
        # prefix slots. Estimate separately rather than charging for free.
        missing = max(0,len(ids)-draft_length)
        catchup = costs.get('draft_prefill',0.) if missing>1 else 0.
        for k in SIZES:
            if k>=left:
                continue
            if model_allowed:
                plan = estimate_plan(costs,policy,'model',k,left,probabilities['model'],
                                     replay_tokens,catchup)
                out.append((plan,None,catchup))
        for k in sorted({min(k,len(lookup)) for k in SIZES}):
            if k<2 or k>=left:
                continue
            plan = estimate_plan(costs,policy,'lookup',k,left,probabilities['lookup'],
                                 replay_tokens)
            out.append((plan,lookup[:k],0.))
        return out

    def record_step(before, started, reason, stats, source='none', proposed=(), accepted=0,
                    draft_ms=0., target_ms=0., plan=None):
        spent = elapsed(started)
        row = dict(reason=reason,source=source,dirty=checkpoint is not None,
                   proposal_ids=list(proposed),requested=0 if plan is None else plan.k,
                   proposed=len(proposed),accepted=accepted,emitted=len(ids)-before,
                   trigger=None,margin_scale=stats[:len(ids)-before],cooldown=0,
                   draft_ms=draft_ms,target_ms=target_ms,
                   policy_us=max(0.,(spent-draft_ms-target_ms)*1000),round_ms=spent)
        if plan is not None:
            row.update(predicted_gain=plan.expected_gain,predicted_suffix_ms=plan.suffix_ms,
                       recovery_probability=plan.recovery_probability)
        trace.append(row)
        return row

    if not eligible:
        return direct('cost_bypass')
    if limit <= policy.min_clean+2 or budget_ms<=0:
        return direct('short_budget')

    while len(ids)-root < limit:
        before = len(ids)
        left = limit-(before-root)
        started = clock()
        dirty = checkpoint is not None
        # Once a trial becomes dirty, spend at most the remaining allowance.
        # One round (incl. synchronization/allocation) can overshoot it.
        spent = elapsed(dirty_start) if dirty else 0.
        options = plans(left) if before-root>=policy.min_clean and left>2 else []
        feasible = []
        for plan,proposal,catchup in options:
            # At admission require full projected suffix to fit the budget.
            # Afterwards enforce the remaining predicted work budget as well.
            if (plan.expected_gain >= policy.minimum_gain and
                spent+plan.suffix_ms<=budget_ms):
                feasible.append((plan,proposal,catchup))
        chosen = max(feasible,key=lambda entry:entry[0].expected_gain,default=None)

        if dirty and spent>=budget_ms:
            return recover('work_budget')
        if dirty and chosen is None and left>2:
            # A failed proposal must not leave a long unprofitable dirty tail.
            return recover('unprofitable_suffix')

        if chosen is None or risk_seen:
            if not dirty and risk_seen:
                return direct('risk_bypass')
            t0=clock()
            guess, stats = target.checked(ids,1)
            target_ms=elapsed(t0)
            ids.append(guess[0])
            row=record_step(before,started,'dirty_tail' if dirty else
                            ('clean_prefix' if before-root<policy.min_clean else 'deferred'),
                            stats,target_ms=target_ms)
            if stats and close_position(stats,1,policy.guard_units if dirty else policy.screen_units) is not None:
                if dirty:
                    return recover('ambiguity',len(ids)-root)
                risk_seen=True
                row['reason']='risk_signal'
            if ids[-1] in eos or len(ids)-root==limit:
                break
            if dirty and elapsed(dirty_start)>budget_ms:
                return recover('work_budget')
            continue

        plan,proposal,catchup=chosen
        # Before this write, retained target slots were computed exclusively
        # with single-token calls (except initial prompt prefill).
        if not dirty:
            checkpoint=list(ids)
            keep=len(ids)-1
            dirty_start=started
        t0=clock()
        if plan.source=='model':
            proposed=[]
            for _ in range(plan.k):
                token,confidence=draft.step(ids+proposed)
                proposed.append(token)
                draft_length=len(ids)+len(proposed)-1
                if token in eos or confidence<.35:
                    break
        else:
            proposed=list(proposal)
            for i,token in enumerate(proposed):
                if token in eos:
                    proposed=proposed[:i+1]
                    break
        draft_ms=elapsed(t0)
        t1=clock()
        winners,stats=target.checked(ids+proposed,len(proposed)+1)
        target_ms=elapsed(t1)
        accepted=0
        while accepted<len(proposed) and proposed[accepted]==winners[accepted]:
            accepted+=1
        ids.extend(proposed[:accepted])
        if not (accepted and ids[-1] in eos):
            ids.append(winners[accepted])
        target.crop(len(ids)-1)
        if draft is not None:
            draft.crop(len(ids)-1)
            draft_length=min(draft_length,len(ids)-1)
        probabilities[plan.source]=.65*probabilities[plan.source]+.35*accepted/len(proposed)
        row=record_step(before,started,'draft',stats,plan.source,proposed,accepted,
                        draft_ms,target_ms,plan)
        close=close_position(stats,row['emitted'],policy.guard_units)
        if close is not None:
            return recover('ambiguity',before-root+close+1)
        if ids[-1] in eos or len(ids)-root == limit:
            break
        if elapsed(dirty_start)>budget_ms:
            return recover('work_budget')
        # One expensive round retires this candidate source. Another can
        # still take over if it clears the risk and budget tests.
        if row['round_ms'] > row['emitted']*costs[0]:
            disabled.add(plan.source)
    if checkpoint is not None and trace:
        spent=elapsed(dirty_start)
        trace[-1].update(trial_ms=spent,waste_budget_ms=budget_ms,
                         budget_overshoot_ms=max(0.,spent-budget_ms))
    return ids[root:],trace
