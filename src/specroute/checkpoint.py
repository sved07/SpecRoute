"""V3.1: one clean pre-draft checkpoint and optional risk screening."""
from time import perf_counter
from .decoder import V3, close_position, decode

V31_MODES = ('v31_checkpoint', 'v31_guard')


def decode_checkpoint(target, draft, prompt, limit, eos, costs, *,
                      mode='v31_guard', prefix_tokens=6, minimum_gain=.08,
                      guard_units=1., risk_reserve=.04, screen_units=2.,
                      full_restart_control=False):
    """Use fresh full-attention backends with append-only KV and exact crop.

    The checkpoint consists of tokens plus a retained KV length, not a copy.
    No retained entry was computed in a call that included draft proposals.
    The callback consumes the old backend only after the speculative loop stops.
    """
    if not prompt or limit < 0 or mode not in V31_MODES:
        raise ValueError('Invalid prompt, budget or policy')
    if not isinstance(prefix_tokens, int) or prefix_tokens < 1:
        raise ValueError('prefix_tokens must be a positive integer')
    if not (0 <= minimum_gain < 1 and 0 <= risk_reserve < 1 and
            guard_units >= 0 and screen_units >= 0):
        raise ValueError('Invalid policy parameters')
    screened = mode == 'v31_guard'
    hurdle = min(.99, minimum_gain + (risk_reserve if screened else 0.))

    def direct(ids, remaining, reason):
        output, trace = decode(target, None, ids, remaining, eos, 'greedy')
        for step in trace:
            step['reason'] = reason
        return output, trace

    if limit <= prefix_tokens + 2:
        return direct(prompt, limit, 'short_budget')
    if not V3(costs, minimum_gain=hurdle).choose(limit-prefix_tokens):
        return direct(prompt, limit, 'cost_bypass')

    ids, lead = list(prompt), []
    for _ in range(prefix_tokens):
        started = perf_counter()
        if screened:
            guesses, stats = target.checked(ids, 1)
        else:
            guesses, stats = target.score(ids, 1), []
        ids.append(guesses[0])
        elapsed = (perf_counter()-started)*1000
        lead.append(dict(reason='clean_prefix', proposal_ids=[], requested=0,
                         proposed=0, accepted=0, emitted=1, trigger=None,
                         margin_scale=stats, cooldown=0, draft_ms=0.,
                         target_ms=elapsed, policy_us=0., round_ms=elapsed))
        if ids[-1] in eos:
            return ids[len(prompt):], lead
        if screened and close_position(stats, 1, screen_units) is not None:
            lead[-1]['reason'] = 'risk_signal'
            tail, log = direct(ids, limit-len(lead), 'risk_bypass')
            return ids[len(prompt):]+tail, lead+log

    # KV contains exactly the clean prefix except its last (pending) ID.
    keep = len(ids)-1
    checkpoint = ids[len(prompt):]
    remaining = limit-len(checkpoint)

    control_out = []
    def recover():
        if full_restart_control:
            target.crop(0)
            full, _ = direct(list(prompt), limit, 'control')
            control_out.extend(full)
            return full[len(checkpoint):]
        target.crop(keep)
        # Discard the entire suffix, including earlier high-margin decisions.
        tail, _ = direct(ids, remaining, 'recovery')
        return tail

    suffix, trace = decode(target, draft, ids, remaining, eos, 'v3_guard',
                           costs, recover, minimum_gain=hurdle, guard_units=guard_units)
    if trace and trace[-1]['trigger'] is not None:
        event = trace[-1]
        event['trigger'] += len(checkpoint)
        event['tentative_ids'] = checkpoint + event['tentative_ids']
        if full_restart_control:
            event['checkpoint_tokens'] = 0
            event['recovered_tokens'] = len(control_out)
            return control_out, lead+trace
        event['checkpoint_tokens'] = len(checkpoint)
        event['recovered_tokens'] = len(suffix)
    return checkpoint+suffix, lead+trace
