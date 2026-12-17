"""Run the V3.2 protocol with the installed Python decoders. Use a fresh process."""
import argparse
from pathlib import Path
import os


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["smoke", "smollm", "qwen", "qwen7"], default="smoke")
    parser.add_argument("--precision", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--workload", choices=["quick", "regression", "lookup", "holdout", "extended"], default="regression")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--profile", type=Path, help="Reuse a matching V3.2 calibration JSON")
    parser.add_argument("--max-replays", type=int, default=8)
    return parser.parse_args()


if __name__ != "__main__":
    raise ImportError("Run scripts/benchmark.py directly; import specroute for the decoder API.")

cli = options()
profile_path = str(cli.profile.resolve()) if cli.profile else ""
cli.output.mkdir(parents=True, exist_ok=True)
os.chdir(cli.output)

from time import perf_counter
from specroute import HFBackend, RiskPolicy, decode, decode_budgeted, decode_checkpoint
from specroute.budgeted import V32_MODES, SIZES, lookup_tokens
from specroute.checkpoint import V31_MODES
from specroute.decoder import V3_MODES

def display(*tables):
    for table in tables:
        print(table.to_string())



# Policy defaults
preset, precision, workload = cli.preset, cli.precision, cli.workload
reuse_profile = bool(profile_path)
max_replays = cli.max_replays
include_hf_assisted = True
guard_units = 1.0
minimum_gain = 0.08
assert 0 <= minimum_gain < 1 and guard_units >= 0 and max_replays >= 0

prefix_tokens = 6
screen_units = 2.0
fp16_reserve = 0.04
bf16_reserve = 0.15
include_hf_lookup = True
include_v3_guard = False
v32_minimum_gain = 0.05
fp16_hazard = 0.006
bf16_hazard = 0.015
fp16_waste_fraction = 0.30
bf16_waste_fraction = 0.25
assert prefix_tokens>=1 and screen_units>=0 and 0<=fp16_reserve<1 and 0<=bf16_reserve<1


# Runtime
import torch, transformers, platform, time, json, copy, statistics, random, gc
from pathlib import Path
from types import SimpleNamespace
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
assert transformers.__version__ == "4.57.3", "Install requirements.txt in a clean environment."
device = "cuda" if torch.cuda.is_available() else "cpu"
gpu = torch.cuda.get_device_name(0) if device=="cuda" else "CPU"
print(gpu, "| torch", torch.__version__, "| transformers", transformers.__version__)
if device=="cuda":
    print("Free VRAM: %.1f GiB" % (torch.cuda.mem_get_info()[0]/2**30))
else:
    print("CPU fallback: use the smoke preset or switch to a GPU.")



# Model and prompt sets
pairs = {
    "smoke": ("HuggingFaceTB/SmolLM-360M","HuggingFaceTB/SmolLM-135M"),
    "smollm": ("HuggingFaceTB/SmolLM-1.7B","HuggingFaceTB/SmolLM-135M"),
    "qwen": ("Qwen/Qwen2.5-1.5B","Qwen/Qwen2.5-0.5B"),
    "qwen7": ("Qwen/Qwen2.5-7B","Qwen/Qwen2.5-0.5B"),
}
if device=="cuda" and precision=="bf16" and torch.cuda.get_device_capability()[0]<8:
    raise ValueError("Choose fp16 on T4.")
dtype = torch.float32 if device=="cpu" else getattr(torch, {"fp16":"float16","bf16":"bfloat16"}[precision])
if preset=="qwen7" and (device!="cuda" or torch.cuda.get_device_properties(0).total_memory<22*2**30):
    raise ValueError("Use a larger GPU or select qwen instead.")
args = SimpleNamespace(target=pairs[preset][0], draft=pairs[preset][1], device=device,
                       tokens=12 if preset=="smoke" else 64, repeats=1 if preset=="smoke" else 3,
                       prompts=3 if preset=="smoke" else 6)
if workload == 'quick' and preset != 'smoke':
    args.repeats = 1



PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    ",
    "Counting from one to twenty: 1, 2, 3, 4, 5,",
    "A real-time operating system must",
    "Explain why the sky appears blue during the day.",
    "To make a cup of coffee, first",
]
# Recorded V1 revisions; unseen models resolve from the Hub.
REVS = {
    "Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796",
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "HuggingFaceTB/SmolLM-360M": "59f7ef243ee09a72cbc14cb054393a3e3b771d41",
    "HuggingFaceTB/SmolLM-135M": "1d461723eec654e65efdc40cf49301c89c0c92f4",
    "HuggingFaceTB/SmolLM-1.7B": "d7449ff7241c863f3e8accc475155f0f97afa011"
}

original = PROMPTS.copy()
if preset != 'smoke':
    if workload == 'quick':
        PROMPTS = [original[i] for i in (0,4,5)]
    elif workload=='lookup':
        args.repeats=1
        PROMPTS = [
            "The log format is: INFO scheduler tick complete; INFO scheduler tick complete; INFO scheduler tick complete. Continue the log: INFO scheduler",
            "Source: The sensor samples every ten milliseconds and stores each reading in a circular buffer. Repeat the source exactly: The sensor samples",
            "Examples: red green blue yellow, red green blue yellow, red green blue yellow, red green",
            "Pattern: 2, 4, 8, 16, 32, 64, 2, 4, 8, 16, 32, 64, 2, 4,",
            'Record: {"id": 42, "status": "ok", "retries": 0}. Duplicate the record: {"id": 42,',
            "Use the exact wording. Step 1: Initialize the device. Step 2: Read the registers. Step 3: Store the result.\nRepeat:\nStep 1: Initialize",
            "The following line is a template: float total = price * quantity + tax;\nMake the same line again:\nfloat total =",
            "The passage says: The northern route takes longer but avoids the steep hill. Complete the quote: The northern route takes",
        ]
    elif workload=='holdout':
        args.repeats=1
        PROMPTS = [
            "A stack differs from a queue in that",
            "Why does a cache need an eviction policy?",
            "The difference between a mutex and a semaphore is",
            "A satellite remains in orbit because",
            "Give two examples of stable sorting algorithms.",
            "def is_palindrome(text):\n    ",
            "SELECT customer_id, COUNT(*) FROM orders GROUP BY",
            "A TCP client detects packet loss when",
            "Describe a simple experiment to measure noise in a dataset.",
            "Write a short story about a cyclist caught in the rain.",
            "If f(x)=3x^2-2x+1, its derivative is",
            "The probability of drawing a red card from a standard deck is",
            "A binary search tree becomes unbalanced if",
            "The purpose of a compiler's intermediate representation is",
            "Explain why a glass of ice water develops condensation.",
            "When scheduling periodic jobs, a deadline can be missed if",
            "A paragraph explaining the advantages of public transit:",
            "A gardener needs to water plants differently in summer because",
            "A database transaction must preserve",
            "def merge_sorted(a,b):\n    ",
            "The main difference between precision and recall is",
            "Describe how a camera lens focuses light onto a sensor.",
            "Translate into English: Les oiseaux traversent le jardin.",
            "Summarize: A town installed solar panels on three schools. The panels generate power during the day and reduce electricity costs. The savings help pay for new classroom materials. Summary:",
        ]
    elif workload == 'extended':
        args.repeats = 1
        for n in range(1,21):
            PROMPTS.extend([
                f"Write a Python function to rotate a list left by {n} places.\ndef rotate(xs):",
                f"Counting in steps of {n}: {n}, {2*n}, {3*n}, {4*n},",
                f"A service receives {n*35} requests per second. Each worker handles {n+4}. How many workers are needed? Show the calculation.",
                f"Describe the main challenge of scheduling {n+1} periodic tasks on one processor. The first constraint is",
                f'Continue this JSON array of records: [{{"id": {n}, "value": {n*n}}},'
            ])
    args.prompts = len(PROMPTS)
PROMPTS = PROMPTS[:args.prompts]
if device=='cpu' and preset!='smoke':
    raise RuntimeError("Choose GPU or use smoke.")
print(args, dtype)

risk_reserve = bf16_reserve if dtype==torch.bfloat16 else fp16_reserve



# Model loading
torch.manual_seed(37)
tok = AutoTokenizer.from_pretrained(args.target,revision=REVS.get(args.target))
dtok = AutoTokenizer.from_pretrained(args.draft,revision=REVS.get(args.draft))
if tok.get_vocab() != dtok.get_vocab() or tok.eos_token_id != dtok.eos_token_id:
    raise ValueError("Pair needs matching vocabulary and EOS")
def load(name):
    return AutoModelForCausalLM.from_pretrained(name, revision=REVS.get(name), dtype=dtype).to(args.device).eval()
target, draft = load(args.target), load(args.draft)
initial = copy.deepcopy(draft.generation_config)
eos = target.generation_config.eos_token_id
eos = [eos] if isinstance(eos, int) else eos or []
modes = ['hf_greedy','greedy'] + (['hf_dynamic'] if include_hf_assisted else []) + (['hf_lookup'] if include_hf_lookup else []) + (['v3_guard'] if include_v3_guard else []) + ['v31_checkpoint','v31_guard',*V32_MODES]

print("Loaded", args.target, "+", args.draft, "on", target.device)
print("Configured vocabulary sizes:", target.config.vocab_size, draft.config.vocab_size)
print("Shared tokenizer vocabulary verified.")
# Restrict draft proposals to real shared tokenizer IDs for padded-vocabulary pairs.
draft_valid_ids = None
if target.config.vocab_size != draft.config.vocab_size:
    shared_ids = sorted(tok.get_vocab().values())
    if max(shared_ids) >= min(target.config.vocab_size, draft.config.vocab_size):
        raise ValueError("Shared tokenizer IDs exceed one model vocabulary")
    draft_valid_ids = torch.zeros(draft.config.vocab_size, dtype=torch.bool, device=draft.device)
    draft_valid_ids[shared_ids] = True



# Calibration
def sync():
    if args.device == 'cuda':
        torch.cuda.synchronize()
    elif args.device == 'mps':
        torch.mps.synchronize()


import hashlib, math
signature = dict(gpu=gpu, dtype=str(dtype), torch=str(torch.__version__),
                 cuda=torch.version.cuda, transformers=transformers.__version__,
                 models=[args.target,args.draft],
                 revisions=[getattr(m.config,'_commit_hash',None) for m in (target,draft)],
                 attention=[getattr(m.config,'_attn_implementation',None) for m in (target,draft)],
                 protocol='sr32-cost-v1')
fingerprint = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:16]
local = Path('sr32_'+fingerprint+'.json')
@torch.inference_mode()
def prepare_shapes():
    prefix = tok.encode('The quick brown fox jumps over the lazy dog. '*3)
    base = len(prefix)
    a,b = HFBackend(target),HFBackend(draft,draft_valid_ids)
    a.score(prefix,1)
    b.step(prefix)
    samples = {str(k):[] for k in (0,2,4,8,'draft')}
    rng = random.Random(37)
    return prefix,base,a,b,samples,rng

@torch.inference_mode()
def sweep(state,record):
    prefix,base,a,b,samples,rng = state
    for _ in range(3 if record else 1):
        for key in rng.sample(list(samples),len(samples)):
            backend = b if key=='draft' else a
            n = 1 if backend is b else int(key)+1
            ids = prefix+prefix[:n]
            backend.crop(base)
            sync()
            t = perf_counter()
            if backend is b:
                b.step(ids)
            else:
                a.score(ids,n)
            sync()
            if record:
                samples[key].append((perf_counter()-t)*1000)
    return samples


@torch.inference_mode()
def extra_sample():
    prefix=tok.encode('The quick brown fox jumps over the lazy dog. '*3)
    longer=tok.encode('The quick brown fox jumps over the lazy dog. '*10)
    b=HFBackend(draft,draft_valid_ids)
    sync(); t=perf_counter()
    b.step(longer)
    sync(); prefill=(perf_counter()-t)*1000
    a=HFBackend(target)
    a.score(prefix,1)
    a.crop(len(prefix))
    sync(); t=perf_counter()
    a.checked(prefix+prefix[:5],5)
    sync(); checked=(perf_counter()-t)*1000
    # A representative repeat/non-repeat search, measured as pairs.
    seq=list(range(128))
    repeated=seq+[20,21,22,23]
    t=perf_counter()
    for _ in range(20):
        lookup_tokens(seq,8)
        lookup_tokens(repeated,8)
    lookup_ms=(perf_counter()-t)*1000/20
    return dict(draft_prefill=prefill,checked4=checked,lookup=lookup_ms)

def get_saved():
    src=Path(profile_path) if profile_path else local
    if not reuse_profile:
        return None
    if not src.exists():
        if profile_path: raise FileNotFoundError(src)
        return None
    obj=json.loads(src.read_text())
    if obj['signature']!=signature:
        raise ValueError("Profile mismatch; disable reuse and measure again.")
    for section,keys in [('samples',('0','2','4','8','draft')),('extra',('draft_prefill','checked4','lookup'))]:
        for key in keys:
            vals=obj[section][key]
            if len(vals)!=3 or not all(math.isfinite(v) and v>0 for v in vals):
                raise ValueError("Invalid profile samples")
    return obj

sync(); start=perf_counter()
state=prepare_shapes()
sweep(state,False)
sync(); prime_s=perf_counter()-start
start=perf_counter()
saved=get_saved()
reused=saved is not None
samples=saved['samples'] if reused else sweep(state,True)
v3_s=perf_counter()-start
del state
sync(); start=perf_counter()
extra_sample()
sync(); extra_prime_s=perf_counter()-start
start=perf_counter()
if reused:
    extra=saved['extra']
else:
    extra={k:[] for k in ('draft_prefill','checked4','lookup')}
    for _ in range(3):
        for k,v in extra_sample().items(): extra[k].append(v)
profile=dict(signature=signature,samples=samples,extra=extra)
if not reused: local.write_text(json.dumps(profile,indent=2))
extra_s=perf_counter()-start
v3_cost={(int(k) if k!='draft' else k):statistics.median(v) for k,v in samples.items()}
v32_cost=dict(v3_cost,draft_prefill=statistics.median(extra['draft_prefill']),
               lookup=statistics.median(extra['lookup']),
               guard_extra=max(0.,statistics.median(extra['checked4'])-v3_cost[4]))
v32_policy=RiskPolicy(minimum_gain=v32_minimum_gain,
    hazard=bf16_hazard if dtype==torch.bfloat16 else fp16_hazard,
    waste_fraction=bf16_waste_fraction if dtype==torch.bfloat16 else fp16_waste_fraction,
    min_clean=prefix_tokens,screen_units=screen_units,guard_units=guard_units)
print(f'Base prime {prime_s:.3f}s | extra prime {extra_prime_s:.3f}s')
print(f'Base calibration {v3_s:.3f}s | extra calibration {extra_s:.3f}s | reused {reused}')
print("Costs in ms",v32_cost)
print("Draft/target ratio:", round(v3_cost['draft']/v3_cost[0],3))
# Optimistic cost screen only, using p=1 (model catch-up not included).
pair_screen=[dict(k=k,model_upper_gain=v3_cost[0]*(k+1)/(v3_cost[k]+k*v3_cost['draft'])-1,
                  lookup_upper_gain=v3_cost[0]*(k+1)/(v3_cost[k]+v32_cost['lookup'])-1)
             for k in SIZES]
display(pd.DataFrame(pair_screen).round(3))
print("Policy:",v32_policy)



# Timed dispatch
@torch.inference_mode()
def run(mode, ids, size):
    draft.generation_config = copy.deepcopy(initial)
    x = torch.tensor([ids], device=args.device)
    mask = torch.ones_like(x)
    trace = []
    sync()
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if mode.startswith('hf_'):
        tokenizer_kwargs = {}
        if mode == 'hf_dynamic' and target.config.vocab_size != draft.config.vocab_size:
            tokenizer_kwargs = dict(tokenizer=tok, assistant_tokenizer=dtok)
        if mode=='hf_lookup':
            tokenizer_kwargs.update(prompt_lookup_num_tokens=8,max_matching_ngram_size=8)
        output = target.generate(x, attention_mask=mask, do_sample=False,
                                 assistant_model=draft if mode=='hf_dynamic' else None,
                                 max_new_tokens=size, pad_token_id=tok.eos_token_id,
                                 **tokenizer_kwargs)
        result = output[0,len(ids):].tolist()
    elif mode in V32_MODES:
        result,trace=decode_budgeted(HFBackend(target),HFBackend(draft,draft_valid_ids),
            ids,size,eos,v32_cost,mode=mode,policy=v32_policy)
    elif mode in V31_MODES:
        result,trace = decode_checkpoint(HFBackend(target),HFBackend(draft,draft_valid_ids),
              ids,size,eos,v3_cost,mode=mode,
              prefix_tokens=prefix_tokens,minimum_gain=minimum_gain,guard_units=guard_units,
              risk_reserve=risk_reserve,screen_units=screen_units,full_restart_control=False)
    else:
        def restart():
            fresh = target.generate(x,attention_mask=mask,do_sample=False,
                                    max_new_tokens=size,pad_token_id=tok.eos_token_id)
            return fresh[0,len(ids):].tolist()
        result, trace = decode(HFBackend(target),HFBackend(draft,draft_valid_ids),
                               ids,size,eos,mode,v3_cost,restart,minimum_gain=minimum_gain,guard_units=guard_units)
    sync()
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated() if args.device == 'cuda' else None
    return dict(mode=mode, seconds=seconds, ids=result, tokens_s=len(result)/seconds,
                peak_cuda_bytes=peak, trace=trace)



# Paired runner
import zipfile
actual_precision = {torch.float32: 'fp32', torch.float16: 'fp16', torch.bfloat16: 'bf16'}[dtype]
stem = 'SpecRoute_V3_2_'+preset+'_'+gpu.replace(' ','_')+'_'+actual_precision+'_'+workload+'_'+time.strftime('%Y%m%d_%H%M%S')
checkpoint = Path(stem+'.jsonl')
print('Partial results:',checkpoint)
rng = random.Random(37)
rows = []
print('Warming up', flush=True)
sync()
warm_start = perf_counter()
for mode in modes:
    run(mode, tok.encode("One two three"), min(6,args.tokens))
sync()
method_warmup_s = perf_counter()-warm_start
for rep in range(args.repeats):
    for i, prompt in enumerate(PROMPTS[:args.prompts]):
        ids = tok.encode(prompt)
        order = rng.sample(modes, len(modes))
        batch = [run(m, ids, args.tokens) for m in order]
        ref = next(b['ids'] for b in batch if b['mode']=='hf_greedy')
        for b in batch:
            b.update(prompt=i, repeat=rep, match=b['ids']==ref)
            if workload!='extended': print(f"{rep+1}:{i} {b['mode']:14} {b['tokens_s']:6.2f} tok/s  {'OK' if b['match'] else 'DIFF'}",flush=True)
        rows.extend(batch)
        with checkpoint.open('a') as f:
            f.write(json.dumps(dict(prompt=prompt,repeat=rep,rows=batch))+'\n')
        if workload=='extended':
            print(i+1,'/',args.prompts,flush=True)

print("Exact matches:",sum(row['match'] for row in rows),"/",len(rows))



# Metrics
df = pd.DataFrame(rows)
table = df.pivot(index=['repeat','prompt'],columns='mode',values='seconds')
assert not table.isna().any().any()
refs = {(r['prompt'],r['repeat']):r['ids'] for r in rows if r['mode']=='hf_greedy'}
def firstdiff(a,b):
    if a==b:
        return None
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))+1)
def at(a,pos):
    return a[pos-1] if pos<=len(a) else None

differences,events,trials,trace_rows,requests = [],[],[],[],[]
for r in rows:
    ref = refs[r['prompt'],r['repeat']]
    where = firstdiff(ref,r['ids'])
    assert (where is None)==r['match']
    context = dict(method=r['mode'],prompt=r['prompt'],repeat=r['repeat'])
    if where:
        differences.append(dict(**context,position=where,expected=at(ref,where),actual=at(r['ids'],where)))
    n_proposed,n_lookup,n_recovery=0,0,0
    for t in r['trace']:
        source=t.get('source','model' if t['proposed'] else 'none')
        trace_rows.append(dict(t,**context,source_label=source))
        n_proposed+=t['proposed']
        if source=='lookup': n_lookup+=t['proposed']
        if 'restart_ms' in t:
            n_recovery+=1
            tentative = t['tentative_ids']
            events.append(dict(**context,position=t['trigger'],restart_ms=t['restart_ms'],
                reason=t.get('recovery_reason','ambiguity'),
                recovery='resume' if t.get('checkpoint_tokens',0) else 'full',
                retained=t.get('checkpoint_tokens',0),regenerated=t.get('recovered_tokens',len(r['ids'])),
                prefix_difference=firstdiff(tentative,ref[:len(tentative)]),final_match=r['match'],
                tentative_ms=t.get('tentative_ms'),waste_budget_ms=t.get('waste_budget_ms'),
                budget_overshoot_ms=t.get('budget_overshoot_ms')))
        if r['mode'] in V32_MODES and ('restart_ms' in t or 'trial_ms' in t):
            trials.append(dict(**context,completed='restart_ms' not in t,
                reason=t.get('recovery_reason','finished'),tentative_ms=t.get('tentative_ms',t.get('trial_ms')),
                budget_ms=t['waste_budget_ms'],overshoot_ms=t['budget_overshoot_ms'],
                recovery_ms=t.get('restart_ms',0.),exact=r['match']))
    if r['mode'] in V32_MODES:
        assert n_recovery<=1
        assert bool(n_proposed)==any(t['method']==r['mode'] and t['prompt']==r['prompt']
                                    and t['repeat']==r['repeat'] for t in trials)
    native=r['mode'].startswith('hf_')
    requests.append(dict(**context,exact=r['match'],tokens=len(r['ids']),
        ms=r['seconds']*1000,tokens_s=r['tokens_s'],
        model_proposals=None if native else n_proposed-n_lookup,
        lookup_proposals=None if native else n_lookup,
        drafted=None if native else bool(n_proposed),
        recovered=None if native else bool(n_recovery),
        completed_trial=None if native else bool(n_proposed and not n_recovery)))

summary = pd.DataFrame(index=modes)
g = df.groupby('mode')
summary['matches'] = g.match.sum()
summary['requests'] = g.size()
summary['exact_pct'] = 100*g.match.mean()
summary['median_tok_s'] = g.tokens_s.median()
summary['median_ms'] = table.median()*1000
summary['p95_ms'] = table.quantile(.95)*1000
summary['max_ms'] = table.max()*1000
summary['generation_s'] = table.sum()
summary['setup_s'] = [v3_s+extra_s if m in V32_MODES else
                      v3_s if m in V3_MODES+V31_MODES else 0 for m in modes]
summary['total_s'] = summary.generation_s+summary.setup_s
summary['with_prime_s'] = summary.total_s + [prime_s+extra_prime_s if m in V32_MODES else
                                             prime_s if m in V3_MODES+V31_MODES else 0 for m in modes]
rq=pd.DataFrame(requests)
for name in ('drafted','completed_trial','model_proposals','lookup_proposals'):
    summary[{'drafted':'draft_requests','completed_trial':'completed_trials'}.get(name,name)] = [
        None if m.startswith('hf_') else sum(r[name] for r in requests if r['method']==m) for m in modes]
summary['resumes'] = [sum(e['method']==m and e['recovery']=='resume' for e in events) for m in modes]
summary['restarts'] = [sum(e['method']==m for e in events) for m in modes]
summary['recovery_ms'] = [sum(e['restart_ms'] for e in events if e['method']==m) for m in modes]
summary['discarded_trial_ms'] = [sum(t['tentative_ms'] for t in trials if t['method']==m and not t['completed'])
                                if m in V32_MODES else None for m in modes]
summary['budget_overshoots'] = [sum(t['overshoot_ms']>0 for t in trials if t['method']==m)
                               if m in V32_MODES else None for m in modes]
if device=='cuda':
    summary['peak_GiB'] = g.peak_cuda_bytes.max()/2**30
for base in ('hf_greedy','v31_guard','hf_lookup','hf_dynamic'):
    if base in modes:
        eligible = (summary.exact_pct==100) & (summary.loc[base,'exact_pct']==100)
        summary['vs_'+base] = table.rdiv(table[base],axis=0).median().where(eligible)
        summary['total_vs_'+base] = (summary.loc[base,'total_s']/summary.total_s).where(eligible)

traces = pd.DataFrame(trace_rows)
routing = traces.groupby('method').agg(rounds=('requested','size'),drafted=('proposed','sum'),
    accepted=('accepted','sum'),bypass_pct=('proposed',lambda s:100*(s==0).mean()))
routing['accept_pct'] = 100*routing.accepted/routing.drafted.where(routing.drafted>0)
reasons = pd.crosstab(traces.method,traces.reason)
by_source=traces.groupby(['method','source_label']).agg(rounds=('requested','size'),
    proposed=('proposed','sum'),accepted=('accepted','sum'),emitted=('emitted','sum'),
    target_ms=('target_ms','sum'),draft_ms=('draft_ms','sum'))
by_source['accept_pct']=100*by_source.accepted/by_source.proposed.where(by_source.proposed>0)
pairs=table.mul(1000).add_suffix('_ms').reset_index()
for mode in V32_MODES:
    if mode in modes:
        pairs[mode+'_delta_vs_greedy_ms']=pairs[mode+'_ms']-pairs['hf_greedy_ms']
        pairs[mode+'_delta_vs_v31_ms']=pairs[mode+'_ms']-pairs['v31_guard_ms']
display(summary.round(3),routing.round(2),by_source.round(2),reasons)
if trials:
    display(pd.DataFrame(trials).head(20))
if events:
    display(pd.DataFrame(events).head(20))
if differences:
    display(pd.DataFrame(differences).head(20))
for m in V32_MODES:
    if summary.loc[m,'exact_pct']<100:
        print(f'STOP: {m} differs from HF greedy. Inspect the ZIP before larger runs.')
    elif not summary.loc[m,'draft_requests']:
        print(f'{m}: bypass only; speculative exactness and acceleration not established.')
    elif not summary.loc[m,'completed_trials']:
        print(f'{m}: all trials recovered; speculative acceleration not established.')
    else:
        print(f"{m}: {int(summary.loc[m,'completed_trials'])} completed trials; review setup-inclusive total and tails.")
fig,ax = plt.subplots(1,3,figsize=(15,4),layout='constrained')
colors = ['#117565' if x==100 else '#ab4a30' for x in summary.exact_pct]
summary.median_tok_s.plot.barh(ax=ax[0],color=colors)
ax[0].set_title('Median tokens/s · rust = mismatch')
summary.total_s.plot.barh(ax=ax[1],color=colors)
ax[1].set_title('Total seconds incl. calibration')
summary.p95_ms.plot.barh(ax=ax[2],color=colors)
ax[2].set_title('p95 request latency (ms)')




# Untimed replay
def locate(r,pos):
    offset = 0
    for j,t in enumerate(r['trace']):
        if offset+t['emitted'] >= pos:
            return j,offset,pos-1-offset
        offset += t['emitted']
    raise ValueError('Position outside tentative trace')

def candidates():
    seen = set()
    for mode in (*V32_MODES,'v31_guard','v31_checkpoint','v3_guard'):
        for r in rows:
            if r['mode'] != mode:
                continue
            last = r['trace'][-1]
            seq = last.get('tentative_ids',r['ids'])
            ref = refs[r['prompt'],r['repeat']]
            pos = firstdiff(seq,ref[:len(seq)])
            if pos is not None and pos<=len(seq):
                key = (mode,r['prompt'],pos)
                if key not in seen:
                    seen.add(key)
                    yield r,seq,pos,'mismatch'
    for r in rows:
        if r['mode'] in (*V32_MODES,'v31_guard','v31_checkpoint','v3_guard'):
            last = r['trace'][-1]
            if last['trigger'] is not None:
                pos = last['trigger']
                key = (r['mode'],r['prompt'],pos)
                if key not in seen:
                    seen.add(key)
                    yield r,last['tentative_ids'],pos,'guard'

def history(backend,prompt,seq,trace,round_idx,offset,blocked):
    if blocked:
        used = 0
        for t in trace[:round_idx]:
            backend.score(prompt+seq[:used]+t['proposal_ids'],1+t['proposed'])
            used += t['emitted']
            backend.crop(len(prompt)+used-1)
        assert used==offset
    else:
        for i in range(offset):
            backend.score(prompt+seq[:i],1)
    return backend

def current(backend,prompt,seq,offset,within,t,blocked):
    if blocked:
        return backend._run(prompt+seq[:offset]+t['proposal_ids'],1+t['proposed'])[within]
    for i in range(within+1):
        logits = backend._run(prompt+seq[:offset+i],1)[0]
    return logits

@torch.inference_mode()
def replay_case(r,seq,pos,kind):
    prompt = tok.encode(PROMPTS[r['prompt']])
    j,offset,within = locate(r,pos)
    t = r['trace'][j]
    ref = refs[r['prompt'],r['repeat']]
    results = []
    for prior in (False,True):
        for block in (False,True):
            b = history(HFBackend(target),prompt,seq,r['trace'],j,offset,prior)
            logits = current(b,prompt,seq,offset,within,t,block).float()
            winner = logits.argmax().item()
            vals,idx = logits.topk(2)
            second = next(i for i in idx.tolist() if i!=winner)
            results.append(dict(method=r['mode'],prompt=r['prompt'],repeat=r['repeat'],position=pos,
                event=kind,reason=t['reason'],proposed=t['proposed'],within=within,
                prior='trace' if prior else 'clean',current='block' if block else 'single',
                reference=at(ref,pos),observed=at(seq,pos),winner=winner,runner=second,
                winner_text=repr(tok.decode([winner])),runner_text=repr(tok.decode([second])),
                gap=(vals[0]-vals[1]).item()))
    for rec in results:
        rec['reproduced'] = results[-1]['winner']==rec['observed']
        rec['history_flip_single'] = results[0]['winner']!=results[2]['winner']
        rec['block_flip_clean'] = results[0]['winner']!=results[1]['winner']
    return results

from itertools import islice
diagnostics = []
for case in islice(candidates(),max_replays):
    diagnostics.extend(replay_case(*case))
if diagnostics:
    display(pd.DataFrame(diagnostics))
else:
    print('No eligible custom trace, or replay disabled.')



# Export
meta = dict(version='V3.2',signature=signature,args=vars(args),preset=preset,workload=workload,
            prompts=PROMPTS,seed=37,profile_reused=reused,profile=profile,v3_setup_s=v3_s,
            prime_s=prime_s,extra_setup_s=extra_s,extra_prime_s=extra_prime_s,
            v32_policy=vars(v32_policy),method_warmup_s=method_warmup_s,
            risk_reserve=risk_reserve,screen_units=screen_units,prefix_tokens=prefix_tokens,
            modes=modes,guard_units=guard_units,minimum_gain=minimum_gain,
            max_replays=max_replays,platform=platform.platform(),rows=rows)
fig.savefig(stem+'.png',dpi=150)
archive = stem+'.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for label,obj in [('raw',meta),('profile',profile),('differences',differences),
                      ('budget_trials',trials),('restarts',events),('replay',diagnostics)]:
        z.writestr(label+'.json',json.dumps(obj,indent=2,allow_nan=False))
    for label,obj in [('summary',summary),('routing',routing),('reasons',reasons)]:
        z.writestr(label+'.csv',obj.to_csv(index_label='method'))
    z.writestr('by_source.csv',by_source.to_csv())
    for label,obj in [('pair_screen',pd.DataFrame(pair_screen)),('requests',rq),('paired_latency',pairs)]:
        z.writestr(label+'.csv',obj.to_csv(index=False))
    z.write(stem+'.png','benchmark.png')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print('Saved',archive)

