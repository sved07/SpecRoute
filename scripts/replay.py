"""Replay one archived V3 proposal history without downloading the draft model."""
import argparse
import json
from pathlib import Path

from specroute import HFBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='V3 directory containing raw.json')
    parser.add_argument('--method', default='v3_route')
    parser.add_argument('--prompt', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=0)
    args = parser.parse_args()
    data = json.loads((args.run/'raw.json').read_text())
    spec = data['signature']
    rows = {r['mode']: r for r in data['rows']
            if (r['prompt'], r['repeat']) == (args.prompt, args.repeat)}
    ref = rows['hf_greedy']['ids']
    row = rows[args.method]
    if not row['trace'] or any('restart_ms' in t for t in row['trace']):
        parser.error('Select a local method without a restart, e.g. v3_route.')
    pos = next((i for i, pair in enumerate(zip(ref, row['ids']))
                if pair[0] != pair[1]), None)
    if pos is None:
        parser.error('No differing token in the shared sequence length.')
    print('Generated position:', pos + 1, 'reference:', ref[pos], 'observed:', row['ids'][pos])
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        parser.error('Use a CUDA GPU matching the original run.')
    name, rev = spec['models'][0], spec['revisions'][0]
    print('Original:', spec['gpu'], 'Current:', torch.cuda.get_device_name())
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    ids = tok.encode(data['prompts'][args.prompt])
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=rev, dtype=getattr(torch, spec['dtype'].split('.')[-1]),
        attn_implementation=spec['attention'][0]).to('cuda').eval()
    with torch.inference_mode():
        for label in ('clean', 'trace'):
            backend = HFBackend(model)
            used = 0
            if label == 'trace':
                for step in row['trace']:
                    if used + step['emitted'] > pos:
                        break
                    backend.score(ids + ref[:used] + step['proposal_ids'], step['proposed'] + 1)
                    used += step['emitted']
                    backend.crop(len(ids) + used - 1)
            for i in range(used, pos):
                backend.score(ids + ref[:i], 1)
            logits = backend._run(ids + ref[:pos], 1)[0].float()
            best = logits.argmax().item()
            a, b = logits.topk(2).values.tolist()
            print(label, best, repr(tok.decode([best])), 'gap:', a - b)


if __name__ == '__main__':
    main()
