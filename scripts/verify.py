"""Audit saved token IDs, request counts and aggregate results without a GPU."""
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit(directory):
    data = json.loads((directory / 'raw.json').read_text())
    with (directory / 'summary.csv').open() as stream:
        reports = {row['method']: row for row in csv.DictReader(stream)}
    rows = data['rows']
    methods = {r['mode'] for r in rows}
    assert methods == set(reports), directory
    pairs = {(p, i) for p in range(len(data['prompts']))
             for i in range(data['args']['repeats'])}
    index = {(r['mode'], r['prompt'], r['repeat']): r for r in rows}
    assert len(index) == len(rows) == len(pairs) * len(methods)
    for method, report in reports.items():
        matches = 0
        rates = []
        for prompt, repeat in pairs:
            row = index[method, prompt, repeat]
            ref = index['hf_greedy', prompt, repeat]['ids']
            correct = row['ids'] == ref
            assert correct == row['match']
            matches += correct
            rate = len(row['ids']) / row['seconds']
            assert math.isclose(rate, row['tokens_s'])
            rates.append(rate)
        saved = float(report.get('median_tok_s') or report['median tok/s'])
        pct = float(report.get('exact_pct') or report['exact %'])
        assert math.isclose(saved, statistics.median(rates)), (directory, method)
        assert math.isclose(pct, 100 * matches / len(pairs)), (directory, method)
        if 'restarts' in report:
            count = sum('restart_ms' in t for r in rows if r['mode'] == method
                        for t in r['trace'])
            assert count == int(report['restarts'])
            total = sum(index[(method,) + key]['seconds'] for key in pairs) + float(report['setup_s'])
            assert math.isclose(total, float(report['total_s']))
    print(directory.relative_to(ROOT), len(rows), 'requests')
    return len(rows)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable assertions.')
    runs = sorted(p.parent for p in (ROOT/'benchmarks').glob('v*/*/raw.json'))
    assert len(runs) >= 15
    count = sum(audit(p) for p in runs)
    for path in (ROOT/'notebooks').glob('*.ipynb'):
        nb = json.loads(path.read_text())
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                assert not cell['outputs']
                code = ''.join(line for line in cell['source'] if not line.startswith('%pip'))
                compile(code, str(path), 'exec')
    print(f'Checked {len(runs)} runs and {count} requests.')
