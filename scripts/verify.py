"""Offline audit of SpecRoute's V3.2 notebook exports. No ML dependencies."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks"
MODES = ("hf_greedy", "greedy", "hf_dynamic", "hf_lookup", "v31_checkpoint",
         "v31_guard", "v32_model", "v32_hybrid")


def check(value, label):
    if not value:
        raise ValueError(label)


def parity():
    nb = json.loads((ROOT / "notebooks/SpecRoute_V3_2.ipynb").read_text())
    definitions = set()
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            check(not cell["outputs"], "Clear notebook output before committing")
            tree = ast.parse("".join(cell["source"]))
            definitions.update(ast.dump(node) for node in tree.body)
    for module in ("decoder", "checkpoint", "budgeted"):
        source = (ROOT / f"src/specroute/{module}.py").read_text()
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Assign)):
                check(ast.dump(node) in definitions, f"Notebook drift: {module}:{node.lineno}")


def audit(path):
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None, "CRC failure")
        raw = json.loads(z.read("raw.json"))
        reports = {r["method"]: r for r in csv.DictReader(io.StringIO(z.read("summary.csv").decode()))}
        trials = json.loads(z.read("budget_trials.json"))
    rows = raw["rows"]
    limit = raw["args"]["tokens"]
    keys = {(p, i) for p in range(len(raw["prompts"])) for i in range(raw["args"]["repeats"])}
    index = {(r["mode"], r["prompt"], r["repeat"]): r for r in rows}
    check(set(reports) == set(MODES) and len(index) == len(rows) == len(keys)*len(MODES), "request grid")
    for m in MODES:
        stats = Counter()
        durations, rates = [], []
        for p, i in sorted(keys):
            row = index[m, p, i]
            ref = index["hf_greedy", p, i]["ids"]
            ids, seconds = row["ids"], row["seconds"]
            check(math.isfinite(seconds) and seconds > 0, "invalid timing")
            durations.append(seconds)
            rates.append(len(ids)/seconds)
            check(math.isclose(rates[-1], row["tokens_s"]), "throughput")
            check((ids == ref) == row["match"], "sequence comparison")
            stats["matches"] += ids == ref
            stats["over_limit"] += len(ids) > limit
            stats["length_only"] += len(ids) > limit and ids[:limit] == ref
            drafted = any(t["proposed"] for t in row["trace"])
            recovered = sum("restart_ms" in t for t in row["trace"])
            stats["draft_requests"] += drafted
            stats["restarts"] += recovered
            stats["completed_trials"] += drafted and not recovered
        report = reports[m]
        setup = (raw["v3_setup_s"] if m.startswith("v3") else 0) + (raw["extra_setup_s"] if m.startswith("v32") else 0)
        total = sum(durations) + setup
        expected = dict(requests=len(keys), matches=stats["matches"], exact_pct=100*stats["matches"]/len(keys),
                        median_tok_s=statistics.median(rates), generation_s=sum(durations), setup_s=setup,
                        total_s=total, p95_ms=1000*statistics.quantiles(durations,n=100,method="inclusive")[94])
        if not m.startswith("hf_"):
            expected.update({k: stats[k] for k in ("draft_requests","completed_trials","restarts")})
        for k, v in expected.items():
            check(math.isclose(float(report[k]), v, abs_tol=1e-8), f"{path.name}: {m}/{k}")
        if m.startswith("v32"):
            events = [t for t in trials if t["method"] == m]
            check(len(events)==stats["draft_requests"] and sum(t["completed"] for t in events)==stats["completed_trials"], "trial accounting")
        yield dict(archive=path.name, method=m, **{k:round(v,6) for k,v in expected.items()},
                   over_limit=stats["over_limit"], length_only=stats["length_only"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild the index and hashes after reviewing input changes")
    args = parser.parse_args()
    parity()
    paths = sorted((BASE/"runs").glob("*.zip"))
    check(len(paths)==13, "Expected 13 frozen V3.2 exports")
    records = [r for path in paths for r in audit(path)]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    hashes = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  runs/{p.name}\n" for p in paths)
    for name, data in (("results.csv",stream.getvalue()), ("SHA256SUMS",hashes)):
        path = BASE/name
        if args.write:
            path.write_bytes(data.encode())
        else:
            check(path.read_text()==data, f"Unexpected change in {name}")
    print(f"Verified {len(paths)} archives, {sum(r['requests'] for r in records)} requests and notebook decoder parity.")
    for m in MODES:
        subset = [r for r in records if r["method"]==m]
        print(m, sum(r["matches"] for r in subset), "/", sum(r["requests"] for r in subset))


if __name__ == "__main__":
    main()
