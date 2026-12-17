# Contributing to SpecRoute

Start with the [API example](docs/API.md) for a small offline run or the [algorithm notes](docs/v3_2.md) for the routing logic. Documentation fixes, minimal reproductions and regression tests are welcome. For a new policy or backend, [open an issue](https://github.com/sved07/SpecRoute/issues) first to agree on the comparison and success criteria.

## Set up a working copy

Fork the repository, then replace YOUR_USERNAME with your GitHub handle. Use Python 3.10 or newer.

```bash
git clone https://github.com/YOUR_USERNAME/SpecRoute.git
cd SpecRoute
git switch -c fix/lookup-boundary
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. Run the remaining commands from the repository root.

## Check a change

```bash
python -m unittest discover -s tests -v
python scripts/verify.py
python examples/lookup.py
python scripts/benchmark.py --help
python -m compileall -q src scripts tests
```

The base install supports offline checks. Optional model tests may skip. The verifier audits archived evidence and decoder parity; it does not run a fresh GPU benchmark. For model or CLI changes, use a dedicated environment with a compatible PyTorch build, then run:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/benchmark.py --preset smoke
```

The smoke run downloads models and writes an archive under `outputs/`. Check the [validation protocol](benchmarks/validation/README.md) and report skips or mismatches. A bypass-only run is not a test of recovery.

## What to include

- **Bug fix:** add a failing example before changing the code. Compare generated IDs and lengths with a fresh target-only run. Include EOS and token-limit boundaries where relevant.
- **Decoder change:** edit [src/specroute](src/specroute/) first, mirror shared logic in the [notebook](notebooks/SpecRoute_V3_2.ipynb), and rerun the verifier. Test acceptance, rejection and rollback rather than relying only on aggregate agreement.
- **Performance claim:** record the commit, model pair, device, dtype, workload, repeats and software versions. Separate generation from calibration-inclusive time. Include a holdout comparison and report slowdowns as well as gains. Keep new results separate from [frozen runs](benchmarks/runs/); do not rewrite checksums to hide failures.
- **Documentation:** check relative links and run any new offline example.

## Submit a pull request

Stage only the intended files, review `git diff --cached`, commit, and push your branch with `git push -u origin HEAD`. Open a pull request against `sved07/SpecRoute:main`. Describe the problem, the change, and the commands you ran with their results. Link the issue if applicable. Do not commit credentials, private prompts, model weights, virtual environments or incidental benchmark outputs.

For setup failures see [Troubleshooting](docs/TROUBLESHOOTING.md). Only maintainers should run the [release workflow](docs/RELEASING.md).
