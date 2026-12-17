# Releasing SpecRoute

[Home](../README.md) · [Changelog](../CHANGELOG.md) · [Publishing workflow](../.github/workflows/publish.yml)

**Maintainers only.** Package versions such as 1.0.1 identify distributions. V3.2 identifies the decoding policy. A GitHub documentation change does not require another PyPI upload. The workflow is manual: publishing a GitHub release does not itself upload a package.

## 1. Confirm publishing access

For an existing package, open the project's **Publishing** settings on PyPI. Check the GitHub Trusted Publisher against this repository:

| Field | Value |
|---|---|
| PyPI project | `specroute` |
| Owner | `sved07` |
| Repository | `SpecRoute` |
| Workflow filename | `publish.yml` (not the full path) |
| Environment | `pypi` |

Check the matching GitHub environment and any required approvals. Keep `id-token: write` scoped to the publish job. This setup does not require a stored PyPI password or API token. Never point a fork at the production publisher.

## 2. Prepare a new version

1. Check the [PyPI release history](https://pypi.org/project/specroute/#history) and [GitHub tags](https://github.com/sved07/SpecRoute/tags). Choose an unused version. **Do not rerun publishing for an already uploaded version.**
2. Update `[project].version` in [pyproject.toml](../pyproject.toml), [CITATION.cff](../CITATION.cff), the changelog and current-version installation examples. Keep historical benchmark labels intact.
3. Run the [contributor checks](../CONTRIBUTING.md#check-a-change). Review the CPU checks and CLI smoke results for this change.
4. In a clean checkout with a fresh environment and no old distributions, check the build locally:

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
```

Expect a wheel and a source archive for the same version. Inspect their contents and test the wheel in a separate environment. Do not commit `dist/`. Merge the reviewed change to `main` and record the exact commit SHA.

## 3. Publish from GitHub Actions

Open [Publish to PyPI](https://github.com/sved07/SpecRoute/actions/workflows/publish.yml), choose **Run workflow**, select **main**, and run it once. This is a production upload, not a dry run. The build job checks the distributions and passes them to the publish job. Confirm that the run SHA matches the reviewed commit before approving any environment gate. Check both jobs, not just the build.

## 4. Verify the public package

In a fresh environment outside the repository, replace X.Y.Z with the new version:

```bash
python -m pip install --no-cache-dir --index-url https://pypi.org/simple "specroute==X.Y.Z"
python -m pip check
python -c "from importlib.metadata import version; from specroute import RiskPolicy, decode_budgeted; assert version('specroute') == 'X.Y.Z'; print('Import OK')"
```

Confirm the version, project links and downloadable files on PyPI. This import check is not a model benchmark.

## 5. Publish matching GitHub notes

Create tag `vX.Y.Z` at the **same commit** used by the publishing workflow. If main has advanced, select the recorded SHA instead of tagging the new tip. In [GitHub Releases](https://github.com/sved07/SpecRoute/releases), draft a release using that tag. Summarize changes, compatibility, validation, known limits and the versioned PyPI link. Publish as stable only for a stable version.

## If a job fails

- **Build:** reproduce the first build or Twine error locally. Fix it before another dispatch.
- **Publisher rejected:** compare the four GitHub identity fields above, environment approval and job permissions. Do not paste tokens into logs.
- **File already exists or upload interrupted:** inspect the public file list before retrying. Never attempt to overwrite released files. For a defective distribution, prepare a corrected version and document the affected one.
- **PyPI succeeded but GitHub notes are missing:** create the matching tag and release only. Do not run the uploader again.

Official references: [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) · [Manual GitHub workflows](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
