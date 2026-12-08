# Contributing to *fMRIPost-AROMA*

*fMRIPost-AROMA* is a project of the
[*NiPreps* Community, which specifies the contributing guidelines](https://www.nipreps.org/community/).

## Lockfile updates

Development environments are locked in `pixi.lock`.
When a pull request changes `pyproject.toml` without updating `pixi.lock`,
a bot pushes the updated lockfile to the pull request branch.
That commit does not trigger CI on branches in this repository,
so push another commit or close and reopen the pull request to run the tests.

## Integration tests

The integration tests (`src/fmripost_aroma/tests/test_cli.py`) run fMRIPost-AROMA end to end
on one run of ds000005, with fMRIPrep 23.2.2 outputs from
[GIN](https://gin.g-node.org/nipreps-data/ds000005-fmriprep).
The first run downloads about 800 MB, listed with checksums in
`src/fmripost_aroma/tests/data/ds000005_files.json`;
set `FMRIPOST_AROMA_TEST_DATA` to a directory to keep the download between runs.

```bash
pixi run -e dev test-integration                           # all three scenarios
pixi run -e dev test-integration -m ds000005_minimal_and_raw  # one of them
```

Each scenario takes about 15–20 minutes.
