# Contributing to *fMRIPost-AROMA*

*fMRIPost-AROMA* is a project of the
[*NiPreps* Community, which specifies the contributing guidelines](https://www.nipreps.org/community/).

## Lockfile updates

Development environments are locked in `pixi.lock`.
When a pull request changes `pyproject.toml` without updating `pixi.lock`,
a bot pushes the updated lockfile to the pull request branch.
That commit does not trigger CI on branches in this repository,
so push another commit or close and reopen the pull request to run the tests.
