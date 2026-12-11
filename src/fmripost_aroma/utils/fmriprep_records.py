"""Read what fMRIPrep recorded about a run, for :mod:`fmripost_aroma.utils.planning`.

These functions do the I/O the pure decision functions in
:mod:`~fmripost_aroma.utils.planning` leave to their caller.

.. autofunction:: find_fmriprep_configs
.. autofunction:: load_sidecars
.. autofunction:: read_confounds_columns
.. autofunction:: detect_dummy_scans
.. autofunction:: fieldmap_estimator_methods
.. autofunction:: group_sessions

"""

from __future__ import annotations

import json
import logging
import tomllib
from collections.abc import Iterable, Mapping
from functools import cache
from pathlib import Path

from fmripost_aroma.utils.planning import agreed_setting, select_fmriprep_configs

LOGGER = logging.getLogger('nipype.workflow')


def find_fmriprep_configs(
    fmriprep_dirs: Iterable[str | Path],
    entities: Mapping,
) -> dict[str, dict]:
    """Load the ``fmriprep.toml`` files of every fMRIPrep run that processed a run's data.

    fMRIPrep writes one configuration per processing group and run, in
    ``sub-<label>/log/<uuid>/`` or ``sub-<label>/ses-<group>/log/<uuid>/``. The session
    folder name may be a hash, so every configuration of the subject is read and
    filtered on its ``processing_groups``, task and BOLD filters (see
    :func:`~fmripost_aroma.utils.planning.select_fmriprep_configs`).

    Parameters
    ----------
    fmriprep_dirs
        fMRIPrep derivatives datasets.
    entities
        Entities of the run (see :func:`~fmripost_aroma.utils.collect.run_entities`).

    Returns
    -------
    configs
        Parsed configurations, keyed by file path.

    """
    subject = entities['subject']
    configs = {}
    for fmriprep_dir in fmriprep_dirs:
        subject_dir = Path(fmriprep_dir) / f'sub-{subject}'
        for path in sorted(subject_dir.glob('**/log/*/fmriprep.toml')):
            if not path.is_file():
                # e.g., a DataLad dataset whose file content was not retrieved
                LOGGER.warning(f'Skipping unreadable fMRIPrep configuration: {path}')
                continue

            with path.open('rb') as fobj:
                configs[str(path)] = tomllib.load(fobj)

    return select_fmriprep_configs(
        configs,
        subject,
        entities.get('session'),
        entities=entities,
    )


def load_sidecars(paths: Iterable[str | Path]) -> dict[str, dict]:
    """Load JSON sidecars, keyed by file path."""
    return {str(path): json.loads(Path(path).read_text()) for path in paths}


def read_confounds_columns(confounds_file: str | Path | None) -> list[str] | None:
    """Return the column names of a confounds TSV file, or ``None`` without one."""
    if not confounds_file:
        return None

    with Path(confounds_file).open() as fobj:
        return fobj.readline().rstrip('\r\n').split('\t')


def detect_dummy_scans(bold_file: str | Path) -> int:
    """Detect non-steady-state volumes as fMRIPrep's fit workflow does.

    Mirrors ``init_raw_boldref_wf`` (``fmriprep/workflows/bold/reference.py``), which
    runs niworkflows' ``NonsteadyStatesDetector`` on the raw BOLD series, and
    ``pass_dummy_scans`` without a user-set count.

    Detection reads the whole series, so its result is cached per file.
    """
    return _detect_dummy_scans(str(Path(bold_file).absolute()))


@cache
def _detect_dummy_scans(bold_file: str) -> int:
    from niworkflows.interfaces.bold import NonsteadyStatesDetector
    from niworkflows.utils.misc import pass_dummy_scans

    result = NonsteadyStatesDetector(in_file=bold_file).run()
    return int(pass_dummy_scans(result.outputs.n_dummy, None))


def fieldmap_estimator_methods(
    layout,
    bold_file: str | Path,
    subject: str,
    session: str | None,
    fmriprep_configs: Mapping[str, Mapping],
    fmap_id: str,
    raw_sources: Iterable[str],
) -> dict[str, object]:
    """Find the method of the fieldmap estimator fMRIPrep applied to a run.

    Calls fMRIPrep's ``map_fieldmap_estimation`` (``fmriprep/workflows/base.py``) on the
    raw dataset with the settings of fMRIPrep's configurations (``--ignore fieldmaps``,
    ``--use-syn-sdc``, ``--force syn-sdc``, the ``fmap`` BIDS filters) and the sessions
    of the run's processing group.

    The estimator is matched to the fieldmap derivative by its raw sources, not by
    identifier: sdcflows numbers automatic identifiers (``auto00000``, ...) in the order
    fMRIPrep found estimators across everything it processed in one call, which cannot
    be reproduced run by run. The derivative's ``RawSources`` omit anatomical images, so
    they must be a subset of the estimator's sources.

    Parameters
    ----------
    fmap_id
        Identifier of the fieldmap derivative applied to the run.
    raw_sources
        ``RawSources`` of the fieldmap derivative.

    Returns
    -------
    methods
        ``{fmap_id: method}`` (an sdcflows ``EstimatorType``) if exactly one estimator
        matches, else an empty dictionary.

    Raises
    ------
    ValueError
        If several estimators match.

    """
    from fmriprep.workflows.base import map_fieldmap_estimation
    from sdcflows.fieldmaps import clear_registry

    def _names(value):
        return sorted(value) if isinstance(value, list | tuple | set) else value

    ignore = agreed_setting(fmriprep_configs, 'workflow', 'ignore', [], normalize=_names) or []
    force = agreed_setting(fmriprep_configs, 'workflow', 'force', [], normalize=_names) or []
    filters = agreed_setting(fmriprep_configs, 'execution', 'bids_filters', {}) or {}

    # Identifiers and sources are registered globally; start from a clean registry
    clear_registry()
    estimators, _ = map_fieldmap_estimation(
        layout=layout,
        subject_id=subject,
        session_id=group_sessions(fmriprep_configs, subject, session),
        bold_data=[[str(bold_file)]],
        ignore_fieldmaps='fieldmaps' in ignore,
        use_syn=agreed_setting(fmriprep_configs, 'workflow', 'use_syn_sdc', False) or False,
        force_syn='syn-sdc' in force,
        filters=_unserialize_queries(filters.get('fmap')),
    )
    clear_registry()

    sources = {Path(source).name for source in raw_sources}
    matches = [
        estimator
        for estimator in estimators
        if sources and sources <= {Path(path).name for path in estimator.paths()}
    ]
    if len(matches) > 1:
        raise ValueError(
            f'The raw sources of fieldmap {fmap_id} match several estimators: '
            f'{", ".join(estimator.bids_id for estimator in matches)}. '
            'Use --force fmap-jacobian or --ignore fmap-jacobian.'
        )

    return {fmap_id: matches[0].method} if matches else {}


def _unserialize_queries(filters: Mapping | None) -> dict | None:
    """Restore the PyBIDS ``Query`` values fMRIPrep wrote to ``fmriprep.toml`` as strings.

    fMRIPrep does the same when it loads its configuration, before it passes the filters
    to sdcflows; without it, ``'<Query.NONE: 1>'`` would be matched as a label.
    """
    from fmripost_aroma.config import _unserialize_query

    if filters is None:
        return None

    return {entity: _unserialize_query(value) for entity, value in filters.items()}


def group_sessions(
    fmriprep_configs: Mapping[str, Mapping],
    subject: str,
    session: str | None,
) -> str | list[str] | None:
    """Return the sessions of the processing group fMRIPrep processed a run in.

    Without a session, or when no configuration lists one, the run's session is
    returned as is (``None`` for all sessions).

    Examples
    --------
    >>> configs = {'a': {'execution': {'processing_groups': ['sub-01_ses-a,b', 'sub-02']}}}
    >>> group_sessions(configs, '01', 'b')
    ['a', 'b']
    >>> group_sessions(configs, '02', None) is None
    True
    >>> group_sessions({}, '01', 'b')
    'b'

    """
    if session is None:
        return None

    groups = set()
    for config in fmriprep_configs.values():
        for group in config.get('execution', {}).get('processing_groups') or []:
            group_subject, _, labels = group.removeprefix('sub-').partition('_ses-')
            if group_subject == subject and session in labels.split(','):
                groups.add(tuple(labels.split(',')))

    if len(groups) == 1:
        return list(groups.pop())

    return session
