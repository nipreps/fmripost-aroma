"""Decide, per run, how to obtain each output space and how fMRIPrep processed the run.

Every function here is pure: it takes already-collected derivatives and parsed
metadata, and does no I/O. Finding and loading the inputs is the caller's job.

.. autofunction:: plan_run
.. autofunction:: get_output_spaces
.. autofunction:: select_fmriprep_configs
.. autofunction:: newest_fmriprep_configs
.. autofunction:: resolve_stc
.. autofunction:: resolve_dummy_scans
.. autofunction:: resolve_jacobian
.. autofunction:: agreed_setting
.. autofunction:: missing_for_motion
.. autofunction:: is_native_resolution
.. autofunction:: output_entities
.. autoclass:: RunPlan
.. autoclass:: SpacePlan

"""

from __future__ import annotations

import dataclasses
import logging
import math
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Literal

from fmripost_aroma.utils import processing
from fmripost_aroma.utils.collect import (
    RUN_ENTITIES,
    RunInputs,
    canonical_reference,
    reference_key,
    template_key,
)

LOGGER = logging.getLogger('nipype.workflow')

#: Overrides for decisions normally read from fMRIPrep's records
Override = Literal['auto', 'on', 'off']


def override_from(name: str, *, force=None, ignore=None) -> Override:
    """Turn ``--force``/``--ignore`` selections into an override of ``name``.

    Examples
    --------
    >>> override_from('slicetiming', force=['resample', 'slicetiming'])
    'on'
    >>> override_from('fmap-jacobian', ignore=['fmap-jacobian'])
    'off'
    >>> override_from('slicetiming', force=['fmap-jacobian'], ignore=None)
    'auto'

    """
    forced = name in (force or ())
    ignored = name in (ignore or ())
    if forced and ignored:
        raise ValueError(f'Cannot both force and ignore {name!r}.')

    if forced:
        return 'on'

    return 'off' if ignored else 'auto'


#: Nonstandard spaces whose target grid is the anatomical reference
ANAT_SPACES = ('T1w', 'anat')
#: Nonstandard spaces whose target grid is the run's coregistration BOLD reference
FUNC_SPACES = ('func', 'run', 'bold', 'boldref')

_NSS_COLUMN = re.compile(r'non_steady_state_outlier\d+')


@dataclasses.dataclass(frozen=True)
class SpacePlan:
    """How to obtain the BOLD series and brain mask of one run in one output space."""

    #: Space name, e.g. ``MNI152NLin6Asym`` or ``T1w``
    space: str
    #: Space specification, e.g. ``{'res': '2'}``
    spec: dict
    #: ``'collect'`` fMRIPrep's outputs, or ``'generate'`` them from the raw BOLD
    action: Literal['collect', 'generate']
    #: ``'template'``, ``'anat'`` or ``'func'``; decides the transform chain and target grid
    kind: Literal['template', 'anat', 'func']
    #: Planned only because the pipeline needs it (see :mod:`~.processing`);
    #: not written as an output
    internal: bool = False
    #: Collected preprocessed BOLD (``action == 'collect'``)
    bold: str | None = None
    #: Collected brain mask (``action == 'collect'``)
    mask: str | None = None
    #: Anatomical-to-template transform (``action == 'generate'``, template spaces)
    anat2std: str | None = None

    @property
    def key(self) -> str:
        """The reference key of the space (see :func:`~.collect.reference_key`)."""
        return reference_key(self.space, self.spec)

    @property
    def entities(self) -> dict:
        """BIDS entities of the space's outputs (see :func:`output_entities`)."""
        return output_entities(self.space, self.spec)


def output_entities(space: str, spec: Mapping | None = None) -> dict:
    """Return the BIDS entities of an output space's files, named as fMRIPrep names them.

    Examples
    --------
    >>> output_entities('MNI152NLin6Asym', {'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2'}
    >>> output_entities('MNI152NLin2009cAsym', {'res': 'native'})
    {'space': 'MNI152NLin2009cAsym'}
    >>> output_entities('MNIPediatricAsym', {'cohort': '1'})
    {'space': 'MNIPediatricAsym', 'cohort': '1'}
    >>> output_entities('anat')
    {'space': 'T1w'}
    >>> output_entities('run')
    {}

    """
    spec = dict(spec or {})
    kind = space_kind(space, spec)
    if kind == 'func':
        return {}

    if kind == 'anat':
        return {'space': 'T1w'}

    entities = {'space': space}
    if 'cohort' in spec:
        entities['cohort'] = str(spec['cohort'])

    if not is_native_resolution(spec):
        entities['res'] = str(spec['res'])

    return entities


@dataclasses.dataclass(frozen=True)
class RunPlan:
    """The plan of every output space of one run."""

    #: One entry per space, the processing space included
    spaces: tuple[SpacePlan, ...]

    @property
    def processing(self) -> SpacePlan:
        """The plan of the space the pipeline runs in (:data:`~.processing.PROCESSING_SPACE`)."""
        key = reference_key(*canonical_reference(*processing.PROCESSING_SPACE))
        return next(plan for plan in self.spaces if plan.key == key)

    @property
    def outputs(self) -> tuple[SpacePlan, ...]:
        """Plans of the spaces the user requested."""
        return tuple(plan for plan in self.spaces if not plan.internal)

    @property
    def generated(self) -> tuple[SpacePlan, ...]:
        """Plans of the spaces generated from the raw BOLD series."""
        return tuple(plan for plan in self.spaces if plan.action == 'generate')

    @property
    def needs_raw(self) -> bool:
        """Whether the raw BOLD series and its metadata are needed."""
        return bool(self.generated)


def space_kind(space: str, spec: dict | None = None) -> Literal['template', 'anat', 'func']:
    """Classify an output space by the transform chain it needs.

    Examples
    --------
    >>> space_kind('MNI152NLin6Asym')
    'template'
    >>> space_kind('T1w')
    'anat'
    >>> space_kind('func')
    'func'
    >>> space_kind('MNIPediatricAsym', {'cohort': '1'})
    'template'

    """
    if space in ANAT_SPACES:
        return 'anat'

    if space in FUNC_SPACES:
        return 'func'

    from niworkflows.utils.spaces import Reference

    # Templates with cohorts only validate with their cohort, so pass the spec
    if Reference(space, dict(spec or {})).standard:
        return 'template'

    raise ValueError(
        f'Output space "{space}" is not supported. '
        f'Use a TemplateFlow template, {", ".join(ANAT_SPACES + FUNC_SPACES)}.'
    )


def get_output_spaces(spaces) -> list[tuple[str, dict]]:
    """Return the output spaces the user requested, as ``(space, spec)`` pairs.

    Only volumetric spaces are supported. Aliases whose outputs would have the same file
    names (``T1w`` and ``anat``, ``func`` and ``run``, a template without a resolution
    and with ``res-native``) are requested once, as first given.

    Parameters
    ----------
    spaces : :obj:`~niworkflows.utils.spaces.SpatialReferences`
        The spatial references of the configuration, checkpointed after parsing the
        user's ``--output-spaces``.

    """
    references = spaces.cached.references if spaces.is_cached() else spaces.references
    surfaces = [str(ref) for ref in references if ref.dim != 3]
    if surfaces:
        raise ValueError(
            f'Surface and CIFTI output spaces are not supported: {", ".join(surfaces)}. '
            "Use --cifti-output for fMRIPrep's CIFTI dense time series."
        )

    requested = {}
    for ref in references:
        entities = tuple(sorted(output_entities(ref.space, ref.spec).items()))
        if entities in requested:
            LOGGER.warning(
                f'Output space {ref} writes the same files as {requested[entities]}; '
                'it is requested once.'
            )
            continue

        requested[entities] = ref

    return [(ref.space, dict(ref.spec)) for ref in requested.values()]


def plan_run(
    run_inputs: RunInputs,
    spaces: Iterable[tuple[str, dict]],
    *,
    has_raw_bold: bool,
    multi_echo: bool = False,
    force_resample: bool = False,
) -> RunPlan:
    """Decide, for each output space, whether to collect or generate the run's BOLD series.

    A space is *collected* when fMRIPrep wrote its preprocessed BOLD series and brain
    mask. Otherwise, or for every space when ``force_resample`` is set, it is
    *generated* from the raw BOLD series. That needs the head-motion transforms, the
    boldref-space brain mask, the fieldmap coefficients when a fieldmap applies to the
    run (with its boldref-to-fieldmap transform), and depending on the kind of space:

    - template: the coregistration chain and the anatomical-to-template transform, and
      the run's coregistration BOLD reference without a resolution;
    - ``T1w``/``anat``: the coregistration chain, the anatomical reference image and
      its brain mask, and the run's coregistration BOLD reference;
    - ``func``/``boldref``: the run's coregistration BOLD reference.

    The processing space (:data:`~.processing.PROCESSING_SPACE`) and the required
    references (:data:`~.processing.REQUIRED_REFERENCES`) are always planned, and marked
    internal unless requested. Every ``func``-kind space (``func``, ``run``, ``bold``,
    ``boldref``) is planned as ``func``, since they share the target grid and output
    file names.

    Parameters
    ----------
    run_inputs
        The run's collected derivatives.
    spaces
        Requested output spaces, as ``(space, spec)`` pairs.
    has_raw_bold
        Whether the raw BOLD series is available.
    multi_echo
        Whether the run is multi-echo. Its spaces cannot be generated, because
        fMRIPost-AROMA does not combine echoes: they must be collected from fMRIPrep's
        optimally combined outputs.
    force_resample
        Generate every space, even those fMRIPrep wrote.

    Raises
    ------
    ValueError
        If any space can be neither collected nor generated. The message lists every
        such space and what it misses.

    """
    requested = {}
    for space, spec in spaces:
        space, spec = canonical_reference(space, spec)
        requested.setdefault(reference_key(space, spec), (space, spec))

    internal = set()
    for space, spec in (processing.PROCESSING_SPACE, *processing.REQUIRED_REFERENCES):
        space, spec = canonical_reference(space, spec)
        key = reference_key(space, spec)
        if key not in requested:
            requested[key] = (space, spec)
            internal.add(key)

    plans = []
    failures = []
    for key, (space, spec) in requested.items():
        kind = space_kind(space, spec)
        is_internal = key in internal
        collected = run_inputs.preproc.get(key, {})
        if not force_resample and collected.get('bold') and collected.get('mask'):
            plans.append(
                SpacePlan(
                    space=space,
                    spec=spec,
                    action='collect',
                    kind=kind,
                    internal=is_internal,
                    bold=collected['bold'],
                    mask=collected['mask'],
                )
            )
            continue

        missing = _missing_for_generation(
            run_inputs,
            space,
            spec,
            kind,
            has_raw_bold,
            multi_echo,
        )
        if missing:
            failures.append((key, missing))
            continue

        plans.append(
            SpacePlan(
                space=space,
                spec=spec,
                action='generate',
                kind=kind,
                internal=is_internal,
                anat2std=(
                    run_inputs.anat2std[template_key(space, spec)] if kind == 'template' else None
                ),
            )
        )

    if failures:
        reason = (
            'resampling was forced'
            if force_resample
            else 'fMRIPrep did not write their preprocessed BOLD series and brain mask'
        )
        details = '\n'.join(f'- {key}: missing {", ".join(missing)}' for key, missing in failures)
        raise ValueError(
            f'Cannot generate these output spaces for {run_inputs.bold_file} '
            f'({reason}):\n{details}'
        )

    return RunPlan(spaces=tuple(plans))


def _missing_for_generation(
    run_inputs: RunInputs,
    space: str,
    spec: dict,
    kind: str,
    has_raw_bold: bool,
    multi_echo: bool = False,
) -> list[str]:
    required = [
        ('raw BOLD series', has_raw_bold),
        (
            "single-echo raw BOLD series (multi-echo runs need fMRIPrep's combined outputs)",
            not multi_echo,
        ),
        ('head-motion transforms', run_inputs.hmc),
        ('boldref-space brain mask', run_inputs.bold_mask),
    ]
    if run_inputs.fmap_id:
        required += [
            (
                f'coefficients of fieldmap {run_inputs.fmap_id}',
                run_inputs.fieldmap.get('coeffs'),
            ),
            (f'boldref-to-fieldmap {run_inputs.fmap_id} transform', run_inputs.run2fmap),
        ]

    if kind == 'template':
        required += [
            ('coregistration transforms', run_inputs.coreg_chain),
            (
                f'anatomical-to-{template_key(space, spec)} transform',
                run_inputs.anat2std.get(template_key(space, spec)),
            ),
        ]
    elif kind == 'anat':
        reference = run_inputs.anat.get('t1w_preproc')
        if space == 'anat':
            reference = reference or run_inputs.anat.get('t2w_preproc')

        required += [
            ('coregistration transforms', run_inputs.coreg_chain),
            ('preprocessed anatomical reference', reference),
            ('anatomical brain mask', run_inputs.anat.get('mask')),
        ]

    # The run's BOLD reference is the target grid of func spaces, and gives the
    # resolution of native-resolution spaces
    if kind != 'template' or is_native_resolution(spec):
        required.append(('coregistration BOLD reference', run_inputs.boldrefs.get('run')))

    return [name for name, value in required if not value]


def missing_for_motion(run_inputs: RunInputs) -> list[str]:
    """List what is missing to rebuild a run's motion confounds, when fMRIPrep wrote none.

    With fMRIPrep's confounds, nothing is needed. Without them, the motion parameters
    are rebuilt from the head-motion transforms and the head-motion reference.

    Examples
    --------
    >>> missing_for_motion(RunInputs(bold_file='bold.nii.gz', entities={}, confounds='c.tsv'))
    []
    >>> missing_for_motion(RunInputs(bold_file='bold.nii.gz', entities={}, hmc='hmc.txt'))
    ['head-motion BOLD reference']

    """
    if run_inputs.confounds:
        return []

    required = [
        ('head-motion transforms', run_inputs.hmc),
        ('head-motion BOLD reference', run_inputs.boldrefs.get('hmc')),
    ]
    return [name for name, value in required if not value]


def is_native_resolution(spec: Mapping) -> bool:
    """Whether a template space is sampled at the resolution of the BOLD series.

    Examples
    --------
    >>> is_native_resolution({})
    True
    >>> is_native_resolution({'res': 'native'})
    True
    >>> is_native_resolution({'res': '2'})
    False

    """
    return str(spec.get('res', 'native')) == 'native'


def select_fmriprep_configs(
    configs: Mapping[str, Mapping],
    subject: str,
    session: str | None,
    *,
    entities: Mapping | None = None,
) -> dict[str, Mapping]:
    """Keep the fMRIPrep run configurations that processed a subject and session.

    fMRIPrep writes one ``fmriprep.toml`` per processing group and run, whose
    ``execution.processing_groups`` serializes every group of that run as
    ``sub-<label>`` or ``sub-<label>_ses-<label>[,<label>...]``. A configuration
    matches if a group has this subject and either this session or no session list.
    Configurations without ``processing_groups`` (older fMRIPrep) match on
    ``execution.participant_label`` and ``execution.session_label`` instead.

    Configurations of runs that processed no BOLD data (``workflow.anat_only`` or
    ``execution.boilerplate_only``) are dropped: their functional settings, such as
    ``workflow.dummy_scans``, were never applied. Of the configurations left, only those
    of the newest fMRIPrep run are kept (see :func:`newest_fmriprep_configs`).

    With ``entities``, configurations whose ``execution.task_id`` or BOLD
    ``execution.bids_filters`` exclude the run are dropped too (``task_id`` replaces the
    filters' ``task``, as in fMRIPrep); serialized PyBIDS
    ``Query`` values are evaluated against the run's entities. Filters on entities that
    do not identify a run are ignored. A configuration whose filters cannot be evaluated
    (e.g., a regular expression) may have processed the run, so it is not dropped, but
    it never replaces a configuration that did: it is kept alongside the newest such
    configuration unless it is older than it, and settings that then disagree raise
    an error (see :func:`agreed_setting`) instead of being guessed.

    Parameters
    ----------
    configs
        Parsed configurations, keyed by a label (e.g., the file path) for messages.
    subject
        Subject label, without ``sub-``.
    session
        Session label of the run, without ``ses-``, or ``None``.
    entities
        Entities of the run (see :func:`~fmripost_aroma.utils.collect.run_entities`).

    Examples
    --------
    >>> configs = {
    ...     'a': {'execution': {'processing_groups': ['sub-01_ses-pre,post', 'sub-02']}},
    ...     'b': {'execution': {'processing_groups': ['sub-01_ses-post']}},
    ... }
    >>> sorted(select_fmriprep_configs(configs, '01', 'pre'))
    ['a']
    >>> sorted(select_fmriprep_configs(configs, '01', 'post'))
    ['a', 'b']
    >>> sorted(select_fmriprep_configs(configs, '02', None))
    ['a']
    >>> configs = {
    ...     'rest': {'execution': {'processing_groups': ['sub-01'], 'task_id': 'rest'}},
    ...     'run1': {
    ...         'execution': {
    ...             'processing_groups': ['sub-01'],
    ...             'bids_filters': {'bold': {'run': ['01']}},
    ...         },
    ...     },
    ... }
    >>> sorted(select_fmriprep_configs(configs, '01', None, entities={'task': 'rest', 'run': 1}))
    ['rest', 'run1']
    >>> sorted(select_fmriprep_configs(configs, '01', None, entities={'task': 'nback', 'run': 1}))
    ['run1']
    >>> sorted(select_fmriprep_configs(configs, '01', None, entities={'task': 'rest', 'run': 2}))
    ['rest']
    >>> execution = {'processing_groups': ['sub-01']}
    >>> configs = {
    ...     'anat': {'execution': execution, 'workflow': {'anat_only': True}},
    ...     'func': {'execution': execution, 'workflow': {'anat_only': False}},
    ... }
    >>> sorted(select_fmriprep_configs(configs, '01', None))
    ['func']

    """
    selected = {
        label: config
        for label, config in configs.items()
        if _config_processed_bold(config) and _config_matches(config, subject, session)
    }
    if entities is None:
        return newest_fmriprep_configs(selected)

    coverage = {label: _config_covers_run(config, entities) for label, config in selected.items()}
    covering = {label: selected[label] for label, covers in coverage.items() if covers}
    kept = newest_fmriprep_configs(covering)
    uncertain = [label for label, covers in coverage.items() if covers is None]
    if not uncertain:
        return kept

    # A configuration whose filters cannot be evaluated may or may not have processed
    # the run. It cannot replace configurations that did, so it is only kept alongside
    # them, and only if it is not older than them (the newer run overwrote its outputs).
    # Settings that then disagree raise in agreed_setting rather than being guessed.
    kept_starts = [_run_start(label, config) for label, config in kept.items()]
    newest = None if not kept or None in kept_starts else max(kept_starts)
    for label in uncertain:
        start = _run_start(label, selected[label])
        if newest is None or start is None or start >= newest:
            kept[label] = selected[label]

    return kept


def _config_processed_bold(config: Mapping) -> bool:
    """Whether the fMRIPrep run of a configuration may have processed BOLD data."""
    if config.get('workflow', {}).get('anat_only'):
        return False

    return not config.get('execution', {}).get('boilerplate_only')


_RUN_UUID_TIME = re.compile(r'(\d{8}-\d{6})_')


def _run_start(label: str, config: Mapping) -> str | None:
    """Return the start time (``YYYYMMDD-HHMMSS``) of the fMRIPrep run of a configuration.

    Read from ``execution.run_uuid``, or else from the name of the ``log/<run_uuid>``
    folder the configuration is in.
    """
    candidates = (
        str(config.get('execution', {}).get('run_uuid') or ''),
        PurePosixPath(label.replace('\\', '/')).parent.name,
    )
    for candidate in candidates:
        if match := _RUN_UUID_TIME.match(candidate):
            return match.group(1)

    return None


def newest_fmriprep_configs(configs: Mapping[str, Mapping]) -> dict[str, Mapping]:
    """Keep the configurations of the newest fMRIPrep run, when fMRIPrep re-ran a run.

    A re-run overwrites the outputs of earlier runs, so the newest configuration
    describes the outputs on disk. Runs are ordered by the start time fMRIPrep puts in
    ``execution.run_uuid`` (``YYYYMMDD-HHMMSS_<uuid>``, also the name of the ``log``
    folder). If any configuration has no such time, all are kept.

    A warning lists older configurations whose ``workflow`` settings differ from the
    newest one, because they are ignored.

    Examples
    --------
    >>> configs = {
    ...     'old': {'execution': {'run_uuid': '20250101-120000_a'}, 'workflow': {'x': 1}},
    ...     'new': {'execution': {'run_uuid': '20260101-120000_b'}, 'workflow': {'x': 1}},
    ... }
    >>> sorted(newest_fmriprep_configs(configs))
    ['new']
    >>> sorted(newest_fmriprep_configs({**configs, 'unknown': {}}))
    ['new', 'old', 'unknown']

    """
    starts = {label: _run_start(label, config) for label, config in configs.items()}
    if len(configs) < 2 or None in starts.values():
        return dict(configs)

    newest = max(starts.values())
    kept = {label: config for label, config in configs.items() if starts[label] == newest}
    workflows = [config.get('workflow', {}) for config in kept.values()]
    differing = [
        label
        for label, config in configs.items()
        if label not in kept and config.get('workflow', {}) not in workflows
    ]
    if differing:
        warnings.warn(
            'fMRIPrep processed this run more than once with different settings. Using the '
            f'newest configuration ({", ".join(kept)}) and ignoring older ones: '
            f'{", ".join(differing)}.',
            stacklevel=2,
        )

    return kept


def _config_covers_run(config: Mapping, entities: Mapping) -> bool | None:
    """Whether fMRIPrep's run filters selected the run with ``entities``.

    Labels are compared with the run's entities, as numbers for ``run`` only (PyBIDS
    stores the other entities as strings). PyBIDS queries, which fMRIPrep writes to
    ``fmriprep.toml`` as their ``repr`` (``'<Query.NONE: 1>'``; ``Query.ANY`` is an
    alias of ``Query.REQUIRED``), are evaluated: ``NONE`` selects runs without the
    entity, ``REQUIRED`` runs with it, and ``OPTIONAL`` every run. A list selects a run
    if any of its values does. As in niworkflows' ``collect_data``, ``execution.task_id``
    (``--task-id``) replaces the ``task`` of the BOLD filters.

    Returns
    -------
    covers
        ``True`` if the filters selected the run, ``False`` if they did not, and ``None``
        if that cannot be told because a filter that would decide it has a value that
        cannot be evaluated (e.g., a regular expression or an unknown query).
        Unevaluable values never exclude a run: :func:`select_fmriprep_configs` keeps
        such configurations, without letting them replace one that covered the run.
    """
    execution = config.get('execution', {})
    task_id = execution.get('task_id')
    if task_id and not _same_label(task_id, entities.get('task')):
        return False

    covers = True
    bold_filters = (execution.get('bids_filters') or {}).get('bold') or {}
    for entity, value in bold_filters.items():
        if entity not in RUN_ENTITIES or entity == 'subject':
            continue

        if entity == 'task' and task_id:
            continue

        values = value if isinstance(value, list) else [value]
        matches = [_filter_matches(val, entities.get(entity), entity) for val in values]
        if True in matches:
            continue

        if None in matches:
            covers = None
            continue

        return False

    return covers


#: A serialized PyBIDS query: its ``repr`` (``<Query.NONE: 1>``) or ``str`` (``Query.NONE``)
_QUERY = re.compile(r'<Query\.([A-Z_]+): -?\d+>|Query\.([A-Z_]+)')


def _filter_matches(filter_value, label, entity: str) -> bool | None:
    """Whether one BIDS filter value selects the ``entity`` label (``None`` if absent).

    Returns ``None`` if the value cannot be evaluated.
    """
    if isinstance(filter_value, bool) or not isinstance(filter_value, str | int):
        return None

    match = _QUERY.fullmatch(filter_value) if isinstance(filter_value, str) else None
    if not match:
        return _same_label(filter_value, label, numeric=entity == 'run')

    query = match.group(1) or match.group(2)
    if query == 'NONE':
        return label is None

    if query in ('REQUIRED', 'ANY'):
        return label is not None

    if query == 'OPTIONAL':
        return True

    return None


def _same_label(filter_value, label, numeric: bool = False) -> bool:
    """Compare a filter value with an entity label, with ``numeric`` as numbers if both are."""
    if label is None:
        return False

    if numeric and str(filter_value).isdigit() and str(label).isdigit():
        return int(filter_value) == int(label)

    return str(filter_value) == str(label)


def _config_matches(config: Mapping, subject: str, session: str | None) -> bool:
    execution = config.get('execution', {})
    groups = execution.get('processing_groups')
    if groups is None:
        subjects = [label.removeprefix('sub-') for label in execution.get('participant_label', [])]
        sessions = execution.get('session_label')
        return subject in subjects and (not sessions or session in sessions)

    for group in groups:
        group_subject, _, group_sessions = group.removeprefix('sub-').partition('_ses-')
        if group_subject != subject:
            continue

        if not group_sessions or session in group_sessions.split(','):
            return True

    return False


def agreed_setting(
    configs: Mapping[str, Mapping],
    section: str,
    key: str,
    default=None,
    normalize: Callable | None = None,
):
    """Return a setting all configurations agree on, or raise if they differ.

    Missing settings take ``default``. With no configuration, return ``default``.

    Examples
    --------
    >>> agreed_setting({'a': {'workflow': {'x': 1}}, 'b': {'workflow': {'x': 1}}}, 'workflow', 'x')
    1
    >>> agreed_setting({}, 'workflow', 'x', 0)
    0

    """
    values = {
        label: config.get(section, {}).get(key, default) for label, config in configs.items()
    }
    if normalize is not None:
        values = {label: normalize(value) for label, value in values.items()}

    distinct = []
    for value in values.values():
        if value not in distinct:
            distinct.append(value)

    if len(distinct) > 1:
        listing = '\n'.join(f'- {label}: {value!r}' for label, value in values.items())
        raise ValueError(
            f'The fMRIPrep configurations of this run disagree on {section}.{key}:\n{listing}'
        )

    return distinct[0] if distinct else default


def _as_names(value) -> tuple[str, ...]:
    """Normalize an ``ignore``/``force`` setting to sorted names."""
    if value is None:
        return ()

    if isinstance(value, str):
        return (value,)

    return tuple(sorted(set(value)))


@dataclasses.dataclass(frozen=True)
class StcDecision:
    """Whether and how fMRIPrep slice-timing corrected a run."""

    #: Whether slice-timing correction was (or is to be) applied
    apply: bool
    #: Reference time of the correction, in seconds (``StartTime`` of the outputs)
    tzero: float | None
    #: Slice onsets to pass to 3dTshift, when applied
    slice_timing: tuple[float, ...] | None
    #: ``'sidecars'``, ``'fmriprep.toml'``, ``'fmriprep defaults'``, ``'force'``
    #: or ``'ignore'``
    source: str


def compute_tzero(slice_timing: Sequence[float], slice_time_ref: float) -> float:
    """Return the reference time fMRIPrep slice-timing corrects to.

    Mirrors ``fmriprep/workflows/bold/stc.py`` (``init_bold_stc_wf``), including its use
    of :func:`numpy.round`, which can differ from Python's :func:`round` at ties.

    Examples
    --------
    >>> compute_tzero([0.0, 0.5, 0.25, 0.75], 0.5)
    0.375
    >>> compute_tzero([0.0, 1.0, 2.0], 0.0)
    0.0
    >>> compute_tzero([0.0, 5.351], 0.5)  # Python's round gives 2.675
    2.676

    """
    import numpy as np

    first, last = min(slice_timing), max(slice_timing)
    return float(np.round(first + slice_time_ref * (last - first), 3))


def resolve_stc(
    raw_metadata: Mapping,
    *,
    preproc_sidecars: Mapping[str, Mapping] | None = None,
    fmriprep_configs: Mapping[str, Mapping] | None = None,
    override: Override = 'auto',
    slice_time_ref: float = 0.5,
) -> StcDecision:
    """Decide whether to slice-timing correct a run before resampling it, as fMRIPrep did.

    With ``override='auto'``, the decision comes from, in order of authority:

    1. The sidecars of the run's preprocessed BOLD series (written by fMRIPrep's
       ``--level full`` only), which must agree on ``SliceTimingCorrected`` and
       ``StartTime``.
    2. fMRIPrep's run configurations: correction was applied iff the raw metadata has
       ``SliceTiming`` and ``'slicetiming'`` is not in ``workflow.ignore``; the
       reference time follows from ``workflow.slice_time_ref``. The configurations
       must agree on both settings.

    When both are available they must agree. When neither is, fMRIPrep's defaults are
    assumed: correction is applied iff the raw metadata has ``SliceTiming``, with the
    reference time from ``slice_time_ref``.

    Parameters
    ----------
    raw_metadata
        Metadata of the raw BOLD series.
    preproc_sidecars
        Parsed sidecars of the run's preprocessed BOLD series, keyed by file name.
    fmriprep_configs
        Parsed fMRIPrep configurations that processed the run
        (see :func:`select_fmriprep_configs`), keyed by file name.
    override
        ``'on'`` (``--force slicetiming``) or ``'off'`` (``--ignore slicetiming``)
        to skip fMRIPrep's records and force the decision.
    slice_time_ref
        Fraction of the slice acquisition range to correct to, with ``override='on'``
        or when fMRIPrep's records are missing.

    Raises
    ------
    ValueError
        If the records disagree, or correction is applied without usable
        ``SliceTiming``.

    """
    if override not in ('auto', 'on', 'off'):
        raise ValueError(f'Unknown slice-timing override: {override!r}')

    slice_timing = raw_metadata.get('SliceTiming') or []
    if override == 'off':
        return StcDecision(apply=False, tzero=None, slice_timing=None, source='ignore')

    if override == 'on':
        _check_slice_timing(slice_timing, 'Slice-timing correction was forced')
        return StcDecision(
            apply=True,
            tzero=compute_tzero(slice_timing, slice_time_ref),
            slice_timing=tuple(slice_timing),
            source='force',
        )

    from_sidecars = _stc_from_sidecars(preproc_sidecars or {})
    from_configs = _stc_from_configs(slice_timing, fmriprep_configs or {})
    if from_sidecars is None and from_configs is None:
        # Neither record exists (e.g., fMRIPrep 23.2.2 wrote no fmriprep.toml):
        # assume fMRIPrep's defaults
        if not slice_timing:
            return StcDecision(
                apply=False,
                tzero=None,
                slice_timing=None,
                source='fmriprep defaults',
            )

        _check_slice_timing(slice_timing, "fMRIPrep's defaults apply slice-timing correction")
        return StcDecision(
            apply=True,
            tzero=compute_tzero(slice_timing, slice_time_ref),
            slice_timing=tuple(slice_timing),
            source='fmriprep defaults',
        )

    if from_sidecars is not None and from_configs is not None:
        same_apply = from_sidecars[0] == from_configs[0]
        same_tzero = (from_sidecars[1] is None and from_configs[1] is None) or (
            from_sidecars[1] is not None
            and from_configs[1] is not None
            and math.isclose(from_sidecars[1], from_configs[1], abs_tol=1e-6)
        )
        if not (same_apply and same_tzero):
            raise ValueError(
                'The preprocessed BOLD sidecars and fmriprep.toml disagree on slice-timing '
                f'correction: sidecars say applied={from_sidecars[0]}, '
                f'StartTime={from_sidecars[1]}; fmriprep.toml implies '
                f'applied={from_configs[0]}, StartTime={from_configs[1]}. '
                'Use --force slicetiming or --ignore slicetiming.'
            )

    apply, tzero = from_sidecars if from_sidecars is not None else from_configs
    source = 'sidecars' if from_sidecars is not None else 'fmriprep.toml'
    if not apply:
        return StcDecision(apply=False, tzero=None, slice_timing=None, source=source)

    _check_slice_timing(slice_timing, f'The {source} record slice-timing correction')
    return StcDecision(
        apply=True,
        tzero=tzero,
        slice_timing=tuple(slice_timing),
        source=source,
    )


def _check_slice_timing(slice_timing: Sequence[float], context: str) -> None:
    if len(slice_timing) < 2:
        raise ValueError(
            f'{context}, but the raw BOLD metadata have '
            f'{"no" if not slice_timing else "a single-value"} SliceTiming.'
        )


def _stc_from_sidecars(sidecars: Mapping[str, Mapping]) -> tuple[bool, float | None] | None:
    records = {
        label: (bool(meta['SliceTimingCorrected']), meta.get('StartTime'))
        for label, meta in sidecars.items()
        if 'SliceTimingCorrected' in meta
    }
    if not records:
        return None

    if len(set(records.values())) > 1:
        listing = '\n'.join(
            f'- {label}: SliceTimingCorrected={applied}, StartTime={tzero}'
            for label, (applied, tzero) in records.items()
        )
        raise ValueError(
            f'The preprocessed BOLD sidecars of this run disagree on slice timing:\n{listing}'
        )

    applied, tzero = next(iter(records.values()))
    if not applied:
        return False, None

    if tzero is None:
        raise ValueError(
            'The preprocessed BOLD sidecars record slice-timing correction without a '
            f'StartTime: {", ".join(records)}'
        )

    return True, float(tzero)


def _stc_from_configs(
    slice_timing: Sequence[float],
    configs: Mapping[str, Mapping],
) -> tuple[bool, float | None] | None:
    if not configs:
        return None

    ignore = agreed_setting(configs, 'workflow', 'ignore', normalize=_as_names)
    if 'slicetiming' in ignore or not slice_timing:
        return False, None

    if len(slice_timing) == 1:
        # fMRIPrep's fit workflow applies STC whenever SliceTiming is non-empty, but its
        # sidecar writer treats a single value as missing; neither is reliable here.
        raise ValueError(
            'The raw BOLD metadata have a single-value SliceTiming, for which fMRIPrep '
            'records slice-timing correction inconsistently. '
            'Use --force slicetiming or --ignore slicetiming.'
        )

    slice_time_ref = agreed_setting(configs, 'workflow', 'slice_time_ref', 0.5)
    return True, compute_tzero(slice_timing, slice_time_ref)


@dataclasses.dataclass(frozen=True)
class DummyScans:
    """The number of initial volumes fMRIPrep treated as non-steady-state."""

    #: Number of volumes
    count: int
    #: ``'fmriprep.toml'``, ``'confounds'`` or ``'detected'``
    source: str


def count_nss_columns(columns: Iterable[str]) -> int:
    """Count fMRIPrep's ``non_steady_state_outlierXX`` confound columns.

    Examples
    --------
    >>> count_nss_columns(['trans_x', 'non_steady_state_outlier00', 'non_steady_state_outlier01'])
    2
    >>> count_nss_columns(['trans_x'])
    0

    """
    return sum(1 for column in columns if _NSS_COLUMN.fullmatch(column))


def resolve_dummy_scans(
    *,
    fmriprep_configs: Mapping[str, Mapping] | None = None,
    confounds_columns: Iterable[str] | None = None,
    detect: Callable[[], int] | None = None,
) -> DummyScans:
    """Resolve the dummy-scan count fMRIPrep used for a run, in this order.

    1. ``workflow.dummy_scans`` of fMRIPrep's configurations, when the user set it.
       The configurations must agree.
    2. The number of ``non_steady_state_outlierXX`` columns in fMRIPrep's confounds.
       ``detect`` is also run, when given, and a different count raises a warning.
    3. The count ``detect`` returns (a reconstruction of fMRIPrep's detection).

    This count is what fMRIPrep passed to slice-timing correction, and is independent of
    fMRIPost-AROMA's own ``--dummy-scans``.

    Parameters
    ----------
    fmriprep_configs
        Parsed fMRIPrep configurations that processed the run.
    confounds_columns
        Column names of the run's fMRIPrep confounds file, if there is one.
    detect
        Returns the count detected on the raw BOLD series as fMRIPrep would.

    Raises
    ------
    ValueError
        If none of the sources is available, or the configurations disagree.

    """
    if fmriprep_configs:
        user_set = agreed_setting(fmriprep_configs, 'workflow', 'dummy_scans')
        if user_set is not None:
            return DummyScans(count=int(user_set), source='fmriprep.toml')

    if confounds_columns is not None:
        count = count_nss_columns(confounds_columns)
        if detect is not None and (detected := detect()) != count:
            warnings.warn(
                f'fMRIPrep confounds mark {count} non-steady-state volumes, but detection '
                f'on the raw BOLD series finds {detected}. Using {count}.',
                stacklevel=2,
            )

        return DummyScans(count=count, source='confounds')

    if detect is not None:
        return DummyScans(count=int(detect()), source='detected')

    raise ValueError(
        'Cannot determine the number of dummy scans fMRIPrep used: it was not set in '
        'fmriprep.toml, there is no confounds file, and the raw BOLD series is unavailable.'
    )


@dataclasses.dataclass(frozen=True)
class JacobianDecision:
    """Whether to modulate a run's fieldmap correction by the Jacobian determinant."""

    #: Whether to apply Jacobian modulation
    apply: bool
    #: ``'no fieldmap'``, ``'fmriprep.toml'``, ``'estimator'``, ``'fmriprep defaults'``,
    #: ``'force'`` or ``'ignore'``
    source: str


def resolve_jacobian(
    fmap_id: str | None,
    *,
    estimator_methods: Mapping[str, object] | Callable[[], Mapping[str, object]] | None = None,
    fmriprep_configs: Mapping[str, Mapping] | None = None,
    override: Override = 'auto',
) -> JacobianDecision:
    """Decide whether to apply Jacobian modulation, as fMRIPrep did.

    Mirrors ``_jacobian_for`` in ``fmriprep/workflows/base.py``: without a fieldmap,
    never; if ``fmap-jacobian`` is in fMRIPrep's ``workflow.force``, always; if it is in
    ``workflow.ignore``, never; otherwise only for PEPOLAR estimators. Without any
    fMRIPrep configuration, fMRIPrep's defaults are assumed (neither ``force`` nor
    ``ignore`` lists ``fmap-jacobian``).

    Parameters
    ----------
    fmap_id
        Identifier of the fieldmap applied to the run, if any.
    estimator_methods
        Estimation method of each fieldmap estimator fMRIPrep found, keyed by
        ``bids_id``: sdcflows ``EstimatorType`` members or their names. May be a
        function returning them, called only when the decision depends on them.
    fmriprep_configs
        Parsed fMRIPrep configurations that processed the run.
    override
        ``'on'`` (``--force fmap-jacobian``) or ``'off'`` (``--ignore fmap-jacobian``)
        to skip fMRIPrep's records and force the decision.

    Raises
    ------
    ValueError
        If the configurations disagree, or ``fmap_id`` is not among the estimators.

    """
    if override not in ('auto', 'on', 'off'):
        raise ValueError(f'Unknown Jacobian override: {override!r}')

    if not fmap_id:
        return JacobianDecision(apply=False, source='no fieldmap')

    if override != 'auto':
        return JacobianDecision(
            apply=override == 'on',
            source='force' if override == 'on' else 'ignore',
        )

    if fmriprep_configs:
        if 'fmap-jacobian' in agreed_setting(
            fmriprep_configs,
            'workflow',
            'force',
            normalize=_as_names,
        ):
            return JacobianDecision(apply=True, source='fmriprep.toml')

        if 'fmap-jacobian' in agreed_setting(
            fmriprep_configs,
            'workflow',
            'ignore',
            normalize=_as_names,
        ):
            return JacobianDecision(apply=False, source='fmriprep.toml')

    if callable(estimator_methods):
        estimator_methods = estimator_methods()

    methods = estimator_methods or {}
    if fmap_id not in methods:
        raise ValueError(
            f'Fieldmap {fmap_id} does not match any estimator fMRIPrep would find '
            f'({", ".join(sorted(methods)) or "none"}). '
            'Use --force fmap-jacobian or --ignore fmap-jacobian.'
        )

    method = methods[fmap_id]
    name = getattr(method, 'name', method)
    return JacobianDecision(
        apply=str(name).upper() == 'PEPOLAR',
        source='estimator' if fmriprep_configs else 'fmriprep defaults',
    )
