"""Collect fMRIPrep derivatives with nipost.

.. autofunction:: collect_runs
.. autofunction:: collect_run
.. autoclass:: RunInputs

"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path

import msgspec
from bids.layout import parse_file_entities
from nipost.bids import collect_derivatives, collect_fieldmaps, load_spec, sanitize_space

from fmripost_aroma.data import load as load_data
from fmripost_aroma.utils import processing

#: Entities that identify a BOLD run, named as in niworkflows' nipreps.json.
#: Other entities of the run's file (e.g., ``space``, ``desc``) must not filter
#: queries for the run's other derivatives.
RUN_ENTITIES = (
    'subject',
    'session',
    'task',
    'acquisition',
    'ceagent',
    'reconstruction',
    'direction',
    'run',
)

#: Coregistration chains fMRIPrep may write, depending on ``--bold-coreg-level``
COREG_CHAINS = (
    ('run2anat',),
    ('run2session', 'session2anat'),
    ('run2subject', 'subject2anat'),
)

#: Nonstandard spaces whose BOLD outputs carry no ``space`` entity
_NO_SPACE_ENTITY = ('func', 'bold', 'boldref', 'run')


@dataclasses.dataclass(frozen=True)
class RunInputs:
    """Derivatives of one BOLD run, collected from one or more fMRIPrep datasets.

    Missing items are ``None`` (or empty containers).
    """

    #: The file that identifies the run: raw BOLD, or preprocessed BOLD in
    #: derivatives-only mode
    bold_file: str
    #: Run-identifying entities, named as in nipreps.json
    entities: dict
    #: Head-motion correction transforms (orig -> run boldref)
    hmc: str | None = None
    #: Transforms from the run boldref to the anatomical reference, in order
    coreg_chain: tuple[str, ...] | None = None
    #: BOLD references from nipost's ``func`` spec (``hmc``, ``run``, ...)
    boldrefs: dict = dataclasses.field(default_factory=dict)
    #: The fieldmap that applies to the run, if any
    fmap_id: str | None = None
    #: Transform from the run boldref to the fieldmap
    run2fmap: str | None = None
    #: The fieldmap's derivatives (``fieldmap``, ``coeffs``, ``magnitude``)
    fieldmap: dict = dataclasses.field(default_factory=dict)
    #: fMRIPrep confounds
    confounds: str | None = None
    #: Brain mask in the space of the coregistration boldref
    bold_mask: str | None = None
    #: Sidecars of every preprocessed BOLD series of the run
    preproc_sidecars: tuple[str, ...] = ()
    #: Preprocessed BOLD and mask per output reference (see :func:`reference_key`)
    preproc: dict = dataclasses.field(default_factory=dict)
    #: Anatomical-to-template transforms, keyed by template (cohort-sanitized)
    anat2std: dict = dataclasses.field(default_factory=dict)
    #: Anatomical images from nipost's ``anat`` spec (``dseg``, ``t1w_preproc``, ...)
    anat: dict = dataclasses.field(default_factory=dict)
    #: fMRIPrep's CIFTI dense time series, at the requested grayordinate density
    cifti: str | None = None

    def as_dict(self) -> dict:
        """Return a JSON-compatible dictionary (tuples become lists), for logging."""
        return json.loads(json.dumps(dataclasses.asdict(self)))


@cache
def _pipeline_spec() -> dict:
    return load_spec(load_data('collect.yml'))


#: fMRIPrep 25 names the run's BOLD-reference-to-fieldmap transform
#: ``from-boldref_to-<fmapid>_mode-image_desc-fmap_xfm.txt``, which nipost's
#: ``func`` spec does not match (it expects ``from-run`` with ``desc-fmap``,
#: or ``from-boldref`` without a ``desc``).
_RUN2FMAP_BOLDREF_DESC = {
    'datatype': 'func',
    'from': 'boldref',
    'to': '{fmapid}',
    'desc': 'fmap',
    'mode': 'image',
    'suffix': 'xfm',
    'extension': '.txt',
}


@cache
def _nipost_spec(name: str) -> dict:
    spec = load_spec(name)
    if name != 'func':
        return spec

    group = spec['fmap_transforms']
    query = group.queries['run2fmap']
    if _RUN2FMAP_BOLDREF_DESC in query.entities:
        return spec

    entities = [query.entities[0], _RUN2FMAP_BOLDREF_DESC, *query.entities[1:]]
    queries = {**group.queries, 'run2fmap': msgspec.structs.replace(query, entities=entities)}
    return {**spec, 'fmap_transforms': msgspec.structs.replace(group, queries=queries)}


def canonical_reference(space: str, spec: dict | None = None) -> tuple[str, dict]:
    """Return the canonical form of an output reference.

    Every nonstandard space without a ``space`` entity (``func``, ``run``, ``bold``,
    ``boldref``) is the run's coregistration BOLD reference, and becomes ``func``.

    Examples
    --------
    >>> canonical_reference('boldref')
    ('func', {})
    >>> canonical_reference('MNI152NLin6Asym', {'res': '2'})
    ('MNI152NLin6Asym', {'res': '2'})

    """
    if space in _NO_SPACE_ENTITY:
        return 'func', {}

    return space, dict(spec or {})


def reference_key(space: str, spec: dict) -> str:
    """Return a unique, readable key for an output reference.

    Numeric resolution labels are written without leading zeros, so that both
    spellings of a resolution (e.g., ``2`` and ``02``) give the same key.

    Examples
    --------
    >>> reference_key('MNI152NLin6Asym', {'res': '2'})
    'MNI152NLin6Asym:res-2'
    >>> reference_key('MNI152NLin6Asym', {'res': '02'})
    'MNI152NLin6Asym:res-2'
    >>> reference_key('MNI152NLin6Asym', {'res': 'native'})
    'MNI152NLin6Asym:res-native'
    >>> reference_key('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    'MNIPediatricAsym:cohort-1:res-2'
    >>> reference_key('T1w', {})
    'T1w'

    """
    spec = dict(spec)
    if str(spec.get('res', '')).isdigit():
        spec['res'] = str(int(spec['res']))

    return ''.join([space, *(f':{key}-{value}' for key, value in sorted(spec.items()))])


def template_key(space: str, spec: dict) -> str:
    """Return the ``to`` entity of an anatomical-to-template transform.

    Examples
    --------
    >>> template_key('MNI152NLin6Asym', {'res': '2'})
    'MNI152NLin6Asym'
    >>> template_key('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    'MNIPediatricAsym+1'

    """
    cohort = spec.get('cohort')
    return sanitize_space(f'{space}:cohort-{cohort}' if cohort is not None else space)


def run_entities(bold_file: str | Path, filters: dict | None = None) -> dict:
    """Return the entities that identify the run of ``bold_file``.

    Every entity of :data:`RUN_ENTITIES` is returned. Those absent from the file
    name are ``None``, which PyBIDS queries read as "absent", so that queries for
    the run's derivatives do not match runs that differ only by having one of them
    (e.g., ``task-rest_acq-mb`` for ``task-rest``).

    ``filters`` only supply the subject, when it cannot be parsed from the path:
    the file name identifies the run.

    Examples
    --------
    >>> entities = run_entities(
    ...     'sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_space-MNI152NLin6Asym_'
    ...     'res-2_desc-preproc_bold.nii.gz'
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'session': '1', 'task': 'rest', 'run': 2}
    >>> [key for key, value in entities.items() if value is None]
    ['acquisition', 'ceagent', 'reconstruction', 'direction']

    The file name wins over ``filters``:

    >>> entities = run_entities(
    ...     'sub-01_task-rest_acq-mb_bold.nii.gz',
    ...     {'subject': '01', 'acquisition': 'other', 'run': 1},
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'task': 'rest', 'acquisition': 'mb'}

    """
    parsed = parse_file_entities(str(bold_file))
    entities = {key: parsed.get(key) for key in RUN_ENTITIES}
    if entities['subject'] is None:
        # PyBIDS only parses the subject after a path separator (sub-<label>/...)
        entities['subject'] = (filters or {}).get('subject')

    if entities['subject'] is None:
        raise ValueError(f'Cannot determine the subject of {bold_file}')

    return entities


def drop_echo(bold_file: str | Path) -> str:
    """Return ``bold_file`` without its ``echo`` entity.

    fMRIPrep combines the echoes of a multi-echo run into one series, whose
    derivatives carry no ``echo`` entity. This name stands for the combined run.

    Examples
    --------
    >>> drop_echo('sub-01/func/sub-01_task-rest_echo-2_part-mag_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_part-mag_bold.nii.gz'
    >>> drop_echo('sub-01/func/sub-01_task-rest_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_bold.nii.gz'

    """
    path = Path(bold_file)
    return str(path.with_name(re.sub(r'_echo-[a-zA-Z0-9]+(?=_)', '', path.name)))


def first_echoes(bold_files: Iterable[str]) -> list[str]:
    """Keep one raw BOLD file per run: the first echo of each multi-echo run.

    fMRIPrep processes the echoes of a run together, and takes the first echo
    for its BOLD reference and non-steady-state detection.

    Examples
    --------
    >>> first_echoes([
    ...     'sub-01_task-me_echo-2_bold.nii.gz',
    ...     'sub-01_task-me_echo-1_bold.nii.gz',
    ...     'sub-01_task-rest_bold.nii.gz',
    ... ])
    ['sub-01_task-me_echo-1_bold.nii.gz', 'sub-01_task-rest_bold.nii.gz']

    """
    first: dict[str, tuple[int, str]] = {}
    for bold_file in bold_files:
        run = drop_echo(bold_file)
        echo = int(parse_file_entities(str(bold_file)).get('echo') or 0)
        if run not in first or echo < first[run][0]:
            first[run] = (echo, bold_file)

    return [bold_file for _, bold_file in first.values()]


def run_echoes(bold_file: str | Path) -> list[str]:
    """List the raw files of every echo of ``bold_file``'s run.

    A single-echo run (with or without an ``echo`` entity) lists only ``bold_file``.

    Examples
    --------
    >>> run_echoes('/nonexistent/sub-01_task-rest_bold.nii.gz')
    ['/nonexistent/sub-01_task-rest_bold.nii.gz']

    """
    path = Path(bold_file)
    if parse_file_entities(str(path)).get('echo') is None:
        return [str(path)]

    pattern = re.sub(r'_echo-[a-zA-Z0-9]+(?=_)', '_echo-*', path.name)
    run = drop_echo(path)
    echoes = {str(sibling) for sibling in path.parent.glob(pattern) if drop_echo(sibling) == run}
    return sorted(echoes | {str(path)})


def collect_runs(
    subject: str,
    *,
    fmriprep_dir: Path,
    filters: dict | None = None,
) -> list[str]:
    """List the preprocessed BOLD runs of a subject in the pipeline's processing space.

    The processing space is :data:`~.processing.PROCESSING_SPACE`.
    This is how runs are found in derivatives-only mode.
    """
    entities = {key: value for key, value in (filters or {}).items() if key in RUN_ENTITIES}
    entities['subject'] = subject
    found = collect_derivatives(
        Path(fmriprep_dir),
        spec={'runs': _pipeline_spec()['runs']},
        entities=entities,
        params=_space_params(*canonical_reference(*processing.PROCESSING_SPACE)),
    )
    return found['runs'].get('bold', [])


def collect_run(
    bold_file: str | Path,
    *,
    fmriprep_dirs: Sequence[Path],
    references: Iterable[tuple[str, dict]] = (),
    cifti_density: str | None = None,
    filters: dict | None = None,
) -> RunInputs:
    """Collect the fMRIPrep derivatives of one BOLD run.

    Parameters
    ----------
    bold_file
        A file identifying the run: raw BOLD, or a preprocessed BOLD series.
    fmriprep_dirs
        fMRIPrep derivatives datasets, searched in order. Each item of
        :class:`RunInputs` may come from any of them, but finding different
        files for the same item in two datasets is an error. Sidecars of
        preprocessed BOLD series are combined from all of them.
    references
        Output references as ``(space, spec)`` pairs, e.g.,
        ``('MNI152NLin6Asym', {'res': '2'})``. The processing space
        (:data:`~.processing.PROCESSING_SPACE`) and the required references
        (:data:`~.processing.REQUIRED_REFERENCES`) are always collected.
    cifti_density
        Grayordinate density (``91k`` or ``170k``) of the CIFTI dense time series to
        collect; ``None`` collects none.
    filters
        BIDS filters; only run-identifying entities are applied.

    Raises
    ------
    ValueError
        If a query matches more than one file, more than one fieldmap applies
        to the run, more than one coregistration chain is present, or two
        datasets provide different files for the same item.
    """
    entities = run_entities(bold_file, filters)
    references = _unique_references(
        [processing.PROCESSING_SPACE, *processing.REQUIRED_REFERENCES, *references]
    )

    merged: dict = {}
    for fmriprep_dir in fmriprep_dirs:
        found = _collect_one(Path(fmriprep_dir), entities, references, cifti_density)
        merged = _merge(merged, found, fmriprep_dir)

    return RunInputs(bold_file=str(bold_file), entities=entities, **merged)


def _unique_references(references: Iterable[tuple[str, dict]]) -> list[tuple[str, dict]]:
    out: dict[str, tuple[str, dict]] = {}
    for space, spec in references:
        space, spec = canonical_reference(space, spec)
        out.setdefault(reference_key(space, spec), (space, spec))
    return list(out.values())


def _collect_one(
    fmriprep_dir: Path,
    entities: dict,
    references: list,
    cifti_density: str | None = None,
) -> dict:
    """Collect every item of :class:`RunInputs` from one dataset, omitting missing ones."""
    out: dict = {}
    subject = entities['subject']
    session = entities.get('session')

    # Fieldmaps, at session or subject level
    fmap_entities = {'subject': subject, 'session': [session, None] if session else None}
    fmaps = collect_fieldmaps(fmriprep_dir, entities=fmap_entities)['fieldmaps']

    # Run-level derivatives from nipost's func spec
    func = collect_derivatives(
        fmriprep_dir,
        spec=_nipost_spec('func'),
        entities=entities,
        params={'fmapid': list(fmaps)},
    )
    transforms = func['transforms']
    if 'hmc' in transforms:
        out['hmc'] = transforms['hmc']

    if func['boldrefs']:
        out['boldrefs'] = func['boldrefs']

    chains = [
        tuple(transforms[key] for key in chain)
        for chain in COREG_CHAINS
        if all(key in transforms for key in chain)
    ]
    if len(chains) > 1:
        raise ValueError(
            f'More than one coregistration chain found for {entities} in {fmriprep_dir}: {chains}'
        )
    if chains:
        out['coreg_chain'] = chains[0]

    applied = {
        fmap_id: found['run2fmap']
        for fmap_id, found in func['fmap_transforms'].items()
        if 'run2fmap' in found
    }
    if len(applied) > 1:
        raise ValueError(
            f'More than one fieldmap applies to {entities} in {fmriprep_dir}: {sorted(applied)}'
        )
    if applied:
        [(fmap_id, run2fmap)] = applied.items()
        out['fmap_id'] = fmap_id
        out['run2fmap'] = run2fmap
        out['fieldmap'] = fmaps[fmap_id]

    # Run-level derivatives beyond nipost's func spec
    pipeline = _pipeline_spec()
    extra = collect_derivatives(fmriprep_dir, spec={'func': pipeline['func']}, entities=entities)
    extra = extra['func']
    if 'confounds' in extra:
        out['confounds'] = extra['confounds']

    if 'bold_mask' in extra:
        out['bold_mask'] = extra['bold_mask']

    if 'preproc_sidecars' in extra:
        out['preproc_sidecars'] = tuple(extra['preproc_sidecars'])

    # Preprocessed BOLD per output reference
    preproc = {}
    for space, spec in references:
        found = collect_derivatives(
            fmriprep_dir,
            spec={'space': pipeline['space']},
            entities=entities,
            params=_space_params(space, spec),
        )['space']
        if found:
            preproc[reference_key(space, spec)] = found

    if preproc:
        out['preproc'] = preproc

    if cifti_density:
        found = collect_derivatives(
            fmriprep_dir,
            spec={'cifti': pipeline['cifti']},
            entities=entities,
        )['cifti']
        cifti = _select_density(found.get('bold', []), cifti_density)
        if cifti:
            out['cifti'] = cifti

    # Anatomical derivatives
    templates = sorted(
        {template_key(space, spec) for space, spec in references if _is_template(space, spec)}
    )
    out.update(_collect_anat(fmriprep_dir, subject, session, templates))
    return out


def _select_density(files: Iterable[str], density: str) -> str | None:
    """Select the CIFTI file of one grayordinate density by its ``den`` entity.

    Examples
    --------
    >>> files = [
    ...     '/d/sub-01_task-rest_space-fsLR_den-91k_bold.dtseries.nii',
    ...     '/d/sub-01_task-rest_space-fsLR_den-170k_bold.dtseries.nii',
    ... ]
    >>> _select_density(files, '170k')
    '/d/sub-01_task-rest_space-fsLR_den-170k_bold.dtseries.nii'
    >>> _select_density(files[:1], '170k') is None
    True

    """
    matches = [
        path for path in files if f'_den-{density}_' in f'_{Path(path).name.split(".")[0]}_'
    ]
    if len(matches) > 1:
        raise ValueError(f'More than one CIFTI file with density {density}: {matches}')

    return matches[0] if matches else None


def _space_params(space: str, spec: dict) -> dict:
    """Bind the placeholders of the ``space`` group for one reference.

    Examples
    --------
    >>> _space_params('MNI152NLin6Asym', {'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2', 'res_alt': '02', 'cohort': None}
    >>> _space_params('MNIPediatricAsym', {'res': '02', 'cohort': '1'})
    {'space': 'MNIPediatricAsym', 'res': '02', 'res_alt': '2', 'cohort': 1}
    >>> _space_params('func', {})
    {'space': None, 'res': None, 'res_alt': None, 'cohort': None}

    fMRIPrep writes native-resolution outputs without ``res``, and ``anat`` as ``T1w``:

    >>> _space_params('MNI152NLin2009cAsym', {'res': 'native'})
    {'space': 'MNI152NLin2009cAsym', 'res': None, 'res_alt': None, 'cohort': None}
    >>> _space_params('anat', {})
    {'space': 'T1w', 'res': None, 'res_alt': None, 'cohort': None}

    """
    if space == 'anat':
        space = 'T1w'

    res = spec.get('res')
    if res == 'native':
        res = None

    res_alt = None
    if res is not None:
        res = str(res)
        if res.startswith('0'):
            res_alt = res.lstrip('0') or '0'
        else:
            res_alt = res.zfill(2)

    cohort = spec.get('cohort')
    return {
        'space': None if space in _NO_SPACE_ENTITY else space,
        'res': res,
        'res_alt': res_alt,
        'cohort': None if cohort is None else int(cohort),
    }


def _is_template(space: str, spec: dict) -> bool:
    """Return whether a reference is a TemplateFlow template.

    The spec is passed because templates with cohorts only validate with their cohort.

    Examples
    --------
    >>> _is_template('MNI152NLin6Asym', {'res': '2'})
    True
    >>> _is_template('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    True
    >>> _is_template('T1w', {})
    False

    """
    from niworkflows.utils.spaces import Reference

    return Reference(space, dict(spec)).standard


def _collect_anat(fmriprep_dir: Path, subject: str, session, templates: list[str]) -> dict:
    """Collect anatomical derivatives for a run.

    Anatomical derivatives are searched in the run's session and at subject level.
    If neither has any, they are taken from another session, provided exactly one
    other session has them.
    """
    if session is None:
        return _query_anat(fmriprep_dir, {'subject': subject, 'session': None}, templates)

    found = _query_anat(fmriprep_dir, {'subject': subject, 'session': [session, None]}, templates)
    if found:
        return found

    candidates = {}
    for other in _sessions(fmriprep_dir, subject):
        if other == session:
            continue

        if other_found := _query_anat(
            fmriprep_dir,
            {'subject': subject, 'session': other},
            templates,
        ):
            candidates[other] = other_found

    if len(candidates) > 1:
        raise ValueError(
            f'Multiple anatomical derivatives found for sub-{subject} ses-{session} '
            f'in {fmriprep_dir}: sessions {sorted(candidates)} have them, and neither '
            'the session of the run nor the subject level has any.'
        )
    return next(iter(candidates.values()), {})


def _query_anat(fmriprep_dir: Path, entities: dict, templates: list[str]) -> dict:
    anat = collect_derivatives(
        fmriprep_dir,
        spec={
            'images': _nipost_spec('anat')['images'],
            'anat_transforms': _pipeline_spec()['anat_transforms'],
        },
        entities=entities,
        params={'space': templates},
    )
    out = {}
    if anat['images']:
        out['anat'] = anat['images']

    anat2std = {
        template: found['forward']
        for template, found in anat['anat_transforms'].items()
        if 'forward' in found
    }
    if anat2std:
        out['anat2std'] = anat2std

    return out


def _sessions(fmriprep_dir: Path, subject: str) -> list[str]:
    subject_dir = fmriprep_dir / f'sub-{subject}'
    return sorted(path.name[len('ses-') :] for path in subject_dir.glob('ses-*') if path.is_dir())


def _merge(merged: dict, found: dict, fmriprep_dir: Path) -> dict:
    """Merge the items found in one dataset into those found in earlier ones.

    Single files (e.g., ``hmc``, ``confounds``) must be the same file in every dataset
    that has them, since nothing says which of two would be right. Items keyed by
    output reference, template, or role are merged per key, under the same rule.
    ``preproc_sidecars`` are combined, in dataset order: each dataset holds the
    sidecars of the spaces it resampled to, and
    :func:`~fmripost_aroma.utils.planning.resolve_stc` requires them all to agree.
    """
    out = dict(merged)
    for key, value in found.items():
        if key not in out:
            out[key] = value
            continue

        if key == 'preproc_sidecars':
            out[key] = tuple(dict.fromkeys([*out[key], *value]))
            continue

        if isinstance(value, dict) and key in ('preproc', 'anat2std', 'anat', 'boldrefs'):
            combined = dict(out[key])
            for subkey, subvalue in value.items():
                if subkey in combined and combined[subkey] != subvalue:
                    raise ValueError(
                        f'Conflicting derivatives for {key}[{subkey!r}]: '
                        f'{combined[subkey]} and {subvalue} (from {fmriprep_dir})'
                    )
                combined[subkey] = subvalue
            out[key] = combined
            continue

        if out[key] != value:
            raise ValueError(
                f'Conflicting derivatives for {key}: {out[key]} and {value} (from {fmriprep_dir})'
            )
    return out
