"""Find the runs to postprocess, and obtain their BOLD series in every planned space.

This module is the same in every fMRIPost pipeline (see
:mod:`fmripost_aroma.utils.processing` for what differs between them).

.. autofunction:: bold_filters
.. autofunction:: collect_bold_files
.. autofunction:: init_space_buffers
.. autofunction:: resolve_generation
.. autofunction:: space_sources
.. autofunction:: warn_or_raise

"""

import dataclasses
import json
import re
from pathlib import Path

import yaml
from nipype.pipeline import engine as pe

from fmripost_aroma import config
from fmripost_aroma.utils.utils import _get_wf_name


def bold_filters(subject_id: str) -> dict:
    """Build the BIDS filters that select a subject's BOLD runs.

    ``--bids-filter-file`` filters are combined with the subject and, when given,
    ``--task-id``. If both set the task, ``--task-id`` wins, so the command line
    can narrow a shared filter file without editing it.
    The filters in the configuration are not modified.
    """
    filters = {**(config.execution.bids_filters or {}), 'subject': subject_id}
    task_id = config.execution.task_id
    if task_id:
        if filters.get('task') not in (None, task_id):
            config.loggers.workflow.warning(
                f'--task-id {task_id!r} overrides the task filter in --bids-filter-file '
                f'({filters["task"]!r}).'
            )

        filters['task'] = task_id

    return filters


def collect_bold_files(subject_id: str) -> list[str]:
    """List the BOLD runs of a subject to postprocess.

    In raw+derivatives mode (``--derivatives``), there is one run per raw BOLD series,
    and a multi-echo run is listed once, by its first echo (see
    :func:`~fmripost_aroma.utils.collect.first_echoes`). In derivatives-only mode,
    there is one run per preprocessed BOLD series in the processing space
    (:data:`~fmripost_aroma.utils.processing.PROCESSING_SPACE`). Both are restricted
    by :func:`bold_filters`.
    """
    from fmripost_aroma.utils.collect import collect_runs, first_echoes

    filters = bold_filters(subject_id)

    if config.execution.derivatives:
        config.loggers.workflow.info('Raw+derivatives workflow mode enabled')
        bold_files = config.execution.layout.get(
            return_type='file',
            **{
                **filters,
                'datatype': 'func',
                'part': ['mag', None],
                'suffix': 'bold',
                'extension': ['.nii.gz', '.nii'],
            },
        )
        return first_echoes(bold_files)

    config.loggers.workflow.info('Derivatives-only workflow mode enabled')
    return collect_runs(
        subject_id,
        fmriprep_dir=config.execution.bids_dir,
        filters=filters,
    )


def fmriprep_dirs() -> list[Path]:
    """Return the fMRIPrep derivatives datasets to collect runs' inputs from."""
    if config.execution.derivatives:
        return [Path(path) for path in config.execution.derivatives.values()]

    return [Path(config.execution.bids_dir)]


def init_space_buffers(
    workflow,
    *,
    plan,
    bold_file,
    metadata,
    run_inputs,
    fmriprep_dirs,
    omp_nthreads,
):
    """Add one buffer per planned space, holding its BOLD series and brain mask.

    Collected spaces get fMRIPrep's files. Generated spaces share one validated,
    slice-timing corrected series, resampled into each space in one step.

    Returns
    -------
    buffers
        ``IdentityInterface`` nodes with ``bold`` and ``bold_mask``, keyed by space key.
    generation
        How fMRIPrep's processing was replayed for the generated spaces, or ``None`` if
        every space was collected.

    """
    from nipype.interfaces import utility as niu

    from fmripost_aroma.workflows.resampling import init_bold_minimal_wf

    buffers = {}
    for space_plan in plan.spaces:
        buffers[space_plan.key] = pe.Node(
            niu.IdentityInterface(fields=['bold', 'bold_mask']),
            name=f'buffer_{space_slug(space_plan)}',
        )

    collected = [space_plan for space_plan in plan.spaces if space_plan.action == 'collect']
    for space_plan in collected:
        buffers[space_plan.key].inputs.bold = space_plan.bold
        buffers[space_plan.key].inputs.bold_mask = space_plan.mask

    if collected:
        workflow.__desc__ += (
            'Preprocessed BOLD series and brain masks were collected from *fMRIPrep* in '
            f'{", ".join(space_plan.key for space_plan in collected)}.\n'
        )

    if not plan.generated:
        return buffers, None

    generation = resolve_generation(
        bold_file=bold_file,
        metadata=metadata,
        run_inputs=run_inputs,
        fmriprep_dirs=fmriprep_dirs,
    )
    bold_minimal_wf = init_bold_minimal_wf(
        bold_file=bold_file,
        metadata=metadata,
        stc=generation.stc,
        stc_skip_vols=generation.stc_skip_vols,
    )
    absorb_desc(workflow, bold_minimal_wf)
    for space_plan in plan.generated:
        bold_resample_wf = init_generate_wf(
            plan=space_plan,
            generation=generation,
            bold_file=bold_file,
            metadata=metadata,
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
        )
        absorb_desc(workflow, bold_resample_wf)
        workflow.connect([
            (bold_minimal_wf, bold_resample_wf, [
                ('outputnode.bold_minimal', 'inputnode.bold_minimal'),
            ]),
            (bold_resample_wf, buffers[space_plan.key], [
                ('outputnode.bold', 'bold'),
                ('outputnode.bold_mask', 'bold_mask'),
            ]),
        ])  # fmt:skip

    return buffers, generation


@dataclasses.dataclass(frozen=True)
class Generation:
    """How fMRIPrep processed a run, to replay when generating its output spaces."""

    #: Slice-timing decision (:class:`~fmripost_aroma.utils.planning.StcDecision`)
    stc: object
    stc_skip_vols: int | None
    jacobian: bool
    fallback_trt: float | str | None
    #: Where the Jacobian decision came from
    jacobian_source: str = 'no fieldmap'


def resolve_generation(*, bold_file, metadata, run_inputs, fmriprep_dirs) -> Generation:
    """Resolve how fMRIPrep processed a run, from its records, --force and --ignore."""
    from functools import partial

    from fmripost_aroma.utils import fmriprep_records as records
    from fmripost_aroma.utils.planning import (
        agreed_setting,
        override_from,
        resolve_dummy_scans,
        resolve_jacobian,
        resolve_stc,
    )

    configs = records.find_fmriprep_configs(fmriprep_dirs, run_inputs.entities)
    log = config.loggers.workflow
    log.info(
        f'fMRIPrep configurations of {Path(bold_file).name}: {", ".join(configs) or "none found"}'
    )

    stc = resolve_stc(
        metadata,
        preproc_sidecars=records.load_sidecars(run_inputs.preproc_sidecars),
        fmriprep_configs=configs,
        override=override_from(
            'slicetiming',
            force=config.workflow.force,
            ignore=config.workflow.ignore,
        ),
        slice_time_ref=config.workflow.slice_time_ref,
    )
    (log.warning if stc.source == 'fmriprep defaults' else log.info)(
        f'Slice-timing correction ({stc.source}): '
        f'{f"tzero={stc.tzero}s" if stc.apply else "not applied"}'
    )

    stc_skip_vols = None
    if stc.apply:
        # Detection reads the whole series, so only run it when no record exists
        dummy = resolve_dummy_scans(
            fmriprep_configs=configs,
            confounds_columns=records.read_confounds_columns(run_inputs.confounds),
            detect=None
            if run_inputs.confounds
            else partial(records.detect_dummy_scans, bold_file),
        )
        stc_skip_vols = dummy.count
        log.info(f'Dummy scans skipped by slice-timing correction ({dummy.source}): {dummy.count}')

    jacobian = resolve_jacobian(
        run_inputs.fmap_id,
        estimator_methods=partial(
            estimator_methods,
            run_inputs=run_inputs,
            bold_file=bold_file,
            configs=configs,
        ),
        fmriprep_configs=configs,
        override=override_from(
            'fmap-jacobian',
            force=config.workflow.force,
            ignore=config.workflow.ignore,
        ),
    )
    (log.warning if jacobian.source == 'fmriprep defaults' else log.info)(
        f'Jacobian modulation ({jacobian.source}): {jacobian.apply}'
    )

    return Generation(
        stc=stc,
        stc_skip_vols=stc_skip_vols,
        jacobian=jacobian.apply,
        fallback_trt=agreed_setting(configs, 'workflow', 'fallback_total_readout_time'),
        jacobian_source=jacobian.source,
    )


def init_generate_wf(*, plan, generation, bold_file, metadata, run_inputs, omp_nthreads):
    """Build the workflow that resamples the raw BOLD series into one space."""
    import nibabel as nb

    from fmripost_aroma.interfaces.nipost import estimate_resample_mem_gb
    from fmripost_aroma.workflows.resampling import get_target_grid, init_bold_resample_wf

    target = get_target_grid(plan, run_inputs)
    mem_gb = estimate_resample_mem_gb(
        nb.load(bold_file).shape,
        target_shape(target, run_inputs.boldrefs.get('run')),
        fieldmap=bool(run_inputs.fmap_id),
        jacobian=generation.jacobian,
    )
    return init_bold_resample_wf(
        metadata=metadata,
        run_inputs=run_inputs,
        plan=plan,
        target=target,
        jacobian=generation.jacobian,
        fallback_trt=generation.fallback_trt,
        omp_nthreads=omp_nthreads,
        mem_gb=mem_gb,
        name=f'bold_{space_slug(plan)}_wf',
    )


def target_shape(target, boldref=None):
    """Return the shape of a target grid, or an upper bound for a native-resolution one.

    A native-resolution grid covers the extent of ``target.fixed_image`` at the voxel
    size of ``boldref``. Its bound is the world-space bounding box of the image, which
    contains the image even when it is oblique, plus one voxel per axis; clipping to
    ``target.fov_mask`` can only make the grid smaller.
    """
    import itertools

    import nibabel as nb
    import numpy as np

    fixed = nb.load(target.fixed_image)
    if not target.keep_native:
        return tuple(int(size) for size in fixed.shape[:3])

    # Outer corners of the corner voxels, in world coordinates
    edges = [(-0.5, size - 0.5) for size in fixed.shape[:3]]
    corners = np.array([[*corner, 1.0] for corner in itertools.product(*edges)])
    world = (fixed.affine @ corners.T)[:3]
    extent = world.max(axis=1) - world.min(axis=1)
    zooms = np.array(nb.load(boldref).header.get_zooms()[:3])
    return tuple(int(size) + 1 for size in np.ceil(extent / zooms))


def space_sources(space_plan, *, bold_file, run_inputs):
    """Return the files the BOLD series and brain mask of one space come from.

    A collected series comes from fMRIPrep's series and mask in that space. A
    generated series comes from the raw series, fMRIPrep's mask of the BOLD reference,
    and every transform applied to them.
    """
    if space_plan.action == 'collect':
        # The series is masked, and reconstructed, with its mask
        return [space_plan.bold, space_plan.mask]

    # fMRIPrep's boldref mask is resampled into each space
    sources = [bold_file, run_inputs.bold_mask, run_inputs.hmc]
    if space_plan.kind != 'func':
        sources += list(run_inputs.coreg_chain or ())

    if space_plan.kind == 'template':
        sources.append(space_plan.anat2std)

    if run_inputs.fmap_id:
        from fmripost_aroma.workflows.resampling import _listify

        sources += [run_inputs.run2fmap, *_listify(run_inputs.fieldmap['coeffs'])]

    return sources


def space_slug(plan):
    """Return a node-name-safe label of a space, e.g. ``MNI152NLin6Asym_res_2``."""
    return re.sub(r'[^0-9a-zA-Z]+', '_', plan.key).strip('_')


def absorb_desc(workflow, child):
    """Move a nested workflow's boilerplate into its parent's, in order.

    The citation boilerplate also visits nested workflows, so the text is cleared
    from ``child`` to be written once.
    """
    workflow.__desc__ = (workflow.__desc__ or '') + (child.__desc__ or '')
    child.__desc__ = ''


def estimator_methods(*, run_inputs, bold_file, configs):
    """Find the method of the fieldmap estimator fMRIPrep applied to a run."""
    from fmripost_aroma.utils import fmriprep_records as records

    images = []
    for value in run_inputs.fieldmap.values():
        images += value if isinstance(value, list | tuple) else [value]

    # RawSources of every derivative of the fieldmap (they share the estimator)
    raw_sources = set()
    for image in images:
        sidecar = Path(str(image).removesuffix('.gz').removesuffix('.nii') + '.json')
        if sidecar.exists():
            raw_sources.update(json.loads(sidecar.read_text()).get('RawSources', []))

    return records.fieldmap_estimator_methods(
        config.execution.layout,
        bold_file,
        run_inputs.entities['subject'],
        run_inputs.entities.get('session'),
        configs,
        fmap_id=run_inputs.fmap_id,
        raw_sources=raw_sources,
    )


def log_run_inputs(run_inputs):
    """Log the derivatives collected for a run, and save them in the log directory."""
    collected = run_inputs.as_dict()
    config.loggers.workflow.info(
        f'Collected run data for {Path(run_inputs.bold_file).name}:\n'
        f'{yaml.dump(collected, default_flow_style=False, indent=4)}'
    )

    log_dir = (
        config.execution.output_dir
        / f'sub-{run_inputs.entities["subject"]}'
        / 'log'
        / config.execution.run_uuid
    )
    log_dir.mkdir(exist_ok=True, parents=True)
    out_file = log_dir / f'{_get_wf_name(run_inputs.bold_file, "run_inputs")}.json'
    out_file.write_text(json.dumps(collected, indent=2, sort_keys=True))


def get_nss(confounds_file):
    """Get number of non-steady state volumes."""
    import numpy as np
    import pandas as pd

    df = pd.read_table(confounds_file)

    nss_cols = [c for c in df.columns if c.startswith('non_steady_state_outlier')]

    dummy_scans = 0
    if nss_cols:
        initial_volumes_df = df[nss_cols]
        dummy_scans = np.any(initial_volumes_df.to_numpy(), axis=1)
        dummy_scans = np.where(dummy_scans)[0]

        # reasonably assumes all NSS volumes are contiguous
        dummy_scans = int(dummy_scans[-1] + 1)

    return dummy_scans


def clean_datasinks(workflow: pe.Workflow, source_file: str | None = None) -> pe.Workflow:
    """Overwrite attributes of DataSinks.

    Every DataSink writes to the output directory, without smriprep's
    ``out_path_base``. With ``source_file``, it also names the outputs, and
    reportlets go to ``figures``.
    """
    for node in workflow.list_node_names():
        node_name = node.split('.')[-1]
        if not node_name.startswith('ds_'):
            continue

        workflow.get_node(node).interface.out_path_base = ''
        workflow.get_node(node).inputs.base_directory = str(config.execution.output_dir)
        if source_file is None:
            continue

        workflow.get_node(node).inputs.source_file = source_file
        if node_name.startswith('ds_report_'):
            workflow.get_node(node).inputs.datatype = 'figures'

    return workflow


def warn_or_raise(message: str) -> None:
    """Log a failed check as a warning, or raise it as an error with --error-on-warnings."""
    if config.workflow.err_on_warn:
        raise RuntimeError(f'{message} (raised because of --error-on-warnings)')

    config.loggers.workflow.warning(message)
