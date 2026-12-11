# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2023 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""
fMRIPost AROMA workflows
^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_fmripost_aroma_wf
.. autofunction:: init_single_subject_wf

"""

import dataclasses
import json
import re
import sys
from copy import deepcopy
from pathlib import Path

import yaml
from nipype.pipeline import engine as pe
from packaging.version import Version

from fmripost_aroma import config
from fmripost_aroma.utils.utils import _get_wf_name


def init_fmripost_aroma_wf():
    """Build *fMRIPost-AROMA*'s pipeline.

    This workflow organizes the execution of fMRIPost-AROMA,
    with a sub-workflow for each subject.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_aroma.utils.docs import mock_config
            from fmripost_aroma.workflows.base import init_fmripost_aroma_wf

            with mock_config():
                wf = init_fmripost_aroma_wf()

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    ver = Version(config.environment.version)

    fmripost_aroma_wf = Workflow(name=f'fmripost_aroma_{ver.major}_{ver.minor}_wf')
    fmripost_aroma_wf.base_dir = config.execution.work_dir

    for subject_id in config.execution.participant_label:
        single_subject_wf = init_single_subject_wf(subject_id)

        single_subject_wf.config['execution']['crashdump_dir'] = str(
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        for node in single_subject_wf._get_all_nodes():
            node.config = deepcopy(single_subject_wf.config)

        fmripost_aroma_wf.add_nodes([single_subject_wf])

        # Dump a copy of the config file into the log directory
        log_dir = (
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        log_dir.mkdir(exist_ok=True, parents=True)
        config.to_filename(log_dir / 'fmripost_aroma.toml')

    return fmripost_aroma_wf


def init_single_subject_wf(subject_id: str):
    """Organize the postprocessing pipeline for a single subject.

    It collects and reports information about the subject,
    and prepares sub-workflows to postprocess each BOLD series.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_aroma.utils.docs import mock_config
            from fmripost_aroma.workflows.base import init_single_subject_wf

            with mock_config():
                wf = init_single_subject_wf('01')

    Parameters
    ----------
    subject_id : :obj:`str`
        Subject label for this single-subject workflow.

    Notes
    -----
    1.  Load fMRIPost-AROMA config file.
    2.  Collect fMRIPrep derivatives.
        -   BOLD file in native space.
        -   Two main possibilities:
            1.  bids_dir is a raw BIDS dataset and preprocessing derivatives
                are provided through ``--derivatives``.
                In this scenario, we only need minimal derivatives.
            2.  bids_dir is a derivatives dataset and we need to collect compliant
                derivatives to get the data into the right space.
    3.  Loop over runs.
    4.  Collect each run's associated files.
        -   Transform(s) to MNI152NLin6Asym
        -   Confounds file, or (when fMRIPrep wrote none) a stand-in rebuilt from
            the head-motion transforms
        -   ICA-AROMA uses its own standard-space edge, CSF, and brain masks,
            so we don't need to worry about those.
    5.  Collect the BOLD series in MNI152NLin6Asym-2mm, or generate it from the raw
        BOLD series with nipost, replaying fMRIPrep's slice-timing and fieldmap
        corrections.
    6.  Convert motion parameters from confounds file to FSL format.
    7.  Run ICA-AROMA.
    8.  Warp BOLD to requested output spaces and denoise with ICA-AROMA.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSInfo
    from niworkflows.interfaces.nilearn import NILEARN_VERSION

    from fmripost_aroma.interfaces.bids import DerivativesDataSink
    from fmripost_aroma.interfaces.reportlets import AboutSummary, SubjectSummary
    from fmripost_aroma.utils.collect import drop_echo

    spaces = config.workflow.spaces

    workflow = Workflow(name=f'sub_{subject_id}_wf')
    workflow.__desc__ = f"""
Results included in this manuscript come from postprocessing
performed using *fMRIPost-AROMA* {config.environment.version} (@ica_aroma),
which is based on *Nipype* {config.environment.nipype_version}
(@nipype1; @nipype2; RRID:SCR_002502).

"""
    workflow.__postdesc__ = f"""

Many internal operations of *fMRIPost-AROMA* use
*Nilearn* {NILEARN_VERSION} [@nilearn, RRID:SCR_001362].
For more details of the pipeline, see [the section corresponding
to workflows in *fMRIPost-AROMA*'s documentation]\
(https://fmripost_aroma.readthedocs.io/en/latest/workflows.html \
"FMRIPrep's documentation").


### Copyright Waiver

The above boilerplate text was automatically generated by fMRIPost-AROMA
with the express intention that users should copy and paste this
text into their manuscripts *unchanged*.
It is released under the [CC0]\
(https://creativecommons.org/publicdomain/zero/1.0/) license.

### References

"""
    bold_files = collect_bold_files(subject_id)

    # Make sure we always go through these two checks
    if not bold_files:
        task_id = config.execution.task_id
        raise RuntimeError(
            f'No BOLD images found for participant {subject_id} and '
            f'task {task_id if task_id else "<all>"}. '
            'All workflows require BOLD images. '
            f'Please check your BIDS filters: {config.execution.bids_filters}.'
        )

    config.loggers.workflow.info(
        f'Collected BOLD runs:\n{yaml.dump(bold_files, default_flow_style=False, indent=4)}',
    )

    bids_info = pe.Node(
        BIDSInfo(
            bids_dir=config.execution.bids_dir,
            bids_validate=False,
            in_file=bold_files[0],
        ),
        name='bids_info',
    )

    summary = pe.Node(
        SubjectSummary(
            bold=bold_files,
            std_spaces=spaces.get_spaces(nonstandard=False),
            nstd_spaces=spaces.get_spaces(standard=False),
        ),
        name='summary',
        run_without_submitting=True,
    )
    workflow.connect([(bids_info, summary, [('subject', 'subject_id')])])

    about = pe.Node(
        AboutSummary(version=config.environment.version, command=' '.join(sys.argv)),
        name='about',
        run_without_submitting=True,
    )

    ds_report_summary = pe.Node(
        DerivativesDataSink(
            source_file=drop_echo(bold_files[0]),
            base_directory=config.execution.output_dir,
            desc='summary',
            datatype='figures',
        ),
        name='ds_report_summary',
        run_without_submitting=True,
    )
    workflow.connect([(summary, ds_report_summary, [('out_report', 'in_file')])])

    ds_report_about = pe.Node(
        DerivativesDataSink(
            source_file=drop_echo(bold_files[0]),
            base_directory=config.execution.output_dir,
            desc='about',
            datatype='figures',
        ),
        name='ds_report_about',
        run_without_submitting=True,
    )
    workflow.connect([(about, ds_report_about, [('out_report', 'in_file')])])

    # Append the functional section to the existing anatomical excerpt
    # That way we do not need to stream down the number of bold datasets
    func_pre_desc = f"""
Functional data postprocessing

: For each of the {len(bold_files)} BOLD runs found per subject
(across all tasks and sessions), the following postprocessing was performed.
"""
    workflow.__desc__ += func_pre_desc

    for bold_file in bold_files:
        single_run_wf = init_single_run_wf(bold_file)
        workflow.add_nodes([single_run_wf])

    return clean_datasinks(workflow)


def bold_filters(subject_id: str) -> dict:
    """Build the BIDS filters that select a subject's BOLD runs.

    ``--bids-filter-file`` filters are combined with the subject and, when given,
    ``--task-id``. If both set the task, ``--task-id`` wins, so the command line
    can narrow a shared filter file without editing it.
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
    there is one run per preprocessed BOLD series in the processing space. Both are
    restricted by :func:`bold_filters`.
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


def init_single_run_wf(bold_file):
    """Set up a single-run workflow for fMRIPost-AROMA.

    For a multi-echo run in raw+derivatives mode, ``bold_file`` is the raw first echo.
    It provides the raw metadata and non-steady-state detection, as in fMRIPrep, while
    the run is processed as fMRIPrep's optimally combined series, and its outputs and
    workflows are named without the ``echo`` entity.
    """
    from fmriprep.utils.misc import estimate_bold_mem_usage
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_aroma.utils.collect import collect_run, drop_echo, run_echoes
    from fmripost_aroma.utils.planning import plan_run
    from fmripost_aroma.workflows.aroma import init_denoise_wf, init_ica_aroma_wf
    from fmripost_aroma.workflows.outputs import init_func_fit_reports_wf

    output_spaces = get_output_spaces(config.workflow.spaces)
    omp_nthreads = config.nipype.omp_nthreads

    # Outputs of a multi-echo run describe the combined series, which has no echo
    name_source = drop_echo(bold_file)
    multi_echo = bool(config.execution.derivatives) and len(run_echoes(bold_file)) > 1

    workflow = Workflow(name=_get_wf_name(name_source, 'single_run'))
    workflow.__desc__ = ''

    bold_metadata = config.execution.layout.get_metadata(bold_file)
    mem_gb = estimate_bold_mem_usage(bold_file)[1]

    if config.execution.derivatives:
        fmriprep_dirs = [Path(path) for path in config.execution.derivatives.values()]
    else:
        fmriprep_dirs = [Path(config.execution.bids_dir)]

    run_inputs = collect_run(
        bold_file,
        fmriprep_dirs=fmriprep_dirs,
        references=output_spaces,
        cifti_density=config.workflow.cifti_output or None,
        filters=config.execution.bids_filters,
    )
    _log_run_inputs(run_inputs)

    # fMRIPrep's confounds, or a stand-in rebuilt from its head-motion transforms
    motion_wf, dummy_scans = _init_motion_confounds(
        bold_file=bold_file,
        run_inputs=run_inputs,
        fmriprep_dirs=fmriprep_dirs,
        has_raw_bold=bool(config.execution.derivatives),
    )
    skip_vols = dummy_scans.count
    if motion_wf is not None:
        _absorb_desc(workflow, motion_wf)

    # For every output space and the processing space (MNI152NLin6Asym:res-2), collect
    # fMRIPrep's BOLD series, or generate it from the raw data
    plan = plan_run(
        run_inputs,
        output_spaces,
        has_raw_bold=bool(config.execution.derivatives),
        multi_echo=multi_echo,
        force_resample='resample' in (config.workflow.force or ()),
    )

    # Run ICA-AROMA
    ica_aroma_wf = init_ica_aroma_wf(
        bold_file=name_source,
        metadata=bold_metadata,
        mem_gb=mem_gb,
        sources=space_sources(plan.processing, bold_file=bold_file, run_inputs=run_inputs),
    )
    ica_aroma_wf.inputs.inputnode.skip_vols = skip_vols
    _connect_confounds(workflow, motion_wf, run_inputs, ica_aroma_wf, 'inputnode.confounds')

    buffers, generation = _init_space_buffers(
        workflow,
        plan=plan,
        bold_file=bold_file,
        metadata=bold_metadata,
        run_inputs=run_inputs,
        fmriprep_dirs=fmriprep_dirs,
        omp_nthreads=omp_nthreads,
    )
    mni6_buffer = buffers[plan.processing.key]
    anat2mni6 = run_inputs.anat2std.get('MNI152NLin6Asym')
    anat_dseg = run_inputs.anat.get('dseg')

    workflow.connect([
        (mni6_buffer, ica_aroma_wf, [
            ('bold', 'inputnode.bold_std'),
            ('bold_mask', 'inputnode.bold_mask_std'),
        ]),
    ])  # fmt:skip

    # Generate reportlets. The normalization report overlays the white matter of the
    # anatomical segmentation, warped to MNI152NLin6Asym.
    if anat2mni6 and anat_dseg:
        func_fit_reports_wf = init_func_fit_reports_wf(output_dir=config.execution.output_dir)
        func_fit_reports_wf.inputs.inputnode.source_file = name_source
        func_fit_reports_wf.inputs.inputnode.anat2std_xfm = anat2mni6
        func_fit_reports_wf.inputs.inputnode.anat_dseg = anat_dseg
        workflow.connect([
            (mni6_buffer, func_fit_reports_wf, [
                ('bold', 'inputnode.bold_mni6'),
                ('bold_mask', 'inputnode.bold_mask_mni6'),
            ]),
        ])  # fmt:skip
    else:
        config.loggers.workflow.warning(
            f'No normalization report for {Path(bold_file).name}: fMRIPrep wrote no '
            'anatomical segmentation or anatomical-to-MNI152NLin6Asym transform.'
        )

    # Denoise the BOLD series of every output space with ICA-AROMA's mixing matrix and
    # classifications, after its final resampling (denoising and resampling don't commute)
    # With an empty --output-spaces, nothing is denoised
    if config.workflow.denoise_method and plan.outputs:
        for space_plan in plan.outputs:
            sidecar, sources = denoised_provenance(
                space_plan,
                bold_file=bold_file,
                metadata=bold_metadata,
                run_inputs=run_inputs,
                generation=generation,
                dummy_scans=dummy_scans,
            )
            denoise_wf = init_denoise_wf(
                bold_file=name_source,
                metadata=bold_metadata,
                entities=space_plan.entities,
                # The carpet-plot parcellation is warped into MNI152NLin6Asym
                carpetplots=space_plan.key == plan.processing.key,
                sidecar=sidecar,
                sources=sources,
                name=f'denoise_{_space_slug(space_plan)}_wf',
            )
            denoise_wf.inputs.inputnode.skip_vols = skip_vols
            _connect_confounds(
                workflow,
                motion_wf,
                run_inputs,
                denoise_wf,
                'inputnode.confounds_file',
            )

            workflow.connect([
                (buffers[space_plan.key], denoise_wf, [
                    ('bold', 'inputnode.bold_file'),
                    ('bold_mask', 'inputnode.bold_mask'),
                ]),
                (ica_aroma_wf, denoise_wf, [
                    ('outputnode.mixing', 'inputnode.mixing'),
                    ('outputnode.aroma_features', 'inputnode.classifications'),
                    ('outputnode.mixing_file', 'inputnode.mixing_file'),
                    ('outputnode.metrics_file', 'inputnode.metrics_file'),
                ]),
            ])  # fmt:skip

        spaces_desc = ', '.join(space_plan.key for space_plan in plan.outputs)
        workflow.__desc__ += (
            'The BOLD series of every output space '
            f'({spaces_desc}) was denoised with the same ICA-AROMA mixing matrix and '
            'classifications, after its final resampling.\n'
        )

    # fMRIPrep's CIFTI dense time series is denoised as it was collected: it cannot be
    # generated without surfaces
    cifti_density = config.workflow.cifti_output
    if config.workflow.denoise_method and cifti_density:
        if not run_inputs.cifti:
            raise ValueError(
                f'fMRIPrep wrote no CIFTI dense time series at {cifti_density} '
                f'grayordinates for {Path(bold_file).name}. fMRIPost-AROMA cannot '
                'generate CIFTI outputs: run fMRIPrep with '
                f'--cifti-output {cifti_density}, or drop --cifti-output.'
            )

        sidecar, sources = cifti_provenance(
            run_inputs.cifti,
            metadata=bold_metadata,
            dummy_scans=dummy_scans,
        )
        denoise_cifti_wf = init_denoise_wf(
            bold_file=name_source,
            metadata=bold_metadata,
            entities={'space': 'fsLR', 'density': cifti_density},
            cifti=True,
            sidecar=sidecar,
            sources=sources,
            name=f'denoise_fsLR_den_{cifti_density}_wf',
        )
        denoise_cifti_wf.inputs.inputnode.bold_file = run_inputs.cifti
        denoise_cifti_wf.inputs.inputnode.skip_vols = skip_vols
        _connect_confounds(
            workflow,
            motion_wf,
            run_inputs,
            denoise_cifti_wf,
            'inputnode.confounds_file',
        )
        workflow.connect([
            (ica_aroma_wf, denoise_cifti_wf, [
                ('outputnode.mixing', 'inputnode.mixing'),
                ('outputnode.aroma_features', 'inputnode.classifications'),
                ('outputnode.mixing_file', 'inputnode.mixing_file'),
                ('outputnode.metrics_file', 'inputnode.metrics_file'),
            ]),
        ])  # fmt:skip
        workflow.__desc__ += (
            f"*fMRIPrep*'s CIFTI dense time series ({cifti_density} grayordinates) was "
            'denoised with the same mixing matrix and classifications, at every '
            'grayordinate.\n'
        )

    # Fill-in datasinks seen so far
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_'):
            workflow.get_node(node).inputs.base_directory = config.execution.output_dir
            workflow.get_node(node).inputs.source_file = name_source

    return workflow


def _init_motion_confounds(*, bold_file, run_inputs, fmriprep_dirs, has_raw_bold):
    """Decide where a run's confounds come from, and how many volumes AROMA skips.

    With fMRIPrep's confounds, nothing is built. Without them (``--level minimal`` or
    ``resampling``), a stand-in is rebuilt from fMRIPrep's head-motion transforms, with
    non-steady-state indicators for the volumes fMRIPrep treated as non-steady-state.

    Returns
    -------
    motion_wf
        The workflow that builds the stand-in confounds, or ``None`` when fMRIPrep's
        confounds are used.
    dummy_scans
        The number of initial volumes ICA-AROMA and denoising skip, and its source
        (see :class:`~fmripost_aroma.utils.planning.DummyScans`): ``--dummy-scans``
        (``'user'``) if set, or else the number of non-steady-state volumes in the
        confounds (``'confounds'``, or for the stand-in, how fMRIPrep's count was found).

    """
    from functools import partial

    from fmripost_aroma.utils import fmriprep_records as records
    from fmripost_aroma.utils.planning import (
        DummyScans,
        agreed_setting,
        missing_for_motion,
        resolve_dummy_scans,
    )
    from fmripost_aroma.workflows.confounds import init_motion_confounds_wf

    user_dummy_scans = config.workflow.dummy_scans
    user = None
    if user_dummy_scans is not None:
        user = DummyScans(count=user_dummy_scans, source='user')

    if run_inputs.confounds:
        return None, user or DummyScans(count=get_nss(run_inputs.confounds), source='confounds')

    run_name = Path(bold_file).name
    missing = missing_for_motion(run_inputs)
    if missing:
        raise ValueError(
            f'fMRIPrep wrote no confounds for {run_name}, and its motion parameters '
            f'cannot be reconstructed: missing {", ".join(missing)}.'
        )

    log = config.loggers.workflow
    configs = records.find_fmriprep_configs(fmriprep_dirs, run_inputs.entities)
    # fMRIPrep records its head-motion method only in its configuration. Versions before
    # --hmc-method only had MCFLIRT, which is still the default.
    hmc_method = agreed_setting(configs, 'workflow', 'hmc_method', 'mcflirt')
    if not configs:
        log.warning(
            f'No fmriprep.toml matches {run_name}, so its head-motion method is unknown; '
            f"assuming fMRIPrep's default ({hmc_method}) for the stand-in confounds."
        )

    # Detection needs the raw series, which derivatives-only mode does not have
    if has_raw_bold or agreed_setting(configs, 'workflow', 'dummy_scans') is not None:
        fmriprep_dummy = resolve_dummy_scans(
            fmriprep_configs=configs,
            detect=partial(records.detect_dummy_scans, bold_file) if has_raw_bold else None,
        )
    elif user_dummy_scans is None:
        raise ValueError(
            f'fMRIPrep wrote no confounds for {run_name}, and the number of '
            'non-steady-state volumes cannot be determined without the raw BOLD '
            'series. Set --dummy-scans.'
        )
    else:
        fmriprep_dummy = None

    if fmriprep_dummy is None:
        log.info(
            f'fMRIPrep wrote no confounds for {run_name}, and its non-steady-state volumes '
            'are unknown; the stand-in confounds have no non-steady-state indicators.'
        )
    else:
        log.info(
            f'fMRIPrep wrote no confounds for {run_name}; rebuilding its motion parameters '
            f'({hmc_method}) with {fmriprep_dummy.count} non-steady-state volumes '
            f'({fmriprep_dummy.source}).'
        )

    motion_wf = init_motion_confounds_wf(
        hmc_xfm=run_inputs.hmc,
        hmc_boldref=run_inputs.boldrefs['hmc'],
        hmc_method=hmc_method,
        hmc_method_assumed=not configs,
        dummy_scans=fmriprep_dummy.count if fmriprep_dummy else None,
    )
    return motion_wf, user or fmriprep_dummy


def _connect_confounds(workflow, motion_wf, run_inputs, target_wf, field):
    """Feed fMRIPrep's confounds, or the stand-in built by ``motion_wf``, to ``field``."""
    if motion_wf is None:
        node, name = field.rsplit('.', 1)
        setattr(target_wf.get_node(node).inputs, name, run_inputs.confounds)
        return

    workflow.connect([(motion_wf, target_wf, [('outputnode.confounds_file', field)])])


def _init_space_buffers(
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
            name=f'buffer_{_space_slug(space_plan)}',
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

    generation = _resolve_generation(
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
    _absorb_desc(workflow, bold_minimal_wf)
    for space_plan in plan.generated:
        bold_resample_wf = _init_generate_wf(
            plan=space_plan,
            generation=generation,
            bold_file=bold_file,
            metadata=metadata,
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
        )
        _absorb_desc(workflow, bold_resample_wf)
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
class _Generation:
    """How fMRIPrep processed a run, to replay when generating its output spaces."""

    #: Slice-timing decision (:class:`~fmripost_aroma.utils.planning.StcDecision`)
    stc: object
    stc_skip_vols: int | None
    jacobian: bool
    fallback_trt: float | str | None
    #: Where the Jacobian decision came from
    jacobian_source: str = 'no fieldmap'


def denoised_provenance(
    space_plan,
    *,
    bold_file,
    metadata,
    run_inputs,
    generation,
    dummy_scans,
):
    """Return the sidecar and the source files of the denoised series of one space.

    A collected series keeps the timing fMRIPrep recorded in its sidecar. A generated
    series gets timing from the raw metadata and the replayed slice-timing decision,
    and records where that decision and the Jacobian decision came from.

    Returns
    -------
    sidecar
        Metadata of the denoised series, without ``Sources``.
    sources
        Paths of the files the series was computed from, before ICA-AROMA's mixing
        matrix and classifications.

    """
    from fmripost_aroma.utils import fmriprep_records as records
    from fmripost_aroma.utils.sidecars import (
        collected_timing,
        denoised_metadata,
        timing_metadata,
    )

    if space_plan.action == 'collect':
        sidecar_file = _sidecar_path(space_plan.bold)
        fmriprep_sidecar = None
        if sidecar_file.is_file():
            fmriprep_sidecar = records.load_sidecars([sidecar_file])[str(sidecar_file)]

        sidecar = denoised_metadata(
            collected_timing(fmriprep_sidecar) or _raw_timing(metadata),
            dummy_scans=dummy_scans.count,
            dummy_scans_source=dummy_scans.source,
        )
        return sidecar, space_sources(space_plan, bold_file=bold_file, run_inputs=run_inputs)

    stc = generation.stc
    timing = timing_metadata(
        metadata,
        slice_timing_corrected=stc.apply,
        start_time=stc.tzero if stc.apply else None,
    )
    sidecar = denoised_metadata(
        timing,
        dummy_scans=dummy_scans.count,
        dummy_scans_source=dummy_scans.source,
        stc_source=stc.source,
        jacobian=generation.jacobian if run_inputs.fmap_id else None,
        jacobian_source=generation.jacobian_source if run_inputs.fmap_id else None,
    )
    return sidecar, space_sources(space_plan, bold_file=bold_file, run_inputs=run_inputs)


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


def _absorb_desc(workflow, child):
    """Move a nested workflow's boilerplate into its parent's, in order.

    The citation boilerplate also visits nested workflows, so the text is cleared
    from ``child`` to be written once.
    """
    workflow.__desc__ = (workflow.__desc__ or '') + (child.__desc__ or '')
    child.__desc__ = ''


def cifti_provenance(cifti_file, *, metadata, dummy_scans):
    """Return the sidecar and the source files of a denoised CIFTI dense time series.

    The description of the grayordinates and the timing are kept from fMRIPrep's
    sidecar, which denoising does not change.

    Returns
    -------
    sidecar
        Metadata of the denoised series, without ``Sources``.
    sources
        Paths of the files the series was computed from, before ICA-AROMA's mixing
        matrix and classifications.

    """
    from fmripost_aroma.utils import fmriprep_records as records
    from fmripost_aroma.utils.sidecars import collected_timing, denoised_metadata

    # BIDS (and fMRIPrep) name the sidecar without the .dtseries extension; older
    # fMRIPrep versions kept it
    path = Path(cifti_file)
    stem = path.name.split('.', 1)[0]
    fmriprep_sidecar = {}
    for sidecar_file in (path.with_name(f'{stem}.json'), path.with_name(f'{stem}.dtseries.json')):
        if sidecar_file.is_file():
            fmriprep_sidecar = records.load_sidecars([sidecar_file])[str(sidecar_file)]
            break

    kept = {
        key: value
        for key, value in fmriprep_sidecar.items()
        if key not in ('Sources', 'RawSources')
    }
    sidecar = denoised_metadata(
        collected_timing(fmriprep_sidecar) or _raw_timing(metadata),
        dummy_scans=dummy_scans.count,
        dummy_scans_source=dummy_scans.source,
    )
    return {**kept, **sidecar}, [cifti_file]


def _sidecar_path(image):
    """Return the JSON sidecar path of a NIfTI image.

    Examples
    --------
    >>> str(_sidecar_path('/data/sub-01_bold.nii.gz'))
    '/data/sub-01_bold.json'
    >>> str(_sidecar_path('/data/sub-01_bold.nii'))
    '/data/sub-01_bold.json'

    """
    path = Path(image)
    stem = path.name.removesuffix('.gz').removesuffix('.nii')
    return path.with_name(f'{stem}.json')


def _raw_timing(metadata):
    """Timing of a series whose slice-timing correction is unrecorded: no STC fields."""
    return {
        key: metadata[key]
        for key in ('RepetitionTime', 'VolumeTiming', 'DelayTime', 'AcquisitionDuration')
        if key in metadata
    }


def _resolve_generation(*, bold_file, metadata, run_inputs, fmriprep_dirs):
    """Resolve how fMRIPrep processed a run, from its records and the overrides."""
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
    log.info(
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
            _estimator_methods,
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
    log.info(f'Jacobian modulation ({jacobian.source}): {jacobian.apply}')

    return _Generation(
        stc=stc,
        stc_skip_vols=stc_skip_vols,
        jacobian=jacobian.apply,
        fallback_trt=agreed_setting(configs, 'workflow', 'fallback_total_readout_time'),
        jacobian_source=jacobian.source,
    )


def _init_generate_wf(*, plan, generation, bold_file, metadata, run_inputs, omp_nthreads):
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
        name=f'bold_{_space_slug(plan)}_wf',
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


def get_output_spaces(spaces):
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
    from fmripost_aroma.utils.planning import output_entities

    references = spaces.cached.references if spaces.is_cached() else spaces.references
    surfaces = [str(ref) for ref in references if ref.dim != 3]
    if surfaces:
        raise ValueError(
            f'Surface and CIFTI output spaces are not supported: {", ".join(surfaces)}.'
        )

    requested = {}
    for ref in references:
        entities = tuple(sorted(output_entities(ref.space, ref.spec).items()))
        if entities in requested:
            config.loggers.workflow.warning(
                f'Output space {ref} writes the same files as {requested[entities]}; '
                'it is requested once.'
            )
            continue

        requested[entities] = ref

    return [(ref.space, dict(ref.spec)) for ref in requested.values()]


def _space_slug(plan):
    """Return a node-name-safe label of a space, e.g. ``MNI152NLin6Asym_res_2``."""
    return re.sub(r'[^0-9a-zA-Z]+', '_', plan.key).strip('_')


def _estimator_methods(*, run_inputs, bold_file, configs):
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


def _log_run_inputs(run_inputs):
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


def _prefix(subid):
    return subid if subid.startswith('sub-') else f'sub-{subid}'


def clean_datasinks(workflow: pe.Workflow) -> pe.Workflow:
    """Overwrite ``out_path_base`` of smriprep's DataSinks."""
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_'):
            workflow.get_node(node).interface.out_path_base = ''
    return workflow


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
