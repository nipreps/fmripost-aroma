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

import sys
from copy import deepcopy
from pathlib import Path

import yaml
from fmripost.workflows.runs import estimate_datasink_mem_gb, output_shape
from nipype.pipeline import engine as pe
from packaging.version import Version

from fmripost_aroma import config
from fmripost_aroma.utils.utils import _get_wf_name
from fmripost_aroma.workflows.runs import (
    absorb_desc,
    clean_datasinks,
    collect_bold_files,
    fmriprep_dirs,
    get_nss,
    init_space_buffers,
    log_run_inputs,
    space_slug,
    space_sources,
)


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
    from fmripost.utils.collect import drop_echo
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSInfo
    from niworkflows.interfaces.nilearn import NILEARN_VERSION

    from fmripost_aroma.interfaces.bids import DerivativesDataSink
    from fmripost_aroma.interfaces.reportlets import AboutSummary, SubjectSummary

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
        sessions = config.execution.session_label
        echo_idx = config.execution.echo_idx
        raise RuntimeError(
            f'No BOLD images found for participant {subject_id}, '
            f'session {", ".join(sessions) if sessions else "<all>"}, '
            f'task {task_id if task_id else "<all>"} and '
            f'echo {"<all>" if echo_idx is None else echo_idx}. '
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
        mem_gb=estimate_datasink_mem_gb(),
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
        mem_gb=estimate_datasink_mem_gb(),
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


def init_single_run_wf(bold_file):
    """Set up a single-run workflow for fMRIPost-AROMA.

    For a multi-echo run in raw+derivatives mode, ``bold_file`` is the raw first echo.
    It provides the raw metadata and non-steady-state detection, as in fMRIPrep, while
    the run is processed as fMRIPrep's optimally combined series, and its outputs and
    workflows are named without the ``echo`` entity.
    """
    from fmripost.utils.collect import collect_run, drop_echo, run_echoes
    from fmripost.utils.misc import estimate_bold_mem_usage
    from fmripost.utils.planning import get_output_spaces, plan_run
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_aroma.utils.processing import PROCESSING_SPACE, REQUIRED_REFERENCES
    from fmripost_aroma.workflows.aroma import init_denoise_wf, init_ica_aroma_wf
    from fmripost_aroma.workflows.outputs import init_func_fit_reports_wf

    output_spaces = get_output_spaces(config.workflow.spaces, allow_surfaces=True)
    cifti_density = config.workflow.cifti_output or None
    omp_nthreads = config.nipype.omp_nthreads

    # Outputs of a multi-echo run describe the combined series, which has no echo
    # entity, unless one echo is processed on its own (--echo-idx)
    echo_idx = config.execution.echo_idx
    name_source = drop_echo(bold_file) if echo_idx is None else str(bold_file)
    multi_echo = (
        echo_idx is None and bool(config.execution.derivatives) and len(run_echoes(bold_file)) > 1
    )

    workflow = Workflow(name=_get_wf_name(name_source, 'single_run'))
    workflow.__desc__ = ''

    bold_metadata = config.execution.layout.get_metadata(bold_file)
    n_volumes, mem_gb = estimate_bold_mem_usage(bold_file)

    datasets = fmriprep_dirs()
    run_inputs = collect_run(
        bold_file,
        fmriprep_dirs=datasets,
        processing_space=PROCESSING_SPACE,
        required_references=REQUIRED_REFERENCES,
        references=output_spaces,
        cifti_density=cifti_density,
        filters=config.execution.bids_filters,
        echo_idx=echo_idx,
    )
    log_run_inputs(run_inputs)

    # fMRIPrep's confounds, or a stand-in rebuilt from its head-motion transforms
    motion_wf, dummy_scans = _init_motion_confounds(
        bold_file=bold_file,
        run_inputs=run_inputs,
        fmriprep_dirs=datasets,
        has_raw_bold=bool(config.execution.derivatives),
    )
    skip_vols = dummy_scans.count
    if motion_wf is not None:
        absorb_desc(workflow, motion_wf)

    # For every output space (volumes, surfaces and the CIFTI file) and the processing
    # space (MNI152NLin6Asym:res-2), collect fMRIPrep's BOLD series, or generate it from
    # the raw data. Surfaces are sampled from the series in the anatomical reference.
    plan = plan_run(
        run_inputs,
        output_spaces,
        processing_space=PROCESSING_SPACE,
        required_references=REQUIRED_REFERENCES,
        has_raw_bold=bool(config.execution.derivatives),
        multi_echo=multi_echo,
        force_resample='resample' in (config.workflow.force or ()),
        ignore_goodvoxels='goodvoxels' in (config.workflow.ignore or ()),
        cifti_density=cifti_density,
    )
    collected_cifti = [
        space_plan.key
        for space_plan in plan.outputs
        if space_plan.kind == 'cifti' and space_plan.action == 'collect'
    ]
    if 'goodvoxels' in (config.workflow.ignore or ()) and collected_cifti:
        # plan_run warns about the surfaces only
        config.loggers.workflow.warning(
            '--ignore goodvoxels has no effect on the CIFTI file collected from fMRIPrep '
            f'({collected_cifti[0]}); use --force resample to generate it.'
        )

    # Run ICA-AROMA
    ica_aroma_wf = init_ica_aroma_wf(
        bold_file=name_source,
        metadata=bold_metadata,
        mem_gb=mem_gb,
        sources=space_sources(plan.processing, bold_file=bold_file, run_inputs=run_inputs),
        bold_shape=output_shape(plan.processing, run_inputs, n_volumes),
    )
    ica_aroma_wf.inputs.inputnode.skip_vols = skip_vols
    _connect_confounds(workflow, motion_wf, run_inputs, ica_aroma_wf, 'inputnode.confounds')

    buffers, generation = init_space_buffers(
        workflow,
        plan=plan,
        bold_file=bold_file,
        metadata=bold_metadata,
        run_inputs=run_inputs,
        fmriprep_dirs=datasets,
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
    # With an empty --output-spaces and no --cifti-output, nothing is denoised
    if config.workflow.denoise_method and plan.outputs:
        for space_plan in plan.outputs:
            kind = _series_kind(space_plan)
            sidecar, sources = denoised_provenance(
                space_plan,
                bold_file=bold_file,
                metadata=bold_metadata,
                run_inputs=run_inputs,
                generation=generation,
                dummy_scans=dummy_scans,
                run_plan=plan,
            )
            # A generated CIFTI file describes its grayordinates in a JSON file
            metadata_file = kind == 'cifti' and space_plan.action == 'generate'
            denoise_wf = init_denoise_wf(
                bold_file=name_source,
                metadata=bold_metadata,
                entities=space_plan.entities,
                # The carpet-plot parcellation is aligned to MNI152NLin6Asym, and a
                # CIFTI file is plotted by grayordinate structure
                carpetplots=kind == 'cifti' or space_plan.key == plan.processing.key,
                kind=kind,
                sidecar=sidecar,
                metadata_file=metadata_file,
                sources=sources,
                bold_shape=output_shape(space_plan, run_inputs, n_volumes),
                name=f'denoise_{space_slug(space_plan)}_wf',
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
                # A copy: nipype keeps this list, and empties it when it runs the workflow
                (buffers[space_plan.key], denoise_wf, list(_BUFFER_INPUTS[kind])),
                (ica_aroma_wf, denoise_wf, [
                    ('outputnode.mixing', 'inputnode.mixing'),
                    ('outputnode.aroma_features', 'inputnode.classifications'),
                    ('outputnode.mixing_file', 'inputnode.mixing_file'),
                    ('outputnode.metrics_file', 'inputnode.metrics_file'),
                ]),
            ])  # fmt:skip
            if metadata_file:
                workflow.connect([
                    (buffers[space_plan.key], denoise_wf, [
                        ('cifti_metadata', 'inputnode.metadata_file'),
                    ]),
                ])  # fmt:skip

        spaces_desc = ', '.join(space_plan.key for space_plan in plan.outputs)
        workflow.__desc__ += (
            'The BOLD series of every output space '
            f'({spaces_desc}) was denoised with the same ICA-AROMA mixing matrix and '
            'classifications, after its final resampling: within the brain mask for '
            'volumes, at every vertex for surfaces (each hemisphere on its own), and at '
            'every grayordinate for the CIFTI dense time series.\n'
        )

    return clean_datasinks(workflow, source_file=name_source)


#: How a denoising workflow takes the series of each kind of buffer
_BUFFER_INPUTS = {
    'volume': [('bold', 'inputnode.bold_file'), ('bold_mask', 'inputnode.bold_mask')],
    'surface': [('bold_gifti', 'inputnode.bold_file')],
    'cifti': [('bold_cifti', 'inputnode.bold_file')],
}


def _series_kind(space_plan):
    """Return the kind of a space's BOLD series: ``'volume'``, ``'surface'`` or ``'cifti'``.

    Examples
    --------
    >>> from fmripost.utils.planning import SpacePlan
    >>> _series_kind(SpacePlan('fsnative', {}, 'collect', 'surface'))
    'surface'
    >>> _series_kind(SpacePlan('fsLR', {'den': '91k'}, 'collect', 'cifti'))
    'cifti'
    >>> _series_kind(SpacePlan('T1w', {}, 'collect', 'anat'))
    'volume'

    """
    return space_plan.kind if space_plan.kind in ('surface', 'cifti') else 'volume'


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
        (see :class:`~fmripost.utils.planning.DummyScans`): ``--dummy-scans``
        (``'user'``) if set, or else the number of non-steady-state volumes in the
        confounds (``'confounds'``, or for the stand-in, how fMRIPrep's count was found).

    """
    from functools import partial

    from fmripost.utils import fmriprep_records as records
    from fmripost.utils.planning import (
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


def denoised_provenance(
    space_plan,
    *,
    bold_file,
    metadata,
    run_inputs,
    generation,
    dummy_scans,
    run_plan=None,
):
    """Return the sidecar and the source files of the denoised series of one space.

    A collected series keeps the timing fMRIPrep recorded in its sidecar; a collected
    CIFTI file also keeps its description of the grayordinates (see
    :func:`cifti_provenance`). So does a volume made from fMRIPrep's multi-echo series in
    the BOLD reference (``source='boldref'``), with that series' sidecar. Any other
    generated volume gets timing from the raw metadata and the replayed slice-timing
    decision, and records where that decision and the Jacobian decision came from.
    A generated surface or CIFTI file has the timing of the volume it was sampled from
    (the anatomical reference's, or MNI152NLin6Asym's), so it needs ``run_plan``.

    Returns
    -------
    sidecar
        Metadata of the denoised series, without ``Sources``.
    sources
        Paths of the files the series was computed from, before ICA-AROMA's mixing
        matrix and classifications.

    """
    from fmripost.utils import fmriprep_records as records

    from fmripost_aroma.utils.sidecars import (
        collected_timing,
        denoised_metadata,
        timing_metadata,
    )

    sources = space_sources(
        space_plan,
        bold_file=bold_file,
        run_inputs=run_inputs,
        run_plan=run_plan,
    )
    kind = _series_kind(space_plan)
    if kind == 'cifti' and space_plan.action == 'collect':
        return cifti_provenance(space_plan.bold, metadata=metadata, dummy_scans=dummy_scans)

    if kind != 'volume' and space_plan.action == 'generate':
        if run_plan is None:
            raise ValueError(f'The provenance of {space_plan.key} needs the run plan.')

        # A CIFTI file depends on an fsLR surface and on the MNI152NLin6Asym series
        plans = {plan.key: plan for plan in run_plan.spaces}
        sidecar, _ = denoised_provenance(
            plans[space_plan.depends_on[-1]],
            bold_file=bold_file,
            metadata=metadata,
            run_inputs=run_inputs,
            generation=generation,
            dummy_scans=dummy_scans,
            run_plan=run_plan,
        )
        return sidecar, sources

    if space_plan.action == 'collect' or space_plan.source == 'boldref':
        if space_plan.action == 'generate':
            # fMRIPrep's combined series, or its echoes, which share their timing
            series = space_plan.boldref_bold or run_inputs.echoes[0]
        elif kind == 'surface':
            # fMRIPrep writes one sidecar per hemisphere, with the same timing
            series = space_plan.bold['L']
        else:
            series = space_plan.bold

        sidecar_file = _sidecar_path(series)
        fmriprep_sidecar = None
        if sidecar_file.is_file():
            fmriprep_sidecar = records.load_sidecars([sidecar_file])[str(sidecar_file)]

        sidecar = denoised_metadata(
            collected_timing(fmriprep_sidecar) or _raw_timing(metadata),
            dummy_scans=dummy_scans.count,
            dummy_scans_source=dummy_scans.source,
        )
        return sidecar, sources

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
    return sidecar, sources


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
    from fmripost.utils import fmriprep_records as records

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
    """Return the JSON sidecar path of a NIfTI or GIFTI image.

    Examples
    --------
    >>> str(_sidecar_path('/data/sub-01_bold.nii.gz'))
    '/data/sub-01_bold.json'
    >>> str(_sidecar_path('/data/sub-01_bold.nii'))
    '/data/sub-01_bold.json'
    >>> str(_sidecar_path('/data/sub-01_hemi-L_space-fsnative_bold.func.gii'))
    '/data/sub-01_hemi-L_space-fsnative_bold.json'

    """
    path = Path(image)
    stem = path.name.split('.', 1)[0]
    return path.with_name(f'{stem}.json')


def _raw_timing(metadata):
    """Timing of a series whose slice-timing correction is unrecorded: no STC fields."""
    return {
        key: metadata[key]
        for key in ('RepetitionTime', 'VolumeTiming', 'DelayTime', 'AcquisitionDuration')
        if key in metadata
    }
