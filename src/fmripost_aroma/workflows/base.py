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

import json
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

            from fmripost_aroma.workflows.tests import mock_config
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

            from fmripost_aroma.workflows.tests import mock_config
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
        -   Confounds file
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
    from fmripost_aroma.utils.collect import collect_runs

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
    entities = {**(config.execution.bids_filters or {}), 'subject': subject_id}

    if config.execution.derivatives:
        # Raw dataset + derivatives dataset: one run per raw BOLD series
        config.loggers.workflow.info('Raw+derivatives workflow mode enabled')
        bold_files = config.execution.layout.get(
            return_type='file',
            **{
                **entities,
                'datatype': 'func',
                'echo': None,
                'part': ['mag', None],
                'suffix': 'bold',
                'extension': ['.nii.gz', '.nii'],
            },
        )
    else:
        # Derivatives dataset only: one run per BOLD series in the processing space
        config.loggers.workflow.info('Derivatives-only workflow mode enabled')
        bold_files = collect_runs(
            subject_id,
            fmriprep_dir=config.execution.bids_dir,
            filters=entities,
        )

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
            source_file=bold_files[0],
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
            source_file=bold_files[0],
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


def init_single_run_wf(bold_file):
    """Set up a single-run workflow for fMRIPost-AROMA."""
    from fmriprep.utils.misc import estimate_bold_mem_usage
    from nipype.interfaces import utility as niu
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_aroma.utils.collect import PROCESSING_SPACE, collect_run
    from fmripost_aroma.utils.planning import plan_run
    from fmripost_aroma.workflows.aroma import init_denoise_wf, init_ica_aroma_wf
    from fmripost_aroma.workflows.outputs import init_func_fit_reports_wf

    spaces = config.workflow.spaces
    omp_nthreads = config.nipype.omp_nthreads

    workflow = Workflow(name=_get_wf_name(bold_file, 'single_run'))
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
        references=[(ref.space, ref.spec) for ref in spaces.references if ref.dim == 3],
        filters=config.execution.bids_filters,
    )
    _log_run_inputs(run_inputs)

    if config.execution.derivatives and not run_inputs.confounds:
        if config.workflow.dummy_scans is None:
            raise ValueError(
                'No confounds detected. '
                'Automatical dummy scan detection cannot be performed. '
                'Please set the `--dummy-scans` flag explicitly.'
            )

        # TODO: Calculate motion parameters from motion correction transform
        raise ValueError('Motion parameters cannot be extracted from transforms yet.')

    if config.workflow.dummy_scans is not None:
        skip_vols = config.workflow.dummy_scans
    else:
        if not run_inputs.confounds:
            raise ValueError(
                'No confounds detected. '
                'Automatical dummy scan detection cannot be performed. '
                'Please set the `--dummy-scans` flag explicitly.'
            )
        skip_vols = get_nss(run_inputs.confounds)

    # Run ICA-AROMA
    ica_aroma_wf = init_ica_aroma_wf(bold_file=bold_file, metadata=bold_metadata, mem_gb=mem_gb)
    ica_aroma_wf.inputs.inputnode.confounds = run_inputs.confounds
    ica_aroma_wf.inputs.inputnode.skip_vols = skip_vols

    mni6_buffer = pe.Node(niu.IdentityInterface(fields=['bold', 'bold_mask']), name='mni6_buffer')

    # Collect the processing space from fMRIPrep, or generate it from the raw data.
    # Other output spaces come later; plan_run already checks them.
    plan = plan_run(
        run_inputs,
        [PROCESSING_SPACE],
        has_raw_bold=bool(config.execution.derivatives),
        force_resample=config.workflow.force_resample,
    )
    mni6 = plan.processing
    anat2mni6 = run_inputs.anat2std.get('MNI152NLin6Asym')
    if mni6.action == 'collect':
        workflow.__desc__ += """\
Preprocessed BOLD series in MNI152NLin6Asym:res-2 space were collected for ICA-AROMA
classification.
"""
        mni6_buffer.inputs.bold = mni6.bold
        mni6_buffer.inputs.bold_mask = mni6.mask
    else:
        bold_resample_wf = _init_generate_wf(
            bold_file=bold_file,
            metadata=bold_metadata,
            run_inputs=run_inputs,
            plan=mni6,
            fmriprep_dirs=fmriprep_dirs,
            omp_nthreads=omp_nthreads,
            name='bold_MNI6_wf',
        )
        workflow.__desc__ += bold_resample_wf.__desc__
        workflow.connect([
            (bold_resample_wf, mni6_buffer, [
                ('outputnode.bold', 'bold'),
                ('outputnode.bold_mask', 'bold_mask'),
            ]),
        ])  # fmt:skip

    workflow.connect([
        (mni6_buffer, ica_aroma_wf, [
            ('bold', 'inputnode.bold_std'),
            ('bold_mask', 'inputnode.bold_mask_std'),
        ]),
    ])  # fmt:skip

    # Generate reportlets
    func_fit_reports_wf = init_func_fit_reports_wf(output_dir=config.execution.output_dir)
    func_fit_reports_wf.inputs.inputnode.source_file = bold_file
    func_fit_reports_wf.inputs.inputnode.anat2std_xfm = anat2mni6
    func_fit_reports_wf.inputs.inputnode.anat_dseg = run_inputs.anat.get('dseg')
    workflow.connect([(mni6_buffer, func_fit_reports_wf, [('bold', 'inputnode.bold_mni6')])])

    if config.workflow.denoise_method:
        # Now denoise the output-space BOLD data using ICA-AROMA
        denoise_wf = init_denoise_wf(bold_file=bold_file, metadata=bold_metadata)
        denoise_wf.inputs.inputnode.skip_vols = skip_vols
        denoise_wf.inputs.inputnode.space = 'MNI152NLin6Asym'
        denoise_wf.inputs.inputnode.res = '2'
        denoise_wf.inputs.inputnode.confounds_file = run_inputs.confounds

        workflow.connect([
            (mni6_buffer, denoise_wf, [
                ('bold', 'inputnode.bold_file'),
                ('bold_mask', 'inputnode.bold_mask'),
            ]),
            (ica_aroma_wf, denoise_wf, [
                ('outputnode.mixing', 'inputnode.mixing'),
                ('outputnode.aroma_features', 'inputnode.classifications'),
            ]),
        ])  # fmt:skip

    # Fill-in datasinks seen so far
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_'):
            workflow.get_node(node).inputs.base_directory = config.execution.output_dir
            workflow.get_node(node).inputs.source_file = bold_file

    return workflow


def _init_generate_wf(
    *,
    bold_file,
    metadata,
    run_inputs,
    plan,
    fmriprep_dirs,
    omp_nthreads,
    name,
):
    """Resolve how fMRIPrep processed a run, and build the workflow that replays it."""
    from functools import partial

    import nibabel as nb

    from fmripost_aroma.interfaces.nipost import estimate_resample_mem_gb
    from fmripost_aroma.utils import fmriprep_records as records
    from fmripost_aroma.utils.planning import (
        agreed_setting,
        resolve_dummy_scans,
        resolve_jacobian,
        resolve_stc,
    )
    from fmripost_aroma.workflows.resampling import get_target_ref, init_bold_resample_wf

    configs = records.find_fmriprep_configs(fmriprep_dirs, run_inputs.entities)
    log = config.loggers.workflow
    log.info(
        f'fMRIPrep configurations of {Path(bold_file).name}: {", ".join(configs) or "none found"}'
    )

    stc = resolve_stc(
        metadata,
        preproc_sidecars=records.load_sidecars(run_inputs.preproc_sidecars),
        fmriprep_configs=configs,
        override=config.workflow.fmriprep_stc,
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
        override=config.workflow.fmap_jacobian,
    )
    log.info(f'Jacobian modulation ({jacobian.source}): {jacobian.apply}')

    target_ref = get_target_ref(plan)
    mem_gb = estimate_resample_mem_gb(
        nb.load(bold_file).shape,
        nb.load(target_ref).shape,
        fieldmap=bool(run_inputs.fmap_id),
        jacobian=jacobian.apply,
    )
    return init_bold_resample_wf(
        bold_file=bold_file,
        metadata=metadata,
        run_inputs=run_inputs,
        plan=plan,
        target_ref=target_ref,
        stc=stc,
        stc_skip_vols=stc_skip_vols,
        jacobian=jacobian.apply,
        fallback_trt=agreed_setting(configs, 'workflow', 'fallback_total_readout_time'),
        omp_nthreads=omp_nthreads,
        mem_gb=mem_gb,
        name=name,
    )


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
