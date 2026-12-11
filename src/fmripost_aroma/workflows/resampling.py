"""Generate BOLD series fMRIPrep did not write, from the raw data, in one resampling step.

The raw series is validated and slice-timing corrected once per run
(:func:`init_bold_minimal_wf`), then resampled in one step into each output space that
must be generated (:func:`init_bold_resample_wf`).

.. autofunction:: init_bold_minimal_wf
.. autofunction:: init_bold_resample_wf
.. autofunction:: get_target_grid
.. autoclass:: TargetGrid

"""

from __future__ import annotations

import dataclasses

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_aroma.utils.collect import RunInputs
from fmripost_aroma.utils.planning import SpacePlan, StcDecision, is_native_resolution


@dataclasses.dataclass(frozen=True)
class TargetGrid:
    """The grid a space is resampled to, as fMRIPrep's ``GenerateSamplingReference`` gets it."""

    #: Image whose grid is the target, or whose extent the target covers (``keep_native``)
    fixed_image: str
    #: Mask that clips the field of view of a ``keep_native`` grid
    fov_mask: str | None = None
    #: Sample the extent of ``fixed_image`` at the resolution of the BOLD reference
    keep_native: bool = False


def get_target_grid(plan: SpacePlan, run_inputs: RunInputs) -> TargetGrid:
    """Return the grid of an output space, as fMRIPrep chooses it.

    Templates are selected with smriprep's ``fetch_template_files``, as fMRIPrep selects
    them (falling back to an available resolution).

    - Template spaces with a resolution: the template's T1w image at that resolution
      (and cohort).
    - Template spaces without a resolution (or ``res-native``): the extent of the
      template's 1 mm T1w image, clipped to its brain mask, at the resolution of the
      BOLD reference.
    - ``T1w``/``anat``: the extent of the anatomical reference, clipped to its brain
      mask, at the resolution of the BOLD reference.
    - ``func``/``boldref``: the run's coregistration BOLD reference.
    """
    if plan.kind == 'func':
        return TargetGrid(fixed_image=run_inputs.boldrefs['run'])

    if plan.kind == 'anat':
        reference = run_inputs.anat.get('t1w_preproc')
        if plan.space == 'anat':
            reference = reference or run_inputs.anat.get('t2w_preproc')

        return TargetGrid(
            fixed_image=reference,
            fov_mask=run_inputs.anat.get('mask'),
            keep_native=True,
        )

    # As smriprep's template iterator: res-1 for native resolution (_no_native)
    native = is_native_resolution(plan.spec)
    files = _template_files(plan, 1 if native else plan.spec['res'])
    if native:
        return TargetGrid(fixed_image=files['t1w'], fov_mask=files['mask'], keep_native=True)

    return TargetGrid(fixed_image=files['t1w'])


def _template_files(plan: SpacePlan, res) -> dict:
    """Select the template's T1w image and brain mask as fMRIPrep does, with fallbacks."""
    from smriprep.interfaces.templateflow import fetch_template_files

    specs = {'resolution': int(res) if str(res).isdigit() else res}
    if 'cohort' in plan.spec:
        specs['cohort'] = plan.spec['cohort']

    files = fetch_template_files(plan.space, specs)
    for name in ('t1w', 'mask'):
        if not files[name] or isinstance(files[name], list):
            raise ValueError(f'No single TemplateFlow {name} image of {plan.key}: {files[name]}')

    return {name: str(files[name]) for name in ('t1w', 'mask')}


def init_bold_minimal_wf(
    *,
    bold_file: str,
    metadata: dict,
    stc: StcDecision,
    stc_skip_vols: int | None,
    name: str = 'bold_minimal_wf',
):
    """Validate the raw BOLD series and slice-timing correct it as fMRIPrep did.

    Parameters
    ----------
    bold_file
        Raw BOLD series.
    metadata
        Metadata of the raw BOLD series.
    stc
        fMRIPrep's slice-timing decision for the run.
    stc_skip_vols
        Initial volumes 3dTshift ignores, as fMRIPrep passed them; required if
        ``stc.apply``.

    Outputs
    -------
    bold_minimal
        The series every output space is resampled from.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.header import ValidateImage

    workflow = Workflow(name=name)
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold_minimal']), name='outputnode')
    validate_bold = pe.Node(ValidateImage(in_file=bold_file), name='validate_bold')

    if not stc.apply:
        workflow.connect([(validate_bold, outputnode, [('out_file', 'bold_minimal')])])
        reason = {
            'ignore': 'as requested with `--ignore slicetiming`',
            'fmriprep defaults': 'as its metadata have no slice timing',
        }.get(stc.source, 'as *fMRIPrep* had not corrected it')
        workflow.__desc__ = f'The raw BOLD series was not slice-time corrected, {reason}. '
        return workflow

    from fmriprep.workflows.bold.stc import TShift
    from niworkflows.interfaces.header import CopyXForm

    if stc_skip_vols is None:
        raise ValueError('Slice-timing correction requires the number of dummy scans.')

    # Mirrors fMRIPrep's init_bold_stc_wf (fmriprep/workflows/bold/stc.py), with the
    # reference time fMRIPrep used instead of fMRIPost-AROMA's configuration
    slice_timing_correction = pe.Node(
        TShift(
            outputtype='NIFTI_GZ',
            tr=f'{metadata["RepetitionTime"]}s',
            slice_timing=list(stc.slice_timing),
            slice_encoding_direction=metadata.get('SliceEncodingDirection', 'k'),
            tzero=stc.tzero,
            ignore=stc_skip_vols,
        ),
        name='slice_timing_correction',
    )
    copy_xform = pe.Node(CopyXForm(), name='copy_xform', mem_gb=0.1)
    workflow.connect([
        (validate_bold, slice_timing_correction, [('out_file', 'in_file')]),
        (slice_timing_correction, copy_xform, [('out_file', 'in_file')]),
        (validate_bold, copy_xform, [('out_file', 'hdr_file')]),
        (copy_xform, outputnode, [('out_file', 'bold_minimal')]),
    ])  # fmt:skip
    reason = {
        'force': 'as requested with `--force slicetiming`',
        'fmriprep defaults': "following *fMRIPrep*'s default behavior",
    }.get(stc.source, 'as by *fMRIPrep*')
    workflow.__desc__ = (
        f'The raw BOLD series was slice-time corrected to {stc.tzero:0.3g}s with '
        f'`3dTshift` from AFNI [@afni, RRID:SCR_005927], {reason}. '
    )
    return workflow


def init_bold_resample_wf(
    *,
    metadata: dict,
    run_inputs: RunInputs,
    plan: SpacePlan,
    target: TargetGrid,
    jacobian: bool,
    fallback_trt: float | str | None = None,
    omp_nthreads: int = 1,
    mem_gb: float = 1.0,
    name: str = 'bold_resample_wf',
):
    """Generate the BOLD series and brain mask of one run in one output space.

    The validated (and slice-timing corrected) series is resampled with nipost in one
    step: head-motion correction, fieldmap correction (when fMRIPrep applied a fieldmap
    to the run), coregistration and normalization, as each kind of space needs. The
    boldref-space brain mask is resampled with the same chain, without head motion or
    distortion.

    Parameters
    ----------
    metadata
        Metadata of the raw BOLD series.
    run_inputs
        The run's collected derivatives.
    plan
        The plan of the space to generate (``action == 'generate'``).
    target
        The grid to resample to (see :func:`get_target_grid`).
    jacobian
        Whether to modulate fieldmap correction by the Jacobian.
    fallback_trt
        fMRIPrep's ``--fallback-total-readout-time``.
    omp_nthreads
        Threads for resampling.
    mem_gb
        Memory estimate of the resampling node.

    Inputs
    ------
    bold_minimal
        The validated, slice-timing corrected series (see :func:`init_bold_minimal_wf`).

    Outputs
    -------
    bold
        Generated BOLD series.
    bold_mask
        Brain mask in the target space.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_aroma.interfaces.nipost import NiPostResample, NiPostResampleImage

    if plan.action != 'generate':
        raise ValueError(f'{plan.key} is planned to be collected, not generated.')

    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['bold_minimal']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold', 'bold_mask']), name='outputnode')

    coreg_xfms = list(run_inputs.coreg_chain or ()) if plan.kind != 'func' else []
    anat2std = [plan.anat2std] if plan.kind == 'template' else []

    resample = pe.Node(
        NiPostResample(
            metadata=metadata,
            hmc_xfm=run_inputs.hmc,
            jacobian=jacobian,
            fallback_trt=fallback_trt,
            nthreads=omp_nthreads,
        ),
        name='resample',
        n_procs=omp_nthreads,
        mem_gb=mem_gb,
    )
    if coreg_xfms:
        resample.inputs.coreg_xfms = coreg_xfms

    if anat2std:
        resample.inputs.anat2std_xfm = anat2std[0]

    sdc = (
        ' No susceptibility distortion correction was applied, as *fMRIPrep* '
        'had not applied a fieldmap to this run.'
    )
    if run_inputs.fmap_id:
        resample.inputs.run2fmap_xfm = run_inputs.run2fmap
        resample.inputs.fmap_coeffs = list(_listify(run_inputs.fieldmap['coeffs']))
        sdc = (
            f' Susceptibility distortions were corrected with fieldmap {run_inputs.fmap_id}'
            f'{", with Jacobian modulation" if jacobian else ""}, as by *fMRIPrep*.'
        )

    resample_mask = pe.Node(
        NiPostResampleImage(in_file=run_inputs.bold_mask, order=0),
        name='resample_mask',
    )
    if coreg_xfms or anat2std:
        resample_mask.inputs.transforms = coreg_xfms + anat2std

    if target.keep_native:
        from niworkflows.interfaces.nibabel import GenerateSamplingReference

        # As fMRIPrep's init_bold_volumetric_resample_wf, for native-resolution outputs
        gen_ref = pe.Node(
            GenerateSamplingReference(
                fixed_image=target.fixed_image,
                moving_image=run_inputs.boldrefs['run'],
                keep_native=True,
            ),
            name='gen_ref',
            mem_gb=0.3,
        )
        if target.fov_mask:
            gen_ref.inputs.fov_mask = target.fov_mask

        workflow.connect([
            (gen_ref, resample, [('out_file', 'target_ref')]),
            (gen_ref, resample_mask, [('out_file', 'target_ref')]),
        ])  # fmt:skip
    else:
        resample.inputs.target_ref = target.fixed_image
        resample_mask.inputs.target_ref = target.fixed_image

    workflow.connect([
        (inputnode, resample, [('bold_minimal', 'bold_file')]),
        (resample, outputnode, [('out_file', 'bold')]),
        (resample_mask, outputnode, [('out_file', 'bold_mask')]),
    ])  # fmt:skip

    target_name = 'its BOLD reference' if plan.kind == 'func' else plan.key
    workflow.__desc__ = (
        f'The BOLD series was resampled to {target_name} in a single step with *nipost* '
        f'{_nipost_version()}, '
        f"combining {_chain_description(plan.kind)} with *fMRIPrep*'s transforms.{sdc}\n"
    )
    return workflow


def _nipost_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f'(version {version("nipost")})'
    except PackageNotFoundError:  # pragma: no cover
        return '(version unknown)'


def _chain_description(kind: str) -> str:
    if kind == 'func':
        return 'head-motion correction'

    if kind == 'anat':
        return 'head-motion correction and coregistration'

    return 'head-motion correction, coregistration, and spatial normalization'


def _listify(value):
    return value if isinstance(value, list | tuple) else [value]
