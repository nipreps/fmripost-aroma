"""Generate BOLD series fMRIPrep did not write, from the raw data, in one resampling step.

.. autofunction:: init_bold_resample_wf
.. autofunction:: get_target_ref

"""

from __future__ import annotations

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_aroma.utils.collect import RunInputs
from fmripost_aroma.utils.planning import SpacePlan, StcDecision


def get_target_ref(plan: SpacePlan) -> str:
    """Return the image whose grid a template space is resampled to.

    As fMRIPrep does for standard spaces, this is the template's brain mask from
    TemplateFlow at the requested resolution (and cohort).
    """
    from templateflow.api import get as get_template

    if plan.kind != 'template':
        raise NotImplementedError(f'Generating {plan.kind} spaces is not supported yet.')

    query = {'desc': 'brain', 'suffix': 'mask', 'extension': ['.nii.gz', '.nii']}
    res = plan.spec.get('res')
    if res is not None:
        query['resolution'] = int(res) if str(res).isdigit() else res

    if 'cohort' in plan.spec:
        query['cohort'] = plan.spec['cohort']

    found = get_template(plan.space, raise_empty=True, **query)
    if isinstance(found, list):
        raise ValueError(f'Several TemplateFlow images match {plan.key}: {found}')

    return str(found)


def init_bold_resample_wf(
    *,
    bold_file: str,
    metadata: dict,
    run_inputs: RunInputs,
    plan: SpacePlan,
    target_ref: str,
    stc: StcDecision,
    stc_skip_vols: int | None,
    jacobian: bool,
    fallback_trt: float | str | None = None,
    omp_nthreads: int = 1,
    mem_gb: float = 1.0,
    name: str = 'bold_resample_wf',
):
    """Generate the BOLD series and brain mask of one run in one output space.

    The raw series is validated, slice-timing corrected as fMRIPrep did (if it did),
    and resampled with nipost in one step: head-motion correction, fieldmap correction
    (when fMRIPrep applied a fieldmap to the run), coregistration and normalization.
    The boldref-space brain mask is resampled with the same chain, without head motion
    or distortion.

    Parameters
    ----------
    bold_file
        Raw BOLD series.
    metadata
        Metadata of the raw BOLD series.
    run_inputs
        The run's collected derivatives.
    plan
        The plan of the space to generate (``action == 'generate'``).
    target_ref
        Image defining the target grid.
    stc
        fMRIPrep's slice-timing decision for the run.
    stc_skip_vols
        Initial volumes 3dTshift ignores, as fMRIPrep passed them; required if
        ``stc.apply``.
    jacobian
        Whether to modulate fieldmap correction by the Jacobian.
    fallback_trt
        fMRIPrep's ``--fallback-total-readout-time``.
    omp_nthreads
        Threads for resampling.
    mem_gb
        Memory estimate of the resampling node.

    Outputs
    -------
    bold
        Generated BOLD series.
    bold_mask
        Brain mask in the target space.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.header import ValidateImage

    from fmripost_aroma.interfaces.nipost import NiPostResample, NiPostResampleImage

    if plan.action != 'generate':
        raise ValueError(f'{plan.key} is planned to be collected, not generated.')

    workflow = Workflow(name=name)
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold', 'bold_mask']), name='outputnode')

    coreg_xfms = list(run_inputs.coreg_chain or ()) if plan.kind != 'func' else []
    anat2std = [plan.anat2std] if plan.kind == 'template' else []

    validate_bold = pe.Node(ValidateImage(in_file=bold_file), name='validate_bold')

    resample = pe.Node(
        NiPostResample(
            metadata=metadata,
            target_ref=target_ref,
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

    sdc = ''
    if run_inputs.fmap_id:
        resample.inputs.run2fmap_xfm = run_inputs.run2fmap
        resample.inputs.fmap_coeffs = list(_listify(run_inputs.fieldmap['coeffs']))
        sdc = (
            f' Susceptibility distortions were corrected with fieldmap {run_inputs.fmap_id}'
            f'{", with Jacobian modulation" if jacobian else ""}, as by *fMRIPrep*.'
        )

    if stc.apply:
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
            (copy_xform, resample, [('out_file', 'bold_file')]),
        ])  # fmt:skip
        stc_desc = (
            f'The raw BOLD series was slice-time corrected to {stc.tzero:0.3g}s with '
            '`3dTshift` from AFNI [@afni, RRID:SCR_005927], as by *fMRIPrep*. '
        )
    else:
        workflow.connect([(validate_bold, resample, [('out_file', 'bold_file')])])
        stc_desc = ''

    resample_mask = pe.Node(
        NiPostResampleImage(
            in_file=run_inputs.bold_mask,
            target_ref=target_ref,
            order=0,
        ),
        name='resample_mask',
    )
    if coreg_xfms or anat2std:
        resample_mask.inputs.transforms = coreg_xfms + anat2std

    workflow.connect([
        (resample, outputnode, [('out_file', 'bold')]),
        (resample_mask, outputnode, [('out_file', 'bold_mask')]),
    ])  # fmt:skip

    workflow.__desc__ = (
        f'{stc_desc}The BOLD series was resampled to {plan.key} in a single step with '
        '*nipost*, combining head-motion correction, coregistration and spatial '
        f"normalization with *fMRIPrep*'s transforms.{sdc}\n"
    )
    return workflow


def _listify(value):
    return value if isinstance(value, list | tuple) else [value]
