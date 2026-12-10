# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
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
Calculate BOLD confounds
^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_carpetplot_wf
.. autofunction:: init_motion_confounds_wf

"""

#: fMRIPrep's head-motion estimators, as ``workflow.hmc_method`` names them
HMC_METHODS = ('mcflirt', '3dvolreg')


def init_motion_confounds_wf(
    *,
    hmc_xfm: str,
    hmc_boldref: str,
    hmc_method: str,
    dummy_scans: int | None,
    hmc_method_assumed: bool = False,
    name: str = 'motion_confounds_wf',
):
    """Rebuild the motion confounds of a run for which fMRIPrep wrote no confounds.

    fMRIPrep writes no confounds at ``--level minimal`` or ``resampling``. This workflow
    reconstructs the columns fMRIPost-AROMA uses (the six motion parameters,
    framewise displacement and the non-steady-state indicators) with the interfaces
    fMRIPrep's confounds workflow uses (``fmriprep/workflows/bold/confounds.py``), from
    the head-motion transforms and the head-motion reference fMRIPrep did write.
    The result is written as ``desc-motion_timeseries.tsv``.

    Parameters
    ----------
    hmc_xfm
        fMRIPrep's head-motion transforms (``from-orig_to-boldref``).
    hmc_boldref
        fMRIPrep's head-motion reference (``desc-hmc_boldref``).
    hmc_method
        fMRIPrep's head-motion estimator, ``'mcflirt'`` or ``'3dvolreg'``, whose
        conventions the motion parameters follow.
    dummy_scans
        Number of non-steady-state volumes fMRIPrep marked, or ``None`` if unknown
        (then there are no ``non_steady_state_outlierXX`` columns).
    hmc_method_assumed
        Whether ``hmc_method`` is fMRIPrep's default, assumed for lack of a record,
        rather than read from fMRIPrep's configuration. The sidecar says so.

    Outputs
    -------
    confounds_file
        The stand-in confounds TSV.

    """
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.confounds import FramewiseDisplacement

    from fmripost_aroma import config
    from fmripost_aroma.interfaces.bids import DerivativesDataSink
    from fmripost_aroma.interfaces.confounds import (
        AFNIMotionParams,
        FSLMotionParams,
        MotionConfounds,
    )

    if hmc_method not in HMC_METHODS:
        raise ValueError(
            f'Unknown fMRIPrep head-motion method {hmc_method!r}; expected one of '
            f'{", ".join(HMC_METHODS)}.'
        )

    if hmc_method == '3dvolreg':
        MotionParams = AFNIMotionParams
    else:
        MotionParams = FSLMotionParams

    workflow = Workflow(name=name)
    workflow.__desc__ = (
        '*fMRIPrep* wrote no confounds for this run, so the head-motion parameters '
        f'(in the conventions of `{hmc_method}`) and framewise displacement [FD, '
        '@power_fd_dvars] were reconstructed from its head-motion transforms, as '
        "*fMRIPrep*'s confounds workflow computes them.\n"
    )

    outputnode = pe.Node(niu.IdentityInterface(fields=['confounds_file']), name='outputnode')

    motion_params = pe.Node(
        MotionParams(xfm_file=hmc_xfm, boldref_file=hmc_boldref),
        name='motion_params',
    )
    fdisp = pe.Node(FramewiseDisplacement(), name='fdisp')
    assemble = pe.Node(MotionConfounds(dummy_scans=dummy_scans), name='assemble')

    def _trans(neg, pos):
        return {
            'Description': f'Translation along {neg}-{pos} axis, positive toward {pos}.',
            'Units': 'mm',
            'Method': hmc_method,
        }

    def _rot(axis, label, afni_note):
        note = f' {afni_note}' if hmc_method == '3dvolreg' else ''
        return {
            'Description': f'Rotation about {axis} axis, also known as "{label}".{note}',
            'Units': 'rad',
            'Method': hmc_method,
        }

    ds_confounds = pe.Node(
        DerivativesDataSink(
            datatype='func',
            desc='motion',
            suffix='timeseries',
            extension='tsv',
            dismiss_entities=('echo', 'space', 'cohort', 'res', 'den'),
            meta_dict={
                'Description': (
                    "A reconstruction of the motion columns of fMRIPrep's confounds, "
                    'from its head-motion transforms, for a run fMRIPrep wrote no '
                    'confounds for. It is not an fMRIPrep output.'
                    + (
                        ' No fMRIPrep configuration recorded the head-motion method, '
                        f"so fMRIPrep's default ({hmc_method}) was assumed."
                        if hmc_method_assumed
                        else ''
                    )
                ),
                'trans_x': _trans('left', 'right'),
                'trans_y': _trans('posterior', 'anterior'),
                'trans_z': _trans('inferior', 'superior'),
                'rot_x': _rot('left-right', 'pitch', 'Negated from AFNI.'),
                'rot_y': _rot(
                    'posterior-anterior',
                    'roll',
                    'AFNI reports its negation as "yaw".',
                ),
                'rot_z': _rot('inferior-superior', 'yaw', 'AFNI reports as "roll".'),
                'framewise_displacement': {
                    'Description': 'Framewise displacement (Power et al., 2012).',
                    'Units': 'mm',
                },
            },
        ),
        name='ds_motion_confounds',
        run_without_submitting=True,
        mem_gb=config.DEFAULT_MEMORY_MIN_GB,
    )

    workflow.connect([
        (motion_params, fdisp, [('out_file', 'in_file')]),
        (motion_params, assemble, [('out_file', 'motion_file')]),
        (fdisp, assemble, [('out_file', 'fd_file')]),
        (assemble, outputnode, [('confounds_file', 'confounds_file')]),
        (assemble, ds_confounds, [('confounds_file', 'in_file')]),
    ])  # fmt:skip

    return workflow


def init_carpetplot_wf(
    mem_gb: float,
    metadata: dict,
    cifti_output: bool,
    name: str = 'bold_carpet_wf',
):
    """Build a workflow to generate *carpet* plots.

    Resamples the MNI parcellation
    (ad-hoc parcellation derived from the Harvard-Oxford template and others).

    Parameters
    ----------
    mem_gb : :obj:`float`
        Size of BOLD file in GB - please note that this size
        should be calculated after resamplings that may extend
        the FoV
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    cifti_output : :obj:`bool`
        Whether ``bold`` is a CIFTI dense time series. It is then plotted alone, by
        grayordinate structure, without the volumetric parcellation.
    name : :obj:`str`
        Name of workflow (default: ``bold_carpet_wf``)

    Inputs
    ------
    bold
        BOLD image, in MNI152NLin6Asym space + 2mm resolution, or a CIFTI dense time
        series (``cifti_output``).
    bold_mask
        BOLD series mask in same space as ``bold``; unused for CIFTI.
    confounds_file
        TSV of all aggregated confounds
    crown_mask
        Mask of brain edge voxels
    acompcor_mask
        Mask of deep WM+CSF
    dummy_scans
        Number of nonsteady states to be dropped at the beginning of the timeseries.

    Outputs
    -------
    out_carpetplot
        Path of the generated SVG file
    """
    from fmriprep.interfaces.confounds import FMRISummary
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from templateflow.api import get as get_template

    from fmripost_aroma.config import DEFAULT_MEMORY_MIN_GB
    from fmripost_aroma.interfaces.bids import DerivativesDataSink
    from fmripost_aroma.interfaces.confounds import CiftiSummary
    from fmripost_aroma.interfaces.nipost import NiPostResampleImage

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'confounds_file',
                'dummy_scans',
                'desc',
            ],
        ),
        name='inputnode',
    )

    outputnode = pe.Node(niu.IdentityInterface(fields=['out_carpetplot']), name='outputnode')

    # Carpetplot and confounds plot
    conf_plot = pe.Node(
        (CiftiSummary if cifti_output else FMRISummary)(
            tr=metadata['RepetitionTime'],
            confounds_list=[
                ('trans_x', 'mm', 'x'),
                ('trans_y', 'mm', 'y'),
                ('trans_z', 'mm', 'z'),
                # fMRIPrep's rotations are in radians, and are plotted as they are
                ('rot_x', 'rad', 'pitch'),
                ('rot_y', 'rad', 'roll'),
                ('rot_z', 'rad', 'yaw'),
                ('framewise_displacement', 'mm', 'FD'),
            ],
        ),
        name='conf_plot',
        mem_gb=mem_gb,
    )
    ds_report_bold_conf = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            extension='svg',
            dismiss_entities=('echo', 'den', 'res'),
        ),
        name='ds_report_bold_conf',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    workflow = Workflow(name=name)
    workflow.connect([
        (inputnode, conf_plot, [
            ('confounds_file', 'confounds_file'),
            ('dummy_scans', 'drop_trs'),
        ]),
        (inputnode, ds_report_bold_conf, [('desc', 'desc')]),
        (conf_plot, ds_report_bold_conf, [('out_file', 'in_file')]),
        (conf_plot, outputnode, [('out_file', 'out_carpetplot')]),
    ])  # fmt:skip

    if cifti_output:
        # Rows are grouped by the structures of the dense time series
        workflow.connect([(inputnode, conf_plot, [('bold', 'in_cifti')])])
        return workflow

    parcels = pe.Node(niu.Function(function=_carpet_parcellation), name='parcels')
    parcels.inputs.nifti = True

    # Warp the segmentation into MNI152NLin6Asym, onto the grid of the BOLD series.
    # Nearest-neighbor interpolation keeps the labels (0-255) intact.
    resample_parc = pe.Node(
        NiPostResampleImage(
            in_file=str(
                get_template(
                    'MNI152NLin2009cAsym',
                    resolution=1,
                    desc='carpet',
                    suffix='dseg',
                    extension=['.nii', '.nii.gz'],
                )
            ),
            transforms=[
                str(
                    get_template(
                        template='MNI152NLin6Asym',
                        mode='image',
                        suffix='xfm',
                        extension='.h5',
                        **{'from': 'MNI152NLin2009cAsym'},
                    ),
                ),
            ],
            order=0,
            output_dtype='uint8',
        ),
        name='resample_parc',
    )
    workflow.connect([
        (inputnode, resample_parc, [('bold_mask', 'target_ref')]),
        (inputnode, conf_plot, [('bold', 'in_nifti')]),
        (resample_parc, parcels, [('out_file', 'segmentation')]),
        (parcels, conf_plot, [('out', 'in_segm')]),
    ])  # fmt:skip
    return workflow


def _carpet_parcellation(segmentation, nifti=False):
    """Generate the union of two masks."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    img = nb.load(segmentation)

    lut = np.zeros((256,), dtype='uint8')
    lut[100:201] = 1 if nifti else 0  # Ctx GM
    lut[30:99] = 2 if nifti else 0  # dGM
    lut[1:11] = 3 if nifti else 1  # WM+CSF
    lut[255] = 5 if nifti else 0  # Cerebellum
    # Apply lookup table
    seg = lut[np.uint16(img.dataobj)]
    # seg[np.bool_(nb.load(crown_mask).dataobj)] = 6 if nifti else 2
    # Separate deep from shallow WM+CSF
    # seg[np.bool_(nb.load(acompcor_mask).dataobj)] = 4 if nifti else 1

    outimg = img.__class__(seg.astype('uint8'), img.affine, img.header)
    outimg.set_data_dtype('uint8')
    out_file = Path('segments.nii.gz').absolute()
    outimg.to_filename(out_file)
    return str(out_file)
