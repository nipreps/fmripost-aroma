"""Handling confounds."""

import os

import nibabel as nb
import nitransforms as nt
import numpy as np
import pandas as pd
from fmriprep.interfaces.confounds import _FMRISummaryInputSpec
from nibabel.orientations import inv_ornt_aff, io_orientation
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    traits,
)
from nipype.utils.filemanip import fname_presuffix
from scipy import stats

from fmripost_aroma import config
from fmripost_aroma.utils.transforms import ras_to_volreg

# The motion-parameter interfaces below are vendored, unchanged apart from import
# paths, from other NiPreps projects that share fMRIPost-AROMA's Apache-2.0 license,
# so fMRIPost-AROMA can depend on released fMRIPrep and NiWorkflows versions:
#
# - FSLMotionParams and its specs: NiWorkflows 1.17.0
#   (niworkflows/interfaces/confounds.py), which reports the parameters on RAS+
#   axes. fMRIPrep 25.2.8 requires NiWorkflows < 1.16, whose FSLMotionParams
#   reports them on FSL's voxel axes instead.
# - AFNIMotionParams: fMRIPrep master at commit
#   2116561a31201741809081832ff98e6f59eb5e9f (fmriprep/interfaces/confounds.py),
#   which is not in any fMRIPrep release yet.
#
# Import them from fMRIPrep and NiWorkflows again once fMRIPost-AROMA can require
# releases that include them.


class _FSLMotionParamsInputSpec(BaseInterfaceInputSpec):
    xfm_file = File(exists=True, desc='Head motion transform file')
    boldref_file = File(exists=True, desc='BOLD reference file')


class _FSLMotionParamsOutputSpec(TraitedSpec):
    out_file = File(desc='Output motion parameters file')


class FSLMotionParams(SimpleInterface):
    """Reconstruct FSL motion parameters from affine transforms.

    The parameters are MCFLIRT's, on the RAS+ axes closest to the boldref grid:
    ``trans_*`` (mm) and ``rot_*`` (rad, right-handed) describe the correction
    that maps each volume onto the reference.
    Rotations are composed in MCFLIRT's order, and translations are relative to
    the reference's center of gravity, as MCFLIRT computes it.
    """

    input_spec = _FSLMotionParamsInputSpec
    output_spec = _FSLMotionParamsOutputSpec

    def _run_interface(self, runtime):
        from scipy import ndimage as ndi
        from scipy.spatial import transform as sst

        self._results['out_file'] = fname_presuffix(
            self.inputs.boldref_file, suffix='_motion.tsv', newpath=runtime.cwd
        )

        boldref = nb.load(self.inputs.boldref_file)
        ornt = io_orientation(boldref.affine)

        # FSL's cog("scaled_mm"): on load, newimage reverses the first voxel axis of
        # images with a positive determinant, and calc_cog weights voxels by value - min
        data = boldref.get_fdata()
        if np.linalg.det(boldref.affine) > 0:
            data = data[::-1]
            ornt[0, 1] *= -1

        center_of_gravity = np.diag(boldref.header.get_zooms()[:3]) @ ndi.center_of_mass(
            data - data.min()
        )

        hmc = nt.linear.load(self.inputs.xfm_file)

        # Revert to vox2vox transforms
        fsl_hmc = nt.io.fsl.FSLLinearTransformArray.from_ras(
            hmc.matrix, reference=boldref, moving=boldref
        )
        fsl_matrix = np.stack([xfm['parameters'] for xfm in fsl_hmc.xforms])

        # Ax = Mx + b
        M, b = fsl_matrix[:, :3, :3], fsl_matrix[:, :3, 3]
        # Translation is the displacement of CoG: (Ac - c) = Mc + b - c
        trans_xyz = M @ center_of_gravity + b - center_of_gravity

        # FSL composes M = Rx(-rot_x) @ Ry(-rot_y) @ Rz(-rot_z)
        # Extracting XYZ retrieves negative rotations, so negate
        rot_xyz = -sst.Rotation.from_matrix(M).as_euler('XYZ')

        # inv_ornt_aff provides an affine that permutes and flips from RAS+ to the image
        # orientation. We updated ornt above to account for the left-handed constraint.
        ras2fsl = inv_ornt_aff(ornt, boldref.shape[:3])[:3, :3]
        # Here we convert translations and rotations to the RAS+ frame of the boldref
        trans_xyz = trans_xyz @ ras2fsl
        rot_xyz = rot_xyz @ ras2fsl

        params = pd.DataFrame(
            data=np.hstack((trans_xyz, rot_xyz)),
            columns=['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z'],
        )

        params.to_csv(self._results['out_file'], sep='\t', index=False, na_rep='n/a')

        return runtime


class AFNIMotionParams(SimpleInterface):
    """Reconstruct AFNI 3dvolreg motion parameters from affine transforms.

    The parameters are 3dvolreg's, on the RAS+ axes closest to the boldref grid:
    ``trans_*`` (mm) and ``rot_*`` (rad, right-handed) describe the correction
    that maps each volume onto the reference.
    Rotations are composed in 3dvolreg's order, about the center of AFNI's
    de-obliqued grid.

    3dvolreg's axes point left, posterior and superior, so ``trans_x``, ``trans_y``
    and ``trans_z`` are ``-dL``, ``-dP`` and ``dS``, and ``rot_x``, ``rot_y`` and
    ``rot_z`` are ``-pitch``, ``-yaw`` and ``roll``.
    To recover 3dvolreg's ``-1Dfile`` (``roll pitch yaw dS dL dP``, in degrees
    and mm), negate ``trans_x``, ``trans_y``, ``rot_x`` and ``rot_y``, convert
    ``rot_*`` with :func:`numpy.rad2deg`, and take the columns in the order
    ``rot_z rot_x rot_y trans_z trans_x trans_y``.
    """

    input_spec = _FSLMotionParamsInputSpec
    output_spec = _FSLMotionParamsOutputSpec

    def _run_interface(self, runtime):
        self._results['out_file'] = fname_presuffix(
            self.inputs.boldref_file, suffix='_motion.tsv', newpath=runtime.cwd
        )

        boldref = nb.load(self.inputs.boldref_file)
        hmc = nt.linear.load(self.inputs.xfm_file)
        roll, pitch, yaw, dS, dL, dP = ras_to_volreg(hmc.matrix, boldref, degrees=False).T

        params = pd.DataFrame(
            {
                'trans_x': -dL,
                'trans_y': -dP,
                'trans_z': dS,
                'rot_x': -pitch,
                'rot_y': -yaw,
                'rot_z': roll,
            }
        )
        params.to_csv(self._results['out_file'], sep='\t', index=False, na_rep='n/a')

        return runtime


class _MotionConfoundsInputSpec(BaseInterfaceInputSpec):
    motion_file = File(exists=True, mandatory=True, desc='trans_* and rot_* motion parameters')
    fd_file = File(exists=True, mandatory=True, desc='FramewiseDisplacement column')
    dummy_scans = traits.Either(
        None,
        traits.Int(),
        default=None,
        usedefault=True,
        desc='number of non-steady-state volumes fMRIPrep marked, if known',
    )


class _MotionConfoundsOutputSpec(TraitedSpec):
    confounds_file = File(exists=True, desc='stand-in confounds TSV')


class MotionConfounds(SimpleInterface):
    """Assemble the stand-in for fMRIPrep's confounds, when fMRIPrep wrote none.

    Columns are named as in fMRIPrep's confounds: the six motion parameters,
    ``framewise_displacement`` (renamed from niworkflows' ``FramewiseDisplacement``, as
    fMRIPrep's confounds workflow does), and one ``non_steady_state_outlierXX`` indicator
    per non-steady-state volume (as nipype's CompCor writes them for fMRIPrep).
    """

    input_spec = _MotionConfoundsInputSpec
    output_spec = _MotionConfoundsOutputSpec

    def _run_interface(self, runtime):
        motion = pd.read_table(self.inputs.motion_file)
        fd = pd.read_table(self.inputs.fd_file)
        confounds = motion[['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']].copy()
        confounds['framewise_displacement'] = fd['FramewiseDisplacement'].to_numpy()

        n_volumes = len(confounds)
        dummy_scans = self.inputs.dummy_scans or 0
        if dummy_scans > n_volumes:
            raise ValueError(
                f'{dummy_scans} non-steady-state volumes, but the series has {n_volumes}.'
            )

        for volume in range(dummy_scans):
            indicator = np.zeros(n_volumes, dtype=int)
            indicator[volume] = 1
            confounds[f'non_steady_state_outlier{volume:02d}'] = indicator

        self._results['confounds_file'] = os.path.join(runtime.cwd, 'motion_timeseries.tsv')
        confounds.to_csv(self._results['confounds_file'], sep='\t', index=False, na_rep='n/a')
        return runtime


class _ICAConfoundsInputSpec(BaseInterfaceInputSpec):
    mixing = File(exists=True, desc='melodic mixing matrix')
    aroma_features = File(exists=True, desc='output confounds file extracted from ICA-AROMA')
    skip_vols = traits.Int(desc='number of non steady state volumes identified')
    err_on_aroma_warn = traits.Bool(
        False,
        usedefault=True,
        desc=(
            'raise an error, instead of a warning, if ICA-AROMA does not produce sensible '
            'output (all the components classified as signal or as noise)'
        ),
    )


class _ICAConfoundsOutputSpec(TraitedSpec):
    aroma_confounds = traits.Either(
        None, File(exists=True, desc='output confounds file extracted from ICA-AROMA')
    )
    mixing = File(exists=True, desc='melodic mix file with skip_vols added back')


class ICAConfounds(SimpleInterface):
    """Extract confounds from ICA-AROMA result directory."""

    input_spec = _ICAConfoundsInputSpec
    output_spec = _ICAConfoundsOutputSpec

    def _run_interface(self, runtime):
        aroma_confounds, mixing = _get_ica_confounds(
            mixing=self.inputs.mixing,
            aroma_features=self.inputs.aroma_features,
            skip_vols=self.inputs.skip_vols,
            newpath=runtime.cwd,
            err_on_aroma_warn=self.inputs.err_on_aroma_warn,
        )

        self._results['aroma_confounds'] = aroma_confounds
        self._results['mixing'] = mixing
        return runtime


def _get_ica_confounds(mixing, aroma_features, skip_vols, newpath=None, err_on_aroma_warn=False):
    """Extract confounds from ICA-AROMA result directory.

    This function does the following:

    1. Add the number of non steady state volumes to the melodic mix file.
    2. Select motion ICs from the mixing matrix for new "confounds" file.

    A classification with no noise components, or no signal components, is not
    sensible ICA-AROMA output. It is logged as a warning, or raised as a
    :obj:`RuntimeError` if ``err_on_aroma_warn`` is set, and otherwise the outputs are
    written as follows.

    * No noise components: there is nothing to regress out, so the confounds file has a
      single ``intercept`` column, as a placeholder: ones on the steady-state volumes.
    * No signal components: the ``aroma_motion_*`` columns are written as usual. The
      ``aroma_orth_motion_*`` columns are the (z-scored) motion components orthogonalized
      against the signal components; with no signal components, the space projected out
      is empty (the projection onto it is zero), so they are the z-scored motion
      components themselves.

    In every case, the mixing matrix and the confounds get one row of zeros per
    non-steady-state volume, at the start.
    """
    if newpath is None:
        newpath = os.getcwd()

    # Load input files
    aroma_features_df = pd.read_table(aroma_features)
    motion_ics = aroma_features_df.loc[
        aroma_features_df['classification'] == 'rejected'
    ].index.values
    signal_ics = aroma_features_df.loc[
        aroma_features_df['classification'] != 'rejected'
    ].index.values
    mixing_arr = np.loadtxt(mixing, ndmin=2)
    n_comps = mixing_arr.shape[1]
    if n_comps != aroma_features_df.shape[0]:
        raise ValueError('Mixing matrix and AROMA features do not match')

    if motion_ics.size == 0 or signal_ics.size == 0:
        kind = 'noise' if signal_ics.size == 0 else 'signal'
        message = (
            f'ICA-AROMA classified all {n_comps} components as {kind}. '
            'The classification is likely to be unreliable.'
        )
        if err_on_aroma_warn:
            raise RuntimeError(message)

        config.loggers.interface.warning(message)

    # Prepare output paths
    mixing_out = os.path.join(newpath, 'mixing.tsv')
    aroma_confounds = os.path.join(newpath, 'AROMAAggrCompAROMAConfounds.tsv')

    # pad mixing_arr with rows of zeros corresponding to number of non steady-state volumes
    padded_mixing_arr = mixing_arr.copy()
    if skip_vols > 0:
        zeros = np.zeros([skip_vols, mixing_arr.shape[1]])
        padded_mixing_arr = np.vstack([zeros, mixing_arr])

    # save mixing_arr
    np.savetxt(mixing_out, padded_mixing_arr, delimiter='	')

    # With no noise components, write a placeholder confounds file
    if motion_ics.size == 0:
        # Write out confounds with single column (intercept) so there's something generated.
        # Like every other column, it is zero on the non-steady-state volumes.
        intercept = np.ones((padded_mixing_arr.shape[0], 1), dtype=int)
        intercept[:skip_vols] = 0
        confounds_df = pd.DataFrame(columns=['intercept'], data=intercept)
        confounds_df.to_csv(aroma_confounds, sep='	', index=False)
        return aroma_confounds, mixing_out

    # Select the mixing matrix columns corresponding to the motion ICs
    aggr_mixing_arr = mixing_arr[:, motion_ics]
    aggr_mixing_arr_z = stats.zscore(aggr_mixing_arr, axis=0)

    if signal_ics.size == 0:
        # Orthogonalizing against no components leaves the motion components unchanged
        orthaggr_mixing_arr = aggr_mixing_arr_z
    else:
        # Regress the good components out of the bad time series to get "pure evil" regressors
        signal_mixing_arr = mixing_arr[:, signal_ics]
        signal_mixing_arr_z = stats.zscore(signal_mixing_arr, axis=0)
        betas = np.linalg.lstsq(signal_mixing_arr_z, aggr_mixing_arr_z, rcond=None)[0]
        pred_bad_timeseries = np.dot(signal_mixing_arr_z, betas)
        orthaggr_mixing_arr = aggr_mixing_arr_z - pred_bad_timeseries

    # pad confounds with rows of zeros corresponding to number of non steady-state volumes
    if skip_vols > 0:
        zeros = np.zeros([skip_vols, aggr_mixing_arr.shape[1]])
        aggr_mixing_arr = np.vstack([zeros, aggr_mixing_arr])
        orthaggr_mixing_arr = np.vstack([zeros, orthaggr_mixing_arr])

    # add one to motion_ic_indices to match melodic report.
    aggr_confounds_df = pd.DataFrame(
        aggr_mixing_arr,
        columns=[f'aroma_motion_{x + 1:02d}' for x in motion_ics],
    )
    orthaggr_confounds_df = pd.DataFrame(
        orthaggr_mixing_arr,
        columns=[f'aroma_orth_motion_{x + 1:02d}' for x in motion_ics],
    )
    confounds_df = pd.concat([aggr_confounds_df, orthaggr_confounds_df], axis=1)
    confounds_df.to_csv(aroma_confounds, sep='	', index=None)

    return aroma_confounds, mixing_out


class _ICADenoiseInputSpec(BaseInterfaceInputSpec):
    method = traits.Enum('aggr', 'nonaggr', 'orthaggr', mandatory=True, desc='denoising method')
    bold_file = File(
        exists=True,
        mandatory=True,
        desc='BOLD series to denoise: a NIfTI series, or a CIFTI dense time series',
    )
    mask_file = File(exists=True, desc='brain mask of a NIfTI series; unused for CIFTI')
    mixing = File(exists=True, mandatory=True, desc='mixing matrix file')
    metrics = File(exists=True, mandatory=True, desc='metrics file')
    skip_vols = traits.Int(
        desc=(
            'Number of non steady state volumes identified. '
            'Will be removed from mixing, but not bold'
        ),
    )


class _ICADenoiseOutputSpec(TraitedSpec):
    denoised_file = File(exists=True, desc='denoised output file')


class ICADenoise(SimpleInterface):
    """Denoise data using ICA components.

    A NIfTI series is denoised within its brain mask; a CIFTI dense time series at every
    grayordinate. Either way, each voxel or grayordinate is regressed on the same
    component time series.
    """

    input_spec = _ICADenoiseInputSpec
    output_spec = _ICADenoiseOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        from nilearn.masking import apply_mask, unmask
        from nipype.interfaces.base import isdefined

        from fmripost_aroma.utils.cifti import is_cifti, series_image

        method = self.inputs.method
        bold_file = self.inputs.bold_file
        skip_vols = self.inputs.skip_vols if isdefined(self.inputs.skip_vols) else 0

        # Load the mixing matrix. It doesn't have a header row
        mixing = np.loadtxt(self.inputs.mixing, ndmin=2)
        mixing = mixing[skip_vols:, :]

        # Split up component time series into accepted and rejected components
        metrics_df = pd.read_table(self.inputs.metrics)
        rejected_idx = metrics_df.loc[metrics_df['classification'] == 'rejected'].index.values
        accepted_idx = metrics_df.loc[metrics_df['classification'] == 'accepted'].index.values
        if rejected_idx.size == 0:
            print('No rejected components detected. Returning input data as "denoised".')
            self._results['denoised_file'] = bold_file
            return runtime

        # Time series (time x voxels or grayordinates)
        bold_img = nb.load(bold_file)
        cifti = is_cifti(bold_img)
        if cifti:
            data = bold_img.get_fdata(dtype=np.float32)
        else:
            if not isdefined(self.inputs.mask_file):
                raise ValueError('A NIfTI series needs a brain mask to be denoised.')

            data = apply_mask(bold_img, self.inputs.mask_file)

        if data.shape[0] != mixing.shape[0]:
            raise ValueError(
                f'{bold_file} has {data.shape[0]} volumes after the {skip_vols} '
                f'non-steady-state ones, but the mixing matrix has {mixing.shape[0]} rows.'
            )

        # Z-score all of the components
        rejected_components = stats.zscore(mixing[:, rejected_idx], axis=0)
        accepted_components = stats.zscore(mixing[:, accepted_idx], axis=0)
        data_denoised = denoise_timeseries(
            data,
            method=method,
            rejected=rejected_components,
            accepted=accepted_components,
        )

        if cifti:
            out_file = os.path.abspath('denoised.dtseries.nii')
            series_image(bold_img, data_denoised).to_filename(out_file)
        else:
            out_file = os.path.abspath('denoised.nii.gz')
            denoised_img = unmask(data_denoised, self.inputs.mask_file)
            denoised_img.header.set_zooms(bold_img.header.get_zooms())
            denoised_img.header.set_xyzt_units(*bold_img.header.get_xyzt_units())
            denoised_img.to_filename(out_file)

        self._results['denoised_file'] = out_file
        return runtime


def denoise_timeseries(data, *, method, rejected, accepted):
    """Remove the rejected components from time series.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        Time series, time by voxels (or grayordinates).
    method : :obj:`str`
        ``'aggr'``: regress out the rejected components; ``'orthaggr'``: regress out
        their part orthogonal to the accepted ones; ``'nonaggr'``: fit both, and
        subtract only the fit of the rejected ones.
    rejected, accepted : :obj:`numpy.ndarray`
        Z-scored component time series, time by components.

    """
    from nilearn.signal import clean

    if method == 'nonaggr':
        # Fit GLM to accepted components and rejected components (after adding a constant term)
        regressors = np.hstack((rejected, accepted, np.ones((rejected.shape[0], 1))))
        betas = np.linalg.lstsq(regressors, data, rcond=None)[0][:-1]

        # Denoise the data using the betas from just the bad components
        return data - np.dot(rejected, betas[: rejected.shape[1], :])

    if method == 'orthaggr':
        # Regress the good components out of the bad time series to get "pure evil" regressors
        betas = np.linalg.lstsq(accepted, rejected, rcond=None)[0]
        confounds = rejected - np.dot(accepted, betas)
    else:
        confounds = rejected

    # Regress out the confounds as nilearn's NiftiMasker does (nothing else is cleaned)
    return clean(
        data,
        detrend=False,
        standardize=False,
        standardize_confounds=True,
        t_r=None,
        low_pass=None,
        high_pass=None,
        confounds=confounds,
    )


class _CiftiSummaryInputSpec(_FMRISummaryInputSpec):
    in_nifti = File(exists=True, desc='unused: a CIFTI series is plotted alone')
    in_cifti = File(exists=True, mandatory=True, desc='CIFTI dense time series')


class _CiftiSummaryOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='written file path')


class CiftiSummary(SimpleInterface):
    """Carpet plot of a CIFTI dense time series alone, by grayordinate structure.

    fMRIPrep's ``FMRISummary`` always loads a volumetric segmentation, to plot white
    matter and CSF alongside the grayordinates.
    """

    input_spec = _CiftiSummaryInputSpec
    output_spec = _CiftiSummaryOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        from nipype.utils.filemanip import fname_presuffix
        from nireports.reportlets.modality.func import fMRIPlot
        from niworkflows.utils.timeseries import _cifti_timeseries

        self._results['out_file'] = fname_presuffix(
            self.inputs.in_cifti,
            suffix='_fmriplot.svg',
            use_ext=False,
            newpath=runtime.cwd,
        )
        dataset, segments = _cifti_timeseries(nb.load(self.inputs.in_cifti))
        # nireports' plot_carpet counts segments before dropping empty ones when it
        # decimates rows, so structures absent from the series (e.g., the cerebellum)
        # are dropped here
        segments = {label: rows for label, rows in segments.items() if len(rows)}

        # Confounds to plot above the carpet, as FMRISummary reads them
        headers, units, names = [], {}, {}
        for item in self.inputs.confounds_list:
            if isinstance(item, list | tuple):
                headers.append(item[0])
                if item[1] is not None:
                    units[item[0]] = item[1]

                if len(item) > 2 and item[2] is not None:
                    names[item[0]] = item[2]
            else:
                headers.append(item)

        confounds = pd.read_csv(
            self.inputs.confounds_file,
            sep='	',
            index_col=None,
            dtype='float32',
            na_filter=True,
            na_values='n/a',
        )
        fig = fMRIPlot(
            dataset,
            segments=segments,
            tr=self.inputs.tr,
            confounds=confounds[headers].rename(columns=names),
            units=units,
            nskip=self.inputs.drop_trs,
            paired_carpet=True,
        ).plot()
        fig.savefig(self._results['out_file'], bbox_inches='tight')
        return runtime
