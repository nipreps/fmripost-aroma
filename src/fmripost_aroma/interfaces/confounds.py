"""Handling confounds."""

import os

import numpy as np
import pandas as pd
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    traits,
)
from scipy import stats

from fmripost_aroma import config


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
    err_on_aroma_warn = traits.Bool(False, usedefault=True, desc='raise error if aroma fails')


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
        )

        if self.inputs.err_on_aroma_warn and aroma_confounds is None:
            raise RuntimeError('ICA-AROMA failed')

        self._results['aroma_confounds'] = aroma_confounds
        self._results['mixing'] = mixing
        return runtime


def _get_ica_confounds(mixing, aroma_features, skip_vols, newpath=None):
    """Extract confounds from ICA-AROMA result directory.

    This function does the following:

    1. Add the number of non steady state volumes to the melodic mix file.
    2. Select motion ICs from the mixing matrix for new "confounds" file.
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

    # Prepare output paths
    mixing_out = os.path.join(newpath, 'mixing.tsv')
    aroma_confounds = os.path.join(newpath, 'AROMAAggrCompAROMAConfounds.tsv')

    # pad mixing_arr with rows of zeros corresponding to number of non steady-state volumes
    padded_mixing_arr = mixing_arr.copy()
    if skip_vols > 0:
        zeros = np.zeros([skip_vols, mixing_arr.shape[1]])
        padded_mixing_arr = np.vstack([zeros, mixing_arr])

    # save mixing_arr
    np.savetxt(mixing_out, padded_mixing_arr, delimiter='\t')

    # Return dummy list of ones if no noise components were found
    if motion_ics.size == 0:
        config.loggers.interface.warning('No noise components were classified')
        # Write out confounds with single column (intercept) so there's something generated.
        confounds_df = pd.DataFrame(
            columns=['intercept'],
            data=np.ones((padded_mixing_arr.shape[0], 1), dtype=int),
        )
        confounds_df.to_csv(aroma_confounds, sep='\t', index=False)
        return aroma_confounds, mixing_out

    # return dummy lists of zeros if no signal components were found
    if signal_ics.size == 0:
        raise Exception('No signal components were classified')

    # Select the mixing matrix columns corresponding to the motion ICs
    aggr_mixing_arr = mixing_arr[:, motion_ics]

    # Regress the good components out of the bad time series to get "pure evil" regressors
    signal_mixing_arr = mixing_arr[:, signal_ics]
    aggr_mixing_arr_z = stats.zscore(aggr_mixing_arr, axis=0)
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
    confounds_df.to_csv(aroma_confounds, sep='\t', index=None)

    return aroma_confounds, mixing_out


class _ICADenoiseInputSpec(BaseInterfaceInputSpec):
    method = traits.Enum('aggr', 'nonaggr', 'orthaggr', mandatory=True, desc='denoising method')
    bold_file = File(exists=True, mandatory=True, desc='input file to denoise')
    mask_file = File(exists=True, mandatory=True, desc='mask file')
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
    """Denoise data using ICA components."""

    input_spec = _ICADenoiseInputSpec
    output_spec = _ICADenoiseOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np
        import pandas as pd
        from nilearn.maskers import NiftiMasker
        from nilearn.masking import apply_mask, unmask

        method = self.inputs.method
        bold_file = self.inputs.bold_file
        mixing_file = self.inputs.mixing
        metrics_file = self.inputs.metrics

        # Load the mixing matrix. It doesn't have a header row
        mixing = np.loadtxt(mixing_file)
        mixing = mixing[self.inputs.skip_vols :, :]

        # Split up component time series into accepted and rejected components
        metrics_df = pd.read_table(metrics_file)
        rejected_idx = metrics_df.loc[metrics_df['classification'] == 'rejected'].index.values
        accepted_idx = metrics_df.loc[metrics_df['classification'] == 'accepted'].index.values
        rejected_components = mixing[:, rejected_idx]
        accepted_components = mixing[:, accepted_idx]
        if rejected_idx.size == 0:
            print('No rejected components detected. Returning input data as "denoised".')
            self._results['denoised_file'] = bold_file
            return runtime

        # Z-score all of the components
        rejected_components = stats.zscore(rejected_components, axis=0)
        accepted_components = stats.zscore(accepted_components, axis=0)

        if method == 'aggr':
            # Denoise the data with the motion components
            masker = NiftiMasker(
                mask_img=self.inputs.mask_file,
                standardize_confounds=True,
                standardize=False,
                smoothing_fwhm=None,
                detrend=False,
                low_pass=None,
                high_pass=None,
                t_r=None,  # This shouldn't be necessary since we aren't bandpass filtering
                reports=False,
            )

            # Denoise the data by fitting and transforming the data file using the masker
            denoised_img_2d = masker.fit_transform(bold_file, confounds=rejected_components)

            # Transform denoised data back into 4D space
            denoised_img = masker.inverse_transform(denoised_img_2d)
        elif method == 'orthaggr':
            # Regress the good components out of the bad time series to get "pure evil" regressors
            betas = np.linalg.lstsq(accepted_components, rejected_components, rcond=None)[0]
            pred_bad_timeseries = np.dot(accepted_components, betas)
            orth_bad_timeseries = rejected_components - pred_bad_timeseries

            # Once you have these "pure evil" components, you can denoise the data
            masker = NiftiMasker(
                mask_img=self.inputs.mask_file,
                standardize_confounds=True,
                standardize=False,
                smoothing_fwhm=None,
                detrend=False,
                low_pass=None,
                high_pass=None,
                t_r=None,  # This shouldn't be necessary since we aren't bandpass filtering
                reports=False,
            )

            # Denoise the data by fitting and transforming the data file using the masker
            denoised_img_2d = masker.fit_transform(bold_file, confounds=orth_bad_timeseries)

            # Transform denoised data back into 4D space
            denoised_img = masker.inverse_transform(denoised_img_2d)
        else:
            # Non-aggressive denoising
            # Apply the mask to the data image to get a 2d array
            bold_img = nb.load(bold_file)
            data = apply_mask(bold_img, self.inputs.mask_file)

            # Fit GLM to accepted components and rejected components (after adding a constant term)
            regressors = np.hstack(
                (
                    rejected_components,
                    accepted_components,
                    np.ones((mixing.shape[0], 1)),
                ),
            )
            betas = np.linalg.lstsq(regressors, data, rcond=None)[0][:-1]

            # Denoise the data using the betas from just the bad components
            confounds_idx = np.arange(rejected_components.shape[1])
            pred_data = np.dot(rejected_components, betas[confounds_idx, :])
            data_denoised = data - pred_data

            # Save to file
            denoised_img = unmask(data_denoised, self.inputs.mask_file)
            denoised_img.header.set_zooms(bold_img.header.get_zooms())
            denoised_img.header.set_xyzt_units(*bold_img.header.get_xyzt_units())

        self._results['denoised_file'] = os.path.abspath('denoised.nii.gz')
        denoised_img.to_filename(self._results['denoised_file'])

        return runtime
