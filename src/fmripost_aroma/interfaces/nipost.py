"""Nipype interfaces to resample BOLD data with nipost, in one shot.

These mirror fMRIPrep's own resampling interfaces
(``fmriprep/interfaces/resampling.py``), which call the same nipost functions, so
that a series generated here matches the one fMRIPrep would have written.

.. autoclass:: NiPostResample
.. autoclass:: NiPostResampleImage
.. autofunction:: estimate_resample_mem_gb

"""

from __future__ import annotations

from collections.abc import Sequence

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import fname_presuffix


class _NiPostResampleInputSpec(BaseInterfaceInputSpec):
    bold_file = File(exists=True, mandatory=True, desc='4D BOLD series to resample')
    metadata = traits.Dict(
        mandatory=True,
        desc='Metadata of the BOLD series (phase encoding, readout time)',
    )
    target_ref = File(
        exists=True,
        mandatory=True,
        desc='Image defining the target grid (shape and affine)',
    )
    hmc_xfm = File(exists=True, desc='Head-motion transforms (orig -> run boldref)')
    coreg_xfms = InputMultiObject(
        File(exists=True),
        desc='Transforms from the run boldref to the anatomical reference, in order',
    )
    anat2std_xfm = File(exists=True, desc='Anatomical-to-template transform')
    run2fmap_xfm = File(exists=True, desc='Transform from the run boldref to the fieldmap')
    fmap_coeffs = InputMultiObject(
        File(exists=True),
        desc='B-spline coefficients of the fieldmap; enables distortion correction',
    )
    jacobian = traits.Bool(
        False,
        usedefault=True,
        desc='Modulate intensities by the Jacobian of the distortion',
    )
    fallback_trt = traits.Either(
        None,
        'estimated',
        traits.Float,
        usedefault=True,
        desc="fMRIPrep's --fallback-total-readout-time, for missing readout metadata",
    )
    order = traits.Int(3, usedefault=True, desc='Interpolation order')
    nthreads = traits.Int(1, usedefault=True, desc='Number of threads')


class _NiPostResampleOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='BOLD series resampled to the target grid')


class NiPostResample(SimpleInterface):
    """Resample a BOLD series to a target grid, applying head-motion correction,
    susceptibility-distortion correction and spatial normalization in one step.

    The transform chain is ``[hmc_xfm, *coreg_xfms, anat2std_xfm]``; leave out
    ``anat2std_xfm`` to resample to the anatomical reference, and ``coreg_xfms`` too
    to resample to the run's BOLD reference.

    As in fMRIPrep's ``ResampleSeries``, the series is reoriented to positive direction
    cosines and the readout is read from the metadata only when a fieldmap applies.
    """

    input_spec = _NiPostResampleInputSpec
    output_spec = _NiPostResampleOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        from nipost import load_transforms, reconstruct_fieldmap, resample_image
        from nipost.epi import ensure_positive_cosines, get_trt
        from nipost.fieldmap import reconstruct_gradient

        source = nb.load(self.inputs.bold_file)
        target = nb.load(self.inputs.target_ref)

        run2target = list(_defined(self.inputs.coreg_xfms) or [])
        if isdefined(self.inputs.anat2std_xfm):
            run2target.append(self.inputs.anat2std_xfm)

        bold2target = [self.inputs.hmc_xfm] if isdefined(self.inputs.hmc_xfm) else []
        bold2target += run2target
        transforms = load_transforms(bold2target, [False])

        fieldmap = gradient = pe_info = None
        if _defined(self.inputs.fmap_coeffs):
            if not isdefined(self.inputs.run2fmap_xfm):
                raise ValueError('Distortion correction requires run2fmap_xfm')

            coefficients = [nb.load(path) for path in self.inputs.fmap_coeffs]
            # Maps target points into the fieldmap space
            fmap2target = load_transforms(
                [self.inputs.run2fmap_xfm, *run2target],
                [True] + [False] * len(run2target),
            )
            fieldmap = reconstruct_fieldmap(coefficients, target, fmap2target)
            if self.inputs.jacobian:
                gradient = reconstruct_gradient(
                    coefficients,
                    target,
                    fmap2target,
                    load_transforms([self.inputs.run2fmap_xfm], [True]),
                )

            # As fMRIPrep's DistortionParameters and ResampleSeries: without a readout
            # time or phase-encoding direction, resample without distortion correction
            fallback = self.inputs.fallback_trt
            ro_time = pe_dir = None
            try:
                ro_time = get_trt(
                    self.inputs.metadata,
                    self.inputs.bold_file,
                    use_estimate=fallback == 'estimated',
                    fallback=fallback if isinstance(fallback, float) else None,
                )
                pe_dir = self.inputs.metadata['PhaseEncodingDirection']
            except (KeyError, ValueError):
                pass

            if pe_dir and ro_time:
                pe_axis = 'ijk'.index(pe_dir[0])
                # nitransforms displacements are positive
                source, axcodes = ensure_positive_cosines(source)
                flip = (axcodes[pe_axis] in 'LPI') ^ pe_dir.endswith('-')
                nvols = source.shape[3] if source.ndim > 3 else 1
                pe_info = [(pe_axis, -ro_time if flip else ro_time)] * nvols
            else:
                # nipost >= 0.4 rejects a fieldmap without phase-encoding info
                fieldmap = gradient = None

        resampled = resample_image(
            source=source,
            target=target,
            transforms=transforms,
            fieldmap=fieldmap,
            pe_info=pe_info,
            fieldmap_gradient=gradient,
            nthreads=self.inputs.nthreads,
            order=self.inputs.order,
        )
        out_file = fname_presuffix(
            self.inputs.bold_file,
            suffix='_resampled',
            newpath=runtime.cwd,
        )
        resampled.to_filename(out_file)
        self._results['out_file'] = out_file
        return runtime


class _NiPostResampleImageInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='3D image to resample')
    target_ref = File(
        exists=True,
        mandatory=True,
        desc='Image defining the target grid (shape and affine)',
    )
    transforms = InputMultiObject(
        File(exists=True),
        desc='Transforms from in_file to target_ref, in order; none for identity',
    )
    inverse = InputMultiObject(
        traits.Bool,
        value=[False],
        usedefault=True,
        desc='Whether to invert each transform (or a single flag for all)',
    )
    order = traits.Int(0, usedefault=True, desc='Interpolation order (0 for labels)')
    output_dtype = traits.Str(
        'uint8',
        usedefault=True,
        desc='Data type of the output (values are rounded for integer types)',
    )


class _NiPostResampleImageOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Image resampled to the target grid')


class NiPostResampleImage(SimpleInterface):
    """Resample a 3D image (a mask or a segmentation) to a target grid.

    Unlike :class:`NiPostResample`, no fieldmap or phase-encoding information is used,
    so images without EPI metadata can be resampled.
    """

    input_spec = _NiPostResampleImageInputSpec
    output_spec = _NiPostResampleImageOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np
        from nipost import load_transforms, resample_image

        transforms = list(_defined(self.inputs.transforms) or [])
        inverse = list(self.inputs.inverse)
        if len(inverse) == 1:
            inverse *= max(len(transforms), 1)

        source = nb.load(self.inputs.in_file)
        resampled = resample_image(
            source=source,
            target=nb.load(self.inputs.target_ref),
            transforms=load_transforms(transforms, inverse[: len(transforms)] or [False]),
            fieldmap=None,
            pe_info=None,
            order=self.inputs.order,
        )

        dtype = np.dtype(self.inputs.output_dtype)
        data = np.asanyarray(resampled.dataobj)
        if np.issubdtype(dtype, np.integer):
            data = np.rint(data)

        out_img = nb.Nifti1Image(data.astype(dtype), resampled.affine, resampled.header)
        out_img.set_data_dtype(dtype)
        out_file = fname_presuffix(
            self.inputs.in_file,
            suffix='_resampled',
            newpath=runtime.cwd,
        )
        out_img.to_filename(out_file)
        self._results['out_file'] = out_file
        return runtime


def _defined(value):
    return value if isdefined(value) else None


def estimate_resample_mem_gb(
    source_shape: Sequence[int],
    target_shape: Sequence[int],
    *,
    fieldmap: bool = False,
    jacobian: bool = False,
) -> float:
    """Estimate the peak memory, in GB, of :class:`NiPostResample`.

    nipost holds the whole source series as float32 and allocates the full output
    series, plus the target coordinates (twice, as float32 and after mapping), the
    fieldmap and its gradient in the target grid.

    Examples
    --------
    >>> round(estimate_resample_mem_gb((64, 64, 32, 200), (91, 109, 91)), 2)
    0.79
    >>> round(estimate_resample_mem_gb((64, 64, 32, 200), (91, 109, 91), jacobian=True), 2)
    0.81

    """
    import numpy as np

    nvols = int(source_shape[3]) if len(source_shape) > 3 else 1
    source_voxels = int(np.prod(source_shape[:3]))
    target_voxels = int(np.prod(target_shape[:3]))
    # float32 series in and out, plus coordinates (3 floats x 2 copies)
    nbytes = 4 * nvols * (source_voxels + target_voxels) + 4 * 6 * target_voxels
    if fieldmap:
        nbytes += 4 * target_voxels

    if jacobian:
        nbytes += 4 * 3 * target_voxels * 2

    return nbytes / 1024**3
