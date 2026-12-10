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
"""Convert AFNI 3dvolreg motion parameters to and from RAS+ affines.

Vendored from fMRIPrep (``fmriprep/utils/transforms.py`` at commit
``2116561a31201741809081832ff98e6f59eb5e9f``), also Apache-2.0 licensed,
because no fMRIPrep release has these functions yet.
Remove this module and import from ``fmriprep.utils.transforms`` once
fMRIPost-AROMA requires an fMRIPrep release that includes them.
"""

import nibabel as nb
import numpy as np
from nitransforms.io.afni import AFNILinearTransform, AFNILinearTransformArray
from scipy.spatial import transform as sst

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def volreg_to_ras(
    params: np.typing.ArrayLike,
    reference: nb.spatialimages.SpatialImage,
    base: nb.spatialimages.SpatialImage | None = None,
) -> np.ndarray:
    """Convert AFNI 3dvolreg motion parameters to RAS+ affines.

    Parameters
    ----------
    params
        ``(T, 6)`` rows of ``roll pitch yaw dS dL dP`` (degrees and mm),
        as written by ``3dvolreg -1Dfile``. A single row may be passed as ``(6,)``.
    reference
        An image on the grid of the registered BOLD series.
    base
        3dvolreg's ``-base`` image. Defaults to ``reference``.

    Returns
    -------
    ``(T, 4, 4)`` RAS+ affines in nitransforms' convention: each maps
    coordinates in ``base`` to the corresponding coordinates in that BOLD volume.

    Examples
    --------
    >>> img = nb.Nifti1Image(np.zeros((10, 10, 10)), np.diag([2.0, 2.0, 2.0, 1.0]))
    >>> np.allclose(volreg_to_ras(np.zeros(6), img), np.eye(4))
    True

    """
    if base is None:
        base = reference

    params = np.asarray(params, dtype=float).reshape(-1, 6)
    roll, pitch, yaw, dS, dL, dP = params.T
    c_inp, c_bas = _afni_center(reference), _afni_center(base)

    # The parameters describe the input -> base correction, in AFNI's DICOM frame.
    # 3dvolreg composes R = Ry(yaw) @ Rx(pitch) @ Rz(roll) (3dvolreg.c VOLREG_MATVEC)
    correction = np.tile(np.eye(4), (len(params), 1, 1))
    correction[:, :3, :3] = R = sst.Rotation.from_euler(
        'YXZ', np.c_[yaw, pitch, roll], degrees=True
    ).as_matrix()
    correction[:, :3, 3] = c_bas + np.c_[dL, dP, dS] - R @ c_inp

    # -1Dmatrix_save stores the inverse, base -> input; convert it as nitransforms
    # converts that file, including AFNI's de-obliquing
    afni = AFNILinearTransformArray()
    afni.xforms = [AFNILinearTransform() for _ in params]
    for xfm, matrix in zip(afni.xforms, np.linalg.inv(correction), strict=True):
        xfm.structarr['parameters'] = matrix
    return afni.to_ras(reference=base, moving=reference)


def ras_to_volreg(
    matrices: np.typing.ArrayLike,
    reference: nb.spatialimages.SpatialImage,
    base: nb.spatialimages.SpatialImage | None = None,
    degrees: bool = True,
) -> np.ndarray:
    """Convert RAS+ affines to AFNI 3dvolreg motion parameters.

    This is the inverse of :func:`volreg_to_ras`.

    Parameters
    ----------
    matrices
        ``(T, 4, 4)`` RAS+ affines in nitransforms' convention, mapping
        coordinates in ``base`` to coordinates in each BOLD volume.
        A single affine may be passed as ``(4, 4)``.
    reference
        An image on the grid of the BOLD series.
    base
        The image the affines map from. Defaults to ``reference``.
    degrees
        Whether to return angles in degrees (default, matching AFNI) or radians.

    Returns
    -------
    ``(T, 6)`` rows of ``roll pitch yaw dS dL dP`` (degrees and mm),
    as ``3dvolreg -1Dfile`` writes them.

    """
    if base is None:
        base = reference

    matrices = np.asarray(matrices, dtype=float).reshape(-1, 4, 4)
    c_inp, c_bas = _afni_center(reference), _afni_center(base)

    afni = AFNILinearTransformArray.from_ras(matrices, reference=base, moving=reference)
    # -1Dmatrix_save holds base -> input; the parameters describe its inverse,
    # the input -> base correction
    correction = np.linalg.inv(np.stack([xfm.structarr['parameters'] for xfm in afni.xforms]))
    R = correction[:, :3, :3]
    # 3dvolreg composes R = Ry(yaw) @ Rx(pitch) @ Rz(roll) (3dvolreg.c VOLREG_MATVEC)
    yaw, pitch, roll = sst.Rotation.from_matrix(R).as_euler('YXZ', degrees=degrees).T
    # Translations relative to the dataset centers
    dL, dP, dS = (correction[:, :3, 3] + R @ c_inp - c_bas).T
    return np.c_[roll, pitch, yaw, dS, dL, dP]


def _deoblique(oblique: np.ndarray) -> np.ndarray:
    """Return a copy of ``affine`` with obliquity removed, in AFNI's DICOM frame.

    AFNI drops an image's obliquity by snapping its direction cosines to the
    nearest axes and rounding its voxel sizes to 4 decimals, keeping the origin.
    """
    # Rely on nibabel to stably identify the orientation
    axes, flips = nb.orientations.io_orientation(oblique).astype(int).T
    # Voxel axis i points along world axis axes[i], so axis indices permute columns
    # of an identity rotation matrix, and flips are applied per-column
    cosines = np.eye(3)[:, axes] * flips
    zooms = np.round(nb.affines.voxel_sizes(oblique), decimals=4)
    cardinal = nb.affines.from_matvec(zooms * cosines, oblique[:3, 3])
    return LPS @ cardinal


def _afni_center(img: nb.spatialimages.SpatialImage) -> np.ndarray:
    """Return the center of ``img``'s grid after AFNI de-obliques it, in AFNI's DICOM frame.

    3dvolreg rotates about this point (``THD_dataset_center``).
    """
    return nb.affines.apply_affine(_deoblique(img.affine), (np.array(img.shape[:3]) - 1) / 2)
