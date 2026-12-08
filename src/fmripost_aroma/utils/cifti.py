"""Helpers for CIFTI dense time series.

The time axis of a CIFTI dense time series (``.dtseries.nii``) comes first, unlike that of
a NIfTI series, so volumes are selected along the first axis.
"""

from __future__ import annotations

import nibabel as nb
import numpy as np


def is_cifti(img) -> bool:
    """Return whether ``img`` is a CIFTI-2 image."""
    return isinstance(img, nb.Cifti2Image)


def series_image(reference: nb.Cifti2Image, data: np.ndarray, first: int = 0) -> nb.Cifti2Image:
    """Return a dense time series with the grayordinates of ``reference``.

    Parameters
    ----------
    reference
        Dense time series whose brain models and timing the new one keeps.
    data
        Time series, with time on the first axis.
    first
        Index, in ``reference``, of the first volume of ``data``; the start time of the
        new series is shifted accordingly.

    """
    series = reference.header.get_axis(0)
    if not isinstance(series, nb.cifti2.SeriesAxis):
        raise ValueError('Not a CIFTI dense time series: its first axis is not a series.')

    axes = (
        nb.cifti2.SeriesAxis(
            start=series.start + first * series.step,
            step=series.step,
            size=data.shape[0],
            unit=series.unit,
        ),
        reference.header.get_axis(1),
    )
    img = nb.Cifti2Image(data, header=axes, nifti_header=reference.nifti_header)
    img.nifti_header.set_intent('ConnDenseSeries')
    return img
