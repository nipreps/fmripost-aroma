"""Helpers for GIFTI time series.

A GIFTI time series (``.func.gii``) of one hemisphere holds one data array per volume,
so its time axis, like that of a CIFTI dense time series, comes first.
"""

from __future__ import annotations

import nibabel as nb
import numpy as np


def is_gifti(img) -> bool:
    """Return whether ``img`` is a GIFTI image."""
    return isinstance(img, nb.GiftiImage)


def series_data(img: nb.GiftiImage) -> np.ndarray:
    """Return the time series of a GIFTI image, time by vertices.

    Examples
    --------
    >>> img = series_image(_example(), np.arange(6, dtype='f4').reshape(2, 3))
    >>> series_data(img).tolist()
    [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]

    """
    return np.vstack([darray.data for darray in img.darrays])


def series_image(reference: nb.GiftiImage, data: np.ndarray, first: int = 0) -> nb.GiftiImage:
    """Return a GIFTI time series with the metadata of ``reference``.

    Parameters
    ----------
    reference
        Time series whose file metadata, and whose data arrays' intent and metadata,
        the new one keeps.
    data
        Time series, time by vertices.
    first
        Index, in ``reference``, of the first volume of ``data``.

    Examples
    --------
    >>> reference = _example(n_volumes=4)
    >>> img = series_image(reference, np.zeros((2, 3), 'f4'), first=2)
    >>> [darray.meta['volume'] for darray in img.darrays]
    ['2', '3']
    >>> img.meta['AnatomicalStructurePrimary']
    'CortexLeft'

    """
    if first + data.shape[0] > len(reference.darrays):
        raise ValueError(
            f'{data.shape[0]} volumes from volume {first} do not fit in a series of '
            f'{len(reference.darrays)} volumes.'
        )

    darrays = []
    for index, row in enumerate(data, start=first):
        template = reference.darrays[index]
        darrays.append(
            nb.gifti.GiftiDataArray(
                np.asarray(row, dtype=np.float32),
                intent=template.intent,
                datatype='NIFTI_TYPE_FLOAT32',
                meta=nb.gifti.GiftiMetaData(template.meta),
            ),
        )

    return nb.GiftiImage(meta=nb.gifti.GiftiMetaData(reference.meta), darrays=darrays)


def _example(n_volumes=2, n_vertices=3):
    """A small GIFTI time series of the left hemisphere, for the examples."""
    darrays = [
        nb.gifti.GiftiDataArray(
            np.zeros(n_vertices, 'f4'),
            intent='NIFTI_INTENT_TIME_SERIES',
            datatype='NIFTI_TYPE_FLOAT32',
            meta=nb.gifti.GiftiMetaData({'volume': str(volume)}),
        )
        for volume in range(n_volumes)
    ]
    meta = nb.gifti.GiftiMetaData({'AnatomicalStructurePrimary': 'CortexLeft'})
    return nb.GiftiImage(meta=meta, darrays=darrays)
