"""Metadata of the denoised BOLD series.

Every function here is pure. The workflows add the BIDS URIs of the files ICA-AROMA
writes (mixing matrix and classifications) to ``Sources`` when they run.

.. autofunction:: timing_metadata
.. autofunction:: collected_timing
.. autofunction:: denoised_metadata

"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

#: Timing fields of a preprocessed BOLD series, as fMRIPrep writes them
TIMING_KEYS = (
    'RepetitionTime',
    'VolumeTiming',
    'DelayTime',
    'AcquisitionDuration',
    'SliceTimingCorrected',
    'StartTime',
)


def timing_metadata(
    raw_metadata: Mapping,
    *,
    slice_timing_corrected: bool,
    start_time: float | None = None,
) -> dict:
    """Return the timing metadata of a BOLD series fMRIPost-AROMA generated.

    Mirrors fMRIPrep's ``prepare_timing_parameters``
    (``fmriprep/workflows/bold/outputs.py``), with the slice-timing decision given
    explicitly instead of read from fMRIPrep's configuration. ``SliceTiming`` no longer
    applies after slice-timing correction or resampling, so it is dropped; when the
    acquisition is shorter than the repetition time, its duration is kept as
    ``DelayTime`` (or ``AcquisitionDuration`` with ``VolumeTiming``).

    Parameters
    ----------
    raw_metadata
        Metadata of the raw BOLD series.
    slice_timing_corrected
        Whether the series was slice-timing corrected.
    start_time
        The reference time of the correction (``tzero``), if it was applied.

    Examples
    --------
    >>> timing_metadata({'RepetitionTime': 2}, slice_timing_corrected=False)
    {'RepetitionTime': 2, 'SliceTimingCorrected': False}
    >>> timing_metadata(
    ...     {'RepetitionTime': 2, 'SliceTiming': [0.0, 0.2, 0.4, 0.6]},
    ...     slice_timing_corrected=True,
    ...     start_time=0.3,
    ... )
    {'RepetitionTime': 2, 'SliceTimingCorrected': True, 'DelayTime': 1.2, 'StartTime': 0.3}
    >>> timing_metadata(
    ...     {'VolumeTiming': [0.0, 1.0, 2.0, 5.0], 'SliceTiming': [0.0, 0.2, 0.4, 0.6, 0.8]},
    ...     slice_timing_corrected=False,
    ... )  # doctest: +NORMALIZE_WHITESPACE
    {'VolumeTiming': [0.0, 1.0, 2.0, 5.0], 'SliceTimingCorrected': False,
     'AcquisitionDuration': 1.0}

    """
    timing = {
        key: raw_metadata[key]
        for key in ('RepetitionTime', 'VolumeTiming', 'DelayTime', 'AcquisitionDuration')
        if key in raw_metadata
    }
    timing['SliceTimingCorrected'] = bool(slice_timing_corrected)

    slice_timing = sorted(raw_metadata.get('SliceTiming') or [])
    if len(slice_timing) > 1:
        # Final slice onset + slice duration
        acquisition = slice_timing[-1] + (slice_timing[1] - slice_timing[0])
        if 'RepetitionTime' in timing:
            repetition_time = timing['RepetitionTime']
            if not np.isclose(repetition_time, acquisition) and acquisition < repetition_time:
                timing['DelayTime'] = repetition_time - acquisition
        elif 'VolumeTiming' in timing:
            timing['AcquisitionDuration'] = acquisition

    if slice_timing_corrected:
        if start_time is None:
            raise ValueError('A slice-timing corrected series needs its StartTime.')

        timing['StartTime'] = float(start_time)

    return timing


def collected_timing(sidecar: Mapping | None) -> dict:
    """Return the timing fields of a collected series' fMRIPrep sidecar.

    Examples
    --------
    >>> collected_timing({'RepetitionTime': 2, 'SliceTimingCorrected': True,
    ...                   'StartTime': 0.9, 'SkullStripped': False})
    {'RepetitionTime': 2, 'SliceTimingCorrected': True, 'StartTime': 0.9}
    >>> collected_timing(None)
    {}

    """
    return {key: sidecar[key] for key in TIMING_KEYS if key in (sidecar or {})}


def denoised_metadata(
    timing: Mapping,
    *,
    dummy_scans: int,
    dummy_scans_source: str,
    stc_source: str | None = None,
    jacobian: bool | None = None,
    jacobian_source: str | None = None,
) -> dict:
    """Assemble the sidecar of a denoised BOLD series, without its ``Sources``.

    Parameters
    ----------
    timing
        Timing metadata of the series (:func:`timing_metadata` or
        :func:`collected_timing`).
    dummy_scans
        Number of initial volumes ICA-AROMA and denoising skipped.
    dummy_scans_source
        Where that number came from: ``'user'`` (``--dummy-scans``), ``'confounds'``
        (fMRIPrep's or the stand-in's non-steady-state columns), ``'fmriprep.toml'``
        or ``'detected'``.
    stc_source
        For a generated series, where the slice-timing decision came from:
        ``'sidecars'``, ``'fmriprep.toml'``, ``'fmriprep defaults'`` (fMRIPrep left no
        record), ``'force'`` (``--force slicetiming``) or ``'ignore'``
        (``--ignore slicetiming``).
    jacobian
        For a generated, fieldmap-corrected series, whether the correction was
        modulated by the Jacobian.
    jacobian_source
        Where the Jacobian decision came from: ``'fmriprep.toml'``, ``'estimator'``,
        ``'fmriprep defaults'``, ``'force'`` or ``'ignore'`` (``--force``/``--ignore
        fmap-jacobian``).

    Examples
    --------
    >>> denoised_metadata(
    ...     {'RepetitionTime': 2, 'SliceTimingCorrected': False},
    ...     dummy_scans=1,
    ...     dummy_scans_source='confounds',
    ... )  # doctest: +NORMALIZE_WHITESPACE
    {'RepetitionTime': 2, 'SliceTimingCorrected': False, 'NonSteadyStateVolumes': 1,
     'NonSteadyStateVolumesSource': 'confounds'}

    """
    metadata = dict(timing)
    if stc_source is not None:
        metadata['SliceTimingCorrectionSource'] = stc_source

    if jacobian is not None:
        metadata['JacobianModulated'] = bool(jacobian)
        metadata['JacobianModulationSource'] = jacobian_source

    metadata['NonSteadyStateVolumes'] = int(dummy_scans)
    metadata['NonSteadyStateVolumesSource'] = dummy_scans_source
    return metadata
