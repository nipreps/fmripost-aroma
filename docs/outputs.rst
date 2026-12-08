.. include:: links.rst

.. _outputs:

---------------------------
Outputs of *fMRIPost-AROMA*
---------------------------

*fMRIPost-AROMA* outputs conform to the :abbr:`BIDS (brain imaging data structure)`
Derivatives specification (see `BIDS Derivatives`_, along with the
upcoming `BEP 011`_ and `BEP 012`_).
*fMRIPost-AROMA* generates three broad classes of outcomes:

1.  **Visual QA (quality assessment) reports**:
    One :abbr:`HTML (hypertext markup language)` per subject,
    that allows the user a thorough visual assessment of the quality
    of processing and ensures the transparency of *fMRIPost-AROMA* operation.

2.  **ICA outputs**:
    Outputs from the independent component analysis (ICA).
    For example, the mixing matrix and component weight maps.

3.  **Derivatives (denoised data)**:
    Denoised fMRI data in the requested output spaces and resolutions.

4.  **Confounds**:
    Time series of ICA components classified as noise.


Layout
------

Assuming fMRIPost-AROMA is invoked with::

    fmripost_aroma <input_dir>/ <output_dir>/ participant [OPTIONS]

The outputs will be a `BIDS Derivatives`_ dataset of the form::

    <output_dir>/
      logs/
      sub-<label>/
      sub-<label>.html
      dataset_description.json
      .bidsignore

For each participant in the dataset,
a directory of derivatives (``sub-<label>/``)
and a visual report (``sub-<label>.html``) are generated.
The log directory contains `citation boilerplate`_ text.
``dataset_description.json`` is a metadata file in which fMRIPost-AROMA
records metadata recommended by the BIDS standard.


Visual Reports
--------------

*fMRIPost-AROMA* outputs summary reports,
written to ``<output dir>/fmripost_aroma/sub-<label>.html``.
These reports provide a quick way to make visual inspection of the results easy.


Derivatives of *fMRIPost-AROMA* (denoised data)
-----------------------------------------------

Derivative data are written to
``<output dir>/sub-<label>/``.
The `BIDS Derivatives`_ specification describes the naming and metadata conventions we follow.

Denoised BOLD series
~~~~~~~~~~~~~~~~~~~~

Each denoised series is written in every output space with a ``desc`` of the
denoising method (``nonaggrDenoised``, ``aggrDenoised`` or ``orthaggrDenoised``)::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_space-<space>_desc-<method>Denoised_bold.nii.gz
      sub-<label>_[specifiers]_space-<space>_desc-<method>Denoised_bold.json

Its JSON sidecar records how the series was made:

``Sources``
    BIDS URIs of the files the series was computed from.
    For a series collected from *fMRIPrep*, its preprocessed BOLD series and brain mask;
    for one fMRIPost-AROMA generated, the raw BOLD series, *fMRIPrep*'s brain mask of
    the BOLD reference, and every transform applied to it (head motion,
    coregistration, normalization and, with a fieldmap, the fieldmap transform and
    coefficients).
    Both also list ICA-AROMA's mixing matrix (``desc-melodic_mixing.tsv``) and
    component classifications (``desc-aroma_metrics.tsv``).
``RepetitionTime`` (or ``VolumeTiming``), ``DelayTime``, ``AcquisitionDuration``
    Timing of the series, as *fMRIPrep* writes it.
``SliceTimingCorrected``, ``StartTime``
    Whether the series was slice-timing corrected and, if so, the time each volume
    was corrected to.
``SliceTimingCorrectionSource``
    For a generated series, where the slice-timing decision came from:
    *fMRIPrep*'s sidecars (``sidecars``), its ``fmriprep.toml`` (``fmriprep.toml``),
    or ``--fmriprep-stc`` (``override``).
``JacobianModulated``, ``JacobianModulationSource``
    For a generated series that was corrected with a fieldmap, whether the correction
    was modulated by the Jacobian of the fieldmap, and where that decision came from.
``NonSteadyStateVolumes``, ``NonSteadyStateVolumesSource``
    The number of initial volumes ICA-AROMA and denoising skipped, and where that
    number came from: ``--dummy-scans`` (``user``), the non-steady-state columns of
    the confounds (``confounds``), ``fmriprep.toml``, or detection (``detected``).

With ``--cifti-output`` (see :ref:`cifti_outputs`), *fMRIPrep*'s CIFTI dense time
series is denoised too, at every grayordinate::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-<method>Denoised_bold.dtseries.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-<method>Denoised_bold.json

Its sidecar keeps the description of the grayordinates and the timing from
*fMRIPrep*'s, and adds ``Sources`` (*fMRIPrep*'s dense time series, the mixing matrix
and the classifications) and ``NonSteadyStateVolumes`` and
``NonSteadyStateVolumesSource``, as above.

``dataset_description.json`` lists, in ``GeneratedBy``, fMRIPost-AROMA, the version of
*nipost* that resampled any series fMRIPost-AROMA generated, and the *fMRIPrep* run
whose derivatives were used.


ICA derivatives
~~~~~~~~~~~~~~~

ICA outputs are stored in the ``func/`` subfolder::

  sub-<label>/
    func/
      sub-<label>_space-MNI152NLin6Asym_res-2_desc-melodic_mixing.tsv
      sub-<label>_space-MNI152NLin6Asym_res-2_desc-melodic_mixing.json
      sub-<label>_space-MNI152NLin6Asym_res-2_desc-melodic_components.nii.gz
      sub-<label>_space-MNI152NLin6Asym_res-2_desc-melodic_components.json


Functional derivatives
~~~~~~~~~~~~~~~~~~~~~~

Functional derivatives are stored in the ``func/`` subfolder.
All derivatives contain ``task-<task_label>`` (mandatory) and ``run-<run_index>`` (optional), and
these will be indicated with ``[specifiers]``::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_space-MNI152NLin6Asym_res-2_desc-aggrDenoised_bold.nii.gz
      sub-<label>_[specifiers]_space-MNI152NLin6Asym_res-2_desc-nonaggrDenoised_bold.nii.gz
      sub-<label>_[specifiers]_space-MNI152NLin6Asym_res-2_desc-orthaggrDenoised_bold.nii.gz

**Regularly gridded outputs (images)**.
Volumetric output spaces labels (``<label>`` above, and in the following) include
``MNI152NLin6Asym`` (default).

**Extracted confounding time series**.
For each :abbr:`BOLD (blood-oxygen level dependent)` run processed with *fMRIPost-AROMA*,
an accompanying *confounds* file will be generated.
Confounds_ are saved as a :abbr:`TSV (tab-separated value)` file::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_desc-aroma_metrics.tsv
      sub-<label>_[specifiers]_desc-aroma_metrics.json
      sub-<label>_[specifiers]_desc-aroma_timeseries.tsv
      sub-<label>_[specifiers]_desc-aroma_timeseries.json

Confounds
---------

*fMRIPost-AROMA* outputs a set of confounds that can be used to denoise the data.
These are stored in a TSV file (``desc-aroma_timeseries.tsv``) and a JSON file
(``desc-aroma_timeseries.json``) that contains metadata about the confounds.

The confounds generated by *fMRIPost-AROMA* are ICA component time series
classified as "rejected" by ICA-AROMA.

Columns starting with ``aroma_motion_`` are the raw noise ICA component time series.
Columns starting with ``aroma_orth_motion_`` are the noise ICA component time series,
after z-scoring and orthogonalization with respect to the signal ICA component time series.

Stand-in motion confounds
~~~~~~~~~~~~~~~~~~~~~~~~~

*fMRIPrep* writes no confounds at ``--level minimal`` or ``--level resampling``.
For those runs, *fMRIPost-AROMA* rebuilds the confounds it needs from *fMRIPrep*'s
head-motion transforms and head-motion reference, with the interfaces *fMRIPrep*'s
confounds workflow uses, and writes them as::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_desc-motion_timeseries.tsv
      sub-<label>_[specifiers]_desc-motion_timeseries.json

The file has the six head-motion parameters (``trans_x``, ``trans_y``, ``trans_z``,
``rot_x``, ``rot_y``, ``rot_z``), ``framewise_displacement``, and one
``non_steady_state_outlierXX`` column per volume *fMRIPrep* treated as non-steady-state
(from its configuration, or detected on the raw BOLD series as *fMRIPrep* detects them).
It is a reconstruction, not an *fMRIPrep* output, and is used for ICA-AROMA's motion
features and the carpet plots.

Confounds and "carpet"-plot on the visual reports
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The visual reports provide several sections per task and run to aid designing
a denoising strategy for subsequent analysis.
Some of the estimated confounds are plotted with a "carpet" visualization of the
:abbr:`BOLD (blood-oxygen level-dependent)` time series [Power2016]_.
An example of these plots follows:

See implementation on :mod:`~fmripost_aroma.workflows.bold.confounds.init_bold_confs_wf`.
