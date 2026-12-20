.. include:: links.rst

.. _outputs:

---------------------------
Outputs of *fMRIPost-AROMA*
---------------------------

*fMRIPost-AROMA* outputs conform to the :abbr:`BIDS (brain imaging data structure)`
Derivatives specification (see `BIDS Derivatives`_, along with the
upcoming `BEP 011`_ and `BEP 012`_).
The ICA outputs follow the draft `BEP 039`_ (dimensionality reduction-based
networks), as the model ``AROMA``.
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
      models.tsv
      model-AROMA_bold.json
      model-AROMA_participants.tsv
      .bidsignore

For each participant in the dataset,
a directory of derivatives (``sub-<label>/``)
and a visual report (``sub-<label>.html``) are generated.
The log directory contains `citation boilerplate`_ text.
``dataset_description.json`` is a metadata file in which fMRIPost-AROMA
records metadata recommended by the BIDS standard.
``models.tsv``, ``model-AROMA_bold.json`` and ``model-AROMA_participants.tsv``
describe the ICA-AROMA model (see :ref:`ica_outputs`).
As `BEP 039`_ is not part of BIDS yet, ``.bidsignore`` hides its files from the
BIDS validator.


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
    Both also list ICA-AROMA's mixing matrix (``param-mixing_timeseries.tsv``) and
    component classifications (``model-AROMA_metrics.tsv``).
``RepetitionTime`` (or ``VolumeTiming``), ``DelayTime``, ``AcquisitionDuration``
    Timing of the series, as *fMRIPrep* writes it.
``SliceTimingCorrected``, ``StartTime``
    Whether the series was slice-timing corrected and, if so, the time each volume
    was corrected to.
``SliceTimingCorrectionSource``
    For a generated series, where the slice-timing decision came from:
    *fMRIPrep*'s sidecars (``sidecars``), its ``fmriprep.toml`` (``fmriprep.toml``),
    *fMRIPrep*'s defaults when it left no record (``fmriprep defaults``, with
    ``--slice-time-ref``), ``--force slicetiming`` (``force``) or
    ``--ignore slicetiming`` (``ignore``).
``JacobianModulated``, ``JacobianModulationSource``
    For a generated series that was corrected with a fieldmap, whether the correction
    was modulated by the Jacobian of the fieldmap, and where that decision came from:
    *fMRIPrep*'s ``fmriprep.toml`` (``fmriprep.toml``), the method of the fieldmap
    estimator (``estimator``), *fMRIPrep*'s defaults when it left no record
    (``fmriprep defaults``), ``--force fmap-jacobian`` (``force``) or
    ``--ignore fmap-jacobian`` (``ignore``).
``NonSteadyStateVolumes``, ``NonSteadyStateVolumesSource``
    The number of initial volumes ICA-AROMA and denoising skipped, and where that
    number came from: ``--dummy-scans`` (``user``), the non-steady-state columns of
    the confounds (``confounds``), ``fmriprep.toml``, or detection (``detected``).

In a surface output space (see :ref:`output-spaces`), each hemisphere is denoised
and written on its own, with its own sidecar::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_hemi-<L|R>_space-<space>[_den-<density>]_desc-<method>Denoised_bold.func.gii
      sub-<label>_[specifiers]_hemi-<L|R>_space-<space>[_den-<density>]_desc-<method>Denoised_bold.json

A surface series collected from *fMRIPrep* has the fields above, with *fMRIPrep*'s
timing. A generated one has the timing of the series in the anatomical reference it
was sampled from, and its ``Sources`` also list the surfaces, spheres and good-voxels
mask it was sampled with.

With ``--cifti-output`` (see :ref:`cifti_outputs`), a CIFTI dense time series is
denoised too, at every grayordinate::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-<method>Denoised_bold.dtseries.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-<method>Denoised_bold.json

Its sidecar keeps the description of the grayordinates (from *fMRIPrep*'s sidecar,
or from the generation of the file) and adds ``Sources`` and ``NonSteadyStateVolumes``
and ``NonSteadyStateVolumesSource``, as above.
A collected file keeps *fMRIPrep*'s timing; a generated one has the timing of the
MNI152NLin6Asym series its subcortical structures come from.

``dataset_description.json`` lists, in ``GeneratedBy``, fMRIPost-AROMA, the version of
*nipost* that resampled any series fMRIPost-AROMA generated, and the *fMRIPrep* run
whose derivatives were used.


.. _ica_outputs:

ICA derivatives
~~~~~~~~~~~~~~~

The ICA outputs follow the draft `BEP 039`_, as the model ``AROMA``: the spatial ICA
of each run with FSL MELODIC, whose components ICA-AROMA classifies.
The model is described at the root of the dataset::

  <output_dir>/
    models.tsv
    model-AROMA_bold.json
    model-AROMA_participants.tsv

``models.tsv`` lists the model (``model_id``, ``datatype`` and ``description``).
``model-AROMA_bold.json`` describes it: ``ModelType`` (``ICA``), ``Algorithm``
(``MELODIC``), MELODIC's parameters (``AlgorithmParams``: ``--melodic-dimensionality``,
the mixture-model threshold and ``--melodic-seed``), ``NDimensions`` when the number
of components was fixed, the ``Mask``, the ``Software`` (FSL MELODIC and its version),
and, in ``SoftwareParameters``, the classifier, the space, the SUSAN smoothing and the
version of fMRIPost-AROMA.
``model-AROMA_participants.tsv`` lists every participant with ICA-AROMA outputs in the
dataset.

The outputs of each run are stored in the ``func/`` subfolder::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_model-AROMA_space-MNI152NLin6Asym_res-2_param-components_stat-z_boldmap.nii.gz
      sub-<label>_[specifiers]_model-AROMA_space-MNI152NLin6Asym_res-2_param-components_stat-z_boldmap.json
      sub-<label>_[specifiers]_model-AROMA_space-MNI152NLin6Asym_res-2_param-components_stat-z_desc-thresholded_boldmap.nii.gz
      sub-<label>_[specifiers]_model-AROMA_space-MNI152NLin6Asym_res-2_param-components_stat-z_desc-thresholded_boldmap.json
      sub-<label>_[specifiers]_model-AROMA_space-MNI152NLin6Asym_res-2_param-mixing_timeseries.tsv
      sub-<label>_[specifiers]_model-AROMA_space-MNI152NLin6Asym_res-2_param-mixing_timeseries.json
      sub-<label>_[specifiers]_model-AROMA_metrics.tsv
      sub-<label>_[specifiers]_model-AROMA_metrics.json

The components map (``param-components``) has the z-statistic map of each component
along the fourth dimension (MELODIC's ``melodic_IC.nii.gz``).
The thresholded components map (``param-components_stat-z_desc-thresholded``) has the
same maps after MELODIC's mixture-model thresholding (p > 0.5), merged from its
``stats/thresh_zstat*`` files as the original ICA-AROMA does.
ICA-AROMA computes its spatial features (edge and CSF fractions) on the thresholded maps.
The mixing matrix (``param-mixing``) has the time series of each component, in columns
named ``1`` to ``N``, in the order of the maps.
MELODIC orders components by the variance they explain.
The non-steady-state volumes, removed before ICA, are zeros in the mixing matrix.

The sidecars of the component maps and the mixing matrix hold the `BEP 039`_ metadata:
``ModelDescriptionPath`` (``bids::model-AROMA_bold.json``), ``ComponentsOrdered``,
``ComponentsOrderedDescription``, ``ComponentsType`` (``Timepoints``), ``Sources``
(BIDS URIs of the BOLD series and brain mask ICA was run on, or, if fMRIPost-AROMA
generated that series, of the files it was generated from),
``VarianceExplained`` (the percentage of the total variance each component explains)
and ``Dropped`` (``true`` for the components ICA-AROMA classified as motion-related).
Both are keyed by component number.
The sidecar of the mixing matrix also has ``NonSteadyStateVolumes``.

The metrics (``model-AROMA_metrics.tsv``) have one row per component: its number
(``component``), the features ICA-AROMA classified it with, its classification
(``accepted`` or ``rejected``), the rationale, and the variance it explains.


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
      sub-<label>_[specifiers]_model-AROMA_desc-confounds_timeseries.tsv

Confounds
---------

*fMRIPost-AROMA* outputs a set of confounds that can be used to denoise the data.
These are stored in a TSV file (``model-AROMA_desc-confounds_timeseries.tsv``).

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
