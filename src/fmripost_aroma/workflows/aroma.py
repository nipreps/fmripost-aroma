# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2023 The NiPreps Developers <nipreps@gmail.com>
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
"""fMRIPost-AROMA workflows to run ICA-AROMA."""

from fmripost.workflows.runs import estimate_datasink_mem_gb
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_aroma import config
from fmripost_aroma.interfaces.aroma import AROMAClassifier
from fmripost_aroma.interfaces.bids import DerivativesDataSink
from fmripost_aroma.utils.utils import _get_wf_name

#: The BEP039 model of the decomposition and classification
MODEL_ID = 'AROMA'
#: BIDS URI of the model description, at the root of the output dataset
MODEL_DESCRIPTION_URI = f'bids::model-{MODEL_ID}_bold.json'
#: Metadata shared by the components map and the mixing matrix (BEP039)
_ICA_METADATA = {
    'ModelDescriptionPath': MODEL_DESCRIPTION_URI,
    'ComponentsOrdered': True,
    'ComponentsOrderedDescription': 'Ordered by variance explained, in descending order.',
    'ComponentsType': 'Timepoints',
}
COMPONENTS_METADATA = {
    'Description': (
        'Spatial maps of the components MELODIC estimated, as z-statistics, '
        'stacked along the fourth dimension.'
    ),
    **_ICA_METADATA,
}
THRESHOLDED_METADATA = {
    'Description': (
        'Spatial maps of the components MELODIC estimated, as z-statistics, after '
        'its mixture-model thresholding (p > 0.5), stacked along the fourth '
        'dimension. ICA-AROMA computes its spatial features on these maps.'
    ),
    **_ICA_METADATA,
}
MIXING_METADATA = {
    'Description': (
        'Time series of the components MELODIC estimated (the mixing matrix), '
        'one column per component.'
    ),
    **_ICA_METADATA,
}


#: Kernel width (FWHM in mm) of the SUSAN smoothing before MELODIC
SUSAN_FWHM = 6.0


def init_ica_aroma_wf(
    *,
    bold_file: str,
    metadata: dict,
    mem_gb: dict,
    susan_fwhm: float = SUSAN_FWHM,
    sources=None,
    bold_shape=None,
):
    """Build a workflow that runs `ICA-AROMA`_.

    This workflow wraps `ICA-AROMA`_ to identify and remove motion-related
    independent components from a BOLD time series.

    The following steps are performed:

    #. Remove non-steady state volumes from the bold series.
    #. Smooth data using FSL `susan`, with a kernel width FWHM=6.0mm.
    #. Run FSL `melodic` outside of ICA-AROMA to generate the report
    #. Run ICA-AROMA
    #. Aggregate components and classifications to TSVs

    There is a current discussion on whether other confounds should be extracted
    before or after denoising `here
    <http://nbviewer.jupyter.org/github/nipreps/fmriprep-notebooks/blob/
    922e436429b879271fa13e76767a6e73443e74d9/issue-817_aroma_confounds.ipynb>`__.

    .. _ICA-AROMA: https://github.com/maartenmennes/ICA-AROMA

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_aroma.utils.docs import mock_config
            from fmripost_aroma.workflows.aroma import init_ica_aroma_wf

            with mock_config():
                wf = init_ica_aroma_wf(
                    bold_file='sub-01_task-rest_bold.nii.gz',
                    metadata={'RepetitionTime': 1.0},
                    mem_gb={'resampled': 1.0},
                    susan_fwhm=6.0,
                )

    Parameters
    ----------
    bold_file
        BOLD series used as name source for derivatives
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    susan_fwhm : :obj:`float`
        Kernel width (FWHM in mm) for the smoothing step with
        FSL ``susan`` (default: 6.0mm)
    sources
        Paths of the files the decomposition was computed from (the BOLD series in
        MNI152NLin6Asym and its brain mask, or the files they were generated from),
        written to ``Sources`` of the components map and the mixing matrix as BIDS URIs.
    bold_shape
        Shape of the BOLD series in MNI152NLin6Asym, to estimate the memory that writing
        out the components needs.

    Inputs
    ------
    bold_std
        BOLD series in template space
    bold_mask_std
        BOLD series mask in template space
    confounds
        fMRIPrep-formatted confounds file, which must include the following columns:
        "trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z".
    skip_vols
        number of non steady state volumes

    Outputs
    -------
    mixing
        FSL MELODIC mixing matrix
    aroma_features
        TSV of feature values used to classify components in ``mixing``.
    features_metadata
        Dictionary describing the ICA-AROMA run
    aroma_confounds
        TSV of confounds identified as noise by ICA-AROMA
    mixing_file
        The mixing matrix, as written to the output directory
    metrics_file
        The component classifications, as written to the output directory
    """

    from nipype.interfaces import fsl
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSURI

    from fmripost_aroma.interfaces.confounds import ICAConfounds
    from fmripost_aroma.interfaces.nilearn import MeanImage, MedianValue
    from fmripost_aroma.interfaces.reportlets import ICAAROMARPT, ICAAROMAMetricsRPT

    workflow = Workflow(name=_get_wf_name(bold_file, 'aroma'))
    workflow.__postdesc__ = f"""\
Automatic removal of motion artifacts using independent component analysis
[ICA-AROMA, @ica_aroma] was performed on the *preprocessed BOLD on MNI152NLin6Asym space*
time-series after removal of non-steady state volumes and spatial smoothing
with a nonlinear filter that preserves underlying structure [SUSAN, @susan],
using a FWHM of {susan_fwhm} mm.
Additionally, the component time-series classified as "noise" were collected and placed
in the corresponding confounds file.
"""

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold_std',
                'bold_mask_std',
                'confounds',
                'skip_vols',
            ],
        ),
        name='inputnode',
    )

    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'mixing',
                'aroma_features',
                'features_metadata',
                'aroma_confounds',
                'mixing_file',
                'metrics_file',
            ],
        ),
        name='outputnode',
    )

    rm_non_steady_state = pe.Node(
        niu.Function(function=_remove_volumes, output_names=['bold_cut']),
        name='rm_nonsteady',
        mem_gb=mem_gb['resampled'],
    )
    workflow.connect([
        (inputnode, rm_non_steady_state, [
            ('skip_vols', 'skip_vols'),
            ('bold_std', 'bold_file'),
        ]),
    ])  # fmt:skip

    calc_median_val = pe.Node(
        MedianValue(),
        name='calc_median_val',
        mem_gb=mem_gb['resampled'],
    )
    workflow.connect([
        (inputnode, calc_median_val, [('bold_mask_std', 'mask_file')]),
        (rm_non_steady_state, calc_median_val, [('bold_cut', 'bold_file')]),
    ])  # fmt:skip

    calc_bold_mean = pe.Node(
        MeanImage(),
        name='calc_bold_mean',
        mem_gb=mem_gb['resampled'],
    )
    workflow.connect([
        (inputnode, calc_bold_mean, [('bold_mask_std', 'mask_file')]),
        (rm_non_steady_state, calc_bold_mean, [('bold_cut', 'bold_file')]),
    ])  # fmt:skip

    getusans = pe.Node(
        niu.Function(function=_getusans_func, output_names=['usans']),
        name='getusans',
        mem_gb=0.01,
    )
    workflow.connect([
        (calc_median_val, getusans, [('median_value', 'thresh')]),
        (calc_bold_mean, getusans, [('out_file', 'image')]),
    ])  # fmt:skip

    smooth = pe.Node(
        fsl.SUSAN(
            fwhm=susan_fwhm,
            output_type='NIFTI' if config.execution.low_mem else 'NIFTI_GZ',
        ),
        name='smooth',
        mem_gb=mem_gb['resampled'],
    )
    workflow.connect([
        (rm_non_steady_state, smooth, [('bold_cut', 'in_file')]),
        (getusans, smooth, [('usans', 'usans')]),
        (calc_median_val, smooth, [(('median_value', _getbtthresh), 'brightness_threshold')]),
    ])  # fmt:skip

    # ICA with MELODIC
    melodic = pe.Node(
        fsl.MELODIC(
            no_bet=True,
            tr_sec=float(metadata['RepetitionTime']),
            mm_thresh=0.5,
            out_stats=True,
            dim=config.workflow.melodic_dim,
            args=f'--seed={config.seeds.melodic_seed}',
        ),
        name='melodic',
        mem_gb=mem_gb['resampled'],
    )
    workflow.connect([
        (inputnode, melodic, [('bold_mask_std', 'mask')]),
        (smooth, melodic, [('smoothed_file', 'in_files')]),
    ])  # fmt:skip

    select_melodic_files = pe.Node(
        niu.Function(
            function=_select_melodic_files,
            input_names=['melodic_dir'],
            output_names=['mixing', 'component_maps', 'thresholded_maps', 'component_stats'],
        ),
        name='select_melodic_files',
    )
    workflow.connect([(melodic, select_melodic_files, [('out_dir', 'melodic_dir')])])

    # Run the ICA-AROMA classifier
    ica_aroma = pe.Node(
        AROMAClassifier(
            TR=metadata['RepetitionTime'],
            err_on_warn=config.workflow.err_on_warn,
        ),
        name='ica_aroma',
    )
    if config.seeds.numpy is not None:
        # Pass the seed explicitly: worker processes do not inherit NumPy's global seed
        ica_aroma.inputs.seed = config.seeds.numpy

    workflow.connect([
        (inputnode, ica_aroma, [
            ('confounds', 'motpars'),
            ('skip_vols', 'skip_vols'),
        ]),
        (select_melodic_files, ica_aroma, [
            ('mixing', 'mixing'),
            ('thresholded_maps', 'component_maps'),
            ('component_stats', 'component_stats'),
        ]),
        (ica_aroma, outputnode, [
            ('aroma_features', 'aroma_features'),
            ('aroma_metadata', 'features_metadata'),
        ]),
    ])  # fmt:skip

    # Generate reportlets
    aroma_rpt = pe.Node(
        ICAAROMARPT(),
        name='aroma_rpt',
    )
    workflow.connect([
        (inputnode, aroma_rpt, [('bold_mask_std', 'report_mask')]),
        (smooth, aroma_rpt, [('smoothed_file', 'in_file')]),
        (melodic, aroma_rpt, [('out_dir', 'melodic_dir')]),
        (ica_aroma, aroma_rpt, [('aroma_noise_ics', 'aroma_noise_ics')]),
    ])  # fmt:skip

    ds_report_ica_aroma = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            datatype='figures',
            desc='aroma',
            dismiss_entities=('echo', 'den', 'res'),
        ),
        name='ds_report_ica_aroma',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([(aroma_rpt, ds_report_ica_aroma, [('out_report', 'in_file')])])

    # extract the confound ICs from the results
    ica_aroma_confound_extraction = pe.Node(
        ICAConfounds(err_on_aroma_warn=config.workflow.err_on_warn),
        name='ica_aroma_confound_extraction',
    )
    workflow.connect([
        (inputnode, ica_aroma_confound_extraction, [('skip_vols', 'skip_vols')]),
        (select_melodic_files, ica_aroma_confound_extraction, [('mixing', 'mixing')]),
        (ica_aroma, ica_aroma_confound_extraction, [('aroma_features', 'aroma_features')]),
        (ica_aroma_confound_extraction, outputnode, [
            ('aroma_confounds', 'aroma_confounds'),
            ('mixing', 'mixing'),
        ]),
    ])  # fmt:skip

    # Sources of the decomposition, as BIDS URIs of the datasets they belong to
    ica_source_uris = pe.Node(
        BIDSURI(
            numinputs=1,
            dataset_links=getattr(config.execution, 'dataset_links', None) or {},
            out_dir=str(config.execution.output_dir),
        ),
        name='ica_source_uris',
        run_without_submitting=True,
    )
    ica_source_uris.inputs.in1 = [str(path) for path in sources or [] if path]

    # Variance explained and classification of each component (BEP039)
    ica_metadata = pe.Node(
        niu.Function(
            function=_ica_metadata,
            input_names=['metrics_file', 'skip_vols'],
            output_names=['components_metadata', 'thresholded_metadata', 'mixing_metadata'],
        ),
        name='ica_metadata',
        run_without_submitting=True,
    )
    workflow.connect([
        (inputnode, ica_metadata, [('skip_vols', 'skip_vols')]),
        (ica_aroma, ica_metadata, [('aroma_features', 'metrics_file')]),
    ])  # fmt:skip

    # One map per component: --melodic-dimensionality, or fewer than there are volumes
    components_shape = None
    if bold_shape:
        n_components = min(abs(config.workflow.melodic_dim or 0) or bold_shape[3], bold_shape[3])
        components_shape = (*bold_shape[:3], n_components)

    ds_components = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            compress=True,
            datatype='func',
            model=MODEL_ID,
            space='MNI152NLin6Asym',
            res='2',
            param='components',
            statistic='z',
            suffix='boldmap',
            # The source file may be fMRIPrep's preprocessed series
            dismiss_entities=('echo', 'den', 'desc'),
        ),
        name='ds_components',
        mem_gb=estimate_datasink_mem_gb(components_shape),
    )
    workflow.connect([
        (select_melodic_files, ds_components, [('component_maps', 'in_file')]),
        (ica_metadata, ds_components, [('components_metadata', 'meta_dict')]),
        (ica_source_uris, ds_components, [('out', 'Sources')]),
    ])  # fmt:skip

    ds_components_thresholded = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            compress=True,
            datatype='func',
            model=MODEL_ID,
            space='MNI152NLin6Asym',
            res='2',
            param='components',
            statistic='z',
            desc='thresholded',
            suffix='boldmap',
            dismiss_entities=('echo', 'den'),
        ),
        name='ds_components_thresholded',
        mem_gb=estimate_datasink_mem_gb(components_shape),
    )
    workflow.connect([
        (select_melodic_files, ds_components_thresholded, [('thresholded_maps', 'in_file')]),
        (ica_metadata, ds_components_thresholded, [('thresholded_metadata', 'meta_dict')]),
        (ica_source_uris, ds_components_thresholded, [('out', 'Sources')]),
    ])  # fmt:skip

    mixing_to_tsv = pe.Node(
        niu.Function(function=_mixing_to_tsv, output_names=['out_file']),
        name='mixing_to_tsv',
    )
    workflow.connect([(ica_aroma_confound_extraction, mixing_to_tsv, [('mixing', 'in_file')])])

    ds_mixing = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            datatype='func',
            model=MODEL_ID,
            space='MNI152NLin6Asym',
            res='2',
            param='mixing',
            suffix='timeseries',
            extension='tsv',
            dismiss_entities=('echo', 'den', 'desc'),
        ),
        name='ds_mixing',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (mixing_to_tsv, ds_mixing, [('out_file', 'in_file')]),
        (ica_metadata, ds_mixing, [('mixing_metadata', 'meta_dict')]),
        (ica_source_uris, ds_mixing, [('out', 'Sources')]),
        (ds_mixing, outputnode, [('out_file', 'mixing_file')]),
    ])  # fmt:skip

    ds_aroma_features = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            datatype='func',
            model=MODEL_ID,
            suffix='metrics',
            extension='tsv',
            # The source file may be fMRIPrep's preprocessed series
            dismiss_entities=('echo', 'den', 'res', 'desc'),
        ),
        name='ds_aroma_features',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (ica_aroma, ds_aroma_features, [
            ('aroma_features', 'in_file'),
            ('aroma_metadata', 'meta_dict'),
        ]),
        (ds_aroma_features, outputnode, [('out_file', 'metrics_file')]),
    ])  # fmt:skip

    ds_aroma_confounds = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            datatype='func',
            model=MODEL_ID,
            desc='confounds',
            suffix='timeseries',
            extension='tsv',
            dismiss_entities=('echo', 'den', 'space', 'cohort', 'res'),
        ),
        name='ds_aroma_confounds',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (ica_aroma_confound_extraction, ds_aroma_confounds, [('aroma_confounds', 'in_file')]),
    ])  # fmt:skip

    metrics_rpt = pe.Node(
        ICAAROMAMetricsRPT(),
        name='metrics_rpt',
    )
    workflow.connect([(ica_aroma, metrics_rpt, [('aroma_features', 'aroma_features')])])

    ds_report_metrics = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            datatype='figures',
            desc='metrics',
            dismiss_entities=('echo', 'den', 'res'),
        ),
        name='ds_report_metrics',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([(metrics_rpt, ds_report_metrics, [('out_report', 'in_file')])])

    return workflow


def init_denoise_wf(
    bold_file,
    metadata,
    *,
    entities=None,
    carpetplots=True,
    kind='volume',
    sidecar=None,
    metadata_file=False,
    sources=None,
    bold_shape=None,
    name=None,
):
    """Build a workflow that denoises a BOLD series using AROMA confounds.

    It denoises the series of one output space (a volume, a pair of GIFTI time series,
    or a CIFTI dense time series) with the mixing matrix and classifications ICA-AROMA
    estimated in MNI152NLin6Asym.

    Parameters
    ----------
    bold_file
        The run's BOLD series, the source file of the outputs.
    metadata
        Metadata of the BOLD series.
    entities
        BIDS entities of the space (``space``, ``cohort``, ``res`` or ``den``) for the
        outputs.
    carpetplots
        Whether to plot carpet plots. The carpet-plot parcellation is aligned to
        MNI152NLin6Asym, so for volumes this is only valid for series in that space.
        A CIFTI series is plotted by grayordinate structure, and surfaces are never
        plotted.
    kind
        ``'volume'``: a NIfTI series, denoised within ``bold_mask``. ``'surface'``: the
        GIFTI time series of the left and right hemispheres (a list, in that order),
        each denoised at every vertex. ``'cifti'``: a CIFTI dense time series, denoised
        at every grayordinate. ``bold_mask`` is unused for the last two.
    sidecar
        Metadata of the denoised series (see
        :func:`~fmripost_aroma.workflows.base.denoised_provenance`), without
        ``Sources``.
    metadata_file
        Whether ``inputnode.metadata_file``, a JSON file, holds metadata to add to
        ``sidecar``: that of a CIFTI file generated during the run.
    sources
        Paths of the files the series was computed from. ICA-AROMA's mixing matrix
        and classifications (``mixing_file`` and ``metrics_file``) are added, and all
        are written to ``Sources`` as BIDS URIs.
    bold_shape
        Shape of the series (see :func:`fmripost.workflows.runs.output_shape`), to
        estimate the memory that writing it out needs.
    name
        Workflow name; by default, derived from ``bold_file``.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSURI

    from fmripost_aroma.interfaces.confounds import ICADenoise
    from fmripost_aroma.workflows.confounds import init_carpetplot_wf

    if kind not in ('volume', 'surface', 'cifti'):
        raise ValueError(f'Unknown kind of BOLD series: {kind!r}')

    entities = dict(entities or {})
    cifti = kind == 'cifti'
    surface = kind == 'surface'
    carpetplots = carpetplots and not surface
    workflow = Workflow(name=name or _get_wf_name(bold_file, 'denoise'))

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold_file',
                'bold_mask',
                'confounds_file',
                'mixing',
                'classifications',
                'mixing_file',
                'metrics_file',
                'metadata_file',
                'skip_vols',
            ],
        ),
        name='inputnode',
    )

    # Sources of the denoised series, as BIDS URIs of the datasets they belong to
    source_uris = pe.Node(
        BIDSURI(
            numinputs=3,
            dataset_links=getattr(config.execution, 'dataset_links', None) or {},
            out_dir=str(config.execution.output_dir),
        ),
        name='source_uris',
        run_without_submitting=True,
    )
    source_uris.inputs.in1 = [str(path) for path in sources or [] if path]
    workflow.connect([
        (inputnode, source_uris, [
            ('mixing_file', 'in2'),
            ('metrics_file', 'in3'),
        ]),
    ])  # fmt:skip

    # The metadata of a generated CIFTI file (its grayordinates) joins the sidecar
    meta = None
    if metadata_file:
        meta = pe.Node(
            niu.Function(function=_merge_metadata, output_names=['meta_dict']),
            name='merge_metadata',
            run_without_submitting=True,
        )
        meta.inputs.sidecar = dict(sidecar or {})
        workflow.connect([(inputnode, meta, [('metadata_file', 'metadata_file')])])

    # Each hemisphere of a surface space is denoised on its own
    def node(interface, name, iterfield, **kwargs):
        if surface:
            return pe.MapNode(interface, iterfield=iterfield, name=name, **kwargs)

        return pe.Node(interface, name=name, **kwargs)

    rm_non_steady_state = node(
        niu.Function(function=_remove_volumes, output_names=['bold_cut']),
        'rm_nonsteady',
        ['bold_file'],
    )
    workflow.connect([
        (inputnode, rm_non_steady_state, [
            ('skip_vols', 'skip_vols'),
            ('bold_file', 'bold_file'),
        ]),
    ])  # fmt:skip

    # Carpet plots of CIFTI series are named apart from those of MNI152NLin6Asym
    carpet_kind = 'Cifti' if cifti else ''
    if carpetplots:
        preproc_carpetplot_wf = init_carpetplot_wf(
            mem_gb=config.DEFAULT_MEMORY_MIN_GB,
            metadata=metadata,
            cifti_output=cifti,
            name='preproc_carpet_wf',
        )
        preproc_carpetplot_wf.inputs.inputnode.desc = f'preproc{carpet_kind}Carpetplot'
        workflow.connect([
            (inputnode, preproc_carpetplot_wf, [
                ('confounds_file', 'inputnode.confounds_file'),
                ('skip_vols', 'inputnode.dummy_scans'),
                ('bold_file', 'inputnode.bold'),
            ]),
        ])  # fmt:skip
        if not cifti:
            workflow.connect([
                (inputnode, preproc_carpetplot_wf, [('bold_mask', 'inputnode.bold_mask')]),
            ])  # fmt:skip

    for denoise_method in config.workflow.denoise_method:
        denoise = node(
            ICADenoise(method=denoise_method),
            f'denoise_{denoise_method}',
            ['bold_file'],
        )
        workflow.connect([
            (inputnode, denoise, [
                ('mixing', 'mixing'),
                ('classifications', 'metrics'),
                ('skip_vols', 'skip_vols'),
            ]),
            (rm_non_steady_state, denoise, [('bold_cut', 'bold_file')]),
        ])  # fmt:skip
        if kind == 'volume':
            workflow.connect([(inputnode, denoise, [('bold_mask', 'mask_file')])])

        add_non_steady_state = node(
            niu.Function(function=_add_volumes, output_names=['bold_add']),
            f'add_non_steady_state_{denoise_method}',
            ['bold_file', 'bold_cut_file'],
        )
        workflow.connect([
            (inputnode, add_non_steady_state, [
                ('bold_file', 'bold_file'),
                ('skip_vols', 'skip_vols'),
            ]),
            (denoise, add_non_steady_state, [('denoised_file', 'bold_cut_file')]),
        ])  # fmt:skip
        if kind == 'volume':
            workflow.connect([(inputnode, add_non_steady_state, [('bold_mask', 'mask_file')])])

        # One file, and one sidecar, per hemisphere, as fMRIPrep writes them
        ds_denoised = node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=bold_file,
                # GIFTI and CIFTI files keep their .func.gii and .dtseries.nii extensions
                compress=True if kind == 'volume' else None,
                datatype='func',
                desc=f'{denoise_method}Denoised',
                suffix='bold',
                # The source file may be a preprocessed series in another space
                dismiss_entities=['space', 'res', 'cohort', 'den'],
                **entities,
            ),
            f'ds_denoised_{denoise_method}',
            ['in_file', 'hemi'],
            mem_gb=estimate_datasink_mem_gb(bold_shape),
        )
        if surface:
            ds_denoised.inputs.hemi = ['L', 'R']

        if meta is not None:
            workflow.connect([(meta, ds_denoised, [('meta_dict', 'meta_dict')])])
        elif sidecar:
            ds_denoised.inputs.meta_dict = dict(sidecar)

        workflow.connect([
            (add_non_steady_state, ds_denoised, [('bold_add', 'in_file')]),
            (source_uris, ds_denoised, [('out', 'Sources')]),
        ])  # fmt:skip

        if not carpetplots:
            continue

        carpetplot_wf = init_carpetplot_wf(
            mem_gb=config.DEFAULT_MEMORY_MIN_GB,
            metadata=metadata,
            cifti_output=cifti,
            name=f'{denoise_method}_carpet_wf',
        )
        carpetplot_wf.inputs.inputnode.desc = f'{denoise_method}{carpet_kind}Carpetplot'
        workflow.connect([
            (inputnode, carpetplot_wf, [
                ('confounds_file', 'inputnode.confounds_file'),
                ('skip_vols', 'inputnode.dummy_scans'),
            ]),
            (ds_denoised, carpetplot_wf, [('out_file', 'inputnode.bold')]),
        ])  # fmt:skip
        if not cifti:
            workflow.connect([
                (inputnode, carpetplot_wf, [('bold_mask', 'inputnode.bold_mask')]),
            ])  # fmt:skip

    return workflow


def _merge_metadata(metadata_file, sidecar):
    """Add the metadata in ``metadata_file`` to ``sidecar``, which takes precedence."""
    import json
    from pathlib import Path

    return {**json.loads(Path(metadata_file).read_text()), **sidecar}


def _getbtthresh(medianval):
    return 0.75 * medianval


def _getusans_func(image, thresh):
    return [(image, thresh)]


def _remove_volumes(bold_file, skip_vols):
    """Remove skip_vols from bold_file (a NIfTI, GIFTI or CIFTI time series)."""
    import os

    import nibabel as nb
    from nipype.utils.filemanip import fname_presuffix

    from fmripost_aroma.utils import gifti
    from fmripost_aroma.utils.cifti import is_cifti, series_image

    if skip_vols == 0:
        return bold_file

    out = fname_presuffix(bold_file, prefix='cut_', newpath=os.getcwd())
    bold_img = nb.load(bold_file)
    if gifti.is_gifti(bold_img):
        data = gifti.series_data(bold_img)[skip_vols:]
        gifti.series_image(bold_img, data, first=skip_vols).to_filename(out)
        return out

    if is_cifti(bold_img):
        # Time comes first in a dense time series
        series_image(bold_img, bold_img.dataobj[skip_vols:], first=skip_vols).to_filename(out)
        return out

    bold_img.__class__(
        bold_img.dataobj[..., skip_vols:], bold_img.affine, bold_img.header
    ).to_filename(out)
    return out


def _add_volumes(bold_file, bold_cut_file, skip_vols, mask_file=None):
    """Prepend skip_vols from bold_file onto bold_cut_file (NIfTI, GIFTI or CIFTI).

    A NIfTI series is masked with ``mask_file``, if given: it is denoised within its
    brain mask, but the volumes from ``bold_file`` are not masked.
    """
    import os

    import nibabel as nb
    import numpy as np
    from nipype.utils.filemanip import fname_presuffix

    from fmripost_aroma.utils import gifti
    from fmripost_aroma.utils.cifti import is_cifti, series_image

    if skip_vols == 0:
        return bold_cut_file

    bold_img = nb.load(bold_file)
    bold_cut_img = nb.load(bold_cut_file)

    out = fname_presuffix(bold_cut_file, prefix='addnonsteady_', newpath=os.getcwd())
    if gifti.is_gifti(bold_img):
        bold_data = np.concatenate(
            (gifti.series_data(bold_img)[:skip_vols], gifti.series_data(bold_cut_img)),
            axis=0,
        )
        gifti.series_image(bold_img, bold_data).to_filename(out)
        return out

    if is_cifti(bold_img):
        bold_data = np.concatenate((bold_img.dataobj[:skip_vols], bold_cut_img.dataobj), axis=0)
        series_image(bold_img, bold_data).to_filename(out)
        return out

    bold_data = np.concatenate((bold_img.dataobj[..., :skip_vols], bold_cut_img.dataobj), axis=3)
    if mask_file is not None:
        bold_data[~np.asanyarray(nb.load(mask_file).dataobj).astype(bool)] = 0

    bold_img.__class__(bold_data, bold_img.affine, bold_img.header).to_filename(out)
    return out


def _select_melodic_files(melodic_dir):
    """Select the mixing matrix and component maps from the MELODIC output.

    Parameters
    ----------
    melodic_dir : str
        MELODIC output directory, from a run with mixture modeling
        (``--mmthresh``) and ``--Ostats``.

    Returns
    -------
    mixing : str
        Path to the mixing matrix (``melodic_mix``).
    component_maps : str
        Path to the unthresholded component z-maps (``melodic_IC.nii.gz``).
    thresholded_maps : str
        Path to a 4D file of the mixture-model thresholded component z-maps,
        built from ``stats/thresh_zstat*.nii.gz`` by :func:`_merge_thresholded_maps`.
        ICA-AROMA computes its spatial features on these maps.
    component_stats : str
        Path to the component statistics (``melodic_ICstats``).
    """
    import os

    from fmripost_aroma.workflows.aroma import _merge_thresholded_maps

    mixing = os.path.join(melodic_dir, 'melodic_mix')
    if not os.path.isfile(mixing):
        raise FileNotFoundError(f'Missing MELODIC mixing matrix: {mixing}')

    component_maps = os.path.join(melodic_dir, 'melodic_IC.nii.gz')
    if not os.path.isfile(component_maps):
        raise FileNotFoundError(f'Missing MELODIC ICs: {component_maps}')

    component_stats = os.path.join(melodic_dir, 'melodic_ICstats')
    if not os.path.isfile(component_stats):
        raise FileNotFoundError(f'Missing MELODIC IC stats: {component_stats}')

    thresholded_maps = _merge_thresholded_maps(
        melodic_dir,
        component_maps,
        os.path.abspath('melodic_IC_thr.nii.gz'),
    )

    return mixing, component_maps, thresholded_maps, component_stats


def _merge_thresholded_maps(melodic_dir, component_maps, out_file):
    """Merge MELODIC's mixture-model thresholded z-maps into one 4D file.

    This follows ``runICA`` in the original ICA-AROMA (``ICA_AROMA_functions.py``),
    which builds ``melodic_IC_thr.nii.gz`` from ``stats/thresh_zstat<N>.nii.gz``,
    one file per component.
    When the mixture model does not converge for a component,
    its ``thresh_zstat`` file holds two maps,
    and only the last one (from a null-hypothesis test) is usable,
    so the last volume of each file is taken.

    Parameters
    ----------
    melodic_dir : str
        MELODIC output directory, containing a ``stats`` folder.
    component_maps : str
        Path to ``melodic_IC.nii.gz``, which sets the number of components
        and the output header.
    out_file : str
        Path to write the merged 4D file to.

    Returns
    -------
    out_file : str
        Path to the merged 4D file, with one thresholded z-map per component.
    """
    import os

    import nibabel as nb
    import numpy as np

    ic_img = nb.load(component_maps)
    n_components = ic_img.shape[3] if ic_img.ndim == 4 else 1
    maps = []
    for i_comp in range(1, n_components + 1):
        thresh_file = os.path.join(melodic_dir, 'stats', f'thresh_zstat{i_comp}.nii.gz')
        if not os.path.isfile(thresh_file):
            raise FileNotFoundError(
                f'Missing MELODIC thresholded z-map for component {i_comp}: {thresh_file}'
            )

        thresh_img = nb.load(thresh_file)
        if thresh_img.shape[:3] != ic_img.shape[:3]:
            raise ValueError(
                f'Thresholded z-map {thresh_file} has shape {thresh_img.shape}, '
                f'which does not match the MELODIC ICs ({ic_img.shape}).'
            )

        thresh_data = np.asanyarray(thresh_img.dataobj, dtype=np.float32)
        if thresh_data.ndim == 4:
            thresh_data = thresh_data[..., -1]

        maps.append(thresh_data)

    out_img = nb.Nifti1Image(np.stack(maps, axis=-1), ic_img.affine, ic_img.header)
    out_img.set_data_dtype(np.float32)
    out_img.to_filename(out_file)
    return out_file


def _mixing_to_tsv(in_file):
    """Write the mixing matrix as a TSV, with one column per component, named 1 to N.

    Examples
    --------
    >>> import numpy as np
    >>> getfixture('monkeypatch').chdir(getfixture('tmp_path'))
    >>> np.savetxt('mixing', [[0.5, -1.0], [0.25, 2.0]])
    >>> open(_mixing_to_tsv('mixing')).read().splitlines()
    ['1\\t2', '0.5\\t-1.0', '0.25\\t2.0']

    """
    import os

    import numpy as np
    import pandas as pd

    mixing = np.loadtxt(in_file, ndmin=2)
    columns = [str(i_comp + 1) for i_comp in range(mixing.shape[1])]
    out_file = os.path.abspath('mixing.tsv')
    pd.DataFrame(mixing, columns=columns).to_csv(out_file, sep='\t', index=False)
    return out_file


def _ica_metadata(metrics_file, skip_vols):
    """Return the BEP039 metadata of the component maps and the mixing matrix.

    Components are keyed by their number (1 to N), the column names of the mixing
    matrix. ``VarianceExplained`` is the percentage of the total variance MELODIC
    attributes to each component, and ``Dropped`` marks the components ICA-AROMA
    classified as motion-related (``rejected``).

    Examples
    --------
    >>> import pandas as pd
    >>> getfixture('monkeypatch').chdir(getfixture('tmp_path'))
    >>> pd.DataFrame({
    ...     'classification': ['accepted', 'rejected'],
    ...     'total_variance_explained': [0.125, 0.0625],
    ... }).to_csv('metrics.tsv', sep='\\t', index=False)
    >>> components, thresholded, mixing = _ica_metadata('metrics.tsv', skip_vols=2)
    >>> components['VarianceExplained'], components['Dropped']
    ({'1': 12.5, '2': 6.25}, {'1': False, '2': True})
    >>> mixing['NonSteadyStateVolumes']
    2

    """
    import pandas as pd

    from fmripost_aroma.workflows.aroma import (
        COMPONENTS_METADATA,
        MIXING_METADATA,
        THRESHOLDED_METADATA,
    )

    metrics = pd.read_table(metrics_file)
    labels = [str(i_comp + 1) for i_comp in range(metrics.shape[0])]
    per_component = {
        'VarianceExplained': {
            label: round(float(value) * 100, 6)
            for label, value in zip(labels, metrics['total_variance_explained'], strict=True)
        },
        'Dropped': {
            label: bool(value == 'rejected')
            for label, value in zip(labels, metrics['classification'], strict=True)
        },
    }

    mixing_description = MIXING_METADATA['Description']
    if skip_vols:
        mixing_description += (
            f' The first {skip_vols} rows are zeros: the non-steady-state volumes were '
            'removed before ICA and added back as zeros.'
        )

    components_metadata = {**COMPONENTS_METADATA, **per_component}
    thresholded_metadata = {**THRESHOLDED_METADATA, **per_component}
    mixing_metadata = {
        **MIXING_METADATA,
        'Description': mixing_description,
        'NonSteadyStateVolumes': int(skip_vols),
        **per_component,
    }
    return components_metadata, thresholded_metadata, mixing_metadata
