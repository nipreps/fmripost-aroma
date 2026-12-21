"""Tests for the sidecars, sources and boilerplate of the denoised outputs."""

import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import DummyScans, SpacePlan, StcDecision

from fmripost_aroma import config
from fmripost_aroma.utils.sidecars import denoised_metadata, timing_metadata
from fmripost_aroma.workflows.base import denoised_provenance
from fmripost_aroma.workflows.runs import Generation

METADATA = {'RepetitionTime': 2.0, 'SliceTiming': [0.0, 0.5, 1.0, 1.5]}
STC = StcDecision(apply=True, tzero=0.75, slice_timing=(0.0, 0.5, 1.0, 1.5), source='sidecars')
NO_STC = StcDecision(apply=False, tzero=None, slice_timing=None, source='fmriprep.toml')
DUMMY = DummyScans(count=3, source='detected')


def test_timing_requires_start_time():
    with pytest.raises(ValueError, match='needs its StartTime'):
        timing_metadata(METADATA, slice_timing_corrected=True)


def test_timing_ignores_full_acquisition():
    """No DelayTime when the slices fill the repetition time."""
    timing = timing_metadata(
        {'RepetitionTime': 2.0, 'SliceTiming': [0.0, 0.5, 1.0, 1.5]},
        slice_timing_corrected=False,
    )
    assert timing == {'RepetitionTime': 2.0, 'SliceTimingCorrected': False}


def test_timing_matches_fmriprep_unrounded():
    """Values are computed as fMRIPrep's prepare_timing_parameters does, unrounded."""
    slice_timing = [0.0, 0.1234567, 0.2469134, 0.3703701]
    timing = timing_metadata(
        {'RepetitionTime': 2.0, 'SliceTiming': slice_timing},
        slice_timing_corrected=False,
    )
    assert timing['DelayTime'] == 2.0 - (slice_timing[-1] + (slice_timing[1] - slice_timing[0]))
    timing = timing_metadata(
        {'VolumeTiming': [0.0, 2.0], 'SliceTiming': slice_timing},
        slice_timing_corrected=False,
    )
    assert timing['AcquisitionDuration'] == slice_timing[-1] + (slice_timing[1] - slice_timing[0])


def test_denoised_metadata_with_jacobian():
    metadata = denoised_metadata(
        {'RepetitionTime': 2.0},
        dummy_scans=0,
        dummy_scans_source='user',
        stc_source='force',
        jacobian=True,
        jacobian_source='estimator',
    )
    assert metadata == {
        'RepetitionTime': 2.0,
        'SliceTimingCorrectionSource': 'force',
        'JacobianModulated': True,
        'JacobianModulationSource': 'estimator',
        'NonSteadyStateVolumes': 0,
        'NonSteadyStateVolumesSource': 'user',
    }


def _run_inputs(tmp_path, **kwargs):
    values = {
        'bold_file': str(tmp_path / 'sub-01_task-rest_bold.nii.gz'),
        'entities': {'subject': '01', 'task': 'rest'},
        'hmc': str(tmp_path / 'hmc.txt'),
        'coreg_chain': (str(tmp_path / 'run2session.txt'), str(tmp_path / 'session2anat.txt')),
        'bold_mask': str(tmp_path / 'boldref_mask.nii.gz'),
    }
    values.update(kwargs)
    return RunInputs(**values)


def _generated(kind):
    return SpacePlan(
        space='MNI152NLin6Asym' if kind == 'template' else 'T1w',
        spec={'res': '2'} if kind == 'template' else {},
        action='generate',
        kind=kind,
        anat2std='anat2mni6.h5' if kind == 'template' else None,
    )


def test_provenance_of_collected_series(tmp_path):
    """A collected series keeps the timing fMRIPrep recorded."""
    bold = tmp_path / 'sub-01_task-rest_space-T1w_desc-preproc_bold.nii.gz'
    bold.with_name(bold.name.replace('.nii.gz', '.json')).write_text(
        json.dumps(
            {
                'RepetitionTime': 2.0,
                'SliceTimingCorrected': True,
                'StartTime': 0.75,
                'SkullStripped': False,
            },
        ),
    )
    space_plan = SpacePlan(
        space='T1w',
        spec={},
        action='collect',
        kind='anat',
        bold=str(bold),
        mask='mask.nii.gz',
    )

    sidecar, sources = denoised_provenance(
        space_plan,
        bold_file=str(tmp_path / 'sub-01_task-rest_bold.nii.gz'),
        metadata=METADATA,
        run_inputs=_run_inputs(tmp_path),
        generation=None,
        dummy_scans=DUMMY,
    )
    assert sidecar == {
        'RepetitionTime': 2.0,
        'SliceTimingCorrected': True,
        'StartTime': 0.75,
        'NonSteadyStateVolumes': 3,
        'NonSteadyStateVolumesSource': 'detected',
    }
    assert sources == [str(bold), 'mask.nii.gz']


def test_provenance_of_collected_series_without_sidecar(tmp_path):
    """Without fMRIPrep's sidecar, nothing is claimed about slice-timing correction."""
    bold = str(tmp_path / 'sub-01_task-rest_space-T1w_desc-preproc_bold.nii.gz')
    space_plan = SpacePlan(
        space='T1w',
        spec={},
        action='collect',
        kind='anat',
        bold=bold,
        mask='mask.nii.gz',
    )

    sidecar, sources = denoised_provenance(
        space_plan,
        bold_file=bold,
        metadata=METADATA,
        run_inputs=_run_inputs(tmp_path),
        generation=None,
        dummy_scans=DUMMY,
    )
    assert sidecar == {
        'RepetitionTime': 2.0,
        'NonSteadyStateVolumes': 3,
        'NonSteadyStateVolumesSource': 'detected',
    }
    assert sources == [bold, 'mask.nii.gz']


def test_provenance_of_generated_template_series(tmp_path):
    run_inputs = _run_inputs(
        tmp_path,
        fmap_id='auto00000',
        run2fmap='run2fmap.txt',
        fieldmap={'coeffs': ['coeff0.nii.gz', 'coeff1.nii.gz']},
    )
    generation = Generation(
        stc=STC,
        stc_skip_vols=3,
        jacobian=True,
        fallback_trt=None,
        jacobian_source='estimator',
    )

    sidecar, sources = denoised_provenance(
        _generated('template'),
        bold_file=run_inputs.bold_file,
        metadata=METADATA,
        run_inputs=run_inputs,
        generation=generation,
        dummy_scans=DUMMY,
    )
    assert sidecar == {
        'RepetitionTime': 2.0,
        'SliceTimingCorrected': True,
        'StartTime': 0.75,
        'SliceTimingCorrectionSource': 'sidecars',
        'JacobianModulated': True,
        'JacobianModulationSource': 'estimator',
        'NonSteadyStateVolumes': 3,
        'NonSteadyStateVolumesSource': 'detected',
    }
    assert sources == [
        run_inputs.bold_file,
        run_inputs.bold_mask,
        run_inputs.hmc,
        *run_inputs.coreg_chain,
        'anat2mni6.h5',
        'run2fmap.txt',
        'coeff0.nii.gz',
        'coeff1.nii.gz',
    ]


@pytest.mark.parametrize(
    ('kind', 'n_coreg'),
    [('anat', 2), ('func', 0)],
)
def test_provenance_of_generated_series_without_fieldmap(tmp_path, kind, n_coreg):
    run_inputs = _run_inputs(tmp_path)
    generation = Generation(stc=NO_STC, stc_skip_vols=None, jacobian=False, fallback_trt=None)

    sidecar, sources = denoised_provenance(
        _generated(kind),
        bold_file=run_inputs.bold_file,
        metadata=METADATA,
        run_inputs=run_inputs,
        generation=generation,
        dummy_scans=DUMMY,
    )
    assert sidecar['SliceTimingCorrected'] is False
    assert 'StartTime' not in sidecar
    assert sidecar['SliceTimingCorrectionSource'] == 'fmriprep.toml'
    # Without a fieldmap, there is no Jacobian decision to record
    assert 'JacobianModulated' not in sidecar
    assert sources == [
        run_inputs.bold_file,
        run_inputs.bold_mask,
        run_inputs.hmc,
        *list(run_inputs.coreg_chain)[:n_coreg],
    ]


def test_denoise_wf_writes_sidecar_and_sources(tmp_path, monkeypatch):
    """Sources are BIDS URIs, ICA-AROMA's outputs included, and the sidecar is written."""
    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.aroma import init_denoise_wf

    raw_dir = tmp_path / 'raw'
    out_dir = tmp_path / 'out'
    raw_bold = raw_dir / 'sub-01' / 'func' / 'sub-01_task-rest_bold.nii.gz'
    func_dir = out_dir / 'sub-01' / 'func'
    mixing = func_dir / 'sub-01_task-rest_model-AROMA_param-mixing_timeseries.tsv'
    metrics = func_dir / 'sub-01_task-rest_model-AROMA_metrics.tsv'
    sidecar = {'RepetitionTime': 2.0, 'SliceTimingCorrected': False}

    with mock_config():
        config.execution.output_dir = out_dir
        monkeypatch.setattr(
            config.execution,
            'dataset_links',
            {'raw': str(raw_dir)},
            raising=False,
        )
        config.workflow.denoise_method = ['nonaggr', 'aggr']
        workflow = init_denoise_wf(
            bold_file=str(raw_bold),
            metadata={'RepetitionTime': 2.0},
            carpetplots=False,
            sidecar=sidecar,
            sources=[raw_bold, None],  # Missing inputs are dropped
        )

    for method in ('nonaggr', 'aggr'):
        sink = workflow.get_node(f'ds_denoised_{method}')
        assert sink.inputs.meta_dict == sidecar
        edges = workflow._graph.get_edge_data(workflow.get_node('source_uris'), sink)
        assert edges['connect'] == [('out', 'Sources')]

    source_uris = workflow.get_node('source_uris')
    assert source_uris.inputs.in1 == [str(raw_bold)]
    edges = workflow._graph.get_edge_data(workflow.get_node('inputnode'), source_uris)
    assert edges['connect'] == [('mixing_file', 'in2'), ('metrics_file', 'in3')]

    # DerivativesDataSink gives out_file as a list
    source_uris.inputs.in2 = [str(mixing)]
    source_uris.inputs.in3 = [str(metrics)]
    result = source_uris.interface.run()
    assert result.outputs.out == [
        'bids:raw:sub-01/func/sub-01_task-rest_bold.nii.gz',
        'bids::sub-01/func/sub-01_task-rest_model-AROMA_param-mixing_timeseries.tsv',
        'bids::sub-01/func/sub-01_task-rest_model-AROMA_metrics.tsv',
    ]


def test_ica_aroma_wf_exposes_written_files(tmp_path):
    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.aroma import init_ica_aroma_wf

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.workflow.denoise_method = ['nonaggr']
        config.workflow.melodic_dim = -200
        config.workflow.err_on_warn = False
        config.seeds.init()
        workflow = init_ica_aroma_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': 2.0},
            mem_gb={'resampled': 1},
        )

    outputnode = workflow.get_node('outputnode')
    for sink, field in [('ds_mixing', 'mixing_file'), ('ds_aroma_features', 'metrics_file')]:
        edges = workflow._graph.get_edge_data(workflow.get_node(sink), outputnode)
        assert ('out_file', field) in edges['connect']


def test_ica_outputs_have_bep039_sidecars(tmp_path, monkeypatch):
    """The components map and mixing matrix get BEP039 metadata and Sources."""
    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.aroma import init_ica_aroma_wf

    raw_dir = tmp_path / 'raw'
    bold = raw_dir / 'sub-01' / 'func' / 'sub-01_task-rest_bold.nii.gz'
    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        monkeypatch.setattr(
            config.execution,
            'dataset_links',
            {'raw': str(raw_dir)},
            raising=False,
        )
        config.workflow.denoise_method = ['nonaggr']
        config.workflow.melodic_dim = -200
        config.workflow.err_on_warn = False
        config.seeds.init()
        workflow = init_ica_aroma_wf(
            bold_file=str(bold),
            metadata={'RepetitionTime': 2.0},
            mem_gb={'resampled': 1},
            sources=[bold, None],  # Missing inputs are dropped
        )

    source_uris = workflow.get_node('ica_source_uris')
    assert source_uris.inputs.in1 == [str(bold)]
    assert source_uris.interface.run().outputs.out == [
        'bids:raw:sub-01/func/sub-01_task-rest_bold.nii.gz',
    ]

    ica_metadata = workflow.get_node('ica_metadata')
    for sink, field in [
        ('ds_components', 'components_metadata'),
        ('ds_components_thresholded', 'thresholded_metadata'),
        ('ds_mixing', 'mixing_metadata'),
    ]:
        sink_node = workflow.get_node(sink)
        edges = workflow._graph.get_edge_data(ica_metadata, sink_node)
        assert edges['connect'] == [(field, 'meta_dict')]
        edges = workflow._graph.get_edge_data(source_uris, sink_node)
        assert edges['connect'] == [('out', 'Sources')]

    metrics = tmp_path / 'metrics.tsv'
    metrics.write_text(
        'component\tclassification\ttotal_variance_explained\n'
        '1\taccepted\t0.2\n'
        '2\trejected\t0.05\n'
    )
    ica_metadata.inputs.metrics_file = str(metrics)
    ica_metadata.inputs.skip_vols = 3
    ica_metadata.base_dir = str(tmp_path / 'work')
    outputs = ica_metadata.run().outputs
    components, mixing = outputs.components_metadata, outputs.mixing_metadata
    thresholded = outputs.thresholded_metadata
    assert 'thresholding' in thresholded['Description']
    for metadata in (components, thresholded, mixing):
        assert metadata['ModelDescriptionPath'] == 'bids::model-AROMA_bold.json'
        assert metadata['ComponentsOrdered'] is True
        assert metadata['ComponentsType'] == 'Timepoints'
        assert metadata['VarianceExplained'] == {'1': 20.0, '2': 5.0}
        assert metadata['Dropped'] == {'1': False, '2': True}

    assert 'NonSteadyStateVolumes' not in components
    assert 'NonSteadyStateVolumes' not in thresholded
    assert mixing['NonSteadyStateVolumes'] == 3
    assert 'The first 3 rows are zeros' in mixing['Description']


def test_write_model_files(tmp_path):
    """The BEP039 model files list every participant with a mixing matrix."""
    from fmripost_aroma.utils.bids import write_model_files

    for subject in ('02', '01'):
        func_dir = tmp_path / f'sub-{subject}' / 'ses-1' / 'func'
        func_dir.mkdir(parents=True)
        (
            func_dir / f'sub-{subject}_ses-1_task-rest_model-AROMA_space-MNI152NLin6Asym_res-2'
            '_param-mixing_timeseries.tsv'
        ).write_text('')

    # A participant without ICA-AROMA outputs is not listed
    (tmp_path / 'sub-03' / 'func').mkdir(parents=True)

    write_model_files(tmp_path, melodic_dim=-200, melodic_seed=42, fsl_version='6.0.7.1')

    models = pd.read_table(tmp_path / 'models.tsv')
    assert models.columns.tolist() == ['model_id', 'datatype', 'description']
    assert models[['model_id', 'datatype']].values.tolist() == [['AROMA', 'func']]

    model = json.loads((tmp_path / 'model-AROMA_bold.json').read_text())
    for key in ('ModelID', 'ModelType', 'Algorithm', 'AlgorithmParams', 'Software'):
        assert key in model

    assert model['ModelID'] == 'AROMA'
    assert model['AlgorithmParams'] == {'dim': -200, 'mmthresh': 0.5, 'seed': 42}
    assert model['Software'] == 'FSL MELODIC@6.0.7.1'
    # A negative dimensionality is a maximum, not the number of dimensions
    assert 'NDimensions' not in model

    participants = pd.read_table(tmp_path / 'model-AROMA_participants.tsv')
    assert participants['participant_id'].tolist() == ['sub-01', 'sub-02']

    write_model_files(tmp_path, melodic_dim=20, melodic_seed=None)
    model = json.loads((tmp_path / 'model-AROMA_bold.json').read_text())
    assert model['NDimensions'] == 20
    assert model['Software'] == 'FSL MELODIC'


def test_fit_reports_resample_dseg_with_nipost():
    from fmripost.interfaces.nipost import NiPostResampleImage

    from fmripost_aroma.workflows.outputs import init_func_fit_reports_wf

    workflow = init_func_fit_reports_wf(output_dir='/out')
    dseg_to_mni6 = workflow.get_node('dseg_to_mni6')
    assert isinstance(dseg_to_mni6.interface, NiPostResampleImage)
    assert dseg_to_mni6.inputs.order == 0
    assert dseg_to_mni6.inputs.output_dtype == 'uint8'
    edges = workflow._graph.get_edge_data(workflow.get_node('inputnode'), dseg_to_mni6)
    assert sorted(edges['connect']) == [
        ('anat2std_xfm', 'transforms'),
        ('anat_dseg', 'in_file'),
        ('bold_mask_mni6', 'target_ref'),
    ]


def test_carpetplot_resamples_parcellation_with_nipost():
    from fmripost.interfaces.nipost import NiPostResampleImage
    from nipype.interfaces.base import isdefined

    from fmripost_aroma.workflows.confounds import init_carpetplot_wf

    workflow = init_carpetplot_wf(mem_gb=1, metadata={'RepetitionTime': 2.0}, cifti_output=False)
    resample_parc = workflow.get_node('resample_parc')
    assert isinstance(resample_parc.interface, NiPostResampleImage)
    assert resample_parc.inputs.order == 0
    # TemplateFlow 26 renamed res-01 to res-1
    assert Path(resample_parc.inputs.in_file).name in (
        'tpl-MNI152NLin2009cAsym_res-01_desc-carpet_dseg.nii.gz',
        'tpl-MNI152NLin2009cAsym_res-1_desc-carpet_dseg.nii.gz',
    )
    # The atlas's labels are already aligned to MNI152NLin6Asym
    assert not isdefined(resample_parc.inputs.transforms)
    edges = workflow._graph.get_edge_data(workflow.get_node('inputnode'), resample_parc)
    assert edges['connect'] == [('bold_mask', 'target_ref')]


def test_write_derivative_description(tmp_path):
    """fMRIPrep's GeneratedBy is kept, and nipost's is added."""
    from fmripost_aroma.utils.bids import write_derivative_description

    raw = tmp_path / 'raw'
    fmriprep = tmp_path / 'fmriprep'
    out = tmp_path / 'out'
    for path in (raw, fmriprep, out):
        path.mkdir()

    (raw / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.9.0'}),
    )
    (fmriprep / 'dataset_description.json').write_text(
        json.dumps({'GeneratedBy': [{'Name': 'fMRIPrep', 'Version': '23.2.2'}]}),
    )

    write_derivative_description(
        raw,
        out,
        dataset_links={'input': raw, 'templateflow': tmp_path, 'fmriprep': fmriprep},
    )
    description = json.loads((out / 'dataset_description.json').read_text())
    assert [entry['Name'] for entry in description['GeneratedBy']] == [
        'fMRIPost-AROMA',
        'nipost',
        'fMRIPrep',
    ]
    assert description['GeneratedBy'][1]['Version'] == version('nipost')
    assert description['DatasetLinks']['fmriprep'] == str(fmriprep)
    assert description['DatasetLinks']['templateflow'].startswith('https://')


def test_write_derivative_description_without_links(tmp_path):
    from fmripost_aroma.utils.bids import write_derivative_description

    (tmp_path / 'dataset_description.json').write_text(json.dumps({'Name': 'raw'}))
    out = tmp_path / 'out'
    out.mkdir()
    write_derivative_description(tmp_path, out)
    description = json.loads((out / 'dataset_description.json').read_text())
    assert [entry['Name'] for entry in description['GeneratedBy']] == ['fMRIPost-AROMA', 'nipost']


@pytest.fixture
def touched(tmp_path):
    """Empty files, for inputs that must exist."""
    for name in ('bold.nii.gz', 'hmc.txt', 'boldref.nii.gz', 'mask.nii.gz', 'target.nii.gz'):
        (tmp_path / name).write_text('')

    return tmp_path


def test_boilerplate_names_nipost_and_sdc(touched):
    tmp_path = touched
    from fmripost.workflows.resampling import TargetGrid, init_bold_resample_wf

    run_inputs = RunInputs(
        bold_file=str(tmp_path / 'bold.nii.gz'),
        entities={'subject': '01'},
        hmc=str(tmp_path / 'hmc.txt'),
        boldrefs={'run': str(tmp_path / 'boldref.nii.gz')},
        bold_mask=str(tmp_path / 'mask.nii.gz'),
    )
    workflow = init_bold_resample_wf(
        metadata=METADATA,
        run_inputs=run_inputs,
        plan=SpacePlan(space='boldref', spec={}, action='generate', kind='func'),
        target=TargetGrid(fixed_image=str(tmp_path / 'target.nii.gz')),
        jacobian=False,
    )
    assert f'*nipost* (version {version("nipost")})' in workflow.__desc__
    assert 'No susceptibility distortion correction was applied' in workflow.__desc__


@pytest.mark.parametrize(
    ('stc', 'expected'),
    [
        (NO_STC, 'not slice-time corrected, as *fMRIPrep* had not corrected it.'),
        (
            StcDecision(apply=False, tzero=None, slice_timing=None, source='ignore'),
            'not slice-time corrected, as requested with `--ignore slicetiming`.',
        ),
        (STC, 'corrected to 0.75s with `3dTshift` from AFNI [@afni, RRID:SCR_005927], as by'),
        (
            StcDecision(apply=True, tzero=0.75, slice_timing=STC.slice_timing, source='force'),
            'as requested with `--force slicetiming`.',
        ),
        # fMRIPrep left no record of its slice-timing correction
        (
            StcDecision(
                apply=True,
                tzero=0.75,
                slice_timing=STC.slice_timing,
                source='fmriprep defaults',
            ),
            "following *fMRIPrep*'s default behavior.",
        ),
        (
            StcDecision(apply=False, tzero=None, slice_timing=None, source='fmriprep defaults'),
            'not slice-time corrected, as its metadata have no slice timing.',
        ),
    ],
)
def test_boilerplate_describes_stc(touched, stc, expected):
    tmp_path = touched
    from fmripost.workflows.resampling import init_bold_minimal_wf

    workflow = init_bold_minimal_wf(
        bold_file=str(tmp_path / 'bold.nii.gz'),
        metadata=METADATA,
        stc=stc,
        stc_skip_vols=2 if stc.apply else None,
    )
    assert expected in workflow.__desc__


@pytest.mark.parametrize('combined', [True, False])
def test_provenance_of_multi_echo_boldref_series(tmp_path, combined):
    """A series made from fMRIPrep's in the BOLD reference keeps the timing it recorded.

    Nothing is generated from the raw data then, so there is no ``generation``.
    """
    names = ['desc-preproc'] if combined else ['echo-1_desc-preproc', 'echo-2_desc-preproc']
    series = [str(tmp_path / f'sub-01_task-rest_{name}_bold.nii.gz') for name in names]
    Path(series[0].replace('.nii.gz', '.json')).write_text(
        json.dumps({'RepetitionTime': 2.0, 'SliceTimingCorrected': True, 'StartTime': 0.75}),
    )
    kwargs = {} if combined else {'echoes': tuple(series), 'echo_weights': 'weights.nii.gz'}
    run_inputs = _run_inputs(tmp_path, **kwargs)
    volume = SpacePlan(
        space='T1w',
        spec={},
        action='generate',
        kind='anat',
        source='boldref',
        boldref_bold=series[0] if combined else None,
    )
    surface = SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('T1w',))

    for space_plan in (volume, surface):
        sidecar, sources = denoised_provenance(
            space_plan,
            bold_file=run_inputs.bold_file,
            metadata=METADATA,
            run_inputs=run_inputs,
            generation=None,
            dummy_scans=DUMMY,
            run_plan=SimpleNamespace(spaces=(volume, surface)),
        )
        assert sidecar == {
            'RepetitionTime': 2.0,
            'SliceTimingCorrected': True,
            'StartTime': 0.75,
            'NonSteadyStateVolumes': 3,
            'NonSteadyStateVolumesSource': 'detected',
        }
        assert set(series) <= set(sources)
        assert run_inputs.bold_file not in sources
