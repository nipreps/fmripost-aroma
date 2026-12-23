"""Tests for fmripost_aroma.workflows."""

from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from fmripost_aroma import config
from fmripost_aroma.utils.docs import mock_config


def test_init_ica_aroma_wf(tmp_path_factory):
    from fmripost_aroma.workflows.aroma import init_ica_aroma_wf

    tempdir = tmp_path_factory.mktemp('test_init_ica_aroma_wf')

    with mock_config():
        config.execution.output_dir = tempdir / 'out'
        config.execution.work_dir = tempdir / 'work'
        config.workflow.denoise_method = ['nonaggr', 'orthaggr']
        config.workflow.melodic_dim = -200
        config.workflow.err_on_warn = False
        config.seeds.init()

        wf = init_ica_aroma_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': 2.0},
            mem_gb={'resampled': 1},
        )
        assert wf.name == 'aroma_task_rest_wf'
        melodic_node = wf.get_node('melodic')
        assert melodic_node.inputs.args.startswith('--seed=')
        seed_value = melodic_node.inputs.args.split('=')[1]
        assert seed_value.isdigit(), f'Expected integer seed, got: {seed_value}'


@pytest.mark.parametrize(
    'bold_file',
    [
        # Raw BIDS plus derivatives
        'sub-01/func/sub-01_task-rest_bold.nii.gz',
        # Derivatives only: the MNI152NLin6Asym series is the run's file
        'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz',
    ],
)
def test_ica_outputs_are_named_by_their_space(tmp_path, bold_file):
    """The ICA outputs are in MNI152NLin6Asym res-2, whichever file the run comes from."""
    from fmripost_aroma.workflows.aroma import init_ica_aroma_wf

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.workflow.denoise_method = ['nonaggr']
        config.workflow.melodic_dim = -200
        config.workflow.err_on_warn = False
        config.seeds.init()
        workflow = init_ica_aroma_wf(
            bold_file=str(tmp_path / 'in' / bold_file),
            metadata={'RepetitionTime': 2.0},
            mem_gb={'resampled': 1},
        )

    mixing = tmp_path / 'mixing.tsv'
    mixing.write_text('0.1\t0.2\n0.3\t0.4\n')
    components = tmp_path / 'components.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2, 2), 'f4'), np.eye(4)).to_filename(components)

    names = {}
    for node_name, in_file in (
        ('ds_mixing', mixing),
        ('ds_components', components),
        ('ds_components_thresholded', components),
        ('ds_aroma_features', mixing),
        ('ds_aroma_confounds', mixing),
    ):
        sink = workflow.get_node(node_name).interface
        sink.inputs.in_file = str(in_file)
        names[node_name] = Path(sink.run().outputs.out_file).name

    # BEP039 names, without the space or desc entities of fMRIPrep's preprocessed series
    assert names == {
        'ds_mixing': (
            'sub-01_task-rest_model-AROMA_space-MNI152NLin6Asym_res-2_param-mixing_timeseries.tsv'
        ),
        'ds_components': (
            'sub-01_task-rest_model-AROMA_space-MNI152NLin6Asym_res-2_param-components_stat-z'
            '_boldmap.nii.gz'
        ),
        'ds_components_thresholded': (
            'sub-01_task-rest_model-AROMA_space-MNI152NLin6Asym_res-2_param-components_stat-z'
            '_desc-thresholded_boldmap.nii.gz'
        ),
        'ds_aroma_features': 'sub-01_task-rest_model-AROMA_metrics.tsv',
        'ds_aroma_confounds': 'sub-01_task-rest_model-AROMA_desc-confounds_timeseries.tsv',
    }


def test_init_denoise_wf(tmp_path_factory):
    from fmripost_aroma.workflows.aroma import init_denoise_wf

    tempdir = tmp_path_factory.mktemp('test_init_denoise_wf')

    with mock_config():
        config.execution.output_dir = tempdir / 'out'
        config.execution.work_dir = tempdir / 'work'

        config.workflow.denoise_method = ['nonaggr', 'aggr']

        wf = init_denoise_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': 2.0},
        )
        assert wf.name == 'denoise_task_rest_wf'
        assert 'preproc_carpet_wf.conf_plot' in wf.list_node_names()

        wf = init_denoise_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': 2.0},
            entities={'space': 'MNIPediatricAsym', 'cohort': '1', 'res': '2'},
            carpetplots=False,
            name='denoise_MNIPediatricAsym_cohort_1_res_2_wf',
        )
        assert wf.name == 'denoise_MNIPediatricAsym_cohort_1_res_2_wf'
        assert not [name for name in wf.list_node_names() if 'carpet' in name]
        for method in ('nonaggr', 'aggr'):
            datasink = wf.get_node(f'ds_denoised_{method}')
            assert datasink.inputs.space == 'MNIPediatricAsym'
            assert datasink.inputs.cohort == '1'
            assert datasink.inputs.res == '2'
            assert datasink.inputs.desc == f'{method}Denoised'


def _references(*specs):
    from niworkflows.utils.spaces import Reference, SpatialReferences

    return SpatialReferences([ref for spec in specs for ref in Reference.from_string(spec)])


@pytest.mark.parametrize(
    ('specs', 'expected'),
    [
        (['T1w', 'anat'], [('T1w', {})]),
        (['func', 'run'], [('func', {})]),
        (
            ['MNI152NLin6Asym', 'MNI152NLin6Asym:res-native', 'MNI152NLin6Asym:res-2'],
            [('MNI152NLin6Asym', {}), ('MNI152NLin6Asym', {'res': '2'})],
        ),
    ],
)
def test_get_output_spaces_drops_aliases(specs, expected):
    """Aliases would write the same files, so each is requested once."""
    from fmripost.utils.planning import get_output_spaces

    assert get_output_spaces(_references(*specs)) == expected


@pytest.mark.parametrize(
    ('output_spaces', 'expected'),
    [
        (None, ['MNI152NLin6Asym:res-2']),
        ('T1w MNI152NLin2009cAsym', ['T1w', 'MNI152NLin2009cAsym']),
        ('', []),
    ],
)
def test_init_spaces(output_spaces, expected):
    old_output_spaces = config.execution.output_spaces
    old_spaces = getattr(config.workflow, 'spaces', None)
    try:
        config.execution.output_spaces = output_spaces
        config.init_spaces()
        assert [str(ref) for ref in config.workflow.spaces.cached.references] == expected
    finally:
        config.execution.output_spaces = old_output_spaces
        if old_spaces is None:
            del config.workflow.spaces
        else:
            config.workflow.spaces = old_spaces


def test_init_spaces_keeps_empty_cli_request(tmp_path):
    """A bare --output-spaces means no outputs, not the default."""
    from fmripost_aroma.cli.parser import _build_parser

    opts = _build_parser().parse_args(
        [str(tmp_path), str(tmp_path / 'out'), 'participant', '--output-spaces'],
    )
    old_output_spaces = config.execution.output_spaces
    old_spaces = getattr(config.workflow, 'spaces', None)
    try:
        config.execution.output_spaces = opts.output_spaces
        config.init_spaces()
        assert config.workflow.spaces.cached.references == []

        # The command line writes the configuration to TOML and reloads it
        import toml

        saved = toml.loads(toml.dumps(config.execution.get()))
        assert saved['output_spaces'] == ''
        config.execution.output_spaces = None
        config.execution.load({'output_spaces': saved['output_spaces']}, init=False)
        config.init_spaces()
        assert config.workflow.spaces.cached.references == []
    finally:
        config.execution.output_spaces = old_output_spaces
        if old_spaces is None:
            del config.workflow.spaces
        else:
            config.workflow.spaces = old_spaces


@pytest.mark.parametrize('angle', [0.0, np.pi / 4, np.pi / 7])
def test_target_shape_bounds_sampling_reference(tmp_path, angle):
    """The memory estimate's grid is at least as large as GenerateSamplingReference's."""
    from fmripost.workflows.resampling import TargetGrid
    from niworkflows.interfaces.nibabel import GenerateSamplingReference

    from fmripost_aroma.workflows.runs import target_shape

    rotation = np.eye(4)
    rotation[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    affine = rotation @ np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-50.0, -40.0, -30.0]
    fixed = tmp_path / 'fixed.nii.gz'
    nb.Nifti1Image(np.ones((50, 50, 40), 'u1'), affine).to_filename(fixed)
    boldref = tmp_path / 'boldref.nii.gz'
    bold_affine = np.diag([3.0, 3.0, 2.5, 1.0])
    nb.Nifti1Image(np.ones((30, 30, 30), 'f4'), bold_affine).to_filename(boldref)

    assert target_shape(TargetGrid(fixed_image=str(fixed))) == (50, 50, 40)

    native = TargetGrid(fixed_image=str(fixed), keep_native=True)
    bound = target_shape(native, str(boldref))
    generated = GenerateSamplingReference(
        fixed_image=str(fixed),
        moving_image=str(boldref),
        keep_native=True,
    ).run(cwd=str(tmp_path))
    actual = nb.load(generated.outputs.out_file).shape[:3]
    assert all(b >= a for b, a in zip(bound, actual, strict=True)), (bound, actual)
    # Not wildly larger than the actual grid
    assert np.prod(bound) < 3 * np.prod(actual)


def test_denoised_outputs_drop_source_entities(tmp_path):
    """Entities of a source file in another space do not leak into the outputs."""
    from fmripost_aroma.workflows.aroma import init_denoise_wf

    in_file = tmp_path / 'in.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2, 3), 'f4'), np.eye(4)).to_filename(in_file)
    source = 'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz'

    names = {}
    with mock_config():
        config.workflow.denoise_method = ['nonaggr']
        for label, entities in [
            ('func', {}),
            ('T1w', {'space': 'T1w'}),
            ('native', {'space': 'MNI152NLin2009cAsym'}),
            ('cohort', {'space': 'MNIPediatricAsym', 'cohort': '1', 'res': '1'}),
        ]:
            workflow = init_denoise_wf(
                bold_file=source,
                metadata={'RepetitionTime': 2.0},
                entities=entities,
                carpetplots=False,
                name=f'denoise_{label}_wf',
            )
            interface = workflow.get_node('ds_denoised_nonaggr').interface
            interface.inputs.base_directory = str(tmp_path / 'out')
            interface.inputs.source_file = source
            interface.inputs.in_file = str(in_file)
            names[label] = Path(interface.run().outputs.out_file).name

    assert names == {
        'func': 'sub-01_task-rest_desc-nonaggrDenoised_bold.nii.gz',
        'T1w': 'sub-01_task-rest_space-T1w_desc-nonaggrDenoised_bold.nii.gz',
        'native': 'sub-01_task-rest_space-MNI152NLin2009cAsym_desc-nonaggrDenoised_bold.nii.gz',
        'cohort': (
            'sub-01_task-rest_space-MNIPediatricAsym_cohort-1_res-1_desc-nonaggrDenoised_bold.nii.gz'
        ),
    }


def test_space_slug():
    from fmripost.utils.planning import SpacePlan

    from fmripost_aroma.workflows.runs import space_slug

    plan = SpacePlan('MNIPediatricAsym', {'cohort': '1', 'res': '2'}, 'collect', 'template')
    assert space_slug(plan) == 'MNIPediatricAsym_cohort_1_res_2'
    assert space_slug(SpacePlan('T1w', {}, 'collect', 'anat')) == 'T1w'


def _two_task_dataset(root, *, preprocessed):
    """Write one subject with a rest run and an nback run."""
    import json

    from niworkflows.utils.testing import generate_bids_skeleton

    if preprocessed:
        extra = {
            'space': 'MNI152NLin6Asym',
            'res': '2',
            'desc': 'preproc',
            'suffix': 'bold',
        }
    else:
        extra = {'suffix': 'bold'}

    layout = {'01': {'func': [{'task': task, **extra} for task in ('rest', 'nback')]}}
    generate_bids_skeleton(str(root), json.loads(json.dumps(layout)))


@pytest.mark.parametrize('raw', [False, True], ids=['derivatives-only', 'raw+derivatives'])
@pytest.mark.parametrize(
    ('task_id', 'bids_filters', 'expected'),
    [
        (None, None, ['nback', 'rest']),
        ('rest', None, ['rest']),
        (None, {'task': 'nback'}, ['nback']),
        # --task-id wins over a conflicting --bids-filter-file task
        ('rest', {'task': 'nback'}, ['rest']),
    ],
)
def test_collect_bold_files_task_id(tmp_path, raw, task_id, bids_filters, expected):
    """``--task-id`` restricts the runs collected, in both workflow modes."""
    from bids.layout import BIDSLayout, parse_file_entities

    from fmripost_aroma.workflows.runs import collect_bold_files

    root = tmp_path / 'data'
    # In raw+derivatives mode, the runs come from the raw dataset
    _two_task_dataset(root, preprocessed=not raw)

    with mock_config():
        config.execution.bids_dir = root
        config.execution.layout = BIDSLayout(root, validate=False)
        config.execution.derivatives = {'fmriprep': tmp_path / 'fmriprep'} if raw else {}
        config.execution.task_id = task_id
        config.execution.bids_filters = bids_filters
        bold_files = collect_bold_files('01')

    tasks = sorted(parse_file_entities(bold_file)['task'] for bold_file in bold_files)
    assert tasks == expected


def _buffer_edges(workflow, target):
    """Return ``{buffer name: connections}`` for every buffer feeding ``target``."""
    return {
        source.name: data['connect']
        for source, _, data in workflow._graph.in_edges(workflow.get_node(target), data=True)
        if source.name.startswith('buffer_')
    }


@pytest.mark.parametrize('force_resample', [False, True], ids=['mixed', 'force-resample'])
def test_single_run_wf_space_wiring(tmp_path, monkeypatch, force_resample):
    """Each space's series reaches its own consumers; generated spaces are resampled."""
    from tests.test_workflows_confounds import build_single_run_wf

    affine = np.diag([3.0, 3.0, 3.5, 1.0])
    anat = tmp_path / 'anat.nii.gz'
    nb.Nifti1Image(np.ones((10, 11, 9), 'f4'), affine).to_filename(anat)
    bold_mask = tmp_path / 'boldref_mask.nii.gz'
    nb.Nifti1Image(np.ones((20, 22, 18), 'u1'), affine).to_filename(bold_mask)
    identity = tmp_path / 'identity.txt'
    identity.write_text(
        '#Insight Transform File V1.0\n'
        '#Transform 0\n'
        'Transform: MatrixOffsetTransformBase_double_3_3\n'
        'Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\n'
        'FixedParameters: 0 0 0\n'
    )

    # No fMRIPrep record says whether the run was slice-timing corrected
    monkeypatch.setattr(config.workflow, 'ignore', ['slicetiming'])
    boldref = str(tmp_path / 'hmc_boldref.nii.gz')
    workflow, series, _ = build_single_run_wf(
        tmp_path,
        monkeypatch,
        output_spaces=(('MNI152NLin6Asym', {'res': '2'}), ('T1w', {}), ('func', {})),
        force_resample=force_resample,
        boldrefs={'hmc': boldref, 'run': boldref},
        bold_mask=str(bold_mask),
        coreg_chain=(str(identity),),
        anat={'t1w_preproc': str(anat), 'mask': str(anat), 'dseg': str(anat)},
        anat2std={'MNI152NLin6Asym': str(identity)},
    )

    slugs = {'mni6': 'MNI152NLin6Asym_res_2', 't1w': 'T1w', 'func': 'func'}
    collected = {} if force_resample else {'mni6', 't1w'}

    # Each space's series and mask reach its own denoising workflow, and only that one
    for slug in slugs.values():
        assert _buffer_edges(workflow, f'denoise_{slug}_wf') == {
            f'buffer_{slug}': [
                ('bold', 'inputnode.bold_file'),
                ('bold_mask', 'inputnode.bold_mask'),
            ],
        }

    # ICA-AROMA and the normalization report use the MNI152NLin6Asym series and mask
    mni6_buffer = f'buffer_{slugs["mni6"]}'
    assert _buffer_edges(workflow, 'aroma_task_rest_wf') == {
        mni6_buffer: [('bold', 'inputnode.bold_std'), ('bold_mask', 'inputnode.bold_mask_std')],
    }
    assert _buffer_edges(workflow, 'func_fit_reports_wf') == {
        mni6_buffer: [('bold', 'inputnode.bold_mni6'), ('bold_mask', 'inputnode.bold_mask_mni6')],
    }

    # Collected spaces hold fMRIPrep's files; generated ones resample the minimal series
    minimal_wf = workflow.get_node('bold_minimal_wf')
    for label, slug in slugs.items():
        buffer = workflow.get_node(f'buffer_{slug}')
        resample_wf = workflow.get_node(f'bold_{slug}_wf')
        if label in collected:
            assert (buffer.inputs.bold, buffer.inputs.bold_mask) == (
                series[label]['bold'],
                series[label]['mask'],
            )
            assert resample_wf is None
            continue

        assert workflow._graph.get_edge_data(minimal_wf, resample_wf)['connect'] == [
            ('outputnode.bold_minimal', 'inputnode.bold_minimal'),
        ]
        assert workflow._graph.get_edge_data(resample_wf, buffer)['connect'] == [
            ('outputnode.bold', 'bold'),
            ('outputnode.bold_mask', 'bold_mask'),
        ]


@pytest.mark.parametrize('bids_filters', [None, {'task': 'me'}])
def test_collect_bold_files_multi_echo(tmp_path, bids_filters):
    """In raw+derivatives mode, a multi-echo run is collected once, by its first echo."""
    import json

    from bids.layout import BIDSLayout
    from niworkflows.utils.testing import generate_bids_skeleton

    from fmripost_aroma.workflows.runs import collect_bold_files

    root = tmp_path / 'data'
    func = [{'task': 'rest', 'suffix': 'bold'}]
    # Echoes listed out of order, and a magnitude/phase pair for each
    for echo in (3, 1, 2):
        func += [
            {'task': 'me', 'echo': echo, 'part': part, 'suffix': 'bold'}
            for part in ('mag', 'phase')
        ]

    generate_bids_skeleton(str(root), json.loads(json.dumps({'01': {'func': func}})))

    with mock_config():
        config.execution.bids_dir = root
        config.execution.layout = BIDSLayout(root, validate=False)
        config.execution.derivatives = {'fmriprep': tmp_path / 'fmriprep'}
        config.execution.task_id = None
        config.execution.bids_filters = bids_filters
        bold_files = collect_bold_files('01')

    expected = ['sub-01_task-me_echo-1_part-mag_bold.nii.gz']
    if bids_filters is None:
        expected.append('sub-01_task-rest_bold.nii.gz')

    assert sorted(Path(bold_file).name for bold_file in bold_files) == expected


def test_init_single_run_wf_echo_idx():
    """With --echo-idx, the echo is processed on its own, and names its outputs."""
    from fmripost_aroma import config
    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.base import init_single_run_wf
    from fmripost_aroma.workflows.runs import collect_bold_files

    with mock_config():
        # What fMRIPrep writes with --echo-idx 2, next to the outputs of the whole run
        func_dir = config.execution.bids_dir / 'sub-01' / 'func'
        for path in list(func_dir.iterdir()):
            copy = path.with_name(path.name.replace('_task-rest_', '_task-rest_echo-2_'))
            copy.write_bytes(path.read_bytes())

        config.execution.bids_database_dir = None
        config.execution._layout = None
        config.execution.init()
        config.execution.echo_idx = 2
        try:
            [bold_file] = collect_bold_files('01')
            assert '_echo-2_' in bold_file
            workflow = init_single_run_wf(bold_file)
            config.execution.echo_idx = 3
            assert collect_bold_files('01') == []
        finally:
            config.execution.echo_idx = None

    assert 'echo_2' in workflow.name
    sinks = [
        workflow.get_node(name)
        for name in workflow.list_node_names()
        if name.split('.')[-1].startswith('ds_')
    ]
    assert sinks
    for sink in sinks:
        assert '_echo-2_' in str(sink.inputs.source_file)
        assert 'echo' not in (sink.inputs.dismiss_entities or ())


@pytest.mark.parametrize(
    ('session_label', 'echo_idx', 'expected'),
    [
        (['pre', 'post'], 2, 'session pre, post, task <all> and echo 2'),
        (['pre'], None, 'session pre, task <all> and echo <all>'),
        (None, 2, 'session <all>, task <all> and echo 2'),
    ],
)
def test_no_bold_images(monkeypatch, session_label, echo_idx, expected):
    """The error lists the sessions, task and echo that selected no BOLD series."""
    from fmripost_aroma.workflows.base import init_single_subject_wf

    with mock_config():
        # The mock dataset has one run, without sessions or echoes
        monkeypatch.setattr(config.execution, 'session_label', session_label)
        monkeypatch.setattr(config.execution, 'echo_idx', echo_idx)
        with pytest.raises(RuntimeError, match=f'No BOLD images found.*{expected}'):
            init_single_subject_wf('01')
