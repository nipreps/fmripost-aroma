"""Tests for the stand-in confounds of runs fMRIPrep wrote no confounds for."""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from fmripost.utils.collect import RunInputs

from fmripost_aroma import config

MOTION_COLUMNS = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']


def _write_motion(tmp_path, n_volumes=5):
    from niworkflows.interfaces.confounds import FramewiseDisplacement

    rng = np.random.default_rng(0)
    motion = pd.DataFrame(rng.normal(scale=0.1, size=(n_volumes, 6)), columns=MOTION_COLUMNS)
    motion_file = tmp_path / 'motion.tsv'
    motion.to_csv(motion_file, sep='\t', index=False)
    fd_file = FramewiseDisplacement(in_file=str(motion_file)).run(cwd=str(tmp_path))
    return motion, motion_file, Path(fd_file.outputs.out_file)


@pytest.mark.parametrize('dummy_scans', [None, 0, 2])
def test_motion_confounds(tmp_path, dummy_scans):
    from fmripost_aroma.interfaces.confounds import MotionConfounds

    motion, motion_file, fd_file = _write_motion(tmp_path)
    result = MotionConfounds(
        motion_file=str(motion_file),
        fd_file=str(fd_file),
        dummy_scans=dummy_scans,
    ).run(cwd=str(tmp_path))

    confounds = pd.read_table(result.outputs.confounds_file)
    n_nss = dummy_scans or 0
    nss_columns = [f'non_steady_state_outlier{volume:02d}' for volume in range(n_nss)]
    assert list(confounds.columns) == [*MOTION_COLUMNS, 'framewise_displacement', *nss_columns]
    np.testing.assert_allclose(confounds[MOTION_COLUMNS], motion)
    # FD is undefined for the first volume, as in fMRIPrep's confounds
    assert np.isnan(confounds['framewise_displacement'][0])
    expected_fd = motion.diff().abs()
    expected_fd[['rot_x', 'rot_y', 'rot_z']] *= 50
    np.testing.assert_allclose(
        confounds['framewise_displacement'][1:], expected_fd.sum(axis=1)[1:]
    )
    np.testing.assert_array_equal(confounds[nss_columns].to_numpy(), np.eye(5, n_nss))


def test_motion_confounds_nss_used_by_get_nss(tmp_path):
    """The indicators give the same count back to fMRIPost-AROMA's own reader."""
    from fmripost_aroma.interfaces.confounds import MotionConfounds
    from fmripost_aroma.workflows.runs import get_nss

    _, motion_file, fd_file = _write_motion(tmp_path)
    result = MotionConfounds(
        motion_file=str(motion_file),
        fd_file=str(fd_file),
        dummy_scans=3,
    ).run(cwd=str(tmp_path))
    assert get_nss(result.outputs.confounds_file) == 3


def test_motion_confounds_too_many_dummy_scans(tmp_path):
    from fmripost_aroma.interfaces.confounds import MotionConfounds

    _, motion_file, fd_file = _write_motion(tmp_path)
    with pytest.raises(ValueError, match='6 non-steady-state volumes'):
        MotionConfounds(
            motion_file=str(motion_file),
            fd_file=str(fd_file),
            dummy_scans=6,
        ).run(cwd=str(tmp_path))


def _write_hmc(tmp_path, n_volumes=6):
    """Write a boldref and ITK head-motion transforms with known small rotations."""
    from nitransforms.linear import LinearTransformsMapping

    data = np.zeros((20, 22, 18), 'f4')
    data[4:16, 5:18, 3:15] = 100
    affine = np.diag([3.0, 3.0, 3.5, 1.0])
    affine[:3, 3] = [-30, -33, -30]
    boldref = tmp_path / 'hmc_boldref.nii.gz'
    nb.Nifti1Image(data, affine).to_filename(boldref)

    matrices = []
    for volume in range(n_volumes):
        angle = 0.002 * volume
        matrix = np.eye(4)
        matrix[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        matrix[:3, 3] = [0.1 * volume, -0.05 * volume, 0.02 * volume]
        matrices.append(matrix)

    xfm = tmp_path / 'hmc.txt'
    LinearTransformsMapping(np.stack(matrices), reference=str(boldref)).to_filename(
        str(xfm),
        fmt='itk',
    )
    return str(xfm), str(boldref)


@pytest.mark.parametrize('hmc_method', ['mcflirt', '3dvolreg'])
def test_init_motion_confounds_wf(tmp_path, hmc_method):
    from fmripost_aroma.workflows.confounds import init_motion_confounds_wf

    xfm, boldref = _write_hmc(tmp_path)
    workflow = init_motion_confounds_wf(
        hmc_xfm=xfm,
        hmc_boldref=boldref,
        hmc_method=hmc_method,
        dummy_scans=1,
    )
    motion_params = workflow.get_node('motion_params').interface
    expected = 'AFNIMotionParams' if hmc_method == '3dvolreg' else 'FSLMotionParams'
    assert type(motion_params).__name__ == expected
    assert hmc_method in workflow.__desc__

    sink = workflow.get_node('ds_motion_confounds')
    assert sink.inputs.desc == 'motion'
    assert sink.inputs.suffix == 'timeseries'
    assert 'not an fMRIPrep output' in sink.inputs.meta_dict['Description']
    assert sink.inputs.meta_dict['rot_x']['Method'] == hmc_method

    # Run it, except the datasink
    workflow.remove_nodes([sink])
    workflow.base_dir = str(tmp_path / 'work')
    result = workflow.run()
    (assemble,) = [node for node in result.nodes() if node.name == 'assemble']
    confounds = pd.read_table(assemble.result.outputs.confounds_file)
    assert list(confounds.columns) == [
        *MOTION_COLUMNS,
        'framewise_displacement',
        'non_steady_state_outlier00',
    ]
    assert len(confounds) == 6
    # Rotation about the inferior-superior axis grows steadily; the others stay at zero
    rot_z = confounds['rot_z'].to_numpy()
    np.testing.assert_allclose(np.abs(np.diff(rot_z)), 0.002, atol=1e-5)
    np.testing.assert_allclose(confounds[['rot_x', 'rot_y']], 0, atol=1e-6)


def test_init_motion_confounds_wf_unknown_method():
    from fmripost_aroma.workflows.confounds import init_motion_confounds_wf

    with pytest.raises(ValueError, match='Unknown fMRIPrep head-motion method'):
        init_motion_confounds_wf(
            hmc_xfm='hmc.txt',
            hmc_boldref='boldref.nii.gz',
            hmc_method='spm',
            dummy_scans=None,
        )


@pytest.mark.parametrize('cifti_output', [False, '91k'])
def test_carpetplot_motion_units(cifti_output):
    """The carpet plot labels the motion parameters in the units of fMRIPrep's confounds."""
    from fmripost_aroma.workflows.confounds import init_carpetplot_wf

    workflow = init_carpetplot_wf(
        mem_gb=1,
        metadata={'RepetitionTime': 2.0},
        cifti_output=cifti_output,
    )
    units = {name: unit for name, unit, _ in workflow.get_node('conf_plot').inputs.confounds_list}
    assert units == {
        'trans_x': 'mm',
        'trans_y': 'mm',
        'trans_z': 'mm',
        'rot_x': 'rad',
        'rot_y': 'rad',
        'rot_z': 'rad',
        'framewise_displacement': 'mm',
    }


@pytest.fixture
def user_dummy_scans():
    """Set and restore ``config.workflow.dummy_scans``."""
    old = config.workflow.dummy_scans

    def _set(value):
        config.workflow.dummy_scans = value

    yield _set
    config.workflow.dummy_scans = old


def _run_inputs(**kwargs):
    return RunInputs(
        bold_file='sub-01_task-rest_bold.nii.gz', entities={'subject': '01'}, **kwargs
    )


def test_fmriprep_confounds_are_used(tmp_path, user_dummy_scans):
    from fmripost.utils.planning import DummyScans

    from fmripost_aroma.workflows.base import _init_motion_confounds

    confounds = tmp_path / 'confounds.tsv'
    confounds.write_text(
        'trans_x\tnon_steady_state_outlier00\tnon_steady_state_outlier01\n'
        '0\t1\t0\n0\t0\t1\n0\t0\t0\n'
    )
    run_inputs = _run_inputs(confounds=str(confounds))
    kwargs = {
        'bold_file': 'sub-01_task-rest_bold.nii.gz',
        'run_inputs': run_inputs,
        'fmriprep_dirs': [tmp_path],
        'has_raw_bold': True,
    }

    user_dummy_scans(None)
    assert _init_motion_confounds(**kwargs) == (None, DummyScans(2, 'confounds'))
    user_dummy_scans(4)
    assert _init_motion_confounds(**kwargs) == (None, DummyScans(4, 'user'))


def test_standin_requires_hmc(tmp_path, user_dummy_scans):
    from fmripost_aroma.workflows.base import _init_motion_confounds

    user_dummy_scans(None)
    with pytest.raises(ValueError, match='missing head-motion BOLD reference'):
        _init_motion_confounds(
            bold_file='sub-01_task-rest_bold.nii.gz',
            run_inputs=_run_inputs(hmc='hmc.txt'),
            fmriprep_dirs=[tmp_path],
            has_raw_bold=True,
        )


def _write_fmriprep_config(fmriprep_dir, workflow):
    log_dir = fmriprep_dir / 'sub-01' / 'log' / '20260101-000000_uuid'
    log_dir.mkdir(parents=True)
    lines = ['[execution]', 'processing_groups = ["sub-01"]', '', '[workflow]']
    lines += [f'{key} = {json.dumps(value)}' for key, value in workflow.items()]
    (log_dir / 'fmriprep.toml').write_text('\n'.join(lines) + '\n')


@pytest.mark.parametrize(
    ('workflow_config', 'user', 'detected', 'expected'),
    [
        # Detected on the raw series, as fMRIPrep's fit workflow does
        ({}, None, 3, ('mcflirt', 3, 3, 'detected')),
        # fMRIPrep's user-set count, and its head-motion method
        (
            {'dummy_scans': 2, 'hmc_method': '3dvolreg'},
            None,
            3,
            ('3dvolreg', 2, 2, 'fmriprep.toml'),
        ),
        # fMRIPost-AROMA's --dummy-scans only changes what AROMA skips
        ({}, 5, 3, ('mcflirt', 3, 5, 'user')),
    ],
)
def test_standin_confounds(
    tmp_path,
    monkeypatch,
    user_dummy_scans,
    workflow_config,
    user,
    detected,
    expected,
):
    from fmripost.utils import fmriprep_records as records

    from fmripost_aroma.workflows.base import _init_motion_confounds

    _write_fmriprep_config(tmp_path, workflow_config)
    monkeypatch.setattr(records, 'detect_dummy_scans', lambda bold_file: detected)
    user_dummy_scans(user)
    xfm, boldref = _write_hmc(tmp_path)

    motion_wf, dummy_scans = _init_motion_confounds(
        bold_file='sub-01_task-rest_bold.nii.gz',
        run_inputs=_run_inputs(hmc=xfm, boldrefs={'hmc': boldref}),
        fmriprep_dirs=[tmp_path],
        has_raw_bold=True,
    )
    hmc_method, nss, aroma_skip, source = expected
    assert motion_wf.get_node('motion_params').inputs.xfm_file == xfm
    assert motion_wf.get_node('motion_params').inputs.boldref_file == boldref
    assert hmc_method in motion_wf.__desc__
    assert motion_wf.get_node('assemble').inputs.dummy_scans == nss
    assert (dummy_scans.count, dummy_scans.source) == (aroma_skip, source)
    # The method was read from (or defaulted within) a matching configuration
    description = motion_wf.get_node('ds_motion_confounds').inputs.meta_dict['Description']
    assert 'was assumed' not in description


def test_standin_without_raw_bold(tmp_path, user_dummy_scans):
    """Without the raw series, fMRIPrep's count cannot be detected."""
    from fmripost_aroma.workflows.base import _init_motion_confounds

    xfm, boldref = _write_hmc(tmp_path)
    kwargs = {
        'bold_file': 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz',
        'run_inputs': _run_inputs(hmc=xfm, boldrefs={'hmc': boldref}),
        'fmriprep_dirs': [tmp_path],
        'has_raw_bold': False,
    }

    user_dummy_scans(None)
    with pytest.raises(ValueError, match='Set --dummy-scans'):
        _init_motion_confounds(**kwargs)

    # With --dummy-scans, the stand-in has no indicators
    user_dummy_scans(2)
    motion_wf, dummy_scans = _init_motion_confounds(**kwargs)
    assert motion_wf.get_node('assemble').inputs.dummy_scans is None
    assert (dummy_scans.count, dummy_scans.source) == (2, 'user')
    # Without an fmriprep.toml, the head-motion method is assumed, and the sidecar says so
    description = motion_wf.get_node('ds_motion_confounds').inputs.meta_dict['Description']
    assert "fMRIPrep's default (mcflirt) was assumed" in description

    # A count the user gave fMRIPrep needs no detection
    _write_fmriprep_config(tmp_path, {'dummy_scans': 4})
    user_dummy_scans(None)
    motion_wf, dummy_scans = _init_motion_confounds(**kwargs)
    assert motion_wf.get_node('assemble').inputs.dummy_scans == 4
    assert (dummy_scans.count, dummy_scans.source) == (4, 'fmriprep.toml')


def build_single_run_wf(
    tmp_path,
    monkeypatch,
    *,
    cifti_output=None,
    output_spaces=(('MNI152NLin6Asym', {'res': '2'}), ('T1w', {})),
    force_resample=False,
    ignore=(),
    echoes=None,
    **run_inputs,
):
    """Build a single-run workflow from mock inputs, with a stand-in for the confounds.

    fMRIPrep's series exist in ``MNI152NLin6Asym:res-2`` and ``T1w``; other output
    spaces (or every space, with ``force_resample``) are generated from the raw BOLD.
    ``run_inputs`` override the mock :class:`RunInputs` fields.

    With ``echoes``, the raw run is multi-echo, and the workflow is built from its first
    echo.

    Returns the workflow, the collected series (``mni6`` and ``t1w``) and the raw BOLD.
    """
    from types import SimpleNamespace

    from fmripost.utils import collect
    from fmripost.utils import fmriprep_records as records
    from niworkflows.utils.spaces import Reference, SpatialReferences

    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.base import init_single_run_wf

    xfm, boldref = _write_hmc(tmp_path)
    series = {}
    for label in ('mni6', 't1w'):
        bold = tmp_path / f'{label}_bold.nii.gz'
        nb.Nifti1Image(np.zeros((4, 4, 4, 6), 'f4'), np.eye(4)).to_filename(bold)
        mask = tmp_path / f'{label}_mask.nii.gz'
        nb.Nifti1Image(np.ones((4, 4, 4), 'u1'), np.eye(4)).to_filename(mask)
        series[label] = {'bold': str(bold), 'mask': str(mask)}

    raw_names = ['sub-01_task-rest_bold.nii.gz']
    if echoes:
        raw_names = [f'sub-01_task-rest_echo-{echo}_bold.nii.gz' for echo in echoes]

    for name in raw_names:
        nb.Nifti1Image(np.zeros((4, 4, 4, 6), 'f4'), np.eye(4)).to_filename(tmp_path / name)

    raw_bold = tmp_path / raw_names[0]
    inputs = RunInputs(
        **{
            'bold_file': str(raw_bold),
            'entities': {'subject': '01', 'task': 'rest'},
            'hmc': xfm,
            'boldrefs': {'hmc': boldref},
            'preproc': {'MNI152NLin6Asym:res-2': series['mni6'], 'T1w': series['t1w']},
            **run_inputs,
        },
    )
    monkeypatch.setattr(collect, 'collect_run', lambda *args, **kwargs: inputs)
    monkeypatch.setattr(records, 'detect_dummy_scans', lambda bold_file: 2)

    with mock_config():
        # mock_config loads the test configuration, which sets cifti_output
        config.workflow.cifti_output = cifti_output
        config.execution.output_dir = tmp_path / 'out'
        config.execution.derivatives = {'fmriprep': tmp_path / 'fmriprep'}
        config.execution.bids_filters = None
        config.workflow.denoise_method = ['nonaggr']
        config.workflow.dummy_scans = None
        config.workflow.force = ['resample'] if force_resample else []
        config.workflow.ignore = list(ignore)
        config.workflow.melodic_dim = -200
        config.workflow.err_on_warn = False
        config.nipype.omp_nthreads = 1
        config.seeds.init()
        spaces = SpatialReferences([Reference(space, spec) for space, spec in output_spaces])
        spaces.checkpoint()
        config.workflow.spaces = spaces
        # Set directly, not with monkeypatch: mock_config restores the config on exit,
        # and monkeypatch would put back mock_config's layout after that
        config.execution.layout = SimpleNamespace(
            get_metadata=lambda bold_file: {'RepetitionTime': 2.0},
        )

        workflow = init_single_run_wf(str(raw_bold))

    return workflow, series, raw_bold


def test_single_run_wf_uses_standin(tmp_path, monkeypatch):
    """The stand-in reaches ICA-AROMA and every denoising workflow, and is written out."""
    workflow, series, raw_bold = build_single_run_wf(tmp_path, monkeypatch)

    motion_wf = workflow.get_node('motion_confounds_wf')
    consumers = {
        destination.name: [connection[1] for connection in data['connect']]
        for source, destination, data in workflow._graph.out_edges(motion_wf, data=True)
    }
    assert consumers == {
        'aroma_task_rest_wf': ['inputnode.confounds'],
        'denoise_MNI152NLin6Asym_res_2_wf': ['inputnode.confounds_file'],
        'denoise_T1w_wf': ['inputnode.confounds_file'],
    }
    for name in consumers:
        assert workflow.get_node(f'{name}.inputnode').inputs.skip_vols == 2

    # Each denoised series records the count, and the files ICA-AROMA wrote
    aroma_wf = workflow.get_node('aroma_task_rest_wf')
    for name in ('denoise_MNI152NLin6Asym_res_2_wf', 'denoise_T1w_wf'):
        denoise_wf = workflow.get_node(name)
        connections = workflow._graph.get_edge_data(aroma_wf, denoise_wf)['connect']
        assert ('outputnode.mixing_file', 'inputnode.mixing_file') in connections
        assert ('outputnode.metrics_file', 'inputnode.metrics_file') in connections
        meta_dict = workflow.get_node(f'{name}.ds_denoised_nonaggr').inputs.meta_dict
        assert meta_dict['NonSteadyStateVolumes'] == 2
        assert meta_dict['NonSteadyStateVolumesSource'] == 'detected'

    # The nested workflows' boilerplate is written once
    assert workflow.visit_desc().count('wrote no confounds') == 1

    assert workflow.get_node('denoise_T1w_wf.source_uris').inputs.in1 == [
        series['t1w']['bold'],
        series['t1w']['mask'],
    ]

    sink = workflow.get_node('motion_confounds_wf.ds_motion_confounds')
    assert sink.inputs.source_file == [str(raw_bold)]
    assert sink.inputs.base_directory == str(tmp_path / 'out')


def test_single_run_wf_denoises_every_space(tmp_path, monkeypatch):
    """Every output space's series still reaches its denoising in the executed graph.

    nipype expands the nested workflows by editing the connections in place, so a list of
    connections shared by two spaces would lose one of them.
    """
    workflow, _, _ = build_single_run_wf(tmp_path, monkeypatch)
    buffers = {
        destination._hierarchy.split('.')[-1]: (source.name, sorted(data['connect']))
        for source, destination, data in workflow._create_flat_graph().edges(data=True)
        if source.name.startswith('buffer_') and '.denoise_' in destination._hierarchy
    }
    connections = [('bold', 'bold_file'), ('bold_mask', 'bold_mask')]
    assert buffers == {
        'denoise_MNI152NLin6Asym_res_2_wf': ('buffer_MNI152NLin6Asym_res_2', connections),
        'denoise_T1w_wf': ('buffer_T1w', connections),
    }


def test_single_run_wf_multi_echo_names(tmp_path, monkeypatch):
    """A multi-echo run is named as fMRIPrep's combined series, without ``echo``."""
    workflow, series, raw_bold = build_single_run_wf(tmp_path, monkeypatch, echoes=(1, 2, 3))

    assert raw_bold.name == 'sub-01_task-rest_echo-1_bold.nii.gz'
    assert workflow.name == 'single_run_task_rest_wf'
    assert workflow.get_node('aroma_task_rest_wf') is not None

    combined = str(tmp_path / 'sub-01_task-rest_bold.nii.gz')
    sinks = [name for name in workflow.list_node_names() if name.split('.')[-1].startswith('ds_')]
    assert 'motion_confounds_wf.ds_motion_confounds' in sinks
    for name in sinks:
        assert workflow.get_node(name).inputs.source_file == [combined], name

    # The denoised series is written without the echo entity
    in_file = tmp_path / 'denoised.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 6), 'f4'), np.eye(4)).to_filename(in_file)
    interface = workflow.get_node('denoise_T1w_wf.ds_denoised_nonaggr').interface
    interface.inputs.in_file = str(in_file)
    out_file = Path(interface.run().outputs.out_file).name
    assert out_file == 'sub-01_task-rest_space-T1w_desc-nonaggrDenoised_bold.nii.gz'


def test_standin_disagreeing_configs(tmp_path, user_dummy_scans):
    """Disagreeing fMRIPrep configurations are an error, not a missing count."""
    from fmripost_aroma.workflows.base import _init_motion_confounds

    for label, count in [('a', 1), ('b', 2)]:
        _write_fmriprep_config(tmp_path / label, {'dummy_scans': count})

    xfm, boldref = _write_hmc(tmp_path)
    user_dummy_scans(3)
    with pytest.raises(ValueError, match='disagree|differ'):
        _init_motion_confounds(
            bold_file='sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz',
            run_inputs=_run_inputs(hmc=xfm, boldrefs={'hmc': boldref}),
            fmriprep_dirs=[tmp_path / 'a', tmp_path / 'b'],
            has_raw_bold=False,
        )
