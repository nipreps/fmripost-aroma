"""Tests for denoising CIFTI dense time series."""

import json
import os
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from fmripost_aroma import config
from fmripost_aroma.interfaces.confounds import CiftiSummary, ICADenoise
from fmripost_aroma.utils.cifti import is_cifti, series_image

N_VOLUMES = 20
SKIP = 2
TR = 2.0


def _volume_mask():
    mask = np.zeros((4, 5, 3), bool)
    mask[1:3, 1:4, :] = True
    return mask


def _brain_models(mask):
    """Grayordinates: 10 vertices of each cortex, and the voxels of ``mask``."""
    cortex = [
        nb.cifti2.BrainModelAxis.from_mask(np.ones(10, bool), name=name)
        for name in ('cortex_left', 'cortex_right')
    ]
    volume = nb.cifti2.BrainModelAxis.from_mask(mask, affine=np.eye(4), name='thalamus_left')
    return cortex[0] + cortex[1] + volume


def _write_cifti(path, data):
    series = nb.cifti2.SeriesAxis(start=0, step=TR, size=data.shape[0], unit='SECOND')
    img = nb.Cifti2Image(data, header=(series, _brain_models(_volume_mask())))
    img.nifti_header.set_intent('ConnDenseSeries')
    img.to_filename(path)
    return str(path)


@pytest.fixture
def ica(tmp_path):
    """Mixing matrix, classifications, and data built from the components."""
    rng = np.random.default_rng(0)
    mixing = rng.standard_normal((N_VOLUMES, 4))
    mixing_file = tmp_path / 'mixing.tsv'
    np.savetxt(mixing_file, mixing, delimiter='\t')
    metrics_file = tmp_path / 'metrics.tsv'
    pd.DataFrame({'classification': ['accepted', 'rejected', 'accepted', 'rejected']}).to_csv(
        metrics_file,
        sep='\t',
        index=False,
    )
    n_grayordinates = 20 + _volume_mask().sum()
    data = (
        mixing[SKIP:] @ rng.standard_normal((4, n_grayordinates))
        + rng.standard_normal((N_VOLUMES - SKIP, n_grayordinates))
        + 100
    ).astype('f4')
    return {'mixing': str(mixing_file), 'metrics': str(metrics_file), 'data': data}


def _nifti_of(data, path):
    """A NIfTI series whose in-mask voxels hold ``data`` (time x voxels), and its mask."""
    mask = np.zeros((6, 5, 3), bool)
    mask.reshape(-1)[: data.shape[1]] = True
    volume = np.zeros((*mask.shape, data.shape[0]), 'f4')
    volume[mask] = data.T
    bold = path / 'bold.nii.gz'
    nb.Nifti1Image(volume, np.eye(4)).to_filename(bold)
    mask_file = path / 'mask.nii.gz'
    nb.Nifti1Image(mask.astype('u1'), np.eye(4)).to_filename(mask_file)
    return str(bold), str(mask_file), mask


def _run_denoise(cwd, **inputs):
    cwd.mkdir(exist_ok=True)
    old = os.getcwd()
    os.chdir(cwd)
    try:
        return ICADenoise(skip_vols=SKIP, **inputs).run().outputs.denoised_file
    finally:
        os.chdir(old)


@pytest.mark.parametrize('method', ['nonaggr', 'aggr', 'orthaggr'])
def test_cifti_denoised_as_nifti(tmp_path, ica, method):
    """Each grayordinate is denoised as the same time series in a NIfTI series is."""
    cifti = _write_cifti(tmp_path / 'bold.dtseries.nii', ica['data'])
    bold, mask_file, mask = _nifti_of(ica['data'], tmp_path)
    common = {'method': method, 'mixing': ica['mixing'], 'metrics': ica['metrics']}

    cifti_out = _run_denoise(tmp_path / 'cifti', bold_file=cifti, **common)
    nifti_out = _run_denoise(tmp_path / 'nifti', bold_file=bold, mask_file=mask_file, **common)

    assert cifti_out.endswith('.dtseries.nii')
    denoised = nb.load(cifti_out)
    assert is_cifti(denoised)
    assert denoised.nifti_header.get_intent()[0] == 'ConnDenseSeries'
    assert denoised.header.get_axis(1) == nb.load(cifti).header.get_axis(1)
    expected = nb.load(nifti_out).get_fdata()[mask].T
    np.testing.assert_allclose(denoised.get_fdata(), expected, rtol=1e-5, atol=1e-4)
    # The rejected components were removed
    assert not np.allclose(denoised.get_fdata(), ica['data'])


@pytest.mark.parametrize('method', ['aggr', 'orthaggr'])
def test_aggressive_denoising_matches_nifti_masker(tmp_path, ica, method):
    """Moving off NiftiMasker leaves the NIfTI results unchanged."""
    from nilearn.maskers import NiftiMasker
    from scipy import stats

    bold, mask_file, _ = _nifti_of(ica['data'], tmp_path)
    out = _run_denoise(
        tmp_path / 'work',
        method=method,
        bold_file=bold,
        mask_file=mask_file,
        mixing=ica['mixing'],
        metrics=ica['metrics'],
    )

    # The previous implementation
    mixing = np.loadtxt(ica['mixing'])[SKIP:]
    rejected = stats.zscore(mixing[:, [1, 3]], axis=0)
    accepted = stats.zscore(mixing[:, [0, 2]], axis=0)
    if method == 'orthaggr':
        betas = np.linalg.lstsq(accepted, rejected, rcond=None)[0]
        rejected = rejected - accepted @ betas

    masker = NiftiMasker(
        mask_img=mask_file,
        standardize_confounds=True,
        standardize=False,
        smoothing_fwhm=None,
        detrend=False,
        low_pass=None,
        high_pass=None,
        t_r=None,
        reports=False,
    )
    expected = masker.fit_transform(bold, confounds=rejected)
    np.testing.assert_allclose(masker.transform(out), expected, rtol=1e-5, atol=1e-4)


def test_denoise_checks_inputs(tmp_path, ica):
    bold, _, _ = _nifti_of(ica['data'], tmp_path)
    common = {'method': 'nonaggr', 'mixing': ica['mixing'], 'metrics': ica['metrics']}
    with pytest.raises(ValueError, match='needs a brain mask'):
        _run_denoise(tmp_path / 'nomask', bold_file=bold, **common)

    short = _write_cifti(tmp_path / 'short.dtseries.nii', ica['data'][1:])
    with pytest.raises(ValueError, match='but the mixing matrix has 18 rows'):
        _run_denoise(tmp_path / 'short', bold_file=short, **common)


def test_remove_and_add_volumes(tmp_path, monkeypatch):
    """Volumes are cut and restored along the time axis, which comes first in CIFTI."""
    from fmripost_aroma.workflows.aroma import _add_volumes, _remove_volumes

    data = np.arange(N_VOLUMES * 38, dtype='f4').reshape(N_VOLUMES, 38)
    cifti = _write_cifti(tmp_path / 'bold.dtseries.nii', data)
    monkeypatch.chdir(tmp_path)

    cut = nb.load(_remove_volumes(cifti, SKIP))
    np.testing.assert_array_equal(cut.get_fdata(), data[SKIP:])
    assert cut.header.get_axis(0).start == SKIP * TR
    assert cut.header.get_axis(1) == nb.load(cifti).header.get_axis(1)

    cut_file = tmp_path / 'denoised.dtseries.nii'
    series_image(cut, cut.get_fdata() + 1, first=SKIP).to_filename(cut_file)
    restored = nb.load(_add_volumes(cifti, str(cut_file), SKIP))
    np.testing.assert_array_equal(restored.get_fdata()[:SKIP], data[:SKIP])
    np.testing.assert_array_equal(restored.get_fdata()[SKIP:], data[SKIP:] + 1)
    assert restored.header.get_axis(0) == nb.load(cifti).header.get_axis(0)

    assert _remove_volumes(cifti, 0) == cifti


def test_series_image_needs_series(tmp_path):
    scalars = nb.cifti2.ScalarAxis(['a'])
    img = nb.Cifti2Image(np.zeros((1, 38)), header=(scalars, _brain_models(_volume_mask())))
    with pytest.raises(ValueError, match='not a series'):
        series_image(img, np.zeros((2, 38)))


def test_denoise_wf_for_cifti(tmp_path):
    """No mask is used, the output keeps its extension, and carpet plots are CIFTI-only."""
    from fmriprep.workflows.tests import mock_config

    from fmripost_aroma.workflows.aroma import init_denoise_wf

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.workflow.denoise_method = ['nonaggr', 'aggr']
        workflow = init_denoise_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': TR},
            entities={'space': 'fsLR', 'density': '91k'},
            cifti=True,
            name='denoise_fsLR_den_91k_wf',
        )

    inputnode = workflow.get_node('inputnode')
    for method in ('nonaggr', 'aggr'):
        connections = workflow._graph.get_edge_data(
            inputnode,
            workflow.get_node(f'denoise_{method}'),
        )['connect']
        assert ('bold_mask', 'mask_file') not in connections
        sink = workflow.get_node(f'ds_denoised_{method}')
        assert sink.inputs.compress == [None]
        assert (sink.inputs.space, sink.inputs.density) == ('fsLR', '91k')

        carpet = workflow.get_node(f'{method}_carpet_wf')
        assert carpet.inputs.inputnode.desc == f'{method}CiftiCarpetplot'

    carpet = workflow.get_node('preproc_carpet_wf')
    assert carpet.inputs.inputnode.desc == 'preprocCiftiCarpetplot'
    assert not [name for name in carpet.list_node_names() if 'parc' in name]
    conf_plot = carpet.get_node('conf_plot')
    assert isinstance(conf_plot.interface, CiftiSummary)
    connections = carpet._graph.get_edge_data(carpet.get_node('inputnode'), conf_plot)['connect']
    assert ('bold', 'in_cifti') in connections


def test_denoised_cifti_name(tmp_path, ica):
    from fmripost_aroma.interfaces.bids import DerivativesDataSink

    cifti = _write_cifti(tmp_path / 'denoised.dtseries.nii', ica['data'])
    result = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file='sub-01/func/sub-01_task-rest_bold.nii.gz',
        in_file=cifti,
        compress=None,
        datatype='func',
        desc='nonaggrDenoised',
        suffix='bold',
        dismiss_entities=['space', 'res', 'cohort'],
        space='fsLR',
        density='91k',
        meta_dict={'RepetitionTime': TR},
    ).run()
    out_file = Path(result.outputs.out_file)
    assert (
        out_file.name
        == 'sub-01_task-rest_space-fsLR_den-91k_desc-nonaggrDenoised_bold.dtseries.nii'
    )
    sidecar = out_file.with_name(out_file.name.replace('.dtseries.nii', '.json'))
    assert json.loads(sidecar.read_text())['RepetitionTime'] == TR


def test_cifti_provenance(tmp_path):
    from fmripost_aroma.utils.planning import DummyScans
    from fmripost_aroma.workflows.base import cifti_provenance

    cifti = tmp_path / 'sub-01_task-rest_space-fsLR_den-91k_bold.dtseries.nii'
    cifti.with_name(cifti.name.replace('.dtseries.nii', '.json')).write_text(
        json.dumps(
            {
                'RepetitionTime': TR,
                'SliceTimingCorrected': True,
                'StartTime': 0.9,
                'Density': '91k',
                'SpatialReference': {'CIFTI_STRUCTURE_CORTEX_LEFT': 'L.surf.gii'},
                'Sources': ['bids:raw:sub-01/func/sub-01_task-rest_bold.nii.gz'],
            },
        ),
    )
    sidecar, sources = cifti_provenance(
        str(cifti),
        metadata={'RepetitionTime': TR},
        dummy_scans=DummyScans(count=2, source='confounds'),
    )
    assert sidecar == {
        'RepetitionTime': TR,
        'SliceTimingCorrected': True,
        'StartTime': 0.9,
        'Density': '91k',
        'SpatialReference': {'CIFTI_STRUCTURE_CORTEX_LEFT': 'L.surf.gii'},
        'NonSteadyStateVolumes': 2,
        'NonSteadyStateVolumesSource': 'confounds',
    }
    assert sources == [str(cifti)]

    # Older fMRIPrep versions kept the .dtseries extension in the sidecar name
    sidecar_file = cifti.with_name(cifti.name.replace('.dtseries.nii', '.json'))
    sidecar_file.rename(cifti.with_name(cifti.name.replace('.nii', '.json')))
    assert (
        cifti_provenance(
            str(cifti),
            metadata={'RepetitionTime': TR},
            dummy_scans=DummyScans(count=2, source='confounds'),
        )[0]['StartTime']
        == 0.9
    )

    # Without fMRIPrep's sidecar, nothing is claimed about slice-timing correction
    cifti.with_name(cifti.name.replace('.nii', '.json')).unlink()
    sidecar, _ = cifti_provenance(
        str(cifti),
        metadata={'RepetitionTime': TR, 'SliceTiming': [0.0, 1.0]},
        dummy_scans=DummyScans(count=2, source='confounds'),
    )
    assert sidecar == {
        'RepetitionTime': TR,
        'NonSteadyStateVolumes': 2,
        'NonSteadyStateVolumesSource': 'confounds',
    }


def test_single_run_wf_denoises_cifti(tmp_path, monkeypatch):
    from fmripost_aroma.tests.test_workflows_confounds import build_single_run_wf

    cifti = _write_cifti(tmp_path / 'bold.dtseries.nii', np.zeros((6, 38), 'f4'))
    workflow, _, _ = build_single_run_wf(tmp_path, monkeypatch, cifti_output='91k', cifti=cifti)

    denoise_wf = workflow.get_node('denoise_fsLR_den_91k_wf')
    assert denoise_wf.get_node('inputnode').inputs.bold_file == cifti
    assert denoise_wf.get_node('inputnode').inputs.skip_vols == 2
    assert denoise_wf.get_node('source_uris').inputs.in1 == [cifti]
    connections = workflow._graph.get_edge_data(
        workflow.get_node('aroma_task_rest_wf'),
        denoise_wf,
    )['connect']
    assert ('outputnode.mixing', 'inputnode.mixing') in connections
    assert ('outputnode.aroma_features', 'inputnode.classifications') in connections
    assert workflow.get_node('denoise_fsLR_den_91k_wf.ds_denoised_nonaggr').inputs.density == (
        '91k'
    )
    assert 'CIFTI dense time series (91k grayordinates) was denoised' in workflow.visit_desc()


def test_single_run_wf_requires_cifti(tmp_path, monkeypatch):
    from fmripost_aroma.tests.test_workflows_confounds import build_single_run_wf

    with pytest.raises(ValueError, match='cannot generate CIFTI outputs'):
        build_single_run_wf(tmp_path, monkeypatch, cifti_output='170k')


@pytest.mark.parametrize(
    ('args', 'expected'),
    [([], False), (['--cifti-output'], '91k'), (['--cifti-output', '170k'], '170k')],
)
def test_cifti_output_option(tmp_path, args, expected):
    from fmripost_aroma.cli.parser import _build_parser

    opts = _build_parser().parse_args(
        [str(tmp_path), str(tmp_path / 'out'), 'participant', *args],
    )
    assert opts.cifti_output == expected


@pytest.mark.parametrize('n_vertices', [10, 1000])
def test_cifti_summary(tmp_path, monkeypatch, n_vertices):
    """The carpet plot of a dense time series needs no volume or segmentation.

    With many grayordinates, rows are decimated, and structures missing from the
    series (here, the cerebellum) must not break the layout.
    """
    brain_models = (
        nb.cifti2.BrainModelAxis.from_mask(np.ones(n_vertices, bool), name='cortex_left')
        + nb.cifti2.BrainModelAxis.from_mask(np.ones(n_vertices, bool), name='cortex_right')
        + nb.cifti2.BrainModelAxis.from_mask(
            _volume_mask(),
            affine=np.eye(4),
            name='thalamus_left',
        )
    )
    data = np.random.default_rng(0).standard_normal((N_VOLUMES - SKIP, len(brain_models)))
    series = nb.cifti2.SeriesAxis(start=0, step=TR, size=data.shape[0], unit='SECOND')
    img = nb.Cifti2Image(data.astype('f4'), header=(series, brain_models))
    img.nifti_header.set_intent('ConnDenseSeries')
    cifti = str(tmp_path / 'bold.dtseries.nii')
    img.to_filename(cifti)
    confounds = tmp_path / 'confounds.tsv'
    pd.DataFrame(
        {'framewise_displacement': np.linspace(0, 1, N_VOLUMES - SKIP), 'other': 1.0},
    ).to_csv(confounds, sep='	', index=False)
    monkeypatch.chdir(tmp_path)

    result = CiftiSummary(
        in_cifti=cifti,
        confounds_file=str(confounds),
        confounds_list=[('framewise_displacement', 'mm', 'FD')],
        tr=TR,
        drop_trs=1,
    ).run()
    out_file = Path(result.outputs.out_file)
    assert out_file.name == 'bold.dtseries_fmriplot.svg'
    assert out_file.read_text().lstrip().startswith('<?xml')
