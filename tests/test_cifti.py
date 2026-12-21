"""Tests for denoising CIFTI dense time series and GIFTI (surface) time series."""

import json
import os
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from fmripost.workflows.runs import estimate_datasink_mem_gb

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
        standardize=None,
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


def test_add_volumes_masks_nifti(tmp_path, ica, monkeypatch):
    """The restored volumes are masked like the denoised ones, and are not changed inside."""
    from fmripost_aroma.workflows.aroma import _add_volumes, _remove_volumes

    monkeypatch.chdir(tmp_path)
    bold, mask_file, mask = _nifti_of(ica['data'], tmp_path)
    # Signal outside of the mask, as in a resampled series
    bold_img = nb.load(bold)
    data = bold_img.get_fdata(dtype='float32') + 100
    full_file = tmp_path / 'full.nii.gz'
    nb.Nifti1Image(data, bold_img.affine).to_filename(full_file)
    assert not mask.all()

    cut_file = _remove_volumes(str(full_file), SKIP)
    restored = nb.load(_add_volumes(str(full_file), cut_file, SKIP, mask_file)).get_fdata()
    assert restored.shape == data.shape
    np.testing.assert_array_equal(restored[~mask], 0)
    np.testing.assert_array_equal(restored[mask], data[mask])

    # Without a mask, the series is only put back together
    restored = nb.load(_add_volumes(str(full_file), cut_file, SKIP)).get_fdata()
    np.testing.assert_array_equal(restored, data)


@pytest.mark.parametrize('kind', ['volume', 'surface', 'cifti'])
def test_denoise_wf_masks_restored_volumes(kind):
    """The brain mask reaches the step that restores volumes, for volumes only."""
    from fmripost_aroma import config
    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.aroma import init_denoise_wf

    with mock_config():
        config.workflow.denoise_method = ['nonaggr']
        workflow = init_denoise_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': 2.0},
            carpetplots=False,
            kind=kind,
        )

    inputnode = workflow.get_node('inputnode')
    add = workflow.get_node('add_non_steady_state_nonaggr')
    connections = workflow._graph.get_edge_data(inputnode, add)['connect']
    assert (('bold_mask', 'mask_file') in connections) == (kind == 'volume')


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
    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.aroma import init_denoise_wf

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.workflow.denoise_method = ['nonaggr', 'aggr']
        workflow = init_denoise_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': TR},
            entities={'space': 'fsLR', 'den': '91k'},
            kind='cifti',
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
    from fmripost.utils.planning import DummyScans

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
    from tests.test_workflows_confounds import build_single_run_wf

    cifti = _write_cifti(tmp_path / 'bold.dtseries.nii', np.zeros((6, 38), 'f4'))
    workflow, _, _ = build_single_run_wf(tmp_path, monkeypatch, cifti_output='91k', cifti=cifti)

    # fMRIPrep's dense time series is collected into its buffer, and denoised from it
    buffer = workflow.get_node('buffer_fsLR_den_91k')
    assert buffer.inputs.bold_cifti == cifti
    denoise_wf = workflow.get_node('denoise_fsLR_den_91k_wf')
    connections = workflow._graph.get_edge_data(buffer, denoise_wf)['connect']
    assert connections == [('bold_cifti', 'inputnode.bold_file')]
    assert denoise_wf.get_node('inputnode').inputs.skip_vols == 2
    assert denoise_wf.get_node('source_uris').inputs.in1 == [cifti]
    # Its metadata is fMRIPrep's sidecar, read while building the workflow
    assert denoise_wf.get_node('merge_metadata') is None
    connections = workflow._graph.get_edge_data(
        workflow.get_node('aroma_task_rest_wf'),
        denoise_wf,
    )['connect']
    assert ('outputnode.mixing', 'inputnode.mixing') in connections
    assert ('outputnode.aroma_features', 'inputnode.classifications') in connections
    assert workflow.get_node('denoise_fsLR_den_91k_wf.ds_denoised_nonaggr').inputs.density == (
        '91k'
    )
    assert workflow.get_node('denoise_fsLR_den_91k_wf.nonaggr_carpet_wf') is not None
    assert 'every grayordinate for the CIFTI dense time series' in workflow.visit_desc()


def test_single_run_wf_requires_cifti(tmp_path, monkeypatch):
    """Without fMRIPrep's dense time series or the surfaces to generate it, planning fails."""
    from tests.test_workflows_confounds import build_single_run_wf

    with pytest.raises(
        ValueError, match=r'Cannot generate these output spaces(.|\n)*fsLR:den-170k'
    ):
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


def _write_gifti(path, data):
    """A GIFTI time series of the left hemisphere, one data array per volume."""
    darrays = [
        nb.gifti.GiftiDataArray(
            row.astype('f4'),
            intent='NIFTI_INTENT_TIME_SERIES',
            datatype='NIFTI_TYPE_FLOAT32',
            meta=nb.gifti.GiftiMetaData({'volume': str(volume)}),
        )
        for volume, row in enumerate(data)
    ]
    meta = nb.gifti.GiftiMetaData({'AnatomicalStructurePrimary': 'CortexLeft'})
    img = nb.GiftiImage(meta=meta, darrays=darrays)
    img.to_filename(path)
    return str(path)


@pytest.mark.parametrize('method', ['nonaggr', 'aggr', 'orthaggr'])
def test_gifti_denoised_as_nifti(tmp_path, ica, method):
    """Each vertex is denoised as the same time series in a NIfTI series is."""
    gifti = _write_gifti(tmp_path / 'bold.func.gii', ica['data'])
    bold, mask_file, mask = _nifti_of(ica['data'], tmp_path)
    common = {'method': method, 'mixing': ica['mixing'], 'metrics': ica['metrics']}

    gifti_out = _run_denoise(tmp_path / 'gifti', bold_file=gifti, **common)
    nifti_out = _run_denoise(tmp_path / 'nifti', bold_file=bold, mask_file=mask_file, **common)

    assert gifti_out.endswith('.func.gii')
    denoised = nb.load(gifti_out)
    assert len(denoised.darrays) == ica['data'].shape[0]
    assert denoised.meta['AnatomicalStructurePrimary'] == 'CortexLeft'
    assert {darray.intent for darray in denoised.darrays} == {
        nb.nifti1.intent_codes['NIFTI_INTENT_TIME_SERIES'],
    }
    expected = nb.load(nifti_out).get_fdata()[mask].T
    np.testing.assert_allclose(
        np.vstack([darray.data for darray in denoised.darrays]),
        expected,
        rtol=1e-5,
        atol=1e-4,
    )
    # The rejected components were removed
    assert not np.allclose(denoised.darrays[0].data, ica['data'][0])


def test_remove_and_add_volumes_gifti(tmp_path, monkeypatch):
    """Volumes are cut and restored as data arrays, which keep their metadata."""
    from fmripost_aroma.utils.gifti import series_image
    from fmripost_aroma.workflows.aroma import _add_volumes, _remove_volumes

    data = np.arange(N_VOLUMES * 7, dtype='f4').reshape(N_VOLUMES, 7)
    gifti = _write_gifti(tmp_path / 'bold.func.gii', data)
    monkeypatch.chdir(tmp_path)

    cut_file = _remove_volumes(gifti, SKIP)
    assert cut_file.endswith('.func.gii')
    cut = nb.load(cut_file)
    np.testing.assert_array_equal(np.vstack([d.data for d in cut.darrays]), data[SKIP:])
    assert cut.darrays[0].meta['volume'] == str(SKIP)

    denoised = tmp_path / 'denoised.func.gii'
    series_image(cut, data[SKIP:] + 1).to_filename(denoised)
    restored = nb.load(_add_volumes(gifti, str(denoised), SKIP))
    restored_data = np.vstack([d.data for d in restored.darrays])
    np.testing.assert_array_equal(restored_data[:SKIP], data[:SKIP])
    np.testing.assert_array_equal(restored_data[SKIP:], data[SKIP:] + 1)
    assert [d.meta['volume'] for d in restored.darrays] == [str(i) for i in range(N_VOLUMES)]

    assert _remove_volumes(gifti, 0) == gifti


def test_gifti_series_image_checks_length():
    from fmripost_aroma.utils.gifti import _example, series_image

    with pytest.raises(ValueError, match='do not fit'):
        series_image(_example(n_volumes=2), np.zeros((2, 3)), first=1)


def test_denoise_wf_for_surfaces(tmp_path):
    """Each hemisphere is denoised and written on its own, without a mask or carpet plots."""
    from nipype.pipeline import engine as pe

    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.aroma import init_denoise_wf

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.workflow.denoise_method = ['nonaggr', 'aggr']
        workflow = init_denoise_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': TR},
            entities={'space': 'fsaverage', 'den': '10k'},
            kind='surface',
            sidecar={'RepetitionTime': TR},
            name='denoise_fsaverage_den_10k_wf',
        )

    inputnode = workflow.get_node('inputnode')
    assert isinstance(workflow.get_node('rm_nonsteady'), pe.MapNode)
    for method in ('nonaggr', 'aggr'):
        denoise = workflow.get_node(f'denoise_{method}')
        assert isinstance(denoise, pe.MapNode)
        assert denoise.iterfield == ['bold_file']
        connections = workflow._graph.get_edge_data(inputnode, denoise)['connect']
        assert ('bold_mask', 'mask_file') not in connections
        add = workflow.get_node(f'add_non_steady_state_{method}')
        assert add.iterfield == ['bold_file', 'bold_cut_file']

        sink = workflow.get_node(f'ds_denoised_{method}')
        assert isinstance(sink, pe.MapNode)
        assert sink.iterfield == ['in_file', 'hemi']
        assert sink.inputs.hemi == ['L', 'R']
        assert sink.inputs.meta_dict == {'RepetitionTime': TR}
        assert (sink.inputs.space, sink.inputs.density) == ('fsaverage', '10k')

    assert not [name for name in workflow.list_node_names() if 'carpet' in name]


def test_denoise_wf_rejects_unknown_kind():
    from fmripost_aroma.workflows.aroma import init_denoise_wf

    with pytest.raises(ValueError, match='Unknown kind'):
        init_denoise_wf('sub-01_task-rest_bold.nii.gz', {}, kind='mesh')


def test_denoise_wf_merges_generated_cifti_metadata(tmp_path):
    """A generated CIFTI file's description of its grayordinates joins the sidecar."""
    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.aroma import _merge_metadata, init_denoise_wf

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.workflow.denoise_method = ['nonaggr']
        workflow = init_denoise_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': TR},
            entities={'space': 'fsLR', 'den': '91k'},
            kind='cifti',
            sidecar={'RepetitionTime': TR, 'NonSteadyStateVolumes': 2},
            metadata_file=True,
            name='denoise_fsLR_den_91k_wf',
        )

    merge = workflow.get_node('merge_metadata')
    sink = workflow.get_node('ds_denoised_nonaggr')
    assert workflow._graph.get_edge_data(merge, sink)['connect'] == [('meta_dict', 'meta_dict')]
    assert workflow._graph.get_edge_data(workflow.get_node('inputnode'), merge)['connect'] == [
        ('metadata_file', 'metadata_file'),
    ]

    metadata_file = tmp_path / 'cifti.json'
    metadata_file.write_text(json.dumps({'Density': '91k', 'RepetitionTime': 99}))
    assert _merge_metadata(str(metadata_file), merge.inputs.sidecar) == {
        'Density': '91k',
        'RepetitionTime': TR,
        'NonSteadyStateVolumes': 2,
    }


def test_denoised_gifti_name(tmp_path):
    from fmripost_aroma.interfaces.bids import DerivativesDataSink

    gifti = _write_gifti(tmp_path / 'denoised.func.gii', np.zeros((3, 5)))
    result = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file='sub-01/func/sub-01_task-rest_bold.nii.gz',
        in_file=gifti,
        compress=None,
        datatype='func',
        desc='nonaggrDenoised',
        suffix='bold',
        dismiss_entities=['space', 'res', 'cohort', 'den'],
        hemi='L',
        space='fsaverage',
        den='10k',
        meta_dict={'RepetitionTime': TR},
    ).run()
    out_file = Path(result.outputs.out_file)
    assert out_file.name == (
        'sub-01_task-rest_hemi-L_space-fsaverage_den-10k_desc-nonaggrDenoised_bold.func.gii'
    )
    sidecar = out_file.with_name(out_file.name.replace('.func.gii', '.json'))
    assert json.loads(sidecar.read_text())['RepetitionTime'] == TR


def test_collected_surface_provenance(tmp_path):
    """A collected surface keeps the timing of fMRIPrep's sidecar of the left hemisphere."""
    from fmripost.utils.collect import RunInputs
    from fmripost.utils.planning import DummyScans, SpacePlan

    from fmripost_aroma.workflows.base import denoised_provenance

    bold = {
        hemi: str(tmp_path / f'sub-01_task-rest_hemi-{hemi}_space-fsnative_bold.func.gii')
        for hemi in ('L', 'R')
    }
    (tmp_path / 'sub-01_task-rest_hemi-L_space-fsnative_bold.json').write_text(
        json.dumps({'RepetitionTime': TR, 'SliceTimingCorrected': True, 'StartTime': 0.9}),
    )
    space_plan = SpacePlan('fsnative', {}, 'collect', 'surface', bold=bold)
    sidecar, sources = denoised_provenance(
        space_plan,
        bold_file=str(tmp_path / 'sub-01_task-rest_bold.nii.gz'),
        metadata={'RepetitionTime': TR},
        run_inputs=RunInputs(
            bold_file=str(tmp_path / 'sub-01_task-rest_bold.nii.gz'),
            entities={'subject': '01', 'task': 'rest'},
        ),
        generation=None,
        dummy_scans=DummyScans(count=2, source='confounds'),
    )
    assert sidecar['StartTime'] == 0.9
    assert sidecar['SliceTimingCorrected'] is True
    assert sidecar['NonSteadyStateVolumes'] == 2
    assert sources == [bold['L'], bold['R']]


def test_generated_surface_provenance_needs_plan():
    from fmripost.utils.collect import RunInputs
    from fmripost.utils.planning import DummyScans, SpacePlan

    from fmripost_aroma.workflows.base import denoised_provenance

    with pytest.raises(ValueError, match='needs the run plan'):
        denoised_provenance(
            SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('T1w',)),
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={},
            run_inputs=RunInputs(
                bold_file='sub-01_task-rest_bold.nii.gz',
                entities={'subject': '01', 'task': 'rest'},
            ),
            generation=None,
            dummy_scans=DummyScans(count=0, source='confounds'),
        )


@pytest.fixture
def surface_plans(monkeypatch, tmp_path):
    """Plan fsnative and CIFTI (fsLR, 91k) output spaces, with fake surface workflows.

    The mock run has no surfaces, so ``plan_run`` adds the generated surface plans to
    its plan: fsnative, an internal fsLR den-32k surface, and the CIFTI file made from
    it and MNI152NLin6Asym. The surface and CIFTI workflows are stand-ins that record
    their arguments.
    """
    from fmripost.utils import planning
    from fmripost.utils.planning import RunPlan, SpacePlan
    from fmripost.workflows import surfaces
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    calls = {'surface': [], 'cifti': []}
    plan_run = planning.plan_run
    # The planner only generates surfaces with the subject's own
    midthickness = {}
    for hemi in 'LR':
        midthickness[hemi] = str(tmp_path / f'hemi-{hemi}_midthickness.surf.gii')
        coordinates = nb.gifti.GiftiDataArray(np.zeros((12, 3), dtype='float32'))
        nb.GiftiImage(darrays=[coordinates]).to_filename(midthickness[hemi])

    def _plan_run(run_inputs, spaces, **kwargs):
        run_inputs.surfaces['midthickness'] = midthickness
        # The real planner sees the volumes only
        volumes = [(space, spec) for space, spec in spaces if space != 'fsnative']
        run_plan = plan_run(run_inputs, volumes, **{**kwargs, 'cifti_density': None})
        spaces = list(run_plan.spaces)
        [anat] = [space_plan for space_plan in spaces if space_plan.kind == 'anat']
        mni6 = run_plan.processing
        fsnative = SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=(anat.key,))
        fslr = SpacePlan(
            'fsLR',
            {'den': '32k'},
            'generate',
            'surface',
            internal=True,
            depends_on=(anat.key,),
        )
        cifti = SpacePlan(
            'fsLR',
            {'den': '91k'},
            'generate',
            'cifti',
            depends_on=(fslr.key, mni6.key),
            template_files={
                'dparc': {'L': 'L.dlabel.nii', 'R': 'R.dlabel.nii'},
                'dseg': 'dseg.nii.gz',
            },
        )
        return RunPlan(
            spaces=(*spaces, fsnative, fslr, cifti),
            processing_key=run_plan.processing_key,
        )

    def _fake_wf(kind, fields):
        def _init(**kwargs):
            calls[kind].append(kwargs)
            workflow = Workflow(name=f'fake_{kind}_{len(calls[kind])}_wf')
            inputnode = pe.Node(
                niu.IdentityInterface(fields=['bold_anat', 'bold_std']),
                name='inputnode',
            )
            outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')
            workflow.connect([(inputnode, outputnode, [('bold_anat', fields[0])])])
            return workflow

        return _init

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    monkeypatch.setattr(surfaces, 'init_bold_surface_wf', _fake_wf('surface', ['bold_gifti']))
    monkeypatch.setattr(
        surfaces,
        'init_bold_cifti_wf',
        _fake_wf('cifti', ['bold_cifti', 'cifti_metadata']),
    )
    return calls


def test_single_run_wf_denoises_surfaces(tmp_path, monkeypatch, surface_plans):
    """Generated surfaces and CIFTI files are denoised from their buffers.

    The fsLR surface that only the CIFTI file needs is not denoised. A generated
    surface has the timing of the anatomical series it is sampled from, and a generated
    CIFTI file adds the description of its grayordinates.
    """
    from tests.test_workflows_confounds import build_single_run_wf

    workflow, series, _ = build_single_run_wf(
        tmp_path,
        monkeypatch,
        cifti_output='91k',
        output_spaces=(('MNI152NLin6Asym', {'res': '2'}), ('T1w', {}), ('fsnative', {})),
    )
    assert len(surface_plans['surface']) == 1
    assert len(surface_plans['cifti']) == 1
    names = workflow.list_node_names()
    assert not [name for name in names if name.startswith('denoise_fsLR_den_32k_wf')]

    fsnative_wf = workflow.get_node('denoise_fsnative_wf')
    connections = workflow._graph.get_edge_data(
        workflow.get_node('buffer_fsnative'),
        fsnative_wf,
    )['connect']
    assert connections == [('bold_gifti', 'inputnode.bold_file')]
    sink = fsnative_wf.get_node('ds_denoised_nonaggr')
    assert sink.inputs.hemi == ['L', 'R']
    # Each hemisphere's series is read to write it, and a CIFTI file is only copied
    assert sink.mem_gb > estimate_datasink_mem_gb()
    assert sink.inputs.space == 'fsnative'
    assert sink.inputs.meta_dict['RepetitionTime'] == 2.0
    assert sink.inputs.meta_dict['NonSteadyStateVolumes'] == 2
    # Sampled from fMRIPrep's T1w series
    assert set(series['t1w'].values()) <= set(fsnative_wf.get_node('source_uris').inputs.in1)
    assert fsnative_wf.get_node('merge_metadata') is None
    assert not [name for name in fsnative_wf.list_node_names() if 'carpet' in name]

    cifti_wf = workflow.get_node('denoise_fsLR_den_91k_wf')
    connections = workflow._graph.get_edge_data(
        workflow.get_node('buffer_fsLR_den_91k'),
        cifti_wf,
    )['connect']
    assert connections == [
        ('bold_cifti', 'inputnode.bold_file'),
        ('cifti_metadata', 'inputnode.metadata_file'),
    ]
    merge = cifti_wf.get_node('merge_metadata')
    assert merge.inputs.sidecar['NonSteadyStateVolumes'] == 2
    sources = cifti_wf.get_node('source_uris').inputs.in1
    assert set(series['mni6'].values()) <= set(sources)
    assert {'L.dlabel.nii', 'R.dlabel.nii', 'dseg.nii.gz'} <= set(sources)
    assert cifti_wf.get_node('nonaggr_carpet_wf') is not None

    desc = workflow.visit_desc()
    assert 'fsnative' in desc
    assert 'at every vertex for surfaces' in desc


@pytest.mark.parametrize('ignore', [[], ['goodvoxels']])
def test_ignore_goodvoxels(tmp_path, monkeypatch, ignore):
    """--ignore goodvoxels reaches the plan, and can't change the CIFTI file fMRIPrep wrote."""
    from fmripost.utils import planning

    from tests.test_workflows_confounds import build_single_run_wf

    plan_run = planning.plan_run
    ignored = []
    warnings = []

    def _plan_run(*args, **kwargs):
        ignored.append(kwargs['ignore_goodvoxels'])
        return plan_run(*args, **kwargs)

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    monkeypatch.setattr(config.loggers.workflow, 'warning', lambda msg, *_: warnings.append(msg))
    cifti = _write_cifti(tmp_path / 'bold.dtseries.nii', np.zeros((6, 38), 'f4'))
    build_single_run_wf(tmp_path, monkeypatch, cifti_output='91k', ignore=ignore, cifti=cifti)
    assert ignored == [bool(ignore)]
    found = [msg for msg in warnings if '--ignore goodvoxels has no effect' in msg]
    assert len(found) == len(ignore)
    assert all('fsLR:den-91k' in msg for msg in found)
