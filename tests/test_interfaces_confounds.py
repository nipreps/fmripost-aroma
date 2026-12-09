"""Tests for the confounds interfaces with all-noise or all-signal classifications."""

import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fmripost_aroma import config
from fmripost_aroma.interfaces.confounds import ICAConfounds, ICADenoise

N_VOLUMES = 30
N_COMPONENTS = 4
SKIP = 3


@pytest.fixture
def mixing_file(tmp_path):
    """A MELODIC mixing matrix of the steady-state volumes (no header row)."""
    rng = np.random.default_rng(0)
    mixing = rng.standard_normal((N_VOLUMES - SKIP, N_COMPONENTS))
    path = tmp_path / 'melodic_mix'
    np.savetxt(path, mixing, delimiter='\t')
    return path


def _features_file(path, classifications):
    path = path / 'aroma_features.tsv'
    pd.DataFrame({'classification': classifications}).to_csv(path, sep='\t', index=False)
    return path


def _run_confounds(cwd, monkeypatch, mixing, features, **inputs):
    cwd.mkdir(exist_ok=True)
    monkeypatch.chdir(cwd)
    return ICAConfounds(
        mixing=str(mixing),
        aroma_features=str(features),
        skip_vols=SKIP,
        **inputs,
    ).run()


@pytest.fixture
def warnings(monkeypatch):
    """Record the warnings the interface logger emits."""
    messages = []
    monkeypatch.setattr(
        config.loggers.interface,
        'warning',
        lambda msg, *args, **kwargs: messages.append(msg % args if args else msg),
    )
    return messages


def test_all_noise_writes_confounds(tmp_path, monkeypatch, mixing_file, warnings):
    """With every component noise, the orthogonalized columns are the z-scored components."""
    features = _features_file(tmp_path, ['rejected'] * N_COMPONENTS)
    outputs = _run_confounds(tmp_path / 'work', monkeypatch, mixing_file, features).outputs

    mixing = np.loadtxt(mixing_file, ndmin=2)
    padded = np.loadtxt(outputs.mixing, ndmin=2)
    assert padded.shape == (N_VOLUMES, N_COMPONENTS)
    assert np.all(padded[:SKIP] == 0)
    np.testing.assert_allclose(padded[SKIP:], mixing)

    confounds = pd.read_table(outputs.aroma_confounds)
    numbers = [f'{i:02d}' for i in range(1, N_COMPONENTS + 1)]
    assert list(confounds.columns) == (
        [f'aroma_motion_{n}' for n in numbers] + [f'aroma_orth_motion_{n}' for n in numbers]
    )
    assert confounds.shape == (N_VOLUMES, 2 * N_COMPONENTS)
    assert np.all(confounds.iloc[:SKIP].to_numpy() == 0)
    motion = confounds.filter(regex='^aroma_motion_').to_numpy()
    orth = confounds.filter(regex='^aroma_orth_motion_').to_numpy()
    np.testing.assert_allclose(motion[SKIP:], mixing)
    np.testing.assert_allclose(orth[SKIP:], stats.zscore(mixing, axis=0))

    assert len(warnings) == 1
    assert f'all {N_COMPONENTS} components as noise' in warnings[0]


def test_all_signal_writes_confounds(tmp_path, monkeypatch, mixing_file, warnings):
    """With every component signal, the confounds are a placeholder intercept.

    As in every other case, the non-steady-state volumes get rows of zeros.
    """
    features = _features_file(tmp_path, ['accepted'] * N_COMPONENTS)
    outputs = _run_confounds(tmp_path / 'work', monkeypatch, mixing_file, features).outputs

    padded = np.loadtxt(outputs.mixing, ndmin=2)
    assert padded.shape == (N_VOLUMES, N_COMPONENTS)
    assert np.all(padded[:SKIP] == 0)

    confounds = pd.read_table(outputs.aroma_confounds)
    assert list(confounds.columns) == ['intercept']
    assert confounds.shape == (N_VOLUMES, 1)
    assert np.all(confounds['intercept'][:SKIP] == 0)
    assert np.all(confounds['intercept'][SKIP:] == 1)

    assert len(warnings) == 1
    assert f'all {N_COMPONENTS} components as signal' in warnings[0]


@pytest.mark.parametrize(
    ('classification', 'kind'),
    [('rejected', 'noise'), ('accepted', 'signal')],
)
def test_degenerate_classification_raises_on_request(
    tmp_path,
    monkeypatch,
    mixing_file,
    classification,
    kind,
):
    """``err_on_aroma_warn`` turns the warning into an error."""
    features = _features_file(tmp_path, [classification] * N_COMPONENTS)
    with pytest.raises(RuntimeError, match=f'all {N_COMPONENTS} components as {kind}'):
        _run_confounds(
            tmp_path / 'work',
            monkeypatch,
            mixing_file,
            features,
            err_on_aroma_warn=True,
        )


def test_mixed_classification_does_not_raise(tmp_path, monkeypatch, mixing_file, warnings):
    """A sensible classification neither warns nor raises, even with ``err_on_aroma_warn``."""
    features = _features_file(tmp_path, ['accepted', 'rejected', 'accepted', 'rejected'])
    outputs = _run_confounds(
        tmp_path / 'work',
        monkeypatch,
        mixing_file,
        features,
        err_on_aroma_warn=True,
    ).outputs
    assert warnings == []

    confounds = pd.read_table(outputs.aroma_confounds)
    assert list(confounds.columns) == [
        'aroma_motion_02',
        'aroma_motion_04',
        'aroma_orth_motion_02',
        'aroma_orth_motion_04',
    ]
    assert confounds.shape == (N_VOLUMES, 4)
    assert np.all(confounds.iloc[:SKIP].to_numpy() == 0)

    # The orthogonalized columns are orthogonal to the signal components
    signal = stats.zscore(np.loadtxt(mixing_file, ndmin=2)[:, [0, 2]], axis=0)
    orth = confounds.filter(regex='^aroma_orth_motion_').to_numpy()[SKIP:]
    np.testing.assert_allclose(signal.T @ orth, 0, atol=1e-10)


def _denoise_inputs(path, mixing_file, classification):
    """A NIfTI series built from the components, its mask, and the metrics file."""
    rng = np.random.default_rng(1)
    mixing = np.loadtxt(mixing_file, ndmin=2)
    n_voxels = 12
    data = (
        mixing @ rng.standard_normal((N_COMPONENTS, n_voxels))
        + 0.1 * rng.standard_normal((N_VOLUMES - SKIP, n_voxels))
        + 100
    )
    # The series has its non-steady-state volumes removed already; the mixing matrix has
    # zero rows for them
    mask = np.zeros((4, 3, 1), bool)
    mask.reshape(-1)[:n_voxels] = True
    volume = np.zeros((*mask.shape, N_VOLUMES - SKIP), 'f4')
    volume[mask] = data.T
    bold = path / 'bold.nii.gz'
    nb.Nifti1Image(volume, np.eye(4)).to_filename(bold)
    mask_file = path / 'mask.nii.gz'
    nb.Nifti1Image(mask.astype('u1'), np.eye(4)).to_filename(mask_file)

    padded = path / 'mixing.tsv'
    np.savetxt(padded, np.vstack([np.zeros((SKIP, N_COMPONENTS)), mixing]), delimiter='\t')
    metrics = _features_file(path, [classification] * N_COMPONENTS)
    return {
        'bold_file': str(bold),
        'mask_file': str(mask_file),
        'mixing': str(padded),
        'metrics': str(metrics),
    }


@pytest.mark.parametrize('method', ['aggr', 'nonaggr', 'orthaggr'])
def test_denoise_all_noise(tmp_path, monkeypatch, mixing_file, method):
    """With every component noise, all three methods remove all of them."""
    inputs = _denoise_inputs(tmp_path, mixing_file, 'rejected')
    monkeypatch.chdir(tmp_path)
    out_file = ICADenoise(method=method, skip_vols=SKIP, **inputs).run().outputs.denoised_file

    mask = nb.load(inputs['mask_file']).get_fdata().astype(bool)
    denoised = nb.load(out_file).get_fdata()[mask].T
    assert denoised.shape == (N_VOLUMES - SKIP, 12)
    assert np.all(np.isfinite(denoised))

    # What is left is orthogonal to every component
    mixing = stats.zscore(np.loadtxt(mixing_file, ndmin=2), axis=0)
    residual = denoised - denoised.mean(axis=0)
    np.testing.assert_allclose(mixing.T @ residual, 0, atol=1e-2)


@pytest.mark.parametrize('method', ['aggr', 'nonaggr', 'orthaggr'])
def test_denoise_all_signal(tmp_path, mixing_file, method):
    """With every component signal, the series is returned as it is."""
    inputs = _denoise_inputs(tmp_path, mixing_file, 'accepted')
    out_file = ICADenoise(method=method, skip_vols=SKIP, **inputs).run().outputs.denoised_file
    assert out_file == inputs['bold_file']
