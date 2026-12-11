"""Tests for the ICA-AROMA classification features."""

import logging

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from fmripost_aroma.utils.features import feature_frequency, feature_spatial, feature_time_series
from fmripost_aroma.utils.utils import get_spectrum


def _melodic_ftmix(mixing):
    """Emulate FSL MELODIC's ``calc_FFT``, which writes ``melodic_FTmix``.

    Odd-length columns get one appended zero, and the 0 Hz row is dropped.
    """
    if mixing.shape[0] % 2:
        mixing = np.vstack((mixing, np.zeros((1, mixing.shape[1]))))

    return (np.abs(np.fft.rfft(mixing, axis=0)) ** 2)[1:, :]


def _reference_hfc(ft_mix, tr):
    """Original ICA-AROMA ``feature_frequency``, applied to ``melodic_FTmix``."""
    nyquist = 1 / tr / 2
    freqs = nyquist * np.arange(1, ft_mix.shape[0] + 1) / ft_mix.shape[0]
    included = freqs > 0.01
    ft_mix = ft_mix[included, :]
    freqs = freqs[included]
    freqs_norm = (freqs - 0.01) / (nyquist - 0.01)
    fcumsum_fract = np.cumsum(ft_mix, axis=0) / np.sum(ft_mix, axis=0)
    idx_cutoff = np.argmin(np.abs(fcumsum_fract - 0.5), axis=0)
    return freqs_norm[idx_cutoff]


@pytest.mark.parametrize('n_vols', [10, 9])
def test_get_spectrum_frequencies(n_vols):
    """Rows run from 0 Hz to Nyquist in steps of 1 / (N * TR), with N even."""
    data = np.random.default_rng(0).standard_normal((n_vols, 3))
    power, freqs = get_spectrum(data, 2.0)

    np.testing.assert_allclose(freqs, [0.0, 0.05, 0.1, 0.15, 0.2, 0.25])
    assert power.shape == (6, 3)


@pytest.mark.parametrize('n_vols', [100, 99])
def test_get_spectrum_sinusoid_peak(n_vols):
    """A sinusoid's power peaks at its own frequency."""
    tr = 2.0
    freq = 0.1  # Bin 20 of a 100-point spectrum
    time = np.arange(n_vols) * tr
    power, freqs = get_spectrum(np.cos(2 * np.pi * freq * time), tr)

    assert freqs[np.argmax(power[:, 0])] == pytest.approx(freq)


def test_feature_frequency_known_spectrum():
    """Equal power at 0.2 and 0.4 Hz puts the 50% point exactly at 0.2 Hz."""
    tr = 1.0
    freqs = np.fft.rfftfreq(20, tr)  # 0, 0.05, ..., 0.5
    power = np.zeros((freqs.size, 1))
    power[0] = 100  # 0 Hz power must be ignored
    power[np.isclose(freqs, 0.2)] = 1
    power[np.isclose(freqs, 0.4)] = 1

    hfc_df, metadata = feature_frequency(power, freqs, tr)

    assert hfc_df['HFC'].iloc[0] == pytest.approx((0.2 - 0.01) / (0.5 - 0.01))
    assert 'half of its total' in metadata['HFC']['Description']


def test_feature_frequency_two_tone_sinusoid():
    """End to end: equal 0.1 and 0.3 Hz tones put the 50% point at 0.1 Hz."""
    tr = 1.0
    time = np.arange(200) * tr
    data = np.cos(2 * np.pi * 0.1 * time) + np.cos(2 * np.pi * 0.3 * time)
    power, freqs = get_spectrum(data, tr)

    hfc_df, _ = feature_frequency(power, freqs, tr)

    assert hfc_df['HFC'].iloc[0] == pytest.approx((0.1 - 0.01) / (0.5 - 0.01))


@pytest.mark.parametrize('n_vols', [200, 201, 150, 151])
@pytest.mark.parametrize('tr', [0.72, 2.0])
def test_feature_frequency_matches_reference_aroma(n_vols, tr):
    """HFC equals original ICA-AROMA's value on MELODIC's ``melodic_FTmix``."""
    rng = np.random.default_rng(n_vols)
    # Random walk plus noise gives components with HFC spread across [0, 1]
    mixing = np.cumsum(rng.standard_normal((n_vols, 20)), axis=0) * rng.uniform(0, 1, 20)
    mixing += rng.standard_normal((n_vols, 20))
    mixing -= mixing.mean(axis=0)

    power, freqs = get_spectrum(mixing, tr)
    hfc_df, _ = feature_frequency(power, freqs, tr)

    expected = _reference_hfc(_melodic_ftmix(mixing), tr)
    np.testing.assert_allclose(hfc_df['HFC'].to_numpy(), expected)


@pytest.mark.parametrize(('n_vols', 'tr'), [(60, 5.0), (120, 2.5), (240, 2.5)])
def test_feature_frequency_matches_reference_aroma_at_f_hp_bin(n_vols, tr):
    """A bin at exactly 0.01 Hz is included or excluded just as in ICA-AROMA.

    With these settings ``rfftfreq`` gives exactly 0.01 for one bin, but ICA-AROMA's
    ``Nyquist * k / F`` rounds it to slightly above 0.01, so ICA-AROMA keeps it.
    """
    n_freqs = n_vols // 2
    ref_freqs = (1 / tr) / 2 * np.arange(1, n_freqs + 1) / n_freqs
    assert not np.array_equal(np.fft.rfftfreq(n_vols, tr)[1:] > 0.01, ref_freqs > 0.01)

    # All power in the 0.01 Hz bin and one higher bin, so including it moves HFC
    k_hp = int(round(0.01 * n_vols * tr))
    time = np.arange(n_vols)
    mixing = np.cos(2 * np.pi * k_hp * time / n_vols) + np.cos(2 * np.pi * 10 * time / n_vols)
    mixing = mixing[:, None]

    power, freqs = get_spectrum(mixing, tr)
    hfc_df, _ = feature_frequency(power, freqs, tr)

    expected = _reference_hfc(_melodic_ftmix(mixing), tr)
    np.testing.assert_allclose(hfc_df['HFC'].to_numpy(), expected)


def test_feature_frequency_shape_mismatch():
    """Frequencies must match the rows of the spectrum."""
    with pytest.raises(ValueError, match='does not match'):
        feature_frequency(np.ones((5, 2)), np.arange(4), 2.0)


def _motion_and_mixing(n_vols=60, n_components=3, seed=0):
    """Random motion parameters and a mixing matrix that partly follows them."""
    rng = np.random.default_rng(seed)
    motpars = np.cumsum(rng.standard_normal((n_vols, 6)), axis=0) * 0.01
    mixing = rng.standard_normal((n_vols, n_components))
    mixing[:, 0] += motpars[:, 3] * 50
    return motpars, mixing


def _reference_max_rp_corr(mixing, motpars, seed, n_splits=1000):
    """``max_RP_corr`` computed from only the RP-model columns that vary over each subset."""
    rp_der = np.vstack((np.zeros(6), np.diff(motpars, axis=0)))
    rp12 = np.hstack((motpars, rp_der))
    rp12_fw = np.vstack((np.zeros(12), rp12[:-1]))
    rp12_bw = np.vstack((rp12[1:], np.zeros(12)))
    rp_model = np.hstack((rp12, rp12_fw, rp12_bw))

    n_vols = mixing.shape[0]
    rng = np.random.default_rng(seed)
    max_corrs = []
    for _ in range(n_splits):
        rows = rng.choice(n_vols, size=int(round(0.9 * n_vols)), replace=False)
        corrs = []
        pairs = (
            (mixing[rows] ** 2, rp_model[rows] ** 2),
            (mixing[rows], rp_model[rows]),
        )
        for mix, model in pairs:
            model = model[:, np.ptp(model, axis=0) > 0]
            corrs.append(np.corrcoef(mix.T, model.T)[: mix.shape[1], mix.shape[1] :])

        max_corrs.append(np.abs(np.hstack(corrs)).max(axis=1))

    return np.mean(max_corrs, axis=0)


def test_feature_time_series_ignores_constant_regressor(caplog):
    """A rotation that is always zero is ignored instead of making max_RP_corr NaN."""
    motpars, mixing = _motion_and_mixing()
    motpars[:, 0] = 0

    ts_df, metadata = feature_time_series(mixing, motpars, random_state=42)

    max_rp_corr = ts_df['max_RP_corr'].to_numpy()
    assert np.all(np.isfinite(max_rp_corr))
    np.testing.assert_allclose(max_rp_corr, _reference_max_rp_corr(mixing, motpars, seed=42))
    assert 'undefined' not in caplog.text
    assert '36 regressors' in metadata['max_RP_corr']['Description']


def test_feature_time_series_matches_reference_without_constant_columns():
    """With no constant regressors, the result matches the plain reference computation."""
    motpars, mixing = _motion_and_mixing(seed=1)

    ts_df, _ = feature_time_series(mixing, motpars, random_state=7)

    np.testing.assert_allclose(
        ts_df['max_RP_corr'].to_numpy(),
        _reference_max_rp_corr(mixing, motpars, seed=7),
    )


def test_feature_time_series_warns_on_undefined_component(caplog):
    """A component with no defined correlation stays NaN, with a warning."""
    motpars, mixing = _motion_and_mixing()
    mixing[:, 1] = 0

    with caplog.at_level(logging.WARNING, logger='fmripost_aroma.utils.features'):
        ts_df, _ = feature_time_series(mixing, motpars, random_state=0)

    max_rp_corr = ts_df['max_RP_corr'].to_numpy()
    assert np.isnan(max_rp_corr[1])
    assert np.all(np.isfinite(max_rp_corr[[0, 2]]))
    assert 'component(s) 2' in caplog.text


def test_feature_time_series_raises_on_undefined_component():
    """With --error-on-warnings, an undefined component is an error."""
    motpars, mixing = _motion_and_mixing()
    mixing[:, 1] = 0

    with pytest.raises(RuntimeError, match=r'component\(s\) 2.*--error-on-warnings'):
        feature_time_series(mixing, motpars, random_state=0, err_on_warn=True)


def _component_maps_img(n_components, seed=0):
    """Small component maps on a coarse MNI-like grid."""
    rng = np.random.default_rng(seed)
    affine = np.diag([8.0, 8.0, 8.0, 1.0])
    affine[:3, 3] = [-90, -126, -72]
    shape = (23, 28, 23)
    if n_components is not None:
        shape += (n_components,)

    data = rng.standard_normal(shape).astype(np.float32)
    data[np.abs(data) < 1] = 0
    return nb.Nifti1Image(data, affine)


def test_feature_spatial_3d_map_is_one_component(tmp_path):
    """A 3D component map gives the same features as the same map stored as 4D."""
    img_3d = _component_maps_img(None)
    img_4d = nb.Nifti1Image(img_3d.get_fdata()[..., None], img_3d.affine)
    nb.save(img_3d, tmp_path / 'maps3d.nii.gz')
    nb.save(img_4d, tmp_path / 'maps4d.nii.gz')

    df_3d, _ = feature_spatial(str(tmp_path / 'maps3d.nii.gz'))
    df_4d, _ = feature_spatial(str(tmp_path / 'maps4d.nii.gz'))

    assert df_3d.shape == (1, 2)
    pd.testing.assert_frame_equal(df_3d, df_4d)
