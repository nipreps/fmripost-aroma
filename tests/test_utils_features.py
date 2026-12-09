"""Tests for the high-frequency content (HFC) feature and its power spectrum."""

import numpy as np
import pytest

from fmripost_aroma.utils.features import feature_frequency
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
