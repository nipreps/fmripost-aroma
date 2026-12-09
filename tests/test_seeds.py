"""Tests for the reproducibility of runs with a fixed random seed."""

import numpy as np
import pytest

from fmripost_aroma import config
from fmripost_aroma.utils.features import feature_time_series


@pytest.fixture
def seeds(monkeypatch):
    """Start ``config.seeds`` empty, restoring it (and ANTS_RANDOM_SEED) afterwards."""
    monkeypatch.delenv('ANTS_RANDOM_SEED', raising=False)
    for attr in ('_random_seed', 'master', 'ants', 'numpy', 'melodic_seed'):
        monkeypatch.setattr(config.seeds, attr, None)

    return config.seeds


def _reset(seeds):
    for attr in ('_random_seed', 'master', 'ants', 'numpy', 'melodic_seed'):
        setattr(seeds, attr, None)


def _init_from_cli(seeds, random_seed=None, melodic_seed=None):
    """Initialize the seeds as ``config.from_dict`` does with parsed arguments."""
    _reset(seeds)
    seeds.load({'_random_seed': random_seed, 'melodic_seed': melodic_seed})
    return seeds.get()


def test_melodic_seed_derived_from_random_seed(seeds):
    """The same --random-seed gives the same MELODIC seed; another gives another."""
    first = _init_from_cli(seeds, random_seed=42)
    second = _init_from_cli(seeds, random_seed=42)
    other = _init_from_cli(seeds, random_seed=43)

    assert first == second
    assert first['master'] == 42
    assert isinstance(first['melodic_seed'], int)
    assert 1 <= first['melodic_seed'] <= 65536
    assert other['melodic_seed'] != first['melodic_seed']


def test_melodic_seed_option_overrides_random_seed(seeds):
    settings = _init_from_cli(seeds, random_seed=42, melodic_seed=7)
    assert settings['melodic_seed'] == 7
    assert settings['master'] == 42

    derived = _init_from_cli(seeds, random_seed=42)
    # The other seeds are the same whether or not --melodic-seed is given
    assert {k: v for k, v in settings.items() if k != 'melodic_seed'} == {
        k: v for k, v in derived.items() if k != 'melodic_seed'
    }


def test_melodic_seed_time_based_without_any_seed(seeds, monkeypatch):
    import time

    monkeypatch.setattr(time, 'time', lambda: 1234567890.5)
    settings = _init_from_cli(seeds)
    assert settings['melodic_seed'] == 1234567890
    assert settings['master'] is not None


def test_seeds_restored_from_config_file(seeds, tmp_path):
    """The seeds a run records in its config file are the ones a reload uses."""
    _init_from_cli(seeds, random_seed=42)
    saved = config.get()['seeds']

    _reset(seeds)
    seeds.load(saved)
    assert seeds.get() == saved


def test_melodic_node_uses_derived_seed(seeds, tmp_path):
    from fmriprep.workflows.tests import mock_config

    from fmripost_aroma.workflows.aroma import init_ica_aroma_wf

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.execution.work_dir = tmp_path / 'work'
        config.workflow.denoise_method = ['nonaggr']
        config.workflow.melodic_dim = -200
        config.workflow.err_on_warn = False
        settings = _init_from_cli(seeds, random_seed=42)
        workflow = init_ica_aroma_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': 2.0},
            mem_gb={'resampled': 1},
        )

    melodic = workflow.get_node('melodic')
    assert melodic.inputs.args == f'--seed={settings["melodic_seed"]}'
    ica_aroma = workflow.get_node('ica_aroma')
    assert ica_aroma.inputs.seed == settings['numpy']


def _fake_inputs():
    rng = np.random.default_rng(0)
    mixing = rng.standard_normal((100, 5))
    motpars = rng.standard_normal((100, 6))
    return mixing, motpars


def test_feature_time_series_seeded():
    """The same seed gives identical max_RP_corr, whatever NumPy's global state."""
    mixing, motpars = _fake_inputs()

    np.random.seed(1)
    first, _ = feature_time_series(mixing, motpars, random_state=42)
    np.random.seed(2)
    second, _ = feature_time_series(mixing, motpars, random_state=42)
    from_generator, _ = feature_time_series(
        mixing,
        motpars,
        random_state=np.random.default_rng(42),
    )
    other, _ = feature_time_series(mixing, motpars, random_state=43)

    np.testing.assert_array_equal(first['max_RP_corr'], second['max_RP_corr'])
    np.testing.assert_array_equal(first['max_RP_corr'], from_generator['max_RP_corr'])
    assert not np.array_equal(first['max_RP_corr'], other['max_RP_corr'])
