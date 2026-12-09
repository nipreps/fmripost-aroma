"""Tests for the reproducibility of runs with a fixed random seed."""

import numpy as np
import pytest

from fmripost_aroma import config
from fmripost_aroma.utils.features import feature_time_series


SEED_ATTRS = ('_random_seed', '_melodic_seed', 'master', 'ants', 'numpy', 'melodic_seed')


@pytest.fixture
def seeds(monkeypatch):
    """Start ``config.seeds`` empty, restoring it (and ANTS_RANDOM_SEED) afterwards."""
    monkeypatch.delenv('ANTS_RANDOM_SEED', raising=False)
    for attr in SEED_ATTRS:
        monkeypatch.setattr(config.seeds, attr, None, raising=False)

    return config.seeds


def _reset(seeds):
    for attr in SEED_ATTRS:
        setattr(seeds, attr, None)


def _init_from_cli(seeds, random_seed=None, melodic_seed=None, saved=None):
    """Initialize the seeds as ``parse_args`` does.

    ``saved`` is the ``seeds`` section of a config file given with ``--config-file``,
    which is loaded before the command-line options.
    """
    _reset(seeds)
    if saved is not None:
        seeds.load(saved, init=False)

    seeds.load({'_random_seed': random_seed, '_melodic_seed': melodic_seed}, init=False)
    seeds.init()
    return seeds.get()


def test_melodic_seed_option_reaches_config(tmp_path):
    from fmripost_aroma.cli.parser import _build_parser

    opts = _build_parser().parse_args(
        [str(tmp_path), str(tmp_path / 'out'), 'participant', '--melodic-seed', '7'],
    )
    assert vars(opts)['_melodic_seed'] == 7
    assert hasattr(config.seeds, '_melodic_seed')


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


def test_config_file_seeds_with_new_random_seed(seeds):
    """A new --random-seed replaces the MELODIC seed a config file derived from another."""
    saved = _init_from_cli(seeds, random_seed=42)
    fresh = _init_from_cli(seeds, random_seed=43)

    reused = _init_from_cli(seeds, random_seed=43, saved=saved)
    assert reused == fresh
    assert reused['melodic_seed'] != saved['melodic_seed']


def test_config_file_seeds_kept_without_seed_options(seeds):
    """Without seed options, the seeds from a config file are used as they are."""
    saved = _init_from_cli(seeds, random_seed=42, melodic_seed=7)
    assert _init_from_cli(seeds, saved=saved) == saved


def test_melodic_seed_option_overrides_config_file(seeds):
    saved = _init_from_cli(seeds, random_seed=42)
    settings = _init_from_cli(seeds, melodic_seed=7, saved=saved)
    assert settings['melodic_seed'] == 7
    assert settings['master'] == 42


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
