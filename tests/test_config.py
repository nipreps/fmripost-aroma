"""Tests for the BIDS filters in :mod:`fmripost_aroma.config`."""

import json

import pytest
import toml
from bids.layout import Query

from fmripost_aroma import config


@pytest.fixture
def execution(tmp_path, monkeypatch):
    """Point ``config.execution`` at a minimal BIDS dataset, restoring it afterwards."""
    bids_dir = tmp_path / 'bids'
    bids_dir.mkdir()
    (bids_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'test', 'BIDSVersion': '1.9.0'}),
    )
    for attr, value in (
        ('bids_dir', bids_dir),
        ('work_dir', tmp_path / 'work'),
        ('bids_database_dir', None),
        ('derivatives', {}),
        ('debug', []),
        ('fs_license_file', None),
        ('_layout', None),
        ('layout', None),
        ('dataset_links', {}),
        ('bids_filters', None),
    ):
        # raising=False: init() creates dataset_links, so it may not exist yet
        monkeypatch.setattr(config.execution, attr, value, raising=False)

    return config.execution


def _filters():
    return {
        'run': 1,
        'task': 'rest',
        'acquisition': Query.NONE,
        'reconstruction': Query.ANY,
        'echo': [1, 2],
        'session': ['01', Query.NONE],
    }


def _check_filters(filters):
    assert filters == _filters()
    assert type(filters['run']) is int
    assert type(filters['echo'][0]) is int
    assert filters['acquisition'] is Query.NONE
    assert filters['reconstruction'] is Query.ANY
    assert filters['session'][1] is Query.NONE


def test_bids_filters_init(execution):
    """Integer and other non-string filter values survive ``execution.init()``."""
    execution.bids_filters = _filters()
    execution.init()
    _check_filters(execution.bids_filters)


def test_bids_filters_toml_round_trip(execution):
    """Filters written to ``config.toml`` are restored with their original types."""
    execution.bids_filters = _filters()
    text = toml.dumps({'execution': {'bids_filters': execution.bids_filters}})
    loaded = toml.loads(text)['execution']['bids_filters']
    assert loaded['acquisition'] == '<Query.NONE: 1>'

    execution.bids_filters = None
    execution.load({'bids_filters': loaded}, init=True)
    _check_filters(execution.bids_filters)


@pytest.mark.parametrize(
    'value',
    ['Query', 'Query.NONE', '<Query.NOT_A_MEMBER: 9>', '<Query.NONE: 1> ', True, None, 2.5],
)
def test_unserialize_query_passthrough(value):
    """Only the exact serialized form of a ``Query`` member is converted."""
    assert config._unserialize_query(value) == value
