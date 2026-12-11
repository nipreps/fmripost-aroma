"""Tests for fmripost_aroma.workflows.runs.

This file is the same in every fMRIPost pipeline.
"""

import logging

import pytest

from fmripost_aroma import config
from fmripost_aroma.workflows.runs import bold_filters, warn_or_raise


@pytest.fixture
def workflow_config(monkeypatch):
    monkeypatch.setattr(config.workflow, 'err_on_warn', False)
    monkeypatch.setattr(config.execution, 'bids_filters', None)
    monkeypatch.setattr(config.execution, 'task_id', None)
    config.loggers.init()
    return config


def test_warn_or_raise_warns(workflow_config, caplog):
    with caplog.at_level(logging.WARNING, logger='nipype.workflow'):
        warn_or_raise('Something looks off')

    assert 'Something looks off' in caplog.text


def test_warn_or_raise_raises(workflow_config, monkeypatch):
    monkeypatch.setattr(config.workflow, 'err_on_warn', True)
    with pytest.raises(RuntimeError, match='Something looks off.*--error-on-warnings'):
        warn_or_raise('Something looks off')


def test_bold_filters(workflow_config, monkeypatch):
    monkeypatch.setattr(config.execution, 'bids_filters', {'task': 'rest', 'run': 1})
    monkeypatch.setattr(config.execution, 'task_id', 'nback')
    assert bold_filters('01') == {'task': 'nback', 'run': 1, 'subject': '01'}
    assert config.execution.bids_filters == {'task': 'rest', 'run': 1}
