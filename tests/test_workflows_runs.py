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
    monkeypatch.setattr(config.execution, 'session_label', None)
    monkeypatch.setattr(config.execution, 'echo_idx', None)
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


def test_bold_filters_session_label(workflow_config, monkeypatch):
    monkeypatch.setattr(config.execution, 'session_label', ['pre', 'post'])
    assert bold_filters('01') == {'subject': '01', 'session': ['pre', 'post']}


def test_bold_filters_echo_idx(workflow_config, monkeypatch):
    monkeypatch.setattr(config.execution, 'echo_idx', 2)
    assert bold_filters('01') == {'subject': '01', 'echo': 2}


def test_settings_are_passed_to_fmripost(workflow_config, monkeypatch, tmp_path):
    """Each function passes this tool's configuration on to fmripost.workflows.runs."""
    from fmripost.workflows import runs as shared

    from fmripost_aroma.utils import processing
    from fmripost_aroma.workflows import runs

    calls = {}

    def _record(name):
        def _call(*args, **kwargs):
            calls[name] = (args, kwargs)

        return _call

    for name in (
        'collect_bold_files',
        'fmriprep_dirs',
        'init_space_buffers',
        'resolve_generation',
        'estimator_methods',
        'log_run_inputs',
        'clean_datasinks',
    ):
        monkeypatch.setattr(shared, name, _record(name))

    layout = object()
    monkeypatch.setattr(config.execution, 'bids_dir', tmp_path / 'bids')
    monkeypatch.setattr(config.execution, 'derivatives', {'fmriprep': tmp_path / 'deriv'})
    monkeypatch.setattr(config.execution, 'layout', layout)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path / 'out')
    monkeypatch.setattr(config.execution, 'run_uuid', 'uuid')
    monkeypatch.setattr(config.execution, 'session_label', ['pre'])
    monkeypatch.setattr(config.execution, 'echo_idx', 2)
    monkeypatch.setattr(config.workflow, 'force', ['resample'])
    monkeypatch.setattr(config.workflow, 'ignore', None)
    monkeypatch.setattr(config.workflow, 'slice_time_ref', 0.25)
    generation = {
        'layout': layout,
        'force': ['resample'],
        'ignore': (),
        'slice_time_ref': 0.25,
    }

    runs.collect_bold_files('01')
    assert calls['collect_bold_files'] == (
        ('01',),
        {
            'bids_dir': tmp_path / 'bids',
            'processing_space': processing.PROCESSING_SPACE,
            'layout': layout,
            'derivatives': {'fmriprep': tmp_path / 'deriv'},
            'bids_filters': None,
            'task_id': None,
            'session_label': ['pre'],
            'echo_idx': 2,
        },
    )

    runs.fmriprep_dirs()
    assert calls['fmriprep_dirs'] == (
        (),
        {'bids_dir': tmp_path / 'bids', 'derivatives': {'fmriprep': tmp_path / 'deriv'}},
    )

    runs.init_space_buffers('wf', plan='plan')
    assert calls['init_space_buffers'] == (('wf',), {'plan': 'plan', **generation})

    runs.resolve_generation(bold_file='bold.nii.gz')
    assert calls['resolve_generation'] == ((), {'bold_file': 'bold.nii.gz', **generation})

    runs.estimator_methods(run_inputs='inputs', bold_file='bold.nii.gz', configs=[])
    assert calls['estimator_methods'] == (
        (),
        {'run_inputs': 'inputs', 'bold_file': 'bold.nii.gz', 'configs': [], 'layout': layout},
    )

    runs.log_run_inputs('inputs')
    assert calls['log_run_inputs'] == (
        ('inputs',),
        {'output_dir': tmp_path / 'out', 'run_uuid': 'uuid'},
    )

    runs.clean_datasinks('wf', 'source.nii.gz')
    assert calls['clean_datasinks'] == (
        ('wf', 'source.nii.gz'),
        {'output_dir': tmp_path / 'out'},
    )
