"""Tests for fmripost_aroma.reports.core."""

from fmripost_aroma import config, data
from fmripost_aroma.reports import core


class _FakeLayout:
    """Minimal stand-in for a BIDSLayout that only answers ``get_sessions``."""

    def __init__(self, sessions):
        self.sessions = sessions

    def get_sessions(self, subject, **filters):
        return list(self.sessions[subject])


def _record_run_reports(monkeypatch):
    """Replace ``run_reports`` with a stub that records its calls."""
    calls = []

    def _fake_run_reports(output_dir, subject_label, run_uuid, **kwargs):
        calls.append({'subject_label': subject_label, **kwargs})

    monkeypatch.setattr(core, 'run_reports', _fake_run_reports)
    return calls


def test_run_reports_writes_error_file(tmp_path, monkeypatch):
    """A failing report is logged to an .err file and its subject label is returned."""

    class _FailingReport:
        def __init__(self, *args, **kwargs):
            pass

        def generate_report(self):
            raise RuntimeError('boom')

    monkeypatch.setattr(core, 'Report', _FailingReport)

    result = core.run_reports(
        tmp_path,
        '01',
        'uuid',
        errorname='report-uuid-01.err',
        subject='01',
    )

    assert result == '01'
    err_file = tmp_path / 'logs' / 'report-uuid-01.err'
    assert err_file.is_file()
    assert 'RuntimeError: boom' in err_file.read_text()


def test_generate_reports_does_not_leak_between_subjects(tmp_path, monkeypatch):
    """Each subject's report spec and session list are chosen independently."""
    layout = _FakeLayout(
        {
            '01': ['a', 'b', 'c'],
            '02': ['a'],
            '03': ['x', 'y', 'z'],
        }
    )
    monkeypatch.setattr(config.execution, 'layout', layout)
    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 2)
    monkeypatch.setattr(config.execution, 'bids_filters', None)
    calls = _record_run_reports(monkeypatch)

    errors = core.generate_reports(['01', '02', '03'], tmp_path, 'uuid')

    assert errors == []
    by_subject = {}
    for call in calls:
        by_subject.setdefault(call['subject_label'], []).append(call)

    # The second subject has few sessions, so it gets one aggregated report.
    assert len(by_subject['02']) == 1
    assert by_subject['02'][0]['out_filename'] == 'report.html'
    assert by_subject['02'][0]['bootstrap_file'] == data.load('reports-spec.yml')

    # The third subject gets its own sessions, not the first subject's.
    assert by_subject['03'][0]['out_filename'] == 'sub-03_anat.html'
    assert by_subject['03'][0]['bootstrap_file'] == data.load('reports-spec-anat.yml')
    func_calls = by_subject['03'][1:]
    assert [call['session'] for call in func_calls] == ['x', 'y', 'z']
    # Each session's failure log has its own file, so failures do not overwrite each other.
    assert [call['errorname'] for call in func_calls] == [
        'report-uuid-03-ses-x-func.err',
        'report-uuid-03-ses-y-func.err',
        'report-uuid-03-ses-z-func.err',
    ]
    assert all(call['bootstrap_file'] == data.load('reports-spec-func.yml') for call in func_calls)


def test_generate_reports_keeps_subject_label(tmp_path, monkeypatch):
    """Only the literal ``sub-`` prefix is removed from subject labels."""
    monkeypatch.setattr(config.execution, 'layout', _FakeLayout({'s01': ['a', 'b']}))
    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 1)
    monkeypatch.setattr(config.execution, 'bids_filters', None)
    calls = _record_run_reports(monkeypatch)

    core.generate_reports('s01', tmp_path, 'uuid')

    assert [call['out_filename'] for call in calls] == [
        'sub-s01_anat.html',
        'sub-s01_ses-a_func.html',
        'sub-s01_ses-b_func.html',
    ]


def test_generate_reports_session_label(tmp_path, monkeypatch):
    """Per-session reports cover only the sessions of --session-label."""

    class _Layout:
        def get_sessions(self, subject, session=None, **filters):
            return [ses for ses in ('a', 'b', 'c') if session is None or ses in session]

    monkeypatch.setattr(config.execution, 'layout', _Layout())
    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 1)
    monkeypatch.setattr(config.execution, 'bids_filters', {'session': 'a'})
    monkeypatch.setattr(config.execution, 'session_label', ['b', 'd'])
    calls = _record_run_reports(monkeypatch)

    core.generate_reports('01', tmp_path, 'uuid')

    assert [call['out_filename'] for call in calls] == [
        'sub-01_anat.html',
        'sub-01_ses-b_func.html',
    ]
    # The filters in the configuration are not modified
    assert config.execution.bids_filters == {'session': 'a'}


def test_generate_reports_task_id(tmp_path, monkeypatch):
    """Per-session reports cover only the sessions that have the task of --task-id."""
    tasks = {'a': 'rest', 'b': 'rest', 'c': 'nback'}

    class _Layout:
        def get_sessions(self, subject, task=None, **filters):
            return [ses for ses, name in tasks.items() if task in (None, name)]

    monkeypatch.setattr(config.execution, 'layout', _Layout())
    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 1)
    monkeypatch.setattr(config.execution, 'bids_filters', {'task': 'rest'})
    monkeypatch.setattr(config.execution, 'session_label', None)
    monkeypatch.setattr(config.execution, 'task_id', 'nback')
    calls = _record_run_reports(monkeypatch)

    core.generate_reports('01', tmp_path, 'uuid')

    assert [call['out_filename'] for call in calls] == [
        'sub-01_anat.html',
        'sub-01_ses-c_func.html',
    ]
