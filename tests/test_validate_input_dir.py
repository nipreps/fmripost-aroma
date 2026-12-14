"""Tests for validate_input_dir (the BIDS validator call)."""

import json
from pathlib import Path

import pytest

from fmripost_aroma.utils.bids import validate_input_dir


def _touch(root, files):
    for fname in files:
        path = root / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _fake_validator(monkeypatch):
    """Replace the validator call, recording what it would have checked."""
    import subprocess

    calls = []

    def check_call(cmd, **kwargs):
        dataset = Path(cmd[1])
        calls.append(
            {
                'cmd': cmd,
                'dataset': dataset,
                'entries': {entry.name: entry.resolve() for entry in dataset.iterdir()},
                'config': json.loads(Path(cmd[cmd.index('--config') + 1]).read_text()),
            }
        )
        return 0

    monkeypatch.setattr(subprocess, 'check_call', check_call)
    return calls


def _raw_dataset(root):
    _touch(
        root,
        [
            'dataset_description.json',
            'participants.tsv',
            'task-rest_bold.json',
            'sub-01/func/sub-01_task-rest_bold.nii.gz',
            'sub-02/func/sub-02_task-rest_bold.nii.gz',
            'sub-03/func/sub-03_task-rest_bold.nii.gz',
        ],
    )
    return root


def test_validate_input_dir_selected_participants(tmp_path, monkeypatch):
    """Only the selected participants are validated, through a view of the dataset."""
    bids_dir = _raw_dataset(tmp_path / 'raw')
    calls = _fake_validator(monkeypatch)

    validate_input_dir('docker', bids_dir, ['sub-01', '03'])

    assert len(calls) == 1
    call = calls[0]
    assert call['cmd'][0] == 'bids-validator-deno'
    assert call['dataset'] != bids_dir
    assert call['entries'] == {
        name: (bids_dir / name).resolve()
        for name in [
            'dataset_description.json',
            'participants.tsv',
            'sub-01',
            'sub-03',
            'task-rest_bold.json',
        ]
    }
    ignore = call['config']['ignore']
    assert {'code': 'PARTICIPANT_ID_MISMATCH'} in ignore
    # Top-level sidecars may describe only the data of the participants left out
    assert {'code': 'SIDECAR_WITHOUT_DATAFILE', 'location': '/task-rest_bold.json'} in ignore
    # The view is removed afterward
    assert not call['dataset'].exists()


def test_validate_input_dir_all_participants(tmp_path, monkeypatch):
    """Without a selection (or with every participant), the dataset itself is validated."""
    bids_dir = _raw_dataset(tmp_path / 'raw')
    calls = _fake_validator(monkeypatch)

    validate_input_dir('docker', bids_dir, None)
    validate_input_dir('docker', bids_dir, ['01', '02', '03'])

    for call in calls:
        assert call['dataset'] == bids_dir.absolute()
        codes = {issue.get('code') for issue in call['config']['ignore']}
        assert 'SIDECAR_WITHOUT_DATAFILE' not in codes


def test_validate_input_dir_missing_participant(tmp_path, monkeypatch):
    """A selected participant without data is an error, before the validator runs."""
    bids_dir = _raw_dataset(tmp_path / 'raw')
    calls = _fake_validator(monkeypatch)

    with pytest.raises(RuntimeError, match=r'participant\(s\): 04,05\..*docker container'):
        validate_input_dir('docker', bids_dir, ['01', '05', 'sub-04'])

    assert not calls
