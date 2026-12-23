"""Tests for fmripost_aroma.utils.bids."""

import json

import pytest

from fmripost_aroma.utils.bids import write_derivative_description


@pytest.mark.parametrize(
    ('variable', 'value', 'container'),
    [
        (
            'FMRIPOST_AROMA_DOCKER_TAG',
            '1.0.0',
            {'Type': 'docker', 'Tag': 'nipreps/fmripost-aroma:1.0.0'},
        ),
        (
            'FMRIPOST_AROMA_SINGULARITY_URL',
            'docker://image',
            {'Type': 'singularity', 'URI': 'docker://image'},
        ),
    ],
)
def test_write_derivative_description_container(
    tmp_path,
    monkeypatch,
    variable,
    value,
    container,
):
    """The container is described from the environment, and nipost is listed."""
    (tmp_path / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    monkeypatch.setenv(variable, value)

    write_derivative_description(tmp_path, out_dir)

    desc = json.loads((out_dir / 'dataset_description.json').read_text())
    assert desc['GeneratedBy'][0]['Container'] == container
    assert [entry['Name'] for entry in desc['GeneratedBy']] == ['fMRIPost-AROMA', 'nipost']
