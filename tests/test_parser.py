"""Tests for the output-space and resampling options of the command-line parser."""

import pytest

from fmripost_aroma.cli.parser import _build_parser


def _parse(tmp_path, *args):
    return _build_parser().parse_args([str(tmp_path), str(tmp_path / 'out'), 'participant', *args])


def test_resampling_defaults(tmp_path):
    opts = _parse(tmp_path)
    assert opts.force_resample is False
    assert opts.fmriprep_stc == 'auto'
    assert opts.fmap_jacobian == 'auto'
    assert opts.slice_time_ref == 0.5


def test_resampling_options(tmp_path):
    opts = _parse(
        tmp_path,
        '--force-resample',
        '--fmriprep-stc',
        'on',
        '--fmap-jacobian',
        'off',
        '--slice-time-ref',
        '0.25',
    )
    assert opts.force_resample is True
    assert opts.fmriprep_stc == 'on'
    assert opts.fmap_jacobian == 'off'
    assert opts.slice_time_ref == 0.25


@pytest.mark.parametrize(('value', 'expected'), [('start', 0.0), ('middle', 0.5), ('1', 1.0)])
def test_slice_time_ref_aliases(tmp_path, value, expected):
    assert _parse(tmp_path, '--slice-time-ref', value).slice_time_ref == expected


@pytest.mark.parametrize(
    'args',
    [
        ['--slice-time-ref', 'end'],
        ['--slice-time-ref', '1.5'],
        ['--fmriprep-stc', 'maybe'],
        # Replaced by the options above: fMRIPrep's records decide
        ['--ignore', 'slicetiming'],
    ],
)
def test_invalid_options(tmp_path, args):
    with pytest.raises(SystemExit):
        _parse(tmp_path, *args)


def test_output_spaces(tmp_path):
    assert _parse(tmp_path).output_spaces is None

    opts = _parse(tmp_path, '--output-spaces', 'MNI152NLin2009cAsym:res-2', 'T1w', 'func')
    assert [str(ref) for ref in opts.output_spaces.references] == [
        'MNI152NLin2009cAsym:res-2',
        'T1w',
        'func',
    ]


def test_bids_filter_file(tmp_path):
    from bids.layout import Query

    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"task": "rest", "run": 1, "acquisition": null, "echo": "*"}')
    opts = _parse(tmp_path, '--bids-filter-file', str(filter_file))
    assert opts.bids_filters == {
        'task': 'rest',
        'run': 1,
        'acquisition': Query.NONE,
        'echo': Query.ANY,
    }


@pytest.mark.parametrize(
    'content',
    [
        # fMRIPrep's format, keyed by data type
        '{"bold": {"task": "rest"}}',
        '["task", "rest"]',
        '{"task": ',
    ],
)
def test_bids_filter_file_invalid(tmp_path, content):
    filter_file = tmp_path / 'filters.json'
    filter_file.write_text(content)
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--bids-filter-file', str(filter_file))
