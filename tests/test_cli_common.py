"""Tests for the command-line options every fMRIPost pipeline shares.

This file is the same in every fMRIPost pipeline.
"""

import pytest

from fmripost_aroma.cli.parser import _build_parser


def _parse(tmp_path, *args):
    return _build_parser().parse_args([str(tmp_path), str(tmp_path / 'out'), 'participant', *args])


def test_common_defaults(tmp_path):
    opts = _parse(tmp_path)
    assert opts.force == []
    assert opts.ignore == []
    assert opts.slice_time_ref == 0.5
    assert opts.cifti_output is False
    assert opts.err_on_warn is False
    assert opts.output_spaces is None


def test_resampling_options(tmp_path):
    opts = _parse(
        tmp_path,
        '--force',
        'resample',
        'slicetiming',
        '--ignore',
        'fmap-jacobian',
        '--slice-time-ref',
        '0.25',
    )
    assert opts.force == ['resample', 'slicetiming']
    assert opts.ignore == ['fmap-jacobian']
    assert opts.slice_time_ref == 0.25


@pytest.mark.parametrize(('value', 'expected'), [('start', 0.0), ('middle', 0.5), ('1', 1.0)])
def test_slice_time_ref_aliases(tmp_path, value, expected):
    assert _parse(tmp_path, '--slice-time-ref', value).slice_time_ref == expected


@pytest.mark.parametrize(
    ('args', 'expected'),
    [
        (['--cifti-output'], '91k'),
        (['--cifti-output', '170k'], '170k'),
    ],
)
def test_cifti_output(tmp_path, args, expected):
    assert _parse(tmp_path, *args).cifti_output == expected


def test_error_on_warnings(tmp_path):
    assert _parse(tmp_path, '--error-on-warnings').err_on_warn is True


@pytest.mark.parametrize(
    'args',
    [
        ['--slice-time-ref', 'end'],
        ['--slice-time-ref', '1.5'],
        ['--force', 'bbr'],
        # fMRIPrep's good-voxels mask is never recomputed
        ['--force', 'goodvoxels'],
        ['--ignore', 'fieldmaps'],
        ['--cifti-output', '32k'],
        # Replaced by --force resample
        ['--force-resample'],
    ],
)
def test_invalid_options(tmp_path, args):
    with pytest.raises(SystemExit):
        _parse(tmp_path, *args)


def test_output_spaces(tmp_path):
    opts = _parse(tmp_path, '--output-spaces', 'MNI152NLin2009cAsym:res-2', 'T1w', 'func')
    assert [str(ref) for ref in opts.output_spaces.references] == [
        'MNI152NLin2009cAsym:res-2',
        'T1w',
        'func',
    ]


def _config_parse(tmp_path, *args):
    from fmripost_aroma.cli.parser import parse_args

    fmriprep_dir = tmp_path / 'fmriprep'
    fmriprep_dir.mkdir(exist_ok=True)
    (fmriprep_dir / 'dataset_description.json').write_text(
        '{"Name": "fMRIPrep", "BIDSVersion": "1.10.0", "DatasetType": "derivative", '
        '"GeneratedBy": [{"Name": "fMRIPrep"}]}'
    )
    parse_args(
        [
            str(fmriprep_dir),
            str(tmp_path / 'out'),
            'participant',
            '--skip-bids-validation',
            '--notrack',
            '-w',
            str(tmp_path / 'work'),
            *args,
        ]
    )


@pytest.mark.parametrize('name', ['slicetiming', 'fmap-jacobian'])
def test_force_and_ignore_conflict(tmp_path, restore_config, name):
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--force', name, '--ignore', name)


def test_force_and_ignore_stored(tmp_path, restore_config):
    config = restore_config
    _config_parse(tmp_path, '--force', 'resample', 'fmap-jacobian', '--ignore', 'slicetiming')
    assert config.workflow.force == ['resample', 'fmap-jacobian']
    assert config.workflow.ignore == ['slicetiming']


def test_ignore_goodvoxels_with_force_resample(tmp_path, restore_config):
    config = restore_config
    _config_parse(tmp_path, '--force', 'resample', '--ignore', 'goodvoxels')
    assert config.workflow.force == ['resample']
    assert config.workflow.ignore == ['goodvoxels']


def test_default_output_spaces(tmp_path, restore_config):
    """Without --output-spaces, outputs are written in the default spaces."""
    from fmripost.utils.planning import get_output_spaces

    from fmripost_aroma.utils.processing import DEFAULT_OUTPUT_SPACES

    config = restore_config
    _config_parse(tmp_path)
    config.init_spaces()
    assert get_output_spaces(config.workflow.spaces) == [
        (space, dict(spec)) for space, spec in DEFAULT_OUTPUT_SPACES
    ]
