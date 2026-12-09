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


@pytest.fixture
def restore_config():
    """Restore the global config sections that ``parse_args`` modifies.

    Settings that ``parse_args`` checks against the input dataset start from their
    defaults, since earlier tests (e.g., ``mock_config``) may leave others behind.
    """
    from fmripost_aroma import config

    sections = (config.execution, config.workflow, config.nipype, config.seeds)
    saved = {
        section: {k: v for k, v in vars(section).items() if not k.startswith('__')}
        for section in sections
    }
    for name, value in (
        ('participant_label', None),
        ('task_id', None),
        ('bids_filters', None),
        ('derivatives', {}),
        ('bids_database_dir', None),
        ('layout', None),
        ('_layout', None),
        ('reports_only', False),
    ):
        setattr(config.execution, name, value)

    yield config
    for section, attrs in saved.items():
        for name in set(vars(section)) - set(attrs):
            if not name.startswith('__'):
                delattr(section, name)

        for name, value in attrs.items():
            setattr(section, name, value)

    config.loggers.init()


def test_explicit_dests(tmp_path):
    from fmripost_aroma.cli.parser import _explicit_dests

    parser = _build_parser()
    args = [str(tmp_path), str(tmp_path / 'out'), 'participant', '--melodic-dimensionality', '0']
    assert _explicit_dests(parser, args) == {
        'bids_dir',
        'output_dir',
        'analysis_level',
        'melodic_dim',
    }
    # Defaults are restored after the second parse
    assert parser.get_default('melodic_dim') == 0
    assert parser.get_default('work_dir') is not None


def _config_parse(tmp_path, *args, execution='', namespace=None, wrap=list):
    """Run ``parse_args`` on a minimal BIDS dataset with a config file.

    ``execution`` adds TOML lines to the file's execution section, and ``wrap``
    converts the argument list before it is passed (e.g., to a one-shot iterator).
    """
    import json

    from fmripost_aroma.cli.parser import parse_args

    bids_dir = tmp_path / 'bids'
    bids_dir.mkdir(exist_ok=True)
    (bids_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'test', 'BIDSVersion': '1.9.0'}),
    )
    config_file = tmp_path / 'config.toml'
    config_file.write_text(
        '[execution]\n'
        f'work_dir = "{(tmp_path / "file_work").as_posix()}"\n'
        'log_level = 20\n'
        f'{execution}'
        '[workflow]\n'
        'melodic_dim = 15\n'
        'err_on_warn = true\n'
    )
    parse_args(
        wrap(
            [
                str(bids_dir),
                str(tmp_path / 'out'),
                'participant',
                '--notrack',
                '--config-file',
                str(config_file),
                *args,
            ],
        ),
        namespace,
    )


def test_config_file_values_kept(tmp_path, restore_config):
    """Values in the config file are not overwritten by argparse defaults."""
    config = restore_config
    _config_parse(tmp_path)
    assert config.workflow.melodic_dim == 15
    assert config.workflow.err_on_warn is True
    assert config.execution.work_dir == tmp_path / 'file_work'
    assert config.execution.log_level == 20
    assert config.execution.output_dir == tmp_path / 'out'


def test_config_file_cli_overrides(tmp_path, restore_config):
    """Options given on the command line override the config file."""
    config = restore_config
    _config_parse(
        tmp_path,
        '--melodic-dimensionality',
        '20',
        '-w',
        str(tmp_path / 'cli_work'),
        '-vv',
    )
    assert config.workflow.melodic_dim == 20
    assert config.workflow.err_on_warn is True
    assert config.execution.work_dir == tmp_path / 'cli_work'
    assert config.execution.log_level == 15


FILE_RUN_UUID = '20200101-000000_00000000-0000-0000-0000-000000000000'


@pytest.mark.parametrize(
    ('execution', 'args', 'reuses_uuid'),
    [
        # Reports-only set in the file reuses the file's run UUID
        (f'run_uuid = "{FILE_RUN_UUID}"\nreports_only = true\n', (), True),
        # Reports-only set on the command line does too
        (f'run_uuid = "{FILE_RUN_UUID}"\n', ('--reports-only',), True),
        # A full run gets a new run UUID
        (f'run_uuid = "{FILE_RUN_UUID}"\n', (), False),
    ],
)
def test_config_file_run_uuid(tmp_path, restore_config, execution, args, reuses_uuid):
    config = restore_config
    new_run_uuid = config.execution.run_uuid
    _config_parse(tmp_path, *args, execution=execution)
    assert config.execution.reports_only is reuses_uuid
    assert config.execution.run_uuid == (FILE_RUN_UUID if reuses_uuid else new_run_uuid)


def test_config_file_namespace_overrides(tmp_path, restore_config):
    """Values preset on the namespace passed to ``parse_args`` override the file."""
    from argparse import Namespace

    config = restore_config
    _config_parse(tmp_path, namespace=Namespace(melodic_dim=20))
    assert config.workflow.melodic_dim == 20
    assert config.workflow.err_on_warn is True


def test_config_file_iterator_args(tmp_path, restore_config):
    """A one-shot iterator of arguments works with a config file."""
    config = restore_config
    _config_parse(tmp_path, '--melodic-dimensionality', '20', wrap=iter)
    assert config.workflow.melodic_dim == 20
    assert config.workflow.err_on_warn is True
