"""Tests for the output-space and resampling options of the command-line parser."""

import pytest

from fmripost_aroma.cli.parser import _build_parser


def _parse(tmp_path, *args):
    return _build_parser().parse_args([str(tmp_path), str(tmp_path / 'out'), 'participant', *args])


def test_resampling_defaults(tmp_path):
    opts = _parse(tmp_path)
    assert opts.force == []
    assert opts.ignore == []
    assert opts.slice_time_ref == 0.5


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
    'args',
    [
        ['--slice-time-ref', 'end'],
        ['--slice-time-ref', '1.5'],
        ['--force', 'bbr'],
        ['--ignore', 'fieldmaps'],
        # Replaced by --force and --ignore
        ['--force-resample'],
        ['--fmriprep-stc', 'on'],
        ['--fmap-jacobian', 'off'],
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


def test_bids_filter_file_lists(tmp_path):
    """``null`` and ``"*"`` inside lists are converted to ``Query`` values too."""
    from bids.layout import Query

    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"run": [1, "*"], "session": ["01", null]}')
    filters = _parse(tmp_path, '--bids-filter-file', str(filter_file)).bids_filters
    assert filters == {'run': [1, Query.ANY], 'session': ['01', Query.NONE]}
    assert filters['run'][1] is Query.ANY
    assert filters['session'][1] is Query.NONE


@pytest.mark.parametrize(('value', 'expected'), [('0', 0), ('4', 4)])
def test_dummy_scans(tmp_path, value, expected):
    assert _parse(tmp_path, '--dummy-scans', value).dummy_scans == expected


@pytest.mark.parametrize('value', ['-1', 'two', '1.5'])
def test_dummy_scans_invalid(tmp_path, value):
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--dummy-scans', value)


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


@pytest.mark.parametrize(
    ('args', 'dests'),
    [
        # OutputReferencesAction reads its destination from the namespace
        (['--output-spaces', 'MNI152NLin6Asym:res-2', 'T1w'], {'output_spaces'}),
        (['--output-spaces'], {'output_spaces'}),
        # Repeated options read their earlier values
        (['--output-spaces', 'T1w', '--output-spaces', 'func'], {'output_spaces'}),
        (['-vv', '-v'], {'verbose_count'}),
        (['--derivatives', 'fmriprep=/data/fmriprep'], {'derivatives'}),
        (['--debug', 'all'], {'debug'}),
    ],
)
def test_explicit_dests_custom_actions(tmp_path, args, dests):
    """Actions that read the namespace work while the explicit options are detected."""
    from argparse import Namespace

    from fmripost_aroma.cli.parser import _explicit_dests

    parser = _build_parser()
    args = [str(tmp_path), str(tmp_path / 'out'), 'participant', *args]
    expected = vars(parser.parse_args(args))
    explicit = _explicit_dests(parser, args, Namespace(melodic_dim=20))
    assert explicit == {'bids_dir', 'output_dir', 'analysis_level', 'melodic_dim', *dests}
    # The values of the second parse are not used, but the defaults must be untouched
    assert vars(parser.parse_args(args)).keys() == expected.keys()
    assert parser.get_default('output_spaces') is None
    assert parser.get_default('verbose_count') == 0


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


def test_config_file_end_to_end(tmp_path, restore_config):
    """Options given with a config file survive writing and reloading ``config.toml``.

    This is what ``fmripost-aroma`` does: ``parse_args``, then ``config.to_filename``
    and ``config.load`` (in the workflow-building process and after it).
    """
    from bids.layout import Query

    config = restore_config
    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"task": "rest", "run": [1, "*"], "session": ["01", null]}')
    _config_parse(
        tmp_path,
        '--output-spaces',
        'MNI152NLin6Asym:res-2',
        'T1w',
        '--bids-filter-file',
        str(filter_file),
        '--dummy-scans',
        '3',
    )

    def _check():
        filters = config.execution.bids_filters
        assert filters == {
            'task': 'rest',
            'run': [1, Query.ANY],
            'session': ['01', Query.NONE],
        }
        assert type(filters['run'][0]) is int
        assert filters['run'][1] is Query.ANY
        assert filters['session'][1] is Query.NONE
        assert [str(ref) for ref in config.workflow.spaces.references] == [
            'MNI152NLin6Asym:res-2',
            'T1w',
        ]
        assert config.workflow.dummy_scans == 3
        # Kept from the original config file
        assert config.workflow.melodic_dim == 15
        assert config.workflow.err_on_warn is True

    config.init_spaces()
    _check()

    config_file = tmp_path / 'written.toml'
    config.to_filename(config_file)

    config.execution.bids_filters = None
    config.execution.output_spaces = None
    config.workflow.spaces = None
    config.workflow.dummy_scans = None
    config.workflow.melodic_dim = 0
    config.workflow.err_on_warn = False
    config.load(config_file, init=('execution',))
    _check()


def test_raw_derivatives_validation_no_t1w(tmp_path, restore_config, monkeypatch):
    """Raw+derivatives mode does not require a T1w in the raw dataset.

    Anatomical inputs come from the derivatives, so ``NO_T1W`` must not be an error
    in the BIDS validator configuration that ``parse_args`` passes on.
    """
    import json
    import subprocess
    from pathlib import Path

    fmriprep_dir = tmp_path / 'fmriprep'
    fmriprep_dir.mkdir()
    (fmriprep_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'fMRIPrep', 'BIDSVersion': '1.9.0', 'DatasetType': 'derivative'}),
    )

    validator_configs = []

    def _check_call(cmd, *args, **kwargs):
        # The validator configuration is a temporary file, so read it while it exists
        validator_configs.append(json.loads(Path(cmd[cmd.index('-c') + 1]).read_text()))
        return 0

    monkeypatch.setattr(subprocess, 'check_call', _check_call)
    _config_parse(tmp_path, '-d', f'fmriprep={fmriprep_dir}')
    assert len(validator_configs) == 1
    assert 'NO_T1W' not in validator_configs[0]['error']


@pytest.mark.parametrize('name', ['slicetiming', 'fmap-jacobian'])
def test_force_and_ignore_conflict(tmp_path, restore_config, name):
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--force', name, '--ignore', name)


def test_force_and_ignore_stored(tmp_path, restore_config):
    config = restore_config
    _config_parse(tmp_path, '--force', 'resample', 'fmap-jacobian', '--ignore', 'slicetiming')
    assert config.workflow.force == ['resample', 'fmap-jacobian']
    assert config.workflow.ignore == ['slicetiming']
