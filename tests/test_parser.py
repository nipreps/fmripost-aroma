"""Tests of fMRIPost-AROMA's own command-line options and config-file handling.

The options every fMRIPost pipeline shares are tested in test_cli_common.py.
"""

import pytest

from fmripost_aroma.cli.parser import _build_parser


def _parse(tmp_path, *args):
    return _build_parser().parse_args([str(tmp_path), str(tmp_path / 'out'), 'participant', *args])


@pytest.mark.parametrize(
    'args',
    [
        # Replaced by --force and --ignore (the shared cases are in test_cli_common.py)
        ['--fmriprep-stc', 'on'],
        ['--fmap-jacobian', 'off'],
    ],
)
def test_removed_options(tmp_path, args):
    with pytest.raises(SystemExit):
        _parse(tmp_path, *args)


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
    """Raw+derivatives mode validates the raw dataset without requiring a T1w.

    Anatomical inputs come from the derivatives. The BIDS validator has no T1w
    requirement, and the configuration that ``parse_args`` passes on must not promote
    any issue to an error.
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
        assert cmd[0] == 'bids-validator-deno'
        validator_configs.append(json.loads(Path(cmd[cmd.index('--config') + 1]).read_text()))
        return 0

    monkeypatch.setattr(subprocess, 'check_call', _check_call)
    _config_parse(tmp_path, '-d', f'fmriprep={fmriprep_dir}')
    assert len(validator_configs) == 1
    assert not validator_configs[0].get('error')


def test_session_label(tmp_path):
    """Sessions are given with or without their prefix."""
    assert _parse(tmp_path).session_label is None
    opts = _parse(tmp_path, '--session-label', 'ses-pre', 'post')
    assert opts.session_label == ['pre', 'post']


def test_echo_idx(tmp_path):
    assert _parse(tmp_path).echo_idx is None
    assert _parse(tmp_path, '--echo-idx', '2').echo_idx == 2
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--echo-idx', '0')
