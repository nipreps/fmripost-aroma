"""Tests for telemetry, debugging hooks, and the lazy imports of fmripost_aroma modules.

No test here sends telemetry: ``sentry_sdk`` and ``migas`` are replaced with mocks.
"""

import ast
import atexit
import importlib
import sys
import types
import warnings
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest

import fmripost_aroma
from fmripost_aroma import config
from fmripost_aroma.cli import run
from fmripost_aroma.utils import telemetry

PACKAGE_DIR = Path(fmripost_aroma.__file__).parent


def _package_imports():
    """List ``(source file, module, name)`` for every import of a fmripost_aroma module.

    Imports inside functions, which only run in some code paths, are included.
    ``name`` is None for plain ``import fmripost_aroma.x`` statements.
    """
    imports = []
    for path in sorted(PACKAGE_DIR.rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        # Relative imports are resolved against the directory that holds the file
        package = '.'.join(path.parent.relative_to(PACKAGE_DIR.parent).parts)
        guarded = _guarded_imports(tree)
        for node in ast.walk(tree):
            if node in guarded:
                continue

            if isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package.rsplit('.', node.level - 1)[0] if node.level > 1 else package
                    module = f'{base}.{node.module}' if node.module else base
                else:
                    module = node.module

                if module.split('.')[0] != 'fmripost_aroma':
                    continue

                for alias in node.names:
                    imports.append((path, module, alias.name))

            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split('.')[0] == 'fmripost_aroma':
                        imports.append((path, alias.name, None))

    return imports


def _guarded_imports(tree):
    """Find imports in ``try`` blocks that handle ImportError, such as ``_version``."""
    guarded = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue

        handled = set()
        for handler in node.handlers:
            if handler.type is None:
                continue

            types_ = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            handled.update(t.id for t in types_ if isinstance(t, ast.Name))

        if handled & {'ImportError', 'ModuleNotFoundError'}:
            for stmt in node.body:
                guarded.update(
                    n for n in ast.walk(stmt) if isinstance(n, ast.Import | ast.ImportFrom)
                )

    return guarded


@pytest.mark.parametrize(
    ('path', 'module', 'name'),
    _package_imports(),
    ids=lambda x: str(x.relative_to(PACKAGE_DIR)) if isinstance(x, Path) else x,
)
def test_package_imports_resolve(path, module, name, monkeypatch):
    """Every fmripost_aroma module and name imported anywhere in the package exists."""
    # Importing fmripost_aroma._warnings replaces these for the rest of the session.
    monkeypatch.setattr(warnings, 'warn', warnings.warn)
    monkeypatch.setattr(warnings, 'showwarning', warnings.showwarning)
    mod = importlib.import_module(module)
    if name is not None and name != '*' and not hasattr(mod, name):
        # ``from package import submodule``
        importlib.import_module(f'{module}.{name}')


def test_run_lazy_imports_exist():
    """The modules and functions that cli/run.py imports inside functions exist."""
    from niworkflows.utils.debug import setup_exceptionhook

    from fmripost_aroma.utils.telemetry import (
        process_crashfile,
        send_breadcrumb,
        sentry_setup,
        setup_migas,
    )

    for func in (
        setup_exceptionhook,
        process_crashfile,
        send_breadcrumb,
        sentry_setup,
        setup_migas,
    ):
        assert callable(func)


def test_setup_exceptionhook(monkeypatch):
    """setup_exceptionhook replaces sys.excepthook."""
    from niworkflows.utils.debug import setup_exceptionhook

    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    original = sys.excepthook
    setup_exceptionhook()
    assert sys.excepthook is not original


@pytest.fixture
def fake_telemetry(monkeypatch):
    """Replace sentry_sdk and migas with mocks, so no telemetry leaves the machine."""
    fake_sentry = mock.MagicMock(name='sentry_sdk')
    fake_migas = mock.MagicMock(name='migas')
    fake_migas_nipype = types.ModuleType('migas.error.nipype')
    fake_migas_nipype.node_execution_error = mock.MagicMock(name='node_execution_error')

    monkeypatch.setitem(sys.modules, 'sentry_sdk', fake_sentry)
    monkeypatch.setitem(sys.modules, 'migas', fake_migas)
    monkeypatch.setitem(sys.modules, 'migas.error', types.ModuleType('migas.error'))
    monkeypatch.setitem(sys.modules, 'migas.error.nipype', fake_migas_nipype)
    monkeypatch.setattr(telemetry, 'sentry_sdk', fake_sentry)
    monkeypatch.setattr(telemetry, 'migas', fake_migas)
    return fake_sentry, fake_migas


def test_send_breadcrumb(fake_telemetry):
    """send_breadcrumb reports to the fMRIPost-AROMA migas project."""
    _, fake_migas = fake_telemetry
    telemetry.send_breadcrumb(status='C', status_desc='Success')
    fake_migas.add_breadcrumb.assert_called_once_with(
        'nipreps/fmripost-aroma',
        fmripost_aroma.__version__,
        status='C',
        status_desc='Success',
    )


def test_setup_migas_exit_ping(fake_telemetry):
    """setup_migas asks migas to track the exit only when exit_ping is True."""
    _, fake_migas = fake_telemetry
    telemetry.setup_migas(init_ping=False, exit_ping=True)
    fake_migas.track_exit.assert_called_once()
    assert fake_migas.track_exit.call_args.args[0] == 'nipreps/fmripost-aroma'
    fake_migas.add_breadcrumb.assert_not_called()


def test_before_send():
    """before_send drops crashed-node log messages and propagates known fingerprints."""
    assert telemetry.before_send({'logentry': {'message': 'could not run node: x'}}, None) is None
    event = {'breadcrumbs': [{'message': 'no-disk-space'}]}
    assert telemetry.before_send(event, None)['fingerprint'] == ['no-disk-space']


def test_before_send_sentry_breadcrumbs():
    """before_send reads breadcrumbs in the ``{'values': [...]}`` form that sentry-sdk uses."""
    event = {
        'breadcrumbs': {
            'values': [
                {'message': 'fMRIPost-AROMA started', 'level': 'info'},
                {'message': 'memory-error', 'level': 'fatal'},
            ],
        },
    }
    assert telemetry.before_send(event, None)['fingerprint'] == ['memory-error']


def _failing_build_workflow(config_file, retval):
    """Stand-in for build_workflow that fails, so main() exits right after telemetry setup."""
    retval['return_code'] = 1
    return retval


class _CrashingWorkflow:
    """Stand-in for a built workflow whose execution fails."""

    def run(self, **kwargs):
        raise RuntimeError('Workflow did not execute cleanly')


def _crashing_build_workflow(config_file, retval):
    """Stand-in for build_workflow that succeeds and returns a workflow that fails to run."""
    retval['return_code'] = 0
    retval['workflow'] = _CrashingWorkflow()
    return retval


class _SucceedingWorkflow:
    """Stand-in for a built workflow whose execution succeeds."""

    def run(self, **kwargs):
        pass


def _succeeding_build_workflow(config_file, retval):
    """Stand-in for build_workflow that returns a workflow that runs without errors."""
    retval['return_code'] = 0
    retval['workflow'] = _SucceedingWorkflow()
    return retval


class _InlineProcess:
    """Run a multiprocessing target in this process."""

    exitcode = 0

    def __init__(self, target, args):
        self._target = target
        self._args = args

    def start(self):
        self._target(*self._args)

    def join(self):
        pass


class _InlineManager:
    """Stand-in for multiprocessing.Manager that hands out plain dicts."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def dict(self):
        return {}


@contextmanager
def _tracking_main(monkeypatch, tmp_path, build_workflow=_failing_build_workflow):
    """Patch main()'s collaborators so it runs its tracking branch without a real workflow."""
    import multiprocessing

    from fmripost_aroma.cli import parser, workflow

    def _parse_args():
        config.execution.notrack = False
        config.execution.debug = []
        config.execution.track_carbon = False
        config.execution.work_dir = tmp_path
        config.execution.run_uuid = '20261209-000000_0123abcd-4567-89ef-0123-456789abcdef'

    registered = []
    monkeypatch.setattr(parser, 'parse_args', _parse_args)
    monkeypatch.setattr(workflow, 'build_workflow', build_workflow)
    monkeypatch.setattr(run, 'EXITCODE', run.EXITCODE)
    monkeypatch.setattr(multiprocessing, 'Process', _InlineProcess)
    monkeypatch.setattr(multiprocessing, 'Manager', _InlineManager)
    monkeypatch.setattr(atexit, 'register', registered.append)
    for attr in ('notrack', 'debug', 'track_carbon', 'work_dir', 'run_uuid'):
        monkeypatch.setattr(config.execution, attr, getattr(config.execution, attr))

    yield registered


def _stub_outputs(monkeypatch):
    """Skip the boilerplate, reports, and dataset files that main() writes after the workflow."""
    from fmripost_aroma.cli import workflow
    from fmripost_aroma.reports import core
    from fmripost_aroma.utils import bids

    monkeypatch.setattr(workflow, 'build_boilerplate', lambda *args: None)
    monkeypatch.setattr(core, 'generate_reports', lambda **kwargs: [])
    monkeypatch.setattr(run, '_fsl_version', lambda: None)
    for func in ('write_derivative_description', 'write_model_files', 'write_bidsignore'):
        monkeypatch.setattr(bids, func, lambda *args, **kwargs: None)


def _final_breadcrumb(fake_migas):
    """Return the keyword arguments of the last breadcrumb sent to migas."""
    assert fake_migas.add_breadcrumb.call_args.args == (
        'nipreps/fmripost-aroma',
        fmripost_aroma.__version__,
    )
    return fake_migas.add_breadcrumb.call_args.kwargs


def test_main_tracking_branch(monkeypatch, tmp_path, fake_telemetry):
    """main() sets up Sentry and migas when tracking is on, without sending real telemetry."""
    from fmripost_aroma.utils.docs import mock_config

    fake_sentry, fake_migas = fake_telemetry
    with mock_config(), _tracking_main(monkeypatch, tmp_path) as registered:
        with pytest.raises(SystemExit) as excinfo:
            run.main()

    assert excinfo.value.code == 1
    fake_sentry.init.assert_called_once()
    assert fake_sentry.init.call_args.kwargs['before_send'] is telemetry.before_send
    fake_migas.setup.assert_called_once_with(session_id='0123abcd-4567-89ef-0123-456789abcdef')
    assert fake_migas.add_breadcrumb.call_args_list[0] == mock.call(
        'nipreps/fmripost-aroma',
        fmripost_aroma.__version__,
        status='R',
        status_desc='workflow start',
    )
    # run.migas_exit reports the exit, so migas does not track it a second time
    fake_migas.track_exit.assert_not_called()
    # migas cannot send from an atexit hook, so main() reports the exit before it returns
    assert registered == []
    assert fake_migas.add_breadcrumb.call_count == 2
    assert _final_breadcrumb(fake_migas) == {
        'status': 'F',
        'status_desc': 'Completed with exitcode 1',
    }


def test_main_debug_pdb(monkeypatch, tmp_path, fake_telemetry):
    """``--debug pdb`` installs NiWorkflows' post-mortem hook and runs the Linear plugin."""
    import niworkflows.utils.debug

    from fmripost_aroma.cli import parser
    from fmripost_aroma.utils.docs import mock_config

    fake_sentry, _ = fake_telemetry
    hooks = []
    monkeypatch.setattr(niworkflows.utils.debug, 'setup_exceptionhook', lambda: hooks.append(1))
    # Before mock_config, so the plugin set outside this test is the one restored
    monkeypatch.setattr(config.nipype, 'plugin', config.nipype.plugin)
    with mock_config(), _tracking_main(monkeypatch, tmp_path):
        tracking_parse_args = parser.parse_args

        def _parse_args():
            tracking_parse_args()
            config.execution.debug = ['pdb']

        monkeypatch.setattr(parser, 'parse_args', _parse_args)
        with pytest.raises(SystemExit):
            run.main()

        assert config.nipype.plugin == 'Linear'

    assert hooks == [1]
    # Debugging runs are never tracked
    fake_sentry.init.assert_not_called()


def test_main_reports_successful_run(monkeypatch, tmp_path, fake_telemetry):
    """A run that finishes without errors is reported to migas as successful."""
    from fmripost_aroma.utils.docs import mock_config

    _, fake_migas = fake_telemetry
    _stub_outputs(monkeypatch)
    with (
        mock_config(),
        _tracking_main(
            monkeypatch,
            tmp_path,
            build_workflow=_succeeding_build_workflow,
        ) as registered,
    ):
        with pytest.raises(SystemExit) as excinfo:
            run.main()

    assert excinfo.value.code == 0
    assert registered == []
    assert _final_breadcrumb(fake_migas) == {'status': 'C', 'status_desc': 'Success'}


def test_main_reports_failed_run(monkeypatch, tmp_path, fake_telemetry):
    """A run whose workflow fails to execute is reported to migas as failed, not successful."""
    from fmripost_aroma.utils.docs import mock_config

    _, fake_migas = fake_telemetry
    _stub_outputs(monkeypatch)
    with (
        mock_config(),
        _tracking_main(
            monkeypatch,
            tmp_path,
            build_workflow=_crashing_build_workflow,
        ),
    ):
        with pytest.raises(SystemExit) as excinfo:
            run.main()

    assert excinfo.value.code == 1
    assert isinstance(excinfo.value.__context__, RuntimeError)
    assert run.EXITCODE == 1
    assert _final_breadcrumb(fake_migas) == {
        'status': 'F',
        'status_desc': 'Completed with exitcode 1',
    }


def test_main_reports_uncaught_exception(monkeypatch, tmp_path, fake_telemetry):
    """An exception that escapes the run is reported to migas and still propagates."""
    from fmripost_aroma.utils.docs import mock_config

    def _raising_build_workflow(config_file, retval):
        raise OSError('No space left on device')

    _, fake_migas = fake_telemetry
    with (
        mock_config(),
        _tracking_main(
            monkeypatch,
            tmp_path,
            build_workflow=_raising_build_workflow,
        ),
    ):
        with pytest.raises(OSError, match='No space left on device'):
            run.main()

    assert _final_breadcrumb(fake_migas) == {
        'status': 'F',
        'status_desc': 'Finished with error(s)',
        'error_type': 'OSError',
        'error_desc': 'No space left on device',
    }


@pytest.mark.parametrize(
    ('exc', 'expected'),
    [
        (None, {'status': 'C', 'status_desc': 'Success'}),
        (SystemExit(0), {'status': 'C', 'status_desc': 'Success'}),
        (SystemExit(None), {'status': 'C', 'status_desc': 'Success'}),
        (SystemExit(70), {'status': 'F', 'status_desc': 'Completed with exitcode 70'}),
        (KeyboardInterrupt(), {'status': 'S', 'status_desc': 'Suspended'}),
        (
            OSError('No space left on device'),
            {
                'status': 'F',
                'status_desc': 'Finished with error(s)',
                'error_type': 'OSError',
                'error_desc': 'No space left on device',
            },
        ),
    ],
)
def test_migas_exit_status(fake_telemetry, exc, expected):
    """migas_exit reports how the run ended as JSON-serializable values."""
    import json

    _, fake_migas = fake_telemetry
    run.migas_exit(exc)
    assert _final_breadcrumb(fake_migas) == expected
    json.dumps(fake_migas.add_breadcrumb.call_args.kwargs)


def test_migas_exit_send_failure(fake_telemetry):
    """A failure to send the final breadcrumb does not change how the run ends."""
    _, fake_migas = fake_telemetry
    fake_migas.add_breadcrumb.side_effect = RuntimeError(
        'cannot schedule new futures after interpreter shutdown'
    )
    run.migas_exit(SystemExit(0))
    fake_migas.add_breadcrumb.assert_called_once()
