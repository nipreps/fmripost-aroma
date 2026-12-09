"""Tests for telemetry, debugging hooks, and the lazy imports of fmripost_aroma modules.

No test here sends telemetry: ``sentry_sdk`` and ``migas`` are replaced with mocks.
"""

import ast
import atexit
import importlib
import sys
import types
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
def test_package_imports_resolve(path, module, name):
    """Every fmripost_aroma module and name imported anywhere in the package exists."""
    mod = importlib.import_module(module)
    if name is not None and name != '*' and not hasattr(mod, name):
        # ``from package import submodule``
        importlib.import_module(f'{module}.{name}')


def test_run_lazy_imports_exist():
    """The modules and functions that cli/run.py imports inside functions exist."""
    from fmripost_aroma.utils.debug import setup_exceptionhook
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
    from fmripost_aroma.utils.debug import setup_exceptionhook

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
    fake_migas.add_breadcrumb.assert_called_once_with(
        'nipreps/fmripost-aroma',
        fmripost_aroma.__version__,
        status='R',
        status_desc='workflow start',
    )
    # run.migas_exit reports the exit, so migas does not track it a second time
    fake_migas.track_exit.assert_not_called()
    assert registered == [run.migas_exit]

    # The registered exit hook reports the failure
    fake_migas.add_breadcrumb.reset_mock()
    monkeypatch.setattr(run, 'EXITCODE', 1)
    run.migas_exit()
    assert fake_migas.add_breadcrumb.call_args.kwargs['status'] == 'F'


def test_main_reports_failed_run(monkeypatch, tmp_path, fake_telemetry):
    """A run whose workflow fails to execute is reported to migas as failed, not successful."""
    from fmripost_aroma.cli import workflow
    from fmripost_aroma.reports import core
    from fmripost_aroma.utils import bids
    from fmripost_aroma.utils.docs import mock_config

    _, fake_migas = fake_telemetry
    monkeypatch.setattr(workflow, 'build_boilerplate', lambda *args: None)
    monkeypatch.setattr(core, 'generate_reports', lambda **kwargs: [])
    monkeypatch.setattr(run, '_fsl_version', lambda: None)
    for func in ('write_derivative_description', 'write_model_files', 'write_bidsignore'):
        monkeypatch.setattr(bids, func, lambda *args, **kwargs: None)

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

    # sys.exit() records no exception, so migas_exit must learn of the failure from EXITCODE
    monkeypatch.delattr(sys, 'last_type', raising=False)
    monkeypatch.delattr(sys, 'last_exc', raising=False)
    fake_migas.add_breadcrumb.reset_mock()
    run.migas_exit()
    fake_migas.add_breadcrumb.assert_called_once_with(
        'nipreps/fmripost-aroma',
        fmripost_aroma.__version__,
        status='F',
        status_desc='Completed with exitcode 1',
    )


def test_migas_exit_uncaught_exception(monkeypatch, fake_telemetry):
    """migas_exit sends an uncaught exception as JSON-serializable strings."""
    import json

    _, fake_migas = fake_telemetry
    error = OSError('No space left on device')
    monkeypatch.setattr(sys, 'last_type', type(error), raising=False)
    monkeypatch.setattr(sys, 'last_value', error, raising=False)
    monkeypatch.setattr(run, 'EXITCODE', 0)

    run.migas_exit()
    fake_migas.add_breadcrumb.assert_called_once_with(
        'nipreps/fmripost-aroma',
        fmripost_aroma.__version__,
        status='F',
        status_desc='Finished with error(s)',
        error_type='OSError',
        error_desc='No space left on device',
    )
    json.dumps(fake_migas.add_breadcrumb.call_args.kwargs)
