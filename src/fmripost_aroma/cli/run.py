# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2023 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""fMRI preprocessing workflow."""

from fmripost_aroma import config

EXITCODE: int = -1


def main():
    """Entry point."""

    from fmripost_aroma.cli.parser import parse_args

    parse_args()

    # Code Carbon
    carbon_tracker = None
    if config.execution.track_carbon:
        from codecarbon import OfflineEmissionsTracker

        country_iso_code = config.execution.country_code
        config.loggers.workflow.log(25, 'CodeCarbon tracker started ...')
        config.loggers.workflow.log(25, f'Using country_iso_code: {country_iso_code}')
        config.loggers.workflow.log(25, f'Saving logs at: {config.execution.log_dir}')

        carbon_tracker = OfflineEmissionsTracker(
            output_dir=config.execution.log_dir, country_iso_code=country_iso_code
        )
        carbon_tracker.start()

    if 'pdb' in config.execution.debug:
        from fmripost_aroma.utils.debug import setup_exceptionhook

        setup_exceptionhook()
        config.nipype.plugin = 'Linear'

    if config.execution.notrack or config.execution.debug:
        _run(sentry_sdk=None, carbon_tracker=carbon_tracker)
        return

    import sentry_sdk

    from fmripost_aroma.utils.telemetry import sentry_setup, setup_migas

    sentry_setup()
    # migas_exit reports the exit status, so migas does not need to track the exit too
    setup_migas(init_ping=True, exit_ping=False)

    # Report the exit here, not from an atexit hook: migas sends each breadcrumb from a new
    # thread pool, which Python refuses to start once the interpreter is shutting down.
    try:
        _run(sentry_sdk=sentry_sdk, carbon_tracker=carbon_tracker)
    except BaseException as exc:
        migas_exit(exc)
        raise

    migas_exit()


def _run(*, sentry_sdk, carbon_tracker):
    """Build and run the workflow, then exit with its status."""
    import gc
    import sys
    from multiprocessing import Manager, Process
    from os import EX_SOFTWARE
    from pathlib import Path

    from fmripost_aroma.cli.workflow import build_workflow
    from fmripost_aroma.utils.bids import (
        write_bidsignore,
        write_derivative_description,
        write_model_files,
    )

    # CRITICAL Save the config to a file. This is necessary because the execution graph
    # is built as a separate process to keep the memory footprint low. The most
    # straightforward way to communicate with the child process is via the filesystem.
    config_file = config.execution.work_dir / config.execution.run_uuid / 'config.toml'
    config_file.parent.mkdir(exist_ok=True, parents=True)
    config.to_filename(config_file)

    # CRITICAL Call build_workflow(config_file, retval) in a subprocess.
    # Because Python on Linux does not ever free virtual memory (VM), running the
    # workflow construction jailed within a process preempts excessive VM buildup.
    if 'pdb' not in config.execution.debug:
        with Manager() as mgr:
            retval = mgr.dict()
            p = Process(target=build_workflow, args=(str(config_file), retval))
            p.start()
            p.join()
            retval = dict(retval.items())  # Convert to base dictionary

            if p.exitcode:
                retval['return_code'] = p.exitcode

    else:
        retval = build_workflow(str(config_file), {})

    global EXITCODE
    EXITCODE = retval.get('return_code', 0)
    fmripost_aroma_wf = retval.get('workflow', None)

    # CRITICAL Load the config from the file. This is necessary because the ``build_workflow``
    # function executed constrained in a process may change the config (and thus the global
    # state of fMRIPost-AROMA).
    config.load(config_file)

    if config.execution.reports_only:
        sys.exit(int(EXITCODE > 0))

    if fmripost_aroma_wf and config.execution.write_graph:
        fmripost_aroma_wf.write_graph(graph2use='colored', format='svg', simple_form=True)

    EXITCODE = EXITCODE or (fmripost_aroma_wf is None) * EX_SOFTWARE
    if EXITCODE != 0:
        sys.exit(EXITCODE)

    # Generate boilerplate
    with Manager() as mgr:
        from fmripost_aroma.cli.workflow import build_boilerplate

        p = Process(target=build_boilerplate, args=(str(config_file), fmripost_aroma_wf))
        p.start()
        p.join()

    if config.execution.boilerplate_only:
        sys.exit(int(EXITCODE > 0))

    # Clean up master process before running workflow, which may create forks
    gc.collect()

    # Sentry tracking
    if sentry_sdk is not None:
        with sentry_sdk.configure_scope() as scope:
            scope.set_tag('run_uuid', config.execution.run_uuid)
            scope.set_tag('npart', len(config.execution.participant_label))
        sentry_sdk.add_breadcrumb(message='fMRIPost-AROMA started', level='info')
        sentry_sdk.capture_message('fMRIPost-AROMA started', level='info')

    config.loggers.workflow.log(
        15,
        '\n'.join(['fMRIPost-AROMA config:'] + [f'\t\t{s}' for s in config.dumps().splitlines()]),
    )
    config.loggers.workflow.log(25, 'fMRIPost-AROMA started!')
    errno = 1  # Default is error exit unless otherwise set
    try:
        fmripost_aroma_wf.run(**config.nipype.get_plugin())
    except Exception as e:
        if not config.execution.notrack:
            from fmripost_aroma.utils.telemetry import process_crashfile

            crashfolders = [
                config.execution.output_dir / f'sub-{s}' / 'log' / config.execution.run_uuid
                for s in config.execution.participant_label
            ]
            for crashfolder in crashfolders:
                for crashfile in crashfolder.glob('crash*.*'):
                    process_crashfile(crashfile)

            if sentry_sdk is not None and 'Workflow did not execute cleanly' not in str(e):
                sentry_sdk.capture_exception(e)

        config.loggers.workflow.critical('fMRIPost-AROMA failed: %s', e)
        raise

    else:
        config.loggers.workflow.log(25, 'fMRIPost-AROMA finished successfully!')
        if sentry_sdk is not None:
            success_message = 'fMRIPost-AROMA finished without errors'
            sentry_sdk.add_breadcrumb(message=success_message, level='info')
            sentry_sdk.capture_message(success_message, level='info')

        # Bother users with the boilerplate only iff the workflow went okay.
        boiler_file = config.execution.output_dir / 'logs' / 'CITATION.md'
        if boiler_file.exists():
            if config.environment.exec_env in (
                'singularity',
                'docker',
                'fmripost_aroma-docker',
            ):
                boiler_file = Path('<OUTPUT_PATH>') / boiler_file.relative_to(
                    config.execution.output_dir
                )

            config.loggers.workflow.log(
                25,
                'Works derived from this fMRIPost-AROMA execution should include the '
                f'boilerplate text found in {boiler_file}.',
            )

        errno = 0
    finally:
        # Code Carbon
        if config.execution.track_carbon:
            emissions: float = carbon_tracker.stop()
            config.loggers.workflow.log(25, 'CodeCarbon tracker has stopped.')
            config.loggers.workflow.log(25, f'Saving logs at: {config.execution.log_dir}')
            config.loggers.workflow.log(25, f'Carbon emissions: {emissions} kg')

        from fmripost_aroma.reports.core import generate_reports

        # Generate reports phase
        failed_reports = generate_reports(
            subject_list=config.execution.participant_label,
            output_dir=config.execution.output_dir,
            run_uuid=config.execution.run_uuid,
        )
        write_derivative_description(
            input_dir=config.execution.bids_dir,
            output_dir=config.execution.output_dir,
            dataset_links=config.execution.dataset_links,
        )
        write_model_files(
            config.execution.output_dir,
            melodic_dim=config.workflow.melodic_dim,
            melodic_seed=config.seeds.melodic_seed,
            fsl_version=_fsl_version(),
        )
        write_bidsignore(config.execution.output_dir)

        if sentry_sdk is not None and failed_reports:
            sentry_sdk.capture_message(
                f'Report generation failed for {failed_reports} subjects',
                level='error',
            )
        EXITCODE = int((errno + len(failed_reports)) > 0)
        sys.exit(EXITCODE)


def _fsl_version():
    """Return the version of FSL, or None if it is not installed."""
    from nipype.interfaces import fsl

    try:
        return fsl.Info.version()
    except Exception:  # noqa: BLE001
        return None


def migas_exit(exc: BaseException | None = None) -> None:
    """Send a final breadcrumb to the migas server, reporting how the run ended.

    ``exc`` is the exception that ended the run, if any, including the ``SystemExit``
    raised by ``sys.exit()``. ``main`` calls this before the interpreter starts shutting
    down, because migas cannot send a breadcrumb from an ``atexit`` hook.
    """
    from fmripost_aroma.utils.telemetry import send_breadcrumb

    if exc is None or (isinstance(exc, SystemExit) and exc.code in (None, 0)):
        migas_kwargs = {'status': 'C', 'status_desc': 'Success'}
    elif isinstance(exc, SystemExit):
        migas_kwargs = {'status': 'F', 'status_desc': f'Completed with exitcode {exc.code}'}
    elif isinstance(exc, KeyboardInterrupt):
        migas_kwargs = {'status': 'S', 'status_desc': 'Suspended'}
    else:
        # migas sends the breadcrumb as JSON, so the exception is sent as strings
        migas_kwargs = {
            'status': 'F',
            'status_desc': 'Finished with error(s)',
            'error_type': type(exc).__name__,
            'error_desc': str(exc),
        }

    try:
        send_breadcrumb(**migas_kwargs)
    except Exception:  # noqa: BLE001
        # Telemetry must never change how the run ends
        config.loggers.cli.debug('Could not send the final migas breadcrumb', exc_info=True)


if __name__ == '__main__':
    raise RuntimeError(
        'fmripost_aroma/cli/run.py should not be run directly;\n'
        'Please `pip install` fmripost_aroma and use the `fmripost_aroma` command'
    )
