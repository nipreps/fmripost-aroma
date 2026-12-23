"""Run-level helpers, bound to fMRIPost-AROMA's configuration.

The helpers are shared by every fMRIPost tool, in :mod:`fmripost.workflows.runs`,
and take their settings as arguments. The functions here pass them fMRIPost-AROMA's
settings, from :mod:`fmripost_aroma.config` and :mod:`fmripost_aroma.utils.processing`.
"""

from fmripost.workflows import runs as _runs
from fmripost.workflows.runs import (
    Generation,
    absorb_desc,
    get_nss,
    init_generate_wf,
    space_slug,
    space_sources,
    target_shape,
)

from fmripost_aroma import config
from fmripost_aroma.utils import processing

__all__ = [
    'Generation',
    'absorb_desc',
    'bold_filters',
    'clean_datasinks',
    'collect_bold_files',
    'estimator_methods',
    'fmriprep_dirs',
    'get_nss',
    'init_generate_wf',
    'init_space_buffers',
    'log_run_inputs',
    'resolve_generation',
    'space_slug',
    'space_sources',
    'target_shape',
    'warn_or_raise',
]


def bold_filters(subject_id):
    """Build the BIDS filters that select a subject's BOLD runs.

    See :func:`fmripost.workflows.runs.bold_filters`.
    """
    return _runs.bold_filters(
        subject_id,
        bids_filters=config.execution.bids_filters,
        task_id=config.execution.task_id,
        session_label=config.execution.session_label,
        echo_idx=config.execution.echo_idx,
    )


def collect_bold_files(subject_id):
    """List the BOLD runs of a subject to postprocess.

    See :func:`fmripost.workflows.runs.collect_bold_files`.
    """
    return _runs.collect_bold_files(
        subject_id,
        bids_dir=config.execution.bids_dir,
        processing_space=processing.PROCESSING_SPACE,
        layout=config.execution.layout,
        derivatives=config.execution.derivatives,
        bids_filters=config.execution.bids_filters,
        task_id=config.execution.task_id,
        session_label=config.execution.session_label,
        echo_idx=config.execution.echo_idx,
    )


def fmriprep_dirs():
    """Return the fMRIPrep derivatives datasets to collect runs' inputs from."""
    return _runs.fmriprep_dirs(
        bids_dir=config.execution.bids_dir,
        derivatives=config.execution.derivatives,
    )


def _generation_settings():
    """Return the settings that decide how BOLD series are generated."""
    return {
        'layout': config.execution.layout,
        'force': config.workflow.force or (),
        'ignore': config.workflow.ignore or (),
        'slice_time_ref': config.workflow.slice_time_ref,
    }


def init_space_buffers(workflow, **kwargs):
    """Add one buffer per planned space, holding its BOLD series and brain mask.

    See :func:`fmripost.workflows.runs.init_space_buffers`.
    """
    return _runs.init_space_buffers(workflow, **kwargs, **_generation_settings())


def resolve_generation(**kwargs):
    """Resolve how fMRIPrep processed a run, from its records, --force and --ignore.

    See :func:`fmripost.workflows.runs.resolve_generation`.
    """
    return _runs.resolve_generation(**kwargs, **_generation_settings())


def estimator_methods(*, run_inputs, bold_file, configs):
    """Find the method of the fieldmap estimator fMRIPrep applied to a run.

    See :func:`fmripost.workflows.runs.estimator_methods`.
    """
    return _runs.estimator_methods(
        run_inputs=run_inputs,
        bold_file=bold_file,
        configs=configs,
        layout=config.execution.layout,
    )


def log_run_inputs(run_inputs):
    """Log the derivatives collected for a run, and save them in the log directory."""
    _runs.log_run_inputs(
        run_inputs,
        output_dir=config.execution.output_dir,
        run_uuid=config.execution.run_uuid,
    )


def clean_datasinks(workflow, source_file=None):
    """Make every DataSink of ``workflow`` write to the output directory.

    See :func:`fmripost.workflows.runs.clean_datasinks`.
    """
    return _runs.clean_datasinks(workflow, source_file, output_dir=config.execution.output_dir)


def warn_or_raise(message):
    """Log a failed check as a warning, or raise it as an error with --error-on-warnings."""
    _runs.warn_or_raise(message, error=config.workflow.err_on_warn)
