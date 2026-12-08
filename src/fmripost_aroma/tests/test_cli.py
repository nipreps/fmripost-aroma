"""Command-line interface tests.

The integration tests run fMRIPost-AROMA end to end on sub-01 run-01 of ds000005, with
fMRIPrep 23.2.2 outputs from https://gin.g-node.org/nipreps-data/ds000005-fmriprep
(see ``fetch_test_data``):

- derivatives only: the MNI152NLin6Asym series and the confounds fMRIPrep wrote;
- raw BIDS plus full fMRIPrep outputs: the same inputs, with the raw dataset;
- raw BIDS plus minimal fMRIPrep outputs (no confounds, no preprocessed series):
  the series is generated from the raw BOLD with nipost, and the motion confounds are
  rebuilt from fMRIPrep's head-motion transforms.
"""

import os
import sys
from unittest.mock import patch

import nibabel as nb
import numpy as np
import pytest

from fmripost_aroma.cli import run
from fmripost_aroma.cli.parser import parse_args
from fmripost_aroma.cli.workflow import build_boilerplate, build_workflow
from fmripost_aroma.reports.core import generate_reports
from fmripost_aroma.tests.utils import check_generated_files, get_test_data_path
from fmripost_aroma.utils.bids import write_derivative_description

RUN = 'sub-01_task-mixedgamblestask_run-01'
DENOISING = ['--denoising-method', 'aggr', 'nonaggr', 'orthaggr', '--melodic-seed', '42']
# A fixed, small decomposition cuts MELODIC from about 6.5 to 1.5 minutes. The scenario
# without raw data keeps MELODIC's own dimensionality estimate.
FAST_MELODIC = ['--melodic-dimensionality', '10']


@pytest.mark.integration
@pytest.mark.ds000005_deriv_only
def test_ds000005_deriv_only(ds000005, output_dir, working_dir):
    """Run on fMRIPrep's outputs alone, which include the MNI152NLin6Asym series."""
    test_name = 'test_ds000005_deriv_only'
    parameters = [
        str(ds000005 / 'fmriprep'),
        str(output_dir / test_name),
        'participant',
        '--work-dir',
        str(working_dir),
        *DENOISING,
    ]
    _run_and_generate(test_name=test_name, parameters=parameters)


@pytest.mark.integration
@pytest.mark.ds000005_deriv_and_raw
def test_ds000005_deriv_and_raw(ds000005, output_dir, working_dir):
    """Run on the raw dataset with fMRIPrep's full outputs."""
    test_name = 'test_ds000005_deriv_and_raw'
    parameters = [
        str(ds000005 / 'raw'),
        str(output_dir / test_name),
        'participant',
        '--derivatives',
        f'fmriprep={ds000005 / "fmriprep"}',
        '--work-dir',
        str(working_dir),
        *DENOISING,
        *FAST_MELODIC,
    ]
    _run_and_generate(test_name=test_name, parameters=parameters)


@pytest.mark.integration
@pytest.mark.ds000005_minimal_and_raw
def test_ds000005_minimal_and_raw(ds000005, output_dir, working_dir, tmp_path):
    """Run on the raw dataset with fMRIPrep's minimal-level outputs."""
    test_name = 'test_ds000005_minimal_and_raw'
    minimal = _minimal_derivatives(ds000005 / 'fmriprep', tmp_path / 'fmriprep_minimal')
    parameters = [
        str(ds000005 / 'raw'),
        str(output_dir / test_name),
        'participant',
        '--derivatives',
        f'fmriprep={minimal}',
        '--work-dir',
        str(working_dir),
        # fMRIPrep 23.2.2 wrote no fmriprep.toml to say whether it corrected slice timing
        '--fmriprep-stc',
        'off',
        *DENOISING,
        *FAST_MELODIC,
    ]
    _run_and_generate(test_name=test_name, parameters=parameters)


def _minimal_derivatives(fmriprep_dir, out_dir):
    """Link the files fMRIPrep writes at ``--level minimal`` into ``out_dir``.

    That leaves out the confounds and every preprocessed series. fMRIPrep 23.2.2 did not
    write the boldref-space brain mask that newer versions do, so a stand-in is made by
    moving the anatomical brain mask into boldref space.
    """
    import nitransforms as nt

    for path in fmriprep_dir.rglob('*'):
        name = path.name
        if (
            path.is_dir()
            or 'desc-confounds' in name
            or (path.parent.name == 'func' and '_space-' in name)
        ):
            continue

        target = out_dir / path.relative_to(fmriprep_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path)

    func = out_dir / 'sub-01' / 'func'
    boldref = nb.load(func / f'{RUN}_desc-coreg_boldref.nii.gz')
    coreg = nt.linear.load(
        func / f'{RUN}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
        fmt='itk',
    )
    # The inverse of boldref-to-T1w moves the T1w mask onto the boldref grid
    resampled = nt.resampling.apply(
        ~coreg,
        nb.load(out_dir / 'sub-01' / 'anat' / 'sub-01_desc-brain_mask.nii.gz'),
        reference=boldref,
        order=1,
    )
    mask = (np.asanyarray(resampled.dataobj) > 0.5).astype('u1')
    nb.Nifti1Image(mask, boldref.affine).to_filename(func / f'{RUN}_desc-brain_mask.nii.gz')
    return out_dir


def _run_and_generate(test_name, parameters, test_main=True):
    from fmripost_aroma import config

    parameters.append('--clean-workdir')
    parameters.append('--stop-on-first-crash')
    parameters.append('--notrack')
    parameters.append('-v')

    if test_main:
        # This runs, but for some reason doesn't count toward coverage.
        argv = ['fmripost_aroma'] + parameters
        with patch.object(sys, 'argv', argv):
            with pytest.raises(SystemExit) as e:
                run.main()

            assert e.value.code == 0
    else:
        # XXX: I want to drop this option and use the main function,
        # but the main function doesn't track coverage correctly.
        parse_args(parameters)
        config_file = config.execution.work_dir / f'config-{config.execution.run_uuid}.toml'
        config.loggers.cli.warning(f'Saving config file to {config_file}')
        config.to_filename(config_file)

        retval = build_workflow(config_file, retval={})
        wf = retval['workflow']
        wf.run()
        write_derivative_description(
            input_dir=config.execution.bids_dir,
            output_dir=config.execution.output_dir,
            dataset_links={},
        )

        build_boilerplate(str(config_file), wf)
        session_list = (
            config.execution.bids_filters.get('session') if config.execution.bids_filters else None
        )
        generate_reports(
            subject_list=config.execution.participant_label,
            output_dir=config.execution.output_dir,
            run_uuid=config.execution.run_uuid,
            session_list=session_list,
        )

    output_list_file = os.path.join(get_test_data_path(), f'{test_name}_outputs.txt')
    check_generated_files(config.execution.output_dir, output_list_file)
