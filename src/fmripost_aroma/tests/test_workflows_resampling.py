"""Tests for fmripost_aroma.workflows.resampling (workflow construction)."""

from pathlib import Path

import pytest

from fmripost_aroma.utils.collect import RunInputs
from fmripost_aroma.utils.planning import SpacePlan, StcDecision
from fmripost_aroma.workflows.resampling import get_target_ref, init_bold_resample_wf

METADATA = {
    'RepetitionTime': 2.0,
    'SliceTiming': [0.0, 1.0, 0.5, 1.5],
    'PhaseEncodingDirection': 'j-',
    'TotalReadoutTime': 0.05,
}
STC = StcDecision(apply=True, tzero=0.75, slice_timing=(0.0, 1.0, 0.5, 1.5), source='sidecars')
NO_STC = StcDecision(apply=False, tzero=None, slice_timing=None, source='sidecars')


@pytest.fixture
def files(tmp_path):
    names = [
        'bold.nii.gz',
        'hmc.txt',
        'run2session.txt',
        'session2anat.txt',
        'anat2mni6.h5',
        'mask.nii.gz',
        'run2fmap.txt',
        'coeff.nii.gz',
        'target.nii.gz',
    ]
    for name in names:
        (tmp_path / name).write_text('')

    return {name.split('.')[0]: str(tmp_path / name) for name in names}


def _run_inputs(files, **kwargs):
    values = {
        'bold_file': files['bold'],
        'entities': {'subject': '01', 'task': 'rest'},
        'hmc': files['hmc'],
        'coreg_chain': (files['run2session'], files['session2anat']),
        'bold_mask': files['mask'],
        'anat2std': {'MNI152NLin6Asym': files['anat2mni6']},
    }
    values.update(kwargs)
    return RunInputs(**values)


def _plan(files, action='generate'):
    return SpacePlan(
        space='MNI152NLin6Asym',
        spec={'res': '2'},
        action=action,
        kind='template',
        anat2std=files['anat2mni6'],
    )


def _build(files, **kwargs):
    arguments = {
        'bold_file': files['bold'],
        'metadata': METADATA,
        'run_inputs': _run_inputs(files),
        'plan': _plan(files),
        'target_ref': files['target'],
        'stc': STC,
        'stc_skip_vols': 2,
        'jacobian': False,
        'omp_nthreads': 4,
        'mem_gb': 3.5,
    }
    arguments.update(kwargs)
    return init_bold_resample_wf(**arguments)


def test_resample_wf_with_stc(files):
    workflow = _build(files)
    nodes = set(workflow.list_node_names())
    assert {'slice_timing_correction', 'copy_xform', 'resample', 'resample_mask'} <= nodes

    stc = workflow.get_node('slice_timing_correction')
    assert stc.inputs.tzero == 0.75
    assert stc.inputs.ignore == 2
    assert stc.inputs.slice_timing == [0.0, 1.0, 0.5, 1.5]
    assert stc.inputs.tr == '2.0s'
    assert stc.inputs.slice_encoding_direction == 'k'

    resample = workflow.get_node('resample')
    assert resample.inputs.hmc_xfm == files['hmc']
    assert resample.inputs.coreg_xfms == [files['run2session'], files['session2anat']]
    assert resample.inputs.anat2std_xfm == files['anat2mni6']
    assert resample.inputs.nthreads == 4
    assert resample.n_procs == 4
    assert resample.mem_gb == 3.5
    assert not resample.inputs.jacobian

    mask = workflow.get_node('resample_mask')
    assert mask.inputs.transforms == [
        files['run2session'],
        files['session2anat'],
        files['anat2mni6'],
    ]
    assert mask.inputs.order == 0
    assert 'slice-time corrected to 0.75s' in workflow.__desc__


def test_resample_wf_without_stc(files):
    workflow = _build(files, stc=NO_STC, stc_skip_vols=None)
    nodes = set(workflow.list_node_names())
    assert 'slice_timing_correction' not in nodes
    assert {'validate_bold', 'resample', 'resample_mask'} <= nodes
    assert 'slice-time' not in workflow.__desc__


def test_resample_wf_with_fieldmap(files):
    run_inputs = _run_inputs(
        files,
        fmap_id='auto00000',
        run2fmap=files['run2fmap'],
        fieldmap={'coeffs': [files['coeff']]},
    )
    workflow = _build(files, run_inputs=run_inputs, jacobian=True, fallback_trt=0.04)
    resample = workflow.get_node('resample')
    assert resample.inputs.run2fmap_xfm == files['run2fmap']
    assert resample.inputs.fmap_coeffs == [files['coeff']]
    assert resample.inputs.jacobian
    assert resample.inputs.fallback_trt == 0.04
    assert 'fieldmap auto00000, with Jacobian modulation' in workflow.__desc__


def test_resample_wf_requires_dummy_scans_for_stc(files):
    with pytest.raises(ValueError, match='requires the number of dummy scans'):
        _build(files, stc_skip_vols=None)


def test_resample_wf_rejects_collected_space(files):
    with pytest.raises(ValueError, match='planned to be collected'):
        _build(files, plan=_plan(files, action='collect'))


def test_get_target_ref():
    target = get_target_ref(
        SpacePlan(space='MNI152NLin6Asym', spec={'res': '2'}, action='generate', kind='template')
    )
    assert Path(target).name == 'tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz'
    assert Path(target).exists()

    with pytest.raises(NotImplementedError):
        get_target_ref(SpacePlan(space='T1w', spec={}, action='generate', kind='anat'))
