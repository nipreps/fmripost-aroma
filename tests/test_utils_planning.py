"""Tests for fmripost_aroma.utils.planning."""

import warnings

import pytest
from sdcflows.fieldmaps import EstimatorType

from fmripost_aroma.utils.collect import RunInputs
from fmripost_aroma.utils.planning import (
    RunPlan,
    compute_tzero,
    newest_fmriprep_configs,
    override_from,
    plan_run,
    resolve_dummy_scans,
    resolve_jacobian,
    resolve_stc,
    select_fmriprep_configs,
    space_kind,
)

MNI6 = ('MNI152NLin6Asym', {'res': '2'})
MNI09 = ('MNI152NLin2009cAsym', {})
SLICE_TIMING = [0.0, 0.5, 1.0, 1.5]


@pytest.fixture(autouse=True)
def _processing_space(monkeypatch):
    """Run these tests with the processing space of ICA-AROMA (MNI152NLin6Asym, 2 mm).

    The shared modules are the same in every fMRIPost pipeline; only
    :mod:`fmripost_aroma.utils.processing` differs, so it is pinned here.
    """
    from fmripost_aroma.utils import processing

    monkeypatch.setattr(processing, 'PROCESSING_SPACE', ('MNI152NLin6Asym', {'res': '2'}))
    monkeypatch.setattr(processing, 'REQUIRED_REFERENCES', ())


def _run_inputs(**kwargs):
    """Return the inputs of a run with everything needed to generate any space."""
    values = {
        'bold_file': 'sub-01_task-rest_bold.nii.gz',
        'entities': {'subject': '01', 'task': 'rest'},
        'hmc': 'hmc.txt',
        'coreg_chain': ('run2anat.txt',),
        'boldrefs': {'run': 'coreg_boldref.nii.gz'},
        'bold_mask': 'boldref_mask.nii.gz',
        'anat2std': {
            'MNI152NLin6Asym': 'anat2mni6.h5',
            'MNI152NLin2009cAsym': 'anat2mni09.h5',
            'MNIPediatricAsym+1': 'anat2ped.h5',
        },
        'anat': {'t1w_preproc': 'T1w.nii.gz', 'mask': 'T1w_mask.nii.gz'},
    }
    values.update(kwargs)
    return RunInputs(**values)


def _preproc(*keys):
    return {key: {'bold': f'{key}_bold.nii.gz', 'mask': f'{key}_mask.nii.gz'} for key in keys}


# plan_run


def test_plan_collect_requested_processing_space():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI6], has_raw_bold=False)

    [mni6] = plan.spaces
    assert mni6.action == 'collect'
    assert mni6.kind == 'template'
    assert not mni6.internal
    assert mni6.bold == 'MNI152NLin6Asym:res-2_bold.nii.gz'
    assert mni6.mask == 'MNI152NLin6Asym:res-2_mask.nii.gz'
    assert plan.processing is mni6
    assert plan.outputs == (mni6,)
    assert plan.generated == ()
    assert not plan.needs_raw


def test_plan_adds_internal_processing_space():
    run_inputs = _run_inputs(
        preproc=_preproc('MNI152NLin6Asym:res-2', 'MNI152NLin2009cAsym'),
    )
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=False)

    assert [p.key for p in plan.spaces] == ['MNI152NLin2009cAsym', 'MNI152NLin6Asym:res-2']
    assert plan.processing.internal
    assert [p.key for p in plan.outputs] == ['MNI152NLin2009cAsym']
    assert all(p.action == 'collect' for p in plan.spaces)


def test_plan_deduplicates_requested_spaces():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI6, ('MNI152NLin6Asym', {'res': '2'})], has_raw_bold=True)

    assert len(plan.spaces) == 1


def test_plan_resolution_spellings_are_one_space():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [('MNI152NLin6Asym', {'res': '02'})], has_raw_bold=False)

    [mni6] = plan.spaces
    assert not mni6.internal
    assert mni6.action == 'collect'
    assert mni6.spec == {'res': '02'}
    assert plan.processing is mni6


def test_plan_generate_template():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=True)

    mni09 = plan.outputs[0]
    assert mni09.action == 'generate'
    assert mni09.kind == 'template'
    assert mni09.anat2std == 'anat2mni09.h5'
    assert mni09.bold is None
    assert plan.processing.action == 'collect'
    assert plan.generated == (mni09,)
    assert plan.needs_raw


def test_plan_multi_echo_collects_only():
    """A multi-echo run's spaces are collected, never generated from one raw echo."""
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI6], has_raw_bold=True, multi_echo=True)
    assert plan.processing.action == 'collect'

    with pytest.raises(ValueError, match=r'MNI152NLin2009cAsym: missing single-echo raw BOLD'):
        plan_run(run_inputs, [MNI09], has_raw_bold=True, multi_echo=True)

    with pytest.raises(ValueError, match='single-echo raw BOLD'):
        plan_run(
            run_inputs,
            [MNI6],
            has_raw_bold=True,
            multi_echo=True,
            force_resample=True,
        )


def test_plan_generate_template_with_cohort():
    space = ('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    plan = plan_run(_run_inputs(), [space], has_raw_bold=True)

    pediatric = plan.outputs[0]
    assert pediatric.key == 'MNIPediatricAsym:cohort-1:res-2'
    assert pediatric.anat2std == 'anat2ped.h5'


def test_plan_generate_when_mask_missing():
    run_inputs = _run_inputs(preproc={'MNI152NLin6Asym:res-2': {'bold': 'bold.nii.gz'}})
    plan = plan_run(run_inputs, [MNI6], has_raw_bold=True)

    assert plan.processing.action == 'generate'
    assert plan.processing.anat2std == 'anat2mni6.h5'


@pytest.mark.parametrize('space', ['T1w', 'anat'])
def test_plan_generate_anat(space):
    plan = plan_run(_run_inputs(), [(space, {})], has_raw_bold=True)

    anat = plan.outputs[0]
    assert anat.action == 'generate'
    assert anat.kind == 'anat'
    assert anat.anat2std is None


def test_plan_anat_accepts_t2w_reference():
    run_inputs = _run_inputs(anat={'t2w_preproc': 'T2w.nii.gz', 'mask': 'T2w_mask.nii.gz'})
    plan = plan_run(run_inputs, [('anat', {})], has_raw_bold=True)
    assert plan.outputs[0].action == 'generate'

    with pytest.raises(ValueError, match='T1w: missing preprocessed anatomical reference'):
        plan_run(run_inputs, [('T1w', {})], has_raw_bold=True)


@pytest.mark.parametrize('space', ['func', 'run', 'bold', 'boldref'])
def test_plan_generate_func(space):
    # func spaces need neither the coregistration chain nor the anatomical reference
    run_inputs = _run_inputs(
        coreg_chain=None,
        anat={},
        preproc=_preproc('MNI152NLin6Asym:res-2'),
    )
    plan = plan_run(run_inputs, [(space, {})], has_raw_bold=True)

    # Every func-kind space is planned as "func"
    func = next(p for p in plan.spaces if p.space == 'func')
    assert func.action == 'generate'
    assert func.kind == 'func'
    assert not func.internal


def test_plan_func_spaces_are_one_space():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(
        run_inputs,
        [('func', {}), ('boldref', {}), ('run', {}), ('bold', {})],
        has_raw_bold=True,
    )
    assert [p.key for p in plan.spaces] == ['func', 'MNI152NLin6Asym:res-2']


def test_plan_func_processing_space(monkeypatch):
    """A pipeline that runs in the BOLD reference plans it as "func", internal by default."""
    from fmripost_aroma.utils import processing

    monkeypatch.setattr(processing, 'PROCESSING_SPACE', ('boldref', {}))
    plan = plan_run(_run_inputs(), [MNI6], has_raw_bold=True)
    assert plan.processing.key == 'func'
    assert plan.processing.internal
    assert [p.key for p in plan.outputs] == ['MNI152NLin6Asym:res-2']


def test_plan_required_references(monkeypatch):
    """Required references are planned as internal unless requested."""
    from fmripost_aroma.utils import processing

    monkeypatch.setattr(processing, 'REQUIRED_REFERENCES', (MNI09,))
    plan = plan_run(_run_inputs(), [('T1w', {})], has_raw_bold=True)
    assert {p.key: p.internal for p in plan.spaces} == {
        'T1w': False,
        'MNI152NLin6Asym:res-2': True,
        'MNI152NLin2009cAsym': True,
    }

    plan = plan_run(_run_inputs(), [MNI09], has_raw_bold=True)
    assert {p.key: p.internal for p in plan.spaces} == {
        'MNI152NLin2009cAsym': False,
        'MNI152NLin6Asym:res-2': True,
    }


def test_plan_anat_requires_brain_mask():
    run_inputs = _run_inputs(anat={'t1w_preproc': 'T1w.nii.gz'})
    with pytest.raises(ValueError, match='T1w: missing anatomical brain mask'):
        plan_run(run_inputs, [('T1w', {})], has_raw_bold=True)


@pytest.mark.parametrize(
    ('space', 'needs_boldref'),
    [
        (('T1w', {}), True),
        (MNI09, True),
        (('MNI152NLin2009cAsym', {'res': 'native'}), True),
        (('MNI152NLin2009cAsym', {'res': '2'}), False),
    ],
)
def test_plan_native_resolution_requires_coreg_boldref(space, needs_boldref):
    """The BOLD reference gives the resolution of native-resolution grids."""
    run_inputs = _run_inputs(boldrefs={}, preproc=_preproc('MNI152NLin6Asym:res-2'))
    if needs_boldref:
        with pytest.raises(ValueError, match='missing coregistration BOLD reference'):
            plan_run(run_inputs, [space], has_raw_bold=True)
    else:
        plan = plan_run(run_inputs, [space], has_raw_bold=True)
        assert plan.outputs[0].action == 'generate'


def test_plan_func_requires_coreg_boldref():
    run_inputs = _run_inputs(boldrefs={'hmc': 'hmc_boldref.nii.gz'})
    with pytest.raises(ValueError, match='func: missing coregistration BOLD reference'):
        plan_run(run_inputs, [('func', {})], has_raw_bold=True)


def test_plan_collects_func_space():
    run_inputs = _run_inputs(preproc=_preproc('func', 'MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [('func', {})], has_raw_bold=False)

    assert all(p.action == 'collect' for p in plan.spaces)


def test_plan_force_resample():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2', 'T1w'))
    plan = plan_run(run_inputs, [('T1w', {})], has_raw_bold=True, force_resample=True)

    assert all(p.action == 'generate' for p in plan.spaces)
    assert all(p.bold is None for p in plan.spaces)


def test_plan_force_resample_without_raw_bold():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    with pytest.raises(ValueError, match='resampling was forced') as excinfo:
        plan_run(run_inputs, [MNI6], has_raw_bold=False, force_resample=True)

    assert 'MNI152NLin6Asym:res-2: missing raw BOLD series' in str(excinfo.value)


def test_plan_lists_every_unsatisfiable_space():
    run_inputs = _run_inputs(
        hmc=None,
        coreg_chain=None,
        anat2std={},
        anat={},
        preproc=_preproc('func'),
    )
    with pytest.raises(ValueError, match='did not write') as excinfo:
        plan_run(run_inputs, [MNI09, ('T1w', {}), ('func', {})], has_raw_bold=False)

    message = str(excinfo.value)
    assert (
        '- MNI152NLin2009cAsym: missing raw BOLD series, head-motion transforms, '
        'coregistration transforms, anatomical-to-MNI152NLin2009cAsym transform'
    ) in message
    assert (
        '- T1w: missing raw BOLD series, head-motion transforms, '
        'coregistration transforms, preprocessed anatomical reference'
    ) in message
    assert '- MNI152NLin6Asym:res-2: missing' in message
    # func was collected, so it is not listed
    assert '- func' not in message


def test_plan_requires_boldref_mask():
    run_inputs = _run_inputs(bold_mask=None)
    with pytest.raises(ValueError, match='missing boldref-space brain mask'):
        plan_run(run_inputs, [MNI6], has_raw_bold=True)


def test_plan_requires_fieldmap_coefficients():
    run_inputs = _run_inputs(
        fmap_id='auto00000',
        run2fmap='run2fmap.txt',
        fieldmap={'fieldmap': 'fmap.nii.gz'},
    )
    with pytest.raises(ValueError, match='missing coefficients of fieldmap auto00000'):
        plan_run(run_inputs, [MNI6], has_raw_bold=True)

    run_inputs = _run_inputs(
        fmap_id='auto00000',
        run2fmap='run2fmap.txt',
        fieldmap={'coeffs': ['coeff.nii.gz']},
    )
    assert plan_run(run_inputs, [MNI6], has_raw_bold=True).processing.action == 'generate'


def test_plan_requires_fieldmap_transform():
    run_inputs = _run_inputs(
        fmap_id='auto00000',
        run2fmap=None,
        fieldmap={'coeffs': ['coeff.nii.gz']},
    )
    with pytest.raises(ValueError, match='missing boldref-to-fieldmap auto00000 transform'):
        plan_run(run_inputs, [MNI6], has_raw_bold=True)


def test_plan_unsupported_space():
    with pytest.raises(ValueError, match='"T2w" is not supported'):
        plan_run(_run_inputs(), [('T2w', {})], has_raw_bold=True)


def test_space_kind():
    assert space_kind('MNI152NLin2009cAsym') == 'template'
    assert space_kind('T1w') == 'anat'
    assert space_kind('boldref') == 'func'
    assert space_kind('MNIPediatricAsym', {'res': '2', 'cohort': '1'}) == 'template'


def test_run_plan_is_frozen():
    plan = plan_run(_run_inputs(), [MNI6], has_raw_bold=True)
    assert isinstance(plan, RunPlan)
    with pytest.raises(AttributeError):
        plan.spaces = ()


# select_fmriprep_configs


def _pg(*groups):
    return {'execution': {'processing_groups': list(groups)}}


@pytest.mark.parametrize(
    ('groups', 'subject', 'session', 'expected'),
    [
        (['sub-01'], '01', None, True),
        (['sub-01'], '01', 'pre', True),  # sessions not tracked
        (['sub-01_ses-pre'], '01', 'pre', True),
        (['sub-01_ses-pre,post'], '01', 'post', True),
        (['sub-01_ses-pre'], '01', 'post', False),
        (['sub-01_ses-pre'], '01', None, False),
        (['sub-02', 'sub-01_ses-post'], '01', 'post', True),
        (['sub-02'], '01', None, False),
        (['sub-010'], '01', None, False),
        ([], '01', None, False),
    ],
)
def test_select_configs_processing_groups(groups, subject, session, expected):
    selected = select_fmriprep_configs({'a': _pg(*groups)}, subject, session)
    assert bool(selected) is expected


@pytest.mark.parametrize(
    ('execution', 'session', 'expected'),
    [
        ({'participant_label': ['01', '02']}, None, True),
        ({'participant_label': ['sub-01']}, 'pre', True),
        ({'participant_label': ['02']}, None, False),
        ({'participant_label': ['01'], 'session_label': ['pre']}, 'pre', True),
        ({'participant_label': ['01'], 'session_label': ['pre']}, 'post', False),
        ({}, None, False),
    ],
)
def test_select_configs_legacy(execution, session, expected):
    selected = select_fmriprep_configs({'a': {'execution': execution}}, '01', session)
    assert bool(selected) is expected


def test_select_configs_keeps_every_match():
    configs = {
        'sub-01/ses-pre/log/1/fmriprep.toml': _pg('sub-01_ses-pre'),
        'sub-01/ses-multi+ab12/log/2/fmriprep.toml': _pg('sub-01_ses-pre,post,long'),
        'sub-01/ses-post/log/3/fmriprep.toml': _pg('sub-01_ses-post'),
    }
    assert sorted(select_fmriprep_configs(configs, '01', 'pre')) == [
        'sub-01/ses-multi+ab12/log/2/fmriprep.toml',
        'sub-01/ses-pre/log/1/fmriprep.toml',
    ]


def test_newest_configs_by_log_folder_and_run_uuid():
    configs = {
        # Windows paths, ordered by the log folder name
        'sub-01\\log\\20250101-000000_a\\fmriprep.toml': {'workflow': {'dummy_scans': 2}},
        'sub-01\\log\\20260101-000000_b\\fmriprep.toml': {'workflow': {'dummy_scans': 3}},
        # execution.run_uuid takes precedence over the folder name
        'copied/fmriprep.toml': {
            'execution': {'run_uuid': '20240101-000000_c'},
            'workflow': {'dummy_scans': 4},
        },
    }
    with pytest.warns(UserWarning, match='20250101-000000_a.*copied'):
        newest = newest_fmriprep_configs(configs)

    assert list(newest) == ['sub-01\\log\\20260101-000000_b\\fmriprep.toml']


def test_newest_configs_keeps_ties_and_unordered():
    tied = {
        'sub-01/log/20260101-000000_a/fmriprep.toml': _pg('sub-01_ses-pre'),
        'sub-01/ses-pre/log/20260101-000000_a/fmriprep.toml': _pg('sub-01_ses-pre'),
        'sub-01/log/20250101-000000_b/fmriprep.toml': _pg('sub-01_ses-pre'),
    }
    assert sorted(newest_fmriprep_configs(tied)) == sorted(list(tied)[:2])

    # Without a start time for every configuration, they cannot be ordered
    unordered = {**tied, 'sub-01/log/custom/fmriprep.toml': _pg('sub-01_ses-pre')}
    assert newest_fmriprep_configs(unordered) == unordered


RUN = {'subject': '01', 'session': 'pre', 'task': 'rest', 'acquisition': 'mb', 'run': 2}


@pytest.mark.parametrize(
    ('execution', 'expected'),
    [
        ({}, True),
        ({'task_id': 'rest'}, True),
        ({'task_id': 'nback'}, False),
        ({'bids_filters': {'bold': {'task': 'rest'}}}, True),
        ({'bids_filters': {'bold': {'task': ['nback', 'rest']}}}, True),
        ({'bids_filters': {'bold': {'task': 'nback'}}}, False),
        ({'bids_filters': {'bold': {'run': '02'}}}, True),
        ({'bids_filters': {'bold': {'run': 2}}}, True),
        ({'bids_filters': {'bold': {'run': [1, 3]}}}, False),
        ({'bids_filters': {'bold': {'acquisition': 'sb'}}}, False),
        ({'bids_filters': {'bold': {'session': 'pre'}}}, True),
        ({'bids_filters': {'bold': {'session': 'post'}}}, False),
        # The run has no reconstruction entity, so a filter on one excludes it
        ({'bids_filters': {'bold': {'reconstruction': 'mag'}}}, False),
        # Serialized PyBIDS queries: NONE selects runs without the entity, ANY (written as
        # REQUIRED) runs with it, OPTIONAL every run
        ({'bids_filters': {'bold': {'reconstruction': '<Query.NONE: 1>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': '<Query.NONE: 1>'}}}, False),
        ({'bids_filters': {'bold': {'acquisition': '<Query.REQUIRED: 2>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': ['<Query.ANY: 2>']}}}, True),
        ({'bids_filters': {'bold': {'reconstruction': '<Query.REQUIRED: 2>'}}}, False),
        ({'bids_filters': {'bold': {'reconstruction': '<Query.OPTIONAL: 3>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': ['sb', '<Query.NONE: 1>']}}}, False),
        ({'bids_filters': {'bold': {'acquisition': ['mb', '<Query.NONE: 1>']}}}, True),
        ({'bids_filters': {'bold': {'reconstruction': ['mag', '<Query.NONE: 1>']}}}, True),
        ({'bids_filters': {'bold': {'acquisition': 'Query.NONE'}}}, False),
        # Labels that merely contain "Query" are labels
        ({'bids_filters': {'bold': {'acquisition': 'QueryAcq'}}}, False),
        # --task-id replaces the task of the BOLD filters
        ({'task_id': 'rest', 'bids_filters': {'bold': {'task': 'nback'}}}, True),
        ({'task_id': 'nback', 'bids_filters': {'bold': {'task': 'rest'}}}, False),
        # Filters that cannot be evaluated never exclude a run
        ({'bids_filters': {'bold': {'acquisition': '<Query.UNKNOWN: 9>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': ['sb', {'regex': 'm.*'}]}}}, True),
        ({'bids_filters': {'bold': {'suffix': 'sbref'}}}, True),
        ({'bids_filters': {'bold': {'subject': '02'}}}, True),
        # Filters of other data types do not apply to the BOLD series
        ({'bids_filters': {'fmap': {'acquisition': 'sb'}}}, True),
        ({'bids_filters': {}}, True),
    ],
)
def test_select_configs_run_filters(execution, expected):
    configs = {'a': {'execution': {'processing_groups': ['sub-01_ses-pre'], **execution}}}
    assert bool(select_fmriprep_configs(configs, '01', 'pre', entities=RUN)) is expected
    # Without entities, only subject and session are matched
    assert select_fmriprep_configs(configs, '01', 'pre') == configs


@pytest.mark.parametrize(
    ('execution', 'entities', 'expected'),
    [
        ({'bids_filters': {'bold': {'acquisition': 'QueryA'}}}, {'acquisition': 'QueryA'}, True),
        # Only run labels are numbers; other labels are compared as strings
        ({'bids_filters': {'bold': {'task': '01'}}}, {'task': '1'}, False),
        ({'task_id': '01'}, {'task': '1'}, False),
        ({'bids_filters': {'bold': {'acquisition': 2}}}, {'acquisition': '2'}, True),
        ({'bids_filters': {'bold': {'run': '002'}}}, {'run': 2}, True),
    ],
)
def test_select_configs_run_labels(execution, entities, expected):
    configs = {'a': {'execution': {'processing_groups': ['sub-01'], **execution}}}
    entities = {'subject': '01', 'task': 'rest', **entities}
    assert bool(select_fmriprep_configs(configs, '01', None, entities=entities)) is expected


def _filtered_run(start, acquisition, ignore):
    return {
        'execution': {
            'processing_groups': ['sub-01_ses-pre'],
            'run_uuid': f'{start}_x',
            'bids_filters': {'bold': {'acquisition': acquisition}},
        },
        'workflow': {'ignore': ignore},
    }


def test_select_configs_query_filter_does_not_replace_covering_run():
    """A newer run whose ``Query.NONE`` filter excluded the run must not replace an older one.

    fMRIPrep writes ``null`` filters to ``fmriprep.toml`` as ``'<Query.NONE: 1>'``.
    """
    configs = {
        'jan': _filtered_run('20260101-000000', 'mb', ['slicetiming']),
        'feb': _filtered_run('20260201-000000', '<Query.NONE: 1>', []),
    }
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert list(select_fmriprep_configs(configs, '01', 'pre', entities=RUN)) == ['jan']
        no_acq = {key: val for key, val in RUN.items() if key != 'acquisition'}
        assert list(select_fmriprep_configs(configs, '01', 'pre', entities=no_acq)) == ['feb']


@pytest.mark.parametrize(
    ('unknown_start', 'expected'),
    [
        # An unevaluable filter cannot make a newer run replace one that covered the run...
        ('20260201-000000', ['jan', 'unknown']),
        # ...and a run that covered the run replaced older runs, whatever their filters
        ('20251201-000000', ['jan']),
    ],
)
def test_select_configs_unevaluable_filter(unknown_start, expected):
    configs = {
        'jan': _filtered_run('20260101-000000', 'mb', ['slicetiming']),
        'unknown': _filtered_run(unknown_start, {'regex': 'm.*'}, []),
    }
    selected = select_fmriprep_configs(configs, '01', 'pre', entities=RUN)
    assert sorted(selected) == expected


def test_select_configs_unevaluable_filters_only():
    configs = {
        'a': _filtered_run('20260101-000000', {'regex': 'm.*'}, []),
        'b': _filtered_run('20260201-000000', {'regex': 'mb'}, []),
    }
    assert sorted(select_fmriprep_configs(configs, '01', 'pre', entities=RUN)) == ['a', 'b']


# resolve_stc


def _toml(**workflow):
    return {'workflow': workflow}


def test_compute_tzero():
    assert compute_tzero(SLICE_TIMING, 0.5) == 0.75
    assert compute_tzero([1.5, 0.0, 1.0, 0.5], 0.0) == 0.0
    assert compute_tzero(SLICE_TIMING, 1.0) == 1.5
    assert compute_tzero([0.0, 0.1234, 0.2468], 0.5) == 0.123


def test_compute_tzero_rounds_like_numpy():
    # 2.6755 rounds to 2.676 with numpy.round, as in fMRIPrep, but to 2.675 with round()
    assert round(2.6755, 3) == 2.675
    assert compute_tzero([0.0, 5.351], 0.5) == 2.676

    # A sidecar written by fMRIPrep for this run agrees with the toml
    decision = resolve_stc(
        {'SliceTiming': [0.0, 5.351]},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': True, 'StartTime': 2.676}},
        fmriprep_configs={'a': _toml(slice_time_ref=0.5)},
    )
    assert decision.tzero == 2.676


def test_stc_from_sidecars():
    sidecars = {
        'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75},
        'b.json': {'SliceTimingCorrected': True, 'StartTime': 0.75},
    }
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)
    assert decision.apply
    assert decision.tzero == 0.75
    assert decision.slice_timing == tuple(SLICE_TIMING)
    assert decision.source == 'sidecars'


def test_stc_from_sidecars_not_applied():
    sidecars = {'a.json': {'SliceTimingCorrected': False}}
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)
    assert not decision.apply
    assert decision.tzero is None
    assert decision.slice_timing is None
    assert decision.source == 'sidecars'


def test_stc_sidecars_disagree():
    sidecars = {
        'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75},
        'b.json': {'SliceTimingCorrected': True, 'StartTime': 0.5},
    }
    with pytest.raises(ValueError, match='sidecars of this run disagree'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)

    sidecars['b.json'] = {'SliceTimingCorrected': False}
    with pytest.raises(ValueError, match='sidecars of this run disagree'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)


def test_stc_sidecars_without_start_time():
    sidecars = {'a.json': {'SliceTimingCorrected': True}}
    with pytest.raises(ValueError, match='without a StartTime'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)


def test_stc_sidecars_applied_without_raw_slice_timing():
    sidecars = {'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75}}
    with pytest.raises(ValueError, match='sidecars record .* have no SliceTiming'):
        resolve_stc({}, preproc_sidecars=sidecars)


def test_stc_ignores_sidecars_without_record():
    sidecars = {'a.json': {'RepetitionTime': 2.0}}
    configs = {'fmriprep.toml': _toml(slice_time_ref=0.5)}
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars=sidecars,
        fmriprep_configs=configs,
    )
    assert decision.source == 'fmriprep.toml'
    assert decision.apply


@pytest.mark.parametrize(('slice_time_ref', 'tzero'), [(0.5, 0.75), (0.0, 0.0), (1.0, 1.5)])
def test_stc_from_configs(slice_time_ref, tzero):
    configs = {'fmriprep.toml': _toml(slice_time_ref=slice_time_ref, ignore=['fieldmaps'])}
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs=configs)
    assert decision.apply
    assert decision.tzero == tzero
    assert decision.source == 'fmriprep.toml'


def test_stc_from_configs_default_slice_time_ref():
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs={'a': _toml()})
    assert decision.tzero == 0.75


@pytest.mark.parametrize(
    ('metadata', 'workflow'),
    [
        ({'SliceTiming': SLICE_TIMING}, {'ignore': ['slicetiming']}),
        ({'SliceTiming': SLICE_TIMING}, {'ignore': 'slicetiming'}),
        ({'SliceTiming': [0.0]}, {'ignore': ['slicetiming']}),
        ({}, {}),
        ({'SliceTiming': []}, {}),
    ],
)
def test_stc_from_configs_not_applied(metadata, workflow):
    decision = resolve_stc(metadata, fmriprep_configs={'a': _toml(**workflow)})
    assert not decision.apply
    assert decision.tzero is None
    assert decision.source == 'fmriprep.toml'


def test_stc_single_slice_timing():
    with pytest.raises(ValueError, match='single-value SliceTiming'):
        resolve_stc({'SliceTiming': [0.0]}, fmriprep_configs={'a': _toml()})


def test_stc_configs_agree():
    configs = {
        'a': _toml(slice_time_ref=0.5, ignore=['fieldmaps', 'sbref']),
        'b': _toml(slice_time_ref=0.5, ignore=['sbref', 'fieldmaps']),
    }
    assert resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs=configs).apply


@pytest.mark.parametrize(
    ('first', 'second'),
    [
        ({'slice_time_ref': 0.5}, {'slice_time_ref': 0.0}),
        ({}, {'slice_time_ref': 0.0}),
        ({'ignore': ['slicetiming']}, {'ignore': []}),
        ({'ignore': ['slicetiming']}, {}),
    ],
)
def test_stc_configs_disagree(first, second):
    configs = {'a': _toml(**first), 'b': _toml(**second)}
    with pytest.raises(ValueError, match='configurations of this run disagree'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs=configs)


def test_stc_sources_agree():
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75}},
        fmriprep_configs={'a': _toml(slice_time_ref=0.5)},
    )
    assert decision.apply
    assert decision.tzero == 0.75
    assert decision.source == 'sidecars'

    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': False}},
        fmriprep_configs={'a': _toml(ignore=['slicetiming'])},
    )
    assert not decision.apply
    assert decision.source == 'sidecars'


@pytest.mark.parametrize(
    ('sidecar', 'workflow'),
    [
        ({'SliceTimingCorrected': True, 'StartTime': 0.75}, {'ignore': ['slicetiming']}),
        ({'SliceTimingCorrected': False}, {}),
        ({'SliceTimingCorrected': True, 'StartTime': 0.75}, {'slice_time_ref': 0.0}),
    ],
)
def test_stc_sources_disagree(sidecar, workflow):
    with pytest.raises(ValueError, match='sidecars and fmriprep.toml disagree'):
        resolve_stc(
            {'SliceTiming': SLICE_TIMING},
            preproc_sidecars={'a.json': sidecar},
            fmriprep_configs={'a': _toml(**workflow)},
        )


def test_stc_no_source_defaults():
    """Without fMRIPrep's records, its defaults apply: correct to slice_time_ref."""
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, slice_time_ref=0.0)
    assert decision.apply
    assert decision.tzero == 0.0
    assert decision.slice_timing == tuple(SLICE_TIMING)
    assert decision.source == 'fmriprep defaults'


def test_stc_no_source_no_slice_timing():
    decision = resolve_stc({})
    assert not decision.apply
    assert decision.source == 'fmriprep defaults'


def test_stc_no_source_single_value():
    with pytest.raises(ValueError, match='single-value'):
        resolve_stc({'SliceTiming': [0.0]})


def test_stc_override_on():
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': False}},
        override='on',
        slice_time_ref=0.0,
    )
    assert decision.apply
    assert decision.tzero == 0.0
    assert decision.slice_timing == tuple(SLICE_TIMING)
    assert decision.source == 'force'


@pytest.mark.parametrize(
    ('metadata', 'match'), [({}, 'no SliceTiming'), ({'SliceTiming': [0.0]}, 'single-value')]
)
def test_stc_override_on_without_slice_timing(metadata, match):
    with pytest.raises(ValueError, match=match):
        resolve_stc(metadata, override='on')


def test_stc_override_off():
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75}},
        override='off',
    )
    assert not decision.apply
    assert decision.source == 'ignore'


def test_stc_unknown_override():
    with pytest.raises(ValueError, match='Unknown slice-timing override'):
        resolve_stc({}, override='maybe')


# resolve_dummy_scans


def _fail():
    raise AssertionError('detection should not run')


NSS = ['trans_x', 'non_steady_state_outlier00', 'non_steady_state_outlier01']


@pytest.mark.parametrize('count', [0, 3])
def test_dummy_scans_from_configs(count):
    decision = resolve_dummy_scans(
        fmriprep_configs={'a': _toml(dummy_scans=count), 'b': _toml(dummy_scans=count)},
        confounds_columns=NSS,
        detect=_fail,
    )
    assert decision.count == count
    assert decision.source == 'fmriprep.toml'


def test_dummy_scans_configs_disagree():
    configs = {'a': _toml(dummy_scans=2), 'b': _toml()}
    with pytest.raises(ValueError, match='disagree on workflow.dummy_scans'):
        resolve_dummy_scans(fmriprep_configs=configs, confounds_columns=NSS)


def test_dummy_scans_from_confounds():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        decision = resolve_dummy_scans(
            fmriprep_configs={'a': _toml()},
            confounds_columns=NSS,
            detect=lambda: 2,
        )

    assert decision.count == 2
    assert decision.source == 'confounds'


def test_dummy_scans_from_confounds_without_outliers():
    decision = resolve_dummy_scans(confounds_columns=['trans_x', 'non_steady_state_outlier'])
    assert decision.count == 0
    assert decision.source == 'confounds'


def test_dummy_scans_confounds_disagree_with_detection():
    with pytest.warns(UserWarning, match='mark 2 non-steady-state volumes.*finds 4'):
        decision = resolve_dummy_scans(confounds_columns=NSS, detect=lambda: 4)

    assert decision.count == 2
    assert decision.source == 'confounds'


def test_dummy_scans_detected():
    decision = resolve_dummy_scans(fmriprep_configs={'a': _toml()}, detect=lambda: 5)
    assert decision.count == 5
    assert decision.source == 'detected'


def test_dummy_scans_no_source():
    with pytest.raises(ValueError, match='Cannot determine the number of dummy scans'):
        resolve_dummy_scans(fmriprep_configs={'a': _toml()})


# resolve_jacobian

METHODS = {
    'pepolar': EstimatorType.PEPOLAR,
    'phasediff': 'PHASEDIFF',
    'syn': EstimatorType.ANAT,
    'mapped': 'mapped',
    'pepolar_str': 'pepolar',
}


@pytest.mark.parametrize('override', ['auto', 'on', 'off'])
def test_jacobian_without_fieldmap(override):
    decision = resolve_jacobian(None, override=override)
    assert not decision.apply
    assert decision.source == 'no fieldmap'


@pytest.mark.parametrize(('override', 'expected'), [('on', True), ('off', False)])
def test_jacobian_override(override, expected):
    decision = resolve_jacobian('unknown', override=override)
    assert decision.apply is expected
    assert decision.source == ('force' if expected else 'ignore')


@pytest.mark.parametrize(
    ('fmap_id', 'expected'),
    [
        ('pepolar', True),
        ('pepolar_str', True),
        ('phasediff', False),
        ('syn', False),
        ('mapped', False),
    ],
)
def test_jacobian_by_estimator(fmap_id, expected):
    decision = resolve_jacobian(
        fmap_id,
        estimator_methods=METHODS,
        fmriprep_configs={'a': _toml(force=['bbr'], ignore=['slicetiming'])},
    )
    assert decision.apply is expected
    assert decision.source == 'estimator'


@pytest.mark.parametrize('fmap_id', ['pepolar', 'phasediff', 'syn', 'unknown'])
def test_jacobian_forced(fmap_id):
    # force takes precedence over ignore, as in fMRIPrep
    configs = {'a': _toml(force=['fmap-jacobian'], ignore=['fmap-jacobian'])}
    decision = resolve_jacobian(fmap_id, estimator_methods=METHODS, fmriprep_configs=configs)
    assert decision.apply
    assert decision.source == 'fmriprep.toml'


@pytest.mark.parametrize('fmap_id', ['pepolar', 'unknown'])
def test_jacobian_ignored(fmap_id):
    configs = {'a': _toml(ignore=['fmap-jacobian'])}
    decision = resolve_jacobian(fmap_id, estimator_methods=METHODS, fmriprep_configs=configs)
    assert not decision.apply
    assert decision.source == 'fmriprep.toml'


@pytest.mark.parametrize(('fmap_id', 'expected'), [('pepolar', True), ('syn', False)])
def test_jacobian_without_configs(fmap_id, expected):
    """Without fMRIPrep's configuration, its defaults apply: only for PEPOLAR."""
    decision = resolve_jacobian(fmap_id, estimator_methods=METHODS)
    assert decision.apply is expected
    assert decision.source == 'fmriprep defaults'


@pytest.mark.parametrize('methods', [METHODS, {}, None])
def test_jacobian_estimator_mismatch(methods):
    with pytest.raises(ValueError, match='does not match any estimator'):
        resolve_jacobian('unknown', estimator_methods=methods, fmriprep_configs={'a': _toml()})


@pytest.mark.parametrize('key', ['force', 'ignore'])
def test_jacobian_configs_disagree(key):
    configs = {'a': _toml(**{key: ['fmap-jacobian']}), 'b': _toml()}
    with pytest.raises(ValueError, match=f'disagree on workflow.{key}'):
        resolve_jacobian('pepolar', estimator_methods=METHODS, fmriprep_configs=configs)


def test_jacobian_unknown_override():
    with pytest.raises(ValueError, match='Unknown Jacobian override'):
        resolve_jacobian('pepolar', override='maybe')


def test_jacobian_estimator_methods_are_lazy():
    configs = {'a': _toml(force=['fmap-jacobian'])}
    decision = resolve_jacobian('pepolar', estimator_methods=_fail, fmriprep_configs=configs)
    assert decision.apply

    calls = []

    def _methods():
        calls.append(True)
        return METHODS

    decision = resolve_jacobian(
        'pepolar', estimator_methods=_methods, fmriprep_configs={'a': _toml()}
    )
    assert decision.apply
    assert decision.source == 'estimator'
    assert calls == [True]

    for override in ('on', 'off'):
        resolve_jacobian('pepolar', estimator_methods=_fail, override=override)


@pytest.mark.parametrize(
    ('force', 'ignore', 'expected'),
    [
        (None, None, 'auto'),
        ([], [], 'auto'),
        (['resample'], ['fmap-jacobian'], 'auto'),
        (['resample', 'slicetiming'], None, 'on'),
        (None, ['slicetiming'], 'off'),
    ],
)
def test_override_from(force, ignore, expected):
    assert override_from('slicetiming', force=force, ignore=ignore) == expected


def test_override_from_conflict():
    with pytest.raises(ValueError, match='Cannot both force and ignore'):
        override_from('fmap-jacobian', force=['fmap-jacobian'], ignore=['fmap-jacobian'])


def _references(*specs):
    from niworkflows.utils.spaces import Reference, SpatialReferences

    return SpatialReferences([ref for spec in specs for ref in Reference.from_string(spec)])


def test_get_output_spaces():
    from fmripost_aroma.utils.planning import get_output_spaces

    spaces = _references('MNI152NLin2009cAsym:res-2', 'T1w', 'func')
    spaces.checkpoint()
    # References added after the checkpoint (e.g., for internal use) are not outputs
    spaces += _references('MNI152NLin6Asym:res-1').references
    assert get_output_spaces(spaces) == [
        ('MNI152NLin2009cAsym', {'res': '2'}),
        ('T1w', {}),
        ('func', {}),
    ]

    # Before the checkpoint, every reference is an output
    assert get_output_spaces(_references('MNI152NLin6Asym:res-2')) == [
        ('MNI152NLin6Asym', {'res': '2'}),
    ]

    # An empty --output-spaces requests no outputs
    empty = _references()
    empty.checkpoint()
    assert get_output_spaces(empty) == []

    with pytest.raises(ValueError, match='fsaverage'):
        get_output_spaces(_references('MNI152NLin6Asym:res-2', 'fsaverage:den-10k'))
