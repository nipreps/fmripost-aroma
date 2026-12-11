"""Tests for fmripost_aroma.utils.collect, on mock fMRIPrep derivatives."""

import json
from pathlib import Path

import pytest
from niworkflows.utils.testing import generate_bids_skeleton

from fmripost_aroma.utils.collect import collect_run, collect_runs


@pytest.fixture(autouse=True)
def _processing_space(monkeypatch):
    """Run these tests with the processing space of ICA-AROMA (MNI152NLin6Asym, 2 mm).

    The shared modules are the same in every fMRIPost pipeline; only
    :mod:`fmripost_aroma.utils.processing` differs, so it is pinned here.
    """
    from fmripost_aroma.utils import processing

    monkeypatch.setattr(processing, 'PROCESSING_SPACE', ('MNI152NLin6Asym', {'res': '2'}))
    monkeypatch.setattr(processing, 'REQUIRED_REFERENCES', ())


ANAT = [
    {'desc': 'preproc', 'suffix': 'T1w'},
    {'desc': 'brain', 'suffix': 'mask'},
    {'suffix': 'dseg'},
    {'label': 'GM', 'suffix': 'probseg'},
    {'label': 'WM', 'suffix': 'probseg'},
    {'label': 'CSF', 'suffix': 'probseg'},
    {
        'from': 'T1w',
        'to': 'MNI152NLin6Asym',
        'mode': 'image',
        'suffix': 'xfm',
        'extension': '.h5',
    },
    {
        'from': 'T1w',
        'to': 'MNI152NLin2009cAsym',
        'mode': 'image',
        'suffix': 'xfm',
        'extension': '.h5',
    },
]

FMAP = [
    {'fmapid': 'auto00000', 'desc': 'preproc', 'suffix': 'fieldmap'},
    {'fmapid': 'auto00000', 'desc': 'coeff', 'suffix': 'fieldmap'},
    {'fmapid': 'auto00000', 'desc': 'epi', 'suffix': 'fieldmap'},
]

RUN = {'task': 'rest', 'run': '1'}

# What fMRIPrep writes for a run at --level minimal
FUNC_MINIMAL = [
    {**RUN, 'desc': 'hmc', 'suffix': 'boldref'},
    {**RUN, 'desc': 'coreg', 'suffix': 'boldref'},
    {**RUN, 'desc': 'brain', 'suffix': 'mask'},
    {
        **RUN,
        'from': 'orig',
        'to': 'boldref',
        'mode': 'image',
        'desc': 'hmc',
        'suffix': 'xfm',
        'extension': '.txt',
    },
    {
        **RUN,
        'from': 'boldref',
        'to': 'T1w',
        'mode': 'image',
        'desc': 'coreg',
        'suffix': 'xfm',
        'extension': '.txt',
    },
]

# What --level full adds
FUNC_FULL_EXTRA = [
    {**RUN, 'desc': 'confounds', 'suffix': 'timeseries', 'extension': '.tsv'},
    {
        **RUN,
        'space': 'MNI152NLin6Asym',
        'res': '2',
        'desc': 'preproc',
        'suffix': 'bold',
        'metadata': {'SliceTimingCorrected': True, 'StartTime': 0.5},
    },
    {**RUN, 'space': 'MNI152NLin6Asym', 'res': '2', 'desc': 'brain', 'suffix': 'mask'},
    {
        **RUN,
        'space': 'MNI152NLin2009cAsym',
        'desc': 'preproc',
        'suffix': 'bold',
        'metadata': {'SliceTimingCorrected': True, 'StartTime': 0.5},
    },
    {**RUN, 'space': 'MNI152NLin2009cAsym', 'desc': 'brain', 'suffix': 'mask'},
]

FUNC_FMAP = [
    {
        **RUN,
        'from': 'boldref',
        'to': 'auto00000',
        'mode': 'image',
        'suffix': 'xfm',
        'extension': '.txt',
    },
]

BOLD_MNI6 = 'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz'


def _make(tmp_path, name, layout):
    root = tmp_path / name
    # generate_bids_skeleton pops keys from the file dicts. A JSON round trip copies
    # lists shared between sessions separately, which deepcopy would not.
    generate_bids_skeleton(str(root), json.loads(json.dumps(layout)))
    return root


def _names(value):
    """Reduce paths to file names, for comparisons."""
    if isinstance(value, str):
        return Path(value).name
    if isinstance(value, dict):
        return {key: _names(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_names(item) for item in value]
    return value


def _raw(session=None):
    """Return the relative path of the raw BOLD series of the test run."""
    if session is None:
        return 'sub-01/func/sub-01_task-rest_run-1_bold.nii.gz'
    return f'sub-01/ses-{session}/func/sub-01_ses-{session}_task-rest_run-1_bold.nii.gz'


def test_collect_run_full(tmp_path):
    """A full-level dataset provides every run-level item."""
    root = _make(
        tmp_path,
        'full',
        {'01': {'anat': ANAT, 'fmap': FMAP, 'func': FUNC_MINIMAL + FUNC_FULL_EXTRA + FUNC_FMAP}},
    )

    assert _names(collect_runs('01', fmriprep_dir=root)) == [BOLD_MNI6]

    inputs = collect_run(
        root / 'sub-01' / 'func' / BOLD_MNI6,
        fmriprep_dirs=[root],
        references=[('MNI152NLin2009cAsym', {})],
    )
    assert inputs.entities == {
        'subject': '01',
        'session': None,
        'task': 'rest',
        'acquisition': None,
        'ceagent': None,
        'reconstruction': None,
        'direction': None,
        'run': 1,
    }
    assert _names(inputs.hmc) == (
        'sub-01_task-rest_run-1_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt'
    )
    assert _names(inputs.coreg_chain) == [
        'sub-01_task-rest_run-1_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
    ]
    assert _names(inputs.confounds) == 'sub-01_task-rest_run-1_desc-confounds_timeseries.tsv'
    assert _names(inputs.bold_mask) == 'sub-01_task-rest_run-1_desc-brain_mask.nii.gz'
    assert len(inputs.preproc_sidecars) == 2

    # Fieldmap
    assert inputs.fmap_id == 'auto00000'
    assert _names(inputs.run2fmap) == (
        'sub-01_task-rest_run-1_from-boldref_to-auto00000_mode-image_xfm.txt'
    )
    assert _names(inputs.fieldmap['coeffs']) == [
        'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz',
    ]

    # Preprocessed BOLD per reference; the processing space is always included
    assert _names(inputs.preproc) == {
        'MNI152NLin6Asym:res-2': {
            'bold': BOLD_MNI6,
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz',
        },
        'MNI152NLin2009cAsym': {
            'bold': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz',
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz',
        },
    }

    # Anatomical derivatives
    assert _names(inputs.anat2std) == {
        'MNI152NLin2009cAsym': 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
        'MNI152NLin6Asym': 'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',
    }
    assert _names(inputs.anat['dseg']) == 'sub-01_dseg.nii.gz'
    assert _names(inputs.anat['tpms']) == [
        'sub-01_label-GM_probseg.nii.gz',
        'sub-01_label-WM_probseg.nii.gz',
        'sub-01_label-CSF_probseg.nii.gz',
    ]


def test_collect_run_minimal(tmp_path):
    """A minimal-level dataset has no confounds, preprocessed BOLD, or sidecars."""
    root = _make(tmp_path, 'minimal', {'01': {'anat': ANAT, 'func': FUNC_MINIMAL}})

    assert collect_runs('01', fmriprep_dir=root) == []

    raw_bold = _raw()
    inputs = collect_run(raw_bold, fmriprep_dirs=[root])
    assert inputs.bold_file == raw_bold
    assert inputs.hmc is not None
    assert inputs.coreg_chain is not None
    assert inputs.confounds is None
    assert inputs.preproc_sidecars == ()
    assert inputs.preproc == {}
    assert inputs.fmap_id is None
    assert inputs.fieldmap == {}
    assert 'MNI152NLin6Asym' in inputs.anat2std


def test_collect_run_resolution_spellings(tmp_path):
    """res-2 and res-02 are the same resolution, and resolutions do not collide."""
    func = [
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '02', 'desc': 'preproc', 'suffix': 'bold'},
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '02', 'desc': 'brain', 'suffix': 'mask'},
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '1', 'desc': 'preproc', 'suffix': 'bold'},
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '1', 'desc': 'brain', 'suffix': 'mask'},
    ]
    root = _make(tmp_path, 'res', {'01': {'func': func}})

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[root],
        references=[('MNI152NLin6Asym', {'res': '1'})],
    )
    assert _names(inputs.preproc['MNI152NLin6Asym:res-2']['bold']) == (
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-02_desc-preproc_bold.nii.gz'
    )
    assert _names(inputs.preproc['MNI152NLin6Asym:res-1']['bold']) == (
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-1_desc-preproc_bold.nii.gz'
    )


def test_collect_run_session_coreg_chain(tmp_path):
    """Session-level coregistration (--bold-coreg-level session) gives a two-step chain."""
    func = [
        {
            **RUN,
            'from': 'orig',
            'to': 'run',
            'mode': 'image',
            'suffix': 'xfm',
            'extension': '.txt',
        },
        {
            **RUN,
            'from': 'run',
            'to': 'session',
            'mode': 'image',
            'desc': 'coreg',
            'suffix': 'xfm',
            'extension': '.txt',
        },
        {
            'from': 'session',
            'to': 'anat',
            'mode': 'image',
            'suffix': 'xfm',
            'extension': '.txt',
        },
    ]
    root = _make(tmp_path, 'coreg', {'01': [{'session': '1', 'anat': ANAT, 'func': func}]})

    inputs = collect_run(_raw('1'), fmriprep_dirs=[root])
    assert _names(inputs.hmc) == (
        'sub-01_ses-1_task-rest_run-1_from-orig_to-run_mode-image_xfm.txt'
    )
    assert _names(inputs.coreg_chain) == [
        'sub-01_ses-1_task-rest_run-1_from-run_to-session_mode-image_desc-coreg_xfm.txt',
        'sub-01_ses-1_from-session_to-anat_mode-image_xfm.txt',
    ]


def test_collect_run_anat_from_other_session(tmp_path):
    """A session without anatomical derivatives uses the only session that has them."""
    root = _make(
        tmp_path,
        'sessions',
        {
            '01': [
                {'session': '1', 'anat': ANAT, 'func': FUNC_MINIMAL},
                {'session': '2', 'func': FUNC_MINIMAL},
            ],
        },
    )

    inputs = collect_run(_raw('2'), fmriprep_dirs=[root])
    assert _names(inputs.anat2std['MNI152NLin6Asym']) == (
        'sub-01_ses-1_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'
    )
    # The run-level derivatives still come from the run's own session
    assert _names(inputs.hmc).startswith('sub-01_ses-2_')


def test_collect_run_anat_subject_level(tmp_path):
    """Subject-level anatomical derivatives apply to every session."""
    root = _make(
        tmp_path,
        'subject_anat',
        {
            '01': [
                {'anat': ANAT},
                {'session': '1', 'func': FUNC_MINIMAL},
            ],
        },
    )
    inputs = collect_run(_raw('1'), fmriprep_dirs=[root])
    assert _names(inputs.anat2std['MNI152NLin6Asym']) == (
        'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'
    )


def test_collect_run_anat_ambiguous(tmp_path):
    """Anatomical derivatives in several other sessions are ambiguous."""
    root = _make(
        tmp_path,
        'ambiguous',
        {
            '01': [
                {'session': '1', 'anat': ANAT},
                {'session': '2', 'anat': ANAT},
                {'session': '3', 'func': FUNC_MINIMAL},
            ],
        },
    )
    with pytest.raises(ValueError, match='Multiple anatomical derivatives'):
        collect_run(_raw('3'), fmriprep_dirs=[root])


def test_collect_run_multiple_datasets(tmp_path):
    """Items may come from several datasets, but must not conflict."""
    anat_root = _make(tmp_path, 'smriprep', {'01': {'anat': ANAT}})
    func_root = _make(tmp_path, 'fmriprep', {'01': {'func': FUNC_MINIMAL + FUNC_FULL_EXTRA}})

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[anat_root, func_root],
    )
    assert inputs.hmc is not None
    assert inputs.confounds is not None
    assert 'MNI152NLin6Asym' in inputs.anat2std

    other_root = _make(tmp_path, 'other', {'01': {'func': FUNC_MINIMAL}})
    with pytest.raises(ValueError, match='Conflicting derivatives for hmc'):
        collect_run(_raw(), fmriprep_dirs=[func_root, other_root])


def _split_datasets(tmp_path, start_time_b=0.5):
    """Make a full-level dataset in T1w space and a resampling-level one in MNI space.

    Each holds the preprocessed BOLD series, and the sidecar, of its own space.
    """
    func_a = [
        *FUNC_MINIMAL,
        {**RUN, 'desc': 'confounds', 'suffix': 'timeseries', 'extension': '.tsv'},
        {
            **RUN,
            'space': 'T1w',
            'desc': 'preproc',
            'suffix': 'bold',
            'metadata': {'SliceTimingCorrected': True, 'StartTime': 0.5},
        },
        {**RUN, 'space': 'T1w', 'desc': 'brain', 'suffix': 'mask'},
    ]
    func_b = [
        {
            **RUN,
            'space': 'MNI152NLin6Asym',
            'res': '2',
            'desc': 'preproc',
            'suffix': 'bold',
            'metadata': {'SliceTimingCorrected': True, 'StartTime': start_time_b},
        },
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '2', 'desc': 'brain', 'suffix': 'mask'},
    ]
    root_a = _make(tmp_path, 'full', {'01': {'anat': ANAT, 'func': func_a}})
    root_b = _make(tmp_path, 'resampling', {'01': {'func': func_b}})
    return root_a, root_b


def test_collect_run_sidecars_from_several_datasets(tmp_path):
    """Datasets with preprocessed BOLD in different spaces combine their sidecars."""
    root_a, root_b = _split_datasets(tmp_path)

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[root_a, root_b, root_a],
        references=[('T1w', {})],
    )
    assert _names(inputs.preproc_sidecars) == [
        'sub-01_task-rest_run-1_space-T1w_desc-preproc_bold.json',
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.json',
    ]
    assert sorted(inputs.preproc) == ['MNI152NLin6Asym:res-2', 'T1w']
    assert inputs.confounds is not None

    # Dataset order sets the order of the sidecars
    swapped = collect_run(_raw(), fmriprep_dirs=[root_b, root_a])
    assert swapped.preproc_sidecars == inputs.preproc_sidecars[::-1]


def test_collect_run_sidecars_disagree(tmp_path):
    """Sidecars combined from several datasets must agree on slice timing."""
    from fmripost_aroma.utils.fmriprep_records import load_sidecars
    from fmripost_aroma.utils.planning import resolve_stc

    root_a, root_b = _split_datasets(tmp_path, start_time_b=0.3)
    inputs = collect_run(_raw(), fmriprep_dirs=[root_a, root_b])
    assert len(inputs.preproc_sidecars) == 2
    with pytest.raises(ValueError, match='disagree on slice timing'):
        resolve_stc(
            {'SliceTiming': [0.0, 0.5, 1.0]},
            preproc_sidecars=load_sidecars(inputs.preproc_sidecars),
        )


def test_collect_run_two_fieldmaps(tmp_path):
    """More than one fieldmap applying to a run is an error."""
    fmaps = FMAP + [{**item, 'fmapid': 'auto00001'} for item in FMAP]
    func = FUNC_MINIMAL + FUNC_FMAP + [{**FUNC_FMAP[0], 'to': 'auto00001'}]
    root = _make(tmp_path, 'fmaps', {'01': {'fmap': fmaps, 'func': func}})

    with pytest.raises(ValueError, match='More than one fieldmap'):
        collect_run(_raw(), fmriprep_dirs=[root])


def test_collect_run_cifti(tmp_path):
    """fMRIPrep's dense time series is collected at the requested density only."""
    func = [
        {
            **RUN,
            'space': 'fsLR',
            'den': density,
            'suffix': 'bold',
            'extension': '.dtseries.nii',
            'metadata': {'RepetitionTime': 2.0},
        }
        for density in ('91k', '170k')
    ]
    # A postprocessed dense time series another tool wrote alongside fMRIPrep's
    decoy = {**func[0], 'desc': 'smoothed'}
    root = _make(
        tmp_path,
        'cifti',
        {'01': {'anat': ANAT, 'func': [*FUNC_MINIMAL, *func, decoy]}},
    )

    assert collect_run(_raw(), fmriprep_dirs=[root]).cifti is None
    for density in ('91k', '170k'):
        inputs = collect_run(_raw(), fmriprep_dirs=[root], cifti_density=density)
        assert _names(inputs.cifti) == (
            f'sub-01_task-rest_run-1_space-fsLR_den-{density}_bold.dtseries.nii'
        )

    minimal = _make(tmp_path, 'minimal', {'01': {'anat': ANAT, 'func': FUNC_MINIMAL}})
    assert collect_run(_raw(), fmriprep_dirs=[minimal], cifti_density='91k').cifti is None

    # A described dense time series alone is not fMRIPrep's
    only_decoy = _make(tmp_path, 'decoy', {'01': {'anat': ANAT, 'func': [*FUNC_MINIMAL, decoy]}})
    assert collect_run(_raw(), fmriprep_dirs=[only_decoy], cifti_density='91k').cifti is None


def _for_run(items, entities):
    """Rewrite the test run's files for the run with ``entities``."""
    return [
        {**entities, **{key: value for key, value in item.items() if key not in RUN}}
        for item in items
    ]


def test_collect_run_entities_do_not_leak(tmp_path):
    """Runs that differ by an entity one of them lacks collect only their own files."""
    cifti = {
        'space': 'fsLR',
        'den': '91k',
        'suffix': 'bold',
        'extension': '.dtseries.nii',
    }
    runs = {
        'sub-01_task-rest': {'task': 'rest'},
        'sub-01_task-rest_acq-mb': {'task': 'rest', 'acq': 'mb'},
    }
    func = []
    for entities in runs.values():
        func += _for_run([*FUNC_MINIMAL, *FUNC_FULL_EXTRA, *FUNC_FMAP, {**RUN, **cifti}], entities)

    root = _make(tmp_path, 'leak', {'01': {'anat': ANAT, 'fmap': FMAP, 'func': func}})

    for prefix in runs:
        inputs = collect_run(
            f'sub-01/func/{prefix}_bold.nii.gz',
            fmriprep_dirs=[root],
            references=[('MNI152NLin2009cAsym', {})],
            cifti_density='91k',
        )
        files = [
            inputs.hmc,
            *inputs.coreg_chain,
            inputs.run2fmap,
            inputs.confounds,
            inputs.bold_mask,
            *inputs.preproc_sidecars,
            *(path for found in inputs.preproc.values() for path in found.values()),
            inputs.cifti,
        ]
        assert len(inputs.preproc_sidecars) == 2
        assert len(inputs.preproc) == 2
        for path in files:
            assert _names(path).startswith(f'{prefix}_'), path
            assert ('acq-mb' in _names(path)) == ('acq-mb' in prefix), path


def test_collect_run_multi_echo(tmp_path):
    """The first echo of a raw multi-echo run collects fMRIPrep's combined outputs.

    fMRIPrep's derivatives of a multi-echo run have no ``echo`` entity, except the
    per-echo series it writes with ``--me-output-echos``, which must not be collected.
    """
    stc = {'SliceTimingCorrected': True, 'StartTime': 0.5}
    func = [
        *FUNC_MINIMAL,
        *FUNC_FULL_EXTRA,
        # The combined series in the space of the BOLD reference (--output-spaces func)
        {**RUN, 'desc': 'preproc', 'suffix': 'bold', 'metadata': stc},
        {**RUN, 'suffix': 'T2starmap'},
    ]
    for echo in (1, 2, 3):
        func.append({**RUN, 'echo': echo, 'desc': 'preproc', 'suffix': 'bold', 'metadata': stc})

    root = _make(tmp_path, 'me', {'01': {'anat': ANAT, 'func': func}})

    inputs = collect_run(
        'sub-01/func/sub-01_task-rest_run-1_echo-1_bold.nii.gz',
        fmriprep_dirs=[root],
        references=[('func', {}), ('MNI152NLin2009cAsym', {})],
    )

    assert inputs.entities['run'] == 1
    assert 'echo' not in inputs.entities
    assert _names(inputs.preproc) == {
        'MNI152NLin6Asym:res-2': {
            'bold': BOLD_MNI6,
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz',
        },
        'MNI152NLin2009cAsym': {
            'bold': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz',
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz',
        },
        'func': {
            'bold': 'sub-01_task-rest_run-1_desc-preproc_bold.nii.gz',
            'mask': 'sub-01_task-rest_run-1_desc-brain_mask.nii.gz',
        },
    }
    assert sorted(_names(inputs.preproc_sidecars)) == [
        'sub-01_task-rest_run-1_desc-preproc_bold.json',
        'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.json',
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.json',
    ]
    assert _names(inputs.confounds) == 'sub-01_task-rest_run-1_desc-confounds_timeseries.tsv'
    assert inputs.hmc is not None
    assert inputs.coreg_chain is not None


def test_collect_run_fmriprep25_fieldmap_transform(tmp_path):
    """fMRIPrep 25's ``from-boldref``, ``desc-fmap`` transform name is collected."""
    func = FUNC_MINIMAL + [{**FUNC_FMAP[0], 'desc': 'fmap'}]
    root = _make(tmp_path, 'fmriprep25', {'01': {'fmap': FMAP, 'func': func}})

    inputs = collect_run(_raw(), fmriprep_dirs=[root])
    assert inputs.fmap_id == 'auto00000'
    assert _names(inputs.run2fmap) == (
        'sub-01_task-rest_run-1_from-boldref_to-auto00000_mode-image_desc-fmap_xfm.txt'
    )
