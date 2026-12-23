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
"""Utilities and mocks for building the documentation and testing."""

import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

from toml import loads

from fmripost_aroma.data import load as load_data


def _write_skeleton(root):
    """Write a minimal fMRIPrep derivatives dataset with one BOLD run of sub-01.

    The BOLD series is a tiny image: building the workflows reads its header only.
    """
    import nibabel as nb
    import numpy as np

    root = Path(root)
    (root / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep skeleton for documentation',
                'BIDSVersion': '1.10.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep'}],
            },
        ),
    )
    func_dir = root / 'sub-01' / 'func'
    func_dir.mkdir(parents=True)
    stem = 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold'
    bold = nb.Nifti1Image(np.zeros((2, 2, 2, 10), dtype=np.int16), np.diag([2, 2, 2, 1]))
    bold.header.set_xyzt_units('mm', 'sec')
    bold.header['pixdim'][4] = 2.0
    bold.to_filename(func_dir / f'{stem}.nii.gz')
    mask = nb.Nifti1Image(np.ones(bold.shape[:3], dtype=np.uint8), bold.affine)
    mask.to_filename(func_dir / f'{stem.replace("desc-preproc_bold", "desc-brain_mask")}.nii.gz')
    (func_dir / f'{stem}.json').write_text(json.dumps({'RepetitionTime': 2.0}))
    columns = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']
    rows = ['\t'.join(['0'] * len(columns))] * bold.shape[3]
    (func_dir / 'sub-01_task-rest_desc-confounds_timeseries.tsv').write_text(
        '\n'.join(['\t'.join(columns), *rows]) + '\n',
    )
    return root


@contextmanager
def mock_config():
    """Configure fMRIPost-AROMA for building workflows without real data.

    The settings come from ``fmripost_aroma/data/tests/config.toml``.
    The input dataset is an empty fMRIPrep derivatives skeleton,
    and the input, output, working and log directories are temporary,
    so the workflows of :mod:`fmripost_aroma.workflows.base` can be built anywhere,
    for instance by the ``.. workflow::`` directives of the documentation.

    On exit, the config sections it changes are restored, so no setting points to the
    temporary directories it removes.
    """
    from fmripost_aroma import config

    sections = (config.execution, config.workflow, config.nipype, config.seeds)
    saved = {
        section: {k: v for k, v in vars(section).items() if not k.startswith('__')}
        for section in sections
    }

    _old_fs = os.getenv('FREESURFER_HOME')
    if not _old_fs:
        os.environ['FREESURFER_HOME'] = mkdtemp()

    filename = load_data('tests/config.toml').resolve()
    settings = loads(filename.read_text())
    for sectionname, configs in settings.items():
        if sectionname != 'environment':
            section = getattr(config, sectionname)
            section.load(configs, init=False)

    temp_dirs = [Path(mkdtemp()) for _ in range(4)]
    bids_dir, output_dir, work_dir, log_dir = temp_dirs
    # The skeleton is the only input: drop inputs selected by earlier configurations
    config.execution.bids_dir = _write_skeleton(bids_dir)
    config.execution.derivatives = {}
    config.execution.bids_filters = None
    config.execution.session_label = None
    config.execution.task_id = None
    config.execution.echo_idx = None
    config.execution.output_dir = output_dir
    config.execution.work_dir = work_dir
    config.execution.log_dir = log_dir

    config.nipype.omp_nthreads = 1
    config.nipype.init()
    config.loggers.init()

    config.execution.bids_database_dir = None
    config.execution._layout = None
    config.execution.init()
    config.init_spaces()

    try:
        yield
    finally:
        for temp_dir in temp_dirs:
            shutil.rmtree(temp_dir, ignore_errors=True)

        if not _old_fs:
            del os.environ['FREESURFER_HOME']

        for section, attrs in saved.items():
            for name in set(vars(section)) - set(attrs):
                if not name.startswith('__'):
                    delattr(section, name)

            for name, value in attrs.items():
                setattr(section, name, value)

        config.loggers.init()
