# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2024 The NiPreps Developers <nipreps@gmail.com>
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
"""Tests for fmripost_aroma.utils.misc and fmripost_aroma._warnings."""

import importlib
import logging
import sys
import warnings

import nibabel as nb
import numpy as np
from nipype.interfaces.base import CommandLine
from nipype.interfaces.utility import IdentityInterface
from nipype.pipeline import engine as pe

from fmripost_aroma.utils.misc import check_deps, estimate_bold_mem_usage


def test_check_deps_reports_missing_commands():
    """Only command-line nodes whose executable is not on the PATH are listed."""
    workflow = pe.Workflow(name='wf')
    workflow.add_nodes(
        [
            pe.Node(IdentityInterface(fields=['a']), name='identity'),
            pe.Node(CommandLine(command='python'), name='present'),
            pe.Node(CommandLine(command='not-a-real-binary-xyz --flag'), name='missing'),
        ]
    )

    assert check_deps(workflow) == [('CommandLine', 'not-a-real-binary-xyz --flag')]


def test_estimate_bold_mem_usage(tmp_path):
    """The estimates follow the series size and length."""
    estimate_bold_mem_usage.cache_clear()
    shape = (4, 5, 6, 250)
    bold_file = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(np.zeros(shape, dtype='int16'), np.eye(4)).to_filename(bold_file)

    bold_tlen, mem_gb = estimate_bold_mem_usage(str(bold_file))

    size_gb = 8 * np.prod(shape) / (1024**3)
    assert bold_tlen == 250
    assert mem_gb['filesize'] == size_gb
    assert mem_gb['resampled'] == size_gb * 4
    assert mem_gb['largemem'] == size_gb * 6.5


def test_warnings_go_to_logger(monkeypatch, caplog):
    """Importing _warnings routes warnings.warn to the py.warnings logger."""
    monkeypatch.setattr(warnings, 'warn', warnings.warn)
    monkeypatch.setattr(warnings, 'showwarning', warnings.showwarning)
    monkeypatch.delitem(sys.modules, 'fmripost_aroma._warnings', raising=False)
    importlib.import_module('fmripost_aroma._warnings')

    with caplog.at_level(logging.WARNING, logger='py.warnings'):
        warnings.warn('something odd', UserWarning, stacklevel=1)

    assert [rec.name for rec in caplog.records] == ['py.warnings']
    assert caplog.records[0].getMessage().endswith(': something odd')


def test_warnings_showwarning_and_extra_kwargs(monkeypatch, caplog):
    """showwarning is routed too, and unexpected keyword arguments are logged."""
    monkeypatch.setattr(warnings, 'warn', warnings.warn)
    monkeypatch.setattr(warnings, 'showwarning', warnings.showwarning)
    monkeypatch.delitem(sys.modules, 'fmripost_aroma._warnings', raising=False)
    importlib.import_module('fmripost_aroma._warnings')

    with caplog.at_level(logging.WARNING, logger='py.warnings'):
        warnings.showwarning('shown', UserWarning, 'file.py', 1)
        warnings.warn('with extras', UserWarning, stacklevel=1, skip_file_prefixes=())

    messages = [rec.getMessage() for rec in caplog.records]
    assert messages[0].endswith(': shown')
    assert messages[1] == "Extra warning kwargs: {'skip_file_prefixes': ()}"
    assert messages[2].endswith(': with extras')
