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
"""Miscellaneous utilities, adapted from fMRIPrep's ``fmriprep.utils.misc``."""

from functools import cache


def check_deps(workflow):
    """List the workflow's command-line interfaces whose executables are missing.

    Parameters
    ----------
    workflow : :obj:`nipype.pipeline.engine.Workflow`
        The workflow to check.

    Returns
    -------
    missing : :obj:`list` of :obj:`tuple`
        Sorted ``(interface class name, command)`` pairs, one per node whose command
        is not on the ``PATH``.
    """
    from nipype.utils.filemanip import which

    return sorted(
        (node.interface.__class__.__name__, node.interface._cmd)
        for node in workflow._get_all_nodes()
        if (hasattr(node.interface, '_cmd') and which(node.interface._cmd.split()[0]) is None)
    )


@cache
def estimate_bold_mem_usage(bold_fname: str) -> tuple[int, dict]:
    """Estimate the memory needed to process a BOLD series.

    Parameters
    ----------
    bold_fname : :obj:`str`
        Path to the BOLD series.

    Returns
    -------
    bold_tlen : :obj:`int`
        Number of volumes.
    mem_gb : :obj:`dict`
        Memory estimates in GB: ``filesize`` (the series as 8-byte floats),
        ``resampled`` (four times that) and ``largemem`` (more for long series).
    """
    import nibabel as nb
    import numpy as np

    img = nb.load(bold_fname)
    nvox = int(np.prod(img.shape, dtype='u8'))
    # Assume tools will coerce to 8-byte floats to be safe
    bold_size_gb = 8 * nvox / (1024**3)
    bold_tlen = img.shape[-1]
    mem_gb = {
        'filesize': bold_size_gb,
        'resampled': bold_size_gb * 4,
        'largemem': bold_size_gb * (max(bold_tlen / 100, 1.0) + 4),
    }

    return bold_tlen, mem_gb
