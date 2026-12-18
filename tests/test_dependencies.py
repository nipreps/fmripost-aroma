"""Check that the programs fMRIPost-AROMA runs outside Python are installed and work"""

import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which('wb_command') is None, reason='wb_command not found')
def test_wb_command():
    """Connectome Workbench, for surface and CIFTI outputs, runs"""
    result = subprocess.run(  # noqa: S603
        [shutil.which('wb_command'), '-version'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'Connectome Workbench' in result.stdout
