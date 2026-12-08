"""Tests for fmripost_aroma.utils.docs."""

from fmripost_aroma.utils.docs import mock_config


def test_mock_config_builds_documented_workflows():
    """The ``.. workflow::`` directives of the documentation build without real data."""
    from fmripost_aroma import config
    from fmripost_aroma.workflows.base import init_fmripost_aroma_wf, init_single_subject_wf

    with mock_config():
        temp_dirs = [
            config.execution.bids_dir,
            config.execution.output_dir,
            config.execution.work_dir,
            config.execution.log_dir,
        ]
        assert all(temp_dir.is_dir() for temp_dir in temp_dirs)

        subject_wf = init_single_subject_wf('01')
        assert subject_wf.name == 'sub_01_wf'

        wf = init_fmripost_aroma_wf()
        assert wf.list_node_names()

    assert not any(temp_dir.exists() for temp_dir in temp_dirs)
