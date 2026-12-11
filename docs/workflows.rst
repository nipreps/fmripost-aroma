.. include:: links.rst

===========================
Processing pipeline details
===========================

*fMRIPost-AROMA* adapts its pipeline depending on what data and metadata are
available and are used as the input.
For example, BOLD series that *fMRIPrep* did not write are generated from the raw
BOLD series, with slice-timing correction and Jacobian modulation of the fieldmap
correction applied as *fMRIPrep*'s outputs and ``fmriprep.toml`` record.
When *fMRIPrep* left no record of them, *fMRIPrep*'s defaults are assumed (with a
warning), and ``--force``/``--ignore`` override them.

A (very) high-level view of the simplest pipeline is presented below:

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from fmripost_aroma.utils.docs import mock_config
    from fmripost_aroma.workflows.base import init_single_subject_wf

    with mock_config():
        wf = init_single_subject_wf('01')
