"""What fMRIPost-AROMA processes.

The modules shared by the fMRIPost pipelines (:mod:`~fmripost_aroma.utils.collect`,
:mod:`~fmripost_aroma.utils.planning`, :mod:`~fmripost_aroma.utils.fmriprep_records`,
:mod:`~fmripost_aroma.interfaces.nipost` and :mod:`~fmripost_aroma.workflows.resampling`)
are the same in every pipeline. What differs between pipelines is set here.
"""

#: The output reference the pipeline's processing runs in, as a ``(space, spec)`` pair.
#: ICA-AROMA runs in MNI152NLin6Asym at 2 mm, the space of its masks and classifier.
PROCESSING_SPACE = ('MNI152NLin6Asym', {'res': '2'})

#: Output references written when ``--output-spaces`` is not given.
#: An empty ``--output-spaces`` writes none.
DEFAULT_OUTPUT_SPACES: tuple[tuple[str, dict], ...] = (PROCESSING_SPACE,)

#: Other output references that are always collected and planned, whether or not
#: they are requested with ``--output-spaces`` (e.g., a template that confounds are
#: computed in). They are planned as internal unless requested.
REQUIRED_REFERENCES: tuple[tuple[str, dict], ...] = ()
