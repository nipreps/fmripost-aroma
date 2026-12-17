"""What fMRIPost-AROMA processes.

The code shared by the fMRIPost pipelines is in the :mod:`fmripost` package, which
takes what differs between pipelines as arguments. Those values are set here, and
passed to it by :mod:`fmripost_aroma.workflows.runs` and :mod:`fmripost_aroma.workflows.base`.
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
