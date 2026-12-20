"""BIDS-related interfaces for fMRIPost-AROMA."""

from json import loads

from fmripost.interfaces.bids import DerivativesDataSink as _FMRIPostDataSink

from fmripost_aroma.data import load as load_data

#: fMRIPost-AROMA's entities and path patterns
fmripost_aroma_spec = loads(load_data('io_spec.json').read_text())


class DerivativesDataSink(
    _FMRIPostDataSink,
    entities=fmripost_aroma_spec['entities'],
    patterns=fmripost_aroma_spec['patterns'],
):
    """Store derivative files.

    A child class of fMRIPost's DerivativesDataSink, which names surface and CIFTI
    outputs as fMRIPrep does, using fMRIPost-AROMA's entities and path patterns.
    The surface or CIFTI density may be given as ``den`` or ``density``.
    """
