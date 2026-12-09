"""Tests for the ICA-AROMA classification rules and their metadata."""

import numpy as np
import pandas as pd

from fmripost_aroma.utils.utils import HYPERPLANE, THR_CSF, THR_HFC, classification


def _features(**columns):
    defaults = {'edge_fract': 0.0, 'csf_fract': 0.0, 'max_RP_corr': 0.0, 'HFC': 0.0}
    n_rows = len(next(iter(columns.values())))
    data = {key: columns.get(key, [value] * n_rows) for key, value in defaults.items()}
    return pd.DataFrame(data)


def test_hyperplane_rejects_positive_projection_and_metadata_says_so():
    """A component with a projection above zero is rejected, as the metadata states."""
    features_df = _features(max_RP_corr=[1.0, 0.0], edge_fract=[1.0, 0.0])
    proj = HYPERPLANE[0] + features_df[['max_RP_corr', 'edge_fract']].values @ HYPERPLANE[1:]
    assert proj[0] > 0
    assert proj[1] < 0

    clf_df, metadata = classification(features_df)

    assert clf_df['classification'].tolist() == ['rejected', 'accepted']
    assert clf_df['rationale'].tolist() == ['hyperplane', '']
    hyperplane_text = metadata['rationale']['Levels']['hyperplane']
    assert 'greater than zero' in hyperplane_text
    assert 'less than' not in hyperplane_text


def test_threshold_metadata_matches_rules():
    """Components just above the CSF and HFC thresholds are rejected, as the metadata states."""
    features_df = _features(
        csf_fract=[THR_CSF + 0.01, THR_CSF, 0.0],
        HFC=[0.0, 0.0, THR_HFC + 0.01],
    )

    clf_df, metadata = classification(features_df)

    assert clf_df['classification'].tolist() == ['rejected', 'accepted', 'rejected']
    assert clf_df['rationale'].tolist() == ['CSF', '', 'HFC']
    levels = metadata['rationale']['Levels']
    assert levels['CSF'] == f'The csf_fract value is higher than {THR_CSF}'
    assert levels['HFC'] == f'The HFC value is higher than {THR_HFC}'


def test_nan_max_rp_corr_is_not_rejected_by_hyperplane():
    """A NaN feature cannot satisfy the hyperplane criterion (feature_time_series warns)."""
    features_df = _features(max_RP_corr=[np.nan], edge_fract=[1.0])

    clf_df, _ = classification(features_df)

    assert clf_df['classification'].tolist() == ['accepted']
