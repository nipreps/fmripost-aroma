"""Tests for the AROMAClassifier interface."""

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from fmripost_aroma.interfaces.aroma import AROMAClassifier

N_VOLUMES = 50
SKIP = 2


def _write_inputs(path, n_components, maps_ndim):
    """Write motion parameters, a mixing matrix, component maps and stats for the classifier."""
    rng = np.random.default_rng(0)
    motion = pd.DataFrame(
        np.cumsum(rng.standard_normal((N_VOLUMES, 6)), axis=0) * 0.01,
        columns=['rot_x', 'rot_y', 'rot_z', 'trans_x', 'trans_y', 'trans_z'],
    )
    motpars = path / 'confounds.tsv'
    motion.to_csv(motpars, sep='\t', index=False)

    mixing = path / 'melodic_mix'
    np.savetxt(mixing, rng.standard_normal((N_VOLUMES - SKIP, n_components)))

    affine = np.diag([8.0, 8.0, 8.0, 1.0])
    affine[:3, 3] = [-90, -126, -72]
    shape = (23, 28, 23) if maps_ndim == 3 else (23, 28, 23, n_components)
    data = rng.standard_normal(shape).astype(np.float32)
    data[np.abs(data) < 1] = 0
    component_maps = path / 'melodic_IC_thr.nii.gz'
    nb.Nifti1Image(data, affine).to_filename(component_maps)

    component_stats = path / 'melodic_ICstats'
    lines = [f'{10.0 / (i + 1):.4f}  {5.0 / (i + 1):.4f}' for i in range(n_components)]
    component_stats.write_text('\n'.join(lines) + '\n')

    return {
        'motpars': str(motpars),
        'mixing': str(mixing),
        'component_maps': str(component_maps),
        'component_stats': str(component_stats),
    }


@pytest.mark.parametrize(
    ('n_components', 'maps_ndim'),
    [(1, 3), (1, 4), (3, 4)],
)
def test_classifier_runs(tmp_path, monkeypatch, n_components, maps_ndim):
    """One-component inputs (1D mixing matrix, 3D or 4D map) classify like several."""
    inputs = _write_inputs(tmp_path, n_components, maps_ndim)
    monkeypatch.chdir(tmp_path)

    result = AROMAClassifier(TR=2.0, skip_vols=SKIP, seed=0, **inputs).run()

    features_df = pd.read_table(result.outputs.aroma_features)
    assert features_df.shape[0] == n_components
    assert features_df['component'].tolist() == list(range(1, n_components + 1))
    assert set(features_df['classification']) <= {'accepted', 'rejected'}
    assert np.all(np.isfinite(features_df['max_RP_corr']))


def test_classifier_component_count_mismatch(tmp_path, monkeypatch):
    """A 3D map (one component) does not match a two-component mixing matrix."""
    inputs = _write_inputs(tmp_path, 2, 3)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match=r'number of components in component maps file \(1\)'):
        AROMAClassifier(TR=2.0, skip_vols=SKIP, seed=0, **inputs).run()
