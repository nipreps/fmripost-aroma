"""Tests for the helper functions in fmripost_aroma.workflows.aroma."""

import os

import nibabel as nb
import numpy as np
import pytest

from fmripost_aroma.workflows.aroma import _merge_thresholded_maps, _select_melodic_files

SHAPE = (4, 5, 6)


def _write_img(data, path):
    nb.Nifti1Image(data.astype(np.float32), np.eye(4)).to_filename(path)


def _make_melodic_dir(tmp_path, n_components=3, nonconverged=()):
    """Build a fake MELODIC output directory.

    ``melodic_IC.nii.gz`` holds dense (unthresholded) maps, valued ``100 + i``.
    ``stats/thresh_zstat<i>.nii.gz`` holds sparse maps valued ``i`` in a single voxel.
    A component in ``nonconverged`` gets a two-volume file,
    with an empty first volume and the usable map last, as MELODIC writes it
    when mixture modeling does not converge.
    """
    melodic_dir = tmp_path / 'melodic.ica'
    stats_dir = melodic_dir / 'stats'
    stats_dir.mkdir(parents=True)

    ic_data = np.stack(
        [np.full(SHAPE, 100.0 + i_comp) for i_comp in range(1, n_components + 1)],
        axis=-1,
    )
    _write_img(ic_data, melodic_dir / 'melodic_IC.nii.gz')
    (melodic_dir / 'melodic_mix').write_text('0 0 0\n')
    (melodic_dir / 'melodic_ICstats').write_text('0 0\n')

    for i_comp in range(1, n_components + 1):
        thresh = np.zeros(SHAPE)
        thresh[i_comp, 0, 0] = i_comp
        if i_comp in nonconverged:
            thresh = np.stack([np.zeros(SHAPE), thresh], axis=-1)

        _write_img(thresh, stats_dir / f'thresh_zstat{i_comp}.nii.gz')

    return melodic_dir


def test_merge_thresholded_maps(tmp_path):
    """Thresholded maps are merged in component order, not the dense melodic_IC maps."""
    melodic_dir = _make_melodic_dir(tmp_path, n_components=3)
    out_file = _merge_thresholded_maps(
        str(melodic_dir),
        str(melodic_dir / 'melodic_IC.nii.gz'),
        str(tmp_path / 'melodic_IC_thr.nii.gz'),
    )

    data = nb.load(out_file).get_fdata()
    assert data.shape == (*SHAPE, 3)
    for i_comp in range(1, 4):
        comp = data[..., i_comp - 1]
        assert comp[i_comp, 0, 0] == i_comp
        assert np.count_nonzero(comp) == 1


def test_merge_thresholded_maps_nonconverged(tmp_path):
    """When mixture modeling did not converge, the last map of thresh_zstat is used."""
    melodic_dir = _make_melodic_dir(tmp_path, n_components=3, nonconverged=(2,))
    out_file = _merge_thresholded_maps(
        str(melodic_dir),
        str(melodic_dir / 'melodic_IC.nii.gz'),
        str(tmp_path / 'melodic_IC_thr.nii.gz'),
    )

    data = nb.load(out_file).get_fdata()
    assert data.shape == (*SHAPE, 3)
    assert data[2, 0, 0, 1] == 2
    assert np.count_nonzero(data[..., 1]) == 1


def test_merge_thresholded_maps_missing(tmp_path):
    """A missing thresh_zstat file is an error, not a silently shorter file."""
    melodic_dir = _make_melodic_dir(tmp_path, n_components=3)
    os.remove(melodic_dir / 'stats' / 'thresh_zstat3.nii.gz')
    with pytest.raises(FileNotFoundError, match='component 3'):
        _merge_thresholded_maps(
            str(melodic_dir),
            str(melodic_dir / 'melodic_IC.nii.gz'),
            str(tmp_path / 'melodic_IC_thr.nii.gz'),
        )


def test_merge_thresholded_maps_shape_mismatch(tmp_path):
    """A thresholded map on a different grid from melodic_IC is an error."""
    melodic_dir = _make_melodic_dir(tmp_path, n_components=2)
    _write_img(np.zeros((3, 3, 3)), melodic_dir / 'stats' / 'thresh_zstat2.nii.gz')
    with pytest.raises(ValueError, match='does not match'):
        _merge_thresholded_maps(
            str(melodic_dir),
            str(melodic_dir / 'melodic_IC.nii.gz'),
            str(tmp_path / 'melodic_IC_thr.nii.gz'),
        )


def test_select_melodic_files(tmp_path, monkeypatch):
    """The classifier gets the thresholded maps; melodic_IC is still returned unchanged."""
    melodic_dir = _make_melodic_dir(tmp_path, n_components=2)
    work_dir = tmp_path / 'work'
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    outputs = _select_melodic_files(str(melodic_dir))
    mixing, component_maps, thresholded_maps, component_stats = outputs
    assert mixing == str(melodic_dir / 'melodic_mix')
    assert component_maps == str(melodic_dir / 'melodic_IC.nii.gz')
    assert component_stats == str(melodic_dir / 'melodic_ICstats')
    assert thresholded_maps == str(work_dir / 'melodic_IC_thr.nii.gz')

    thr_data = nb.load(thresholded_maps).get_fdata()
    assert thr_data.shape == (*SHAPE, 2)
    assert np.count_nonzero(thr_data) == 2
