"""Tests for fmripost_aroma.interfaces.nipost, against fMRIPrep's own interfaces."""

import nibabel as nb
import nitransforms as nt
import numpy as np
import pytest

from fmripost_aroma.interfaces.nipost import (
    NiPostResample,
    NiPostResampleImage,
    estimate_resample_mem_gb,
)

METADATA = {'PhaseEncodingDirection': 'j-', 'TotalReadoutTime': 0.05, 'RepetitionTime': 2.0}

# The comparisons below follow the resampling interfaces of fMRIPrep's development
# branch (26.0), which added ReconstructGradient; fMRIPrep 25.2's interfaces differ.
requires_fmriprep_26_resampling = pytest.mark.skipif(
    not hasattr(
        pytest.importorskip('fmriprep.interfaces.resampling'),
        'ReconstructGradient',
    ),
    reason="fMRIPrep's resampling interfaces predate 26.0",
)


def _rigid(rotation_z=0.0, translation=(0.0, 0.0, 0.0)):
    cos, sin = np.cos(rotation_z), np.sin(rotation_z)
    matrix = np.eye(4)
    matrix[:2, :2] = [[cos, -sin], [sin, cos]]
    matrix[:3, 3] = translation
    return matrix


@pytest.fixture
def inputs(tmp_path):
    """Write a synthetic BOLD series, transforms, a target grid and fieldmap coefficients."""
    rng = np.random.default_rng(1234)

    # BOLD in LAS orientation, so reorientation to positive cosines matters
    bold_affine = np.diag([-3.0, 3.0, 3.5, 1.0])
    bold_affine[:3, 3] = [24.0, -27.0, -21.0]
    grid = np.mgrid[:16, :18, :12].astype('f4')
    base = np.sin(grid[0] / 3) + np.cos(grid[1] / 4) + grid[2] / 12
    data = np.stack([base + 0.05 * rng.standard_normal(base.shape) for _ in range(4)], axis=-1)
    bold = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(100 + 10 * data.astype('f4'), bold_affine).to_filename(bold)

    mask = tmp_path / 'boldref_mask.nii.gz'
    mask_data = np.zeros((16, 18, 12), dtype='u1')
    mask_data[3:13, 4:14, 2:10] = 1
    nb.Nifti1Image(mask_data, bold_affine).to_filename(mask)

    hmc = tmp_path / 'hmc.txt'
    nt.linear.LinearTransformsMapping(
        [_rigid(0.01 * i, (0.2 * i, -0.1 * i, 0.05 * i)) for i in range(4)]
    ).to_filename(hmc, fmt='itk')

    coreg = tmp_path / 'coreg.txt'
    nt.linear.Affine(_rigid(0.02, (1.0, -0.5, 0.3))).to_filename(coreg, fmt='itk')

    anat2std = tmp_path / 'anat2std.txt'
    nt.linear.Affine(_rigid(-0.01, (-0.4, 0.6, 0.2))).to_filename(anat2std, fmt='itk')

    run2fmap = tmp_path / 'run2fmap.txt'
    nt.linear.Affine(_rigid(0.005, (0.3, 0.2, -0.1))).to_filename(run2fmap, fmt='itk')

    target_affine = np.diag([2.5, 2.5, 2.5, 1.0])
    target_affine[:3, 3] = [-20.0, -22.0, -18.0]
    target = tmp_path / 'target.nii.gz'
    nb.Nifti1Image(np.ones((17, 19, 15), dtype='u1'), target_affine).to_filename(target)

    # One level of B-spline coefficients (Hz) on a 10 mm lattice covering the FoV
    coeff_affine = np.diag([10.0, 10.0, 10.0, 1.0])
    coeff_affine[:3, 3] = [-40.0, -40.0, -40.0]
    coeffs = tmp_path / 'coeff.nii.gz'
    nb.Nifti1Image(
        (20 * rng.standard_normal((9, 9, 9))).astype('f4'),
        coeff_affine,
    ).to_filename(coeffs)

    return {
        'bold': str(bold),
        'mask': str(mask),
        'hmc': str(hmc),
        'coreg': str(coreg),
        'anat2std': str(anat2std),
        'run2fmap': str(run2fmap),
        'target': str(target),
        'coeffs': str(coeffs),
    }


def _fmriprep_resample(inputs, *, fieldmap, jacobian):
    """Resample as fMRIPrep's bold_std_wf does (fmriprep/workflows/bold/apply.py)."""
    from fmriprep.interfaces.resampling import (
        DistortionParameters,
        ReconstructFieldmap,
        ReconstructGradient,
        ResampleSeries,
    )

    resample = ResampleSeries(
        in_file=inputs['bold'],
        ref_file=inputs['target'],
        transforms=[inputs['hmc'], inputs['coreg'], inputs['anat2std']],
    )
    if fieldmap:
        chain = [inputs['run2fmap'], inputs['coreg'], inputs['anat2std']]
        inverse = [True, False, False]
        params = DistortionParameters(metadata=METADATA, in_file=inputs['bold']).run().outputs
        resample.inputs.ro_time = params.readout_time
        resample.inputs.pe_dir = params.pe_direction
        resample.inputs.fieldmap = (
            ReconstructFieldmap(
                in_coeffs=[inputs['coeffs']],
                target_ref_file=inputs['target'],
                transforms=chain,
                inverse=inverse,
            )
            .run()
            .outputs.out_file
        )
        if jacobian:
            resample.inputs.fieldmap_gradient = (
                ReconstructGradient(
                    in_coeffs=[inputs['coeffs']],
                    target_ref_file=inputs['target'],
                    transforms=chain,
                    inverse=inverse,
                    epi2fmap_xfm=inputs['run2fmap'],
                )
                .run()
                .outputs.out_file
            )

    return nb.load(resample.run().outputs.out_file)


@requires_fmriprep_26_resampling
@pytest.mark.parametrize(
    ('fieldmap', 'jacobian'),
    [(False, False), (True, False), (True, True)],
)
def test_resample_matches_fmriprep(inputs, tmp_path, monkeypatch, fieldmap, jacobian):
    monkeypatch.chdir(tmp_path)
    resample = NiPostResample(
        bold_file=inputs['bold'],
        metadata=METADATA,
        target_ref=inputs['target'],
        hmc_xfm=inputs['hmc'],
        coreg_xfms=[inputs['coreg']],
        anat2std_xfm=inputs['anat2std'],
        jacobian=jacobian,
    )
    if fieldmap:
        resample.inputs.run2fmap_xfm = inputs['run2fmap']
        resample.inputs.fmap_coeffs = [inputs['coeffs']]

    ours = nb.load(resample.run().outputs.out_file)
    theirs = _fmriprep_resample(inputs, fieldmap=fieldmap, jacobian=jacobian)

    assert ours.shape == (17, 19, 15, 4)
    assert np.allclose(ours.affine, theirs.affine)
    assert np.array_equal(ours.get_fdata(), theirs.get_fdata())
    assert ours.get_data_dtype() == np.float32
    assert np.count_nonzero(ours.get_fdata()) > 0.5 * ours.get_fdata().size


def test_fieldmap_changes_output(inputs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = {
        'bold_file': inputs['bold'],
        'metadata': METADATA,
        'target_ref': inputs['target'],
        'hmc_xfm': inputs['hmc'],
        'coreg_xfms': [inputs['coreg']],
        'anat2std_xfm': inputs['anat2std'],
    }
    plain = NiPostResample(**common).run().outputs.out_file
    plain = nb.load(plain).get_fdata()
    corrected = NiPostResample(
        **common,
        run2fmap_xfm=inputs['run2fmap'],
        fmap_coeffs=[inputs['coeffs']],
    ).run()
    assert not np.allclose(nb.load(corrected.outputs.out_file).get_fdata(), plain)


def test_resample_without_pe_metadata(inputs, tmp_path, monkeypatch):
    """Without a fieldmap, phase-encoding metadata is not needed."""
    monkeypatch.chdir(tmp_path)
    result = NiPostResample(
        bold_file=inputs['bold'],
        metadata={},
        target_ref=inputs['target'],
        hmc_xfm=inputs['hmc'],
    ).run()
    assert nb.load(result.outputs.out_file).shape == (17, 19, 15, 4)


@pytest.mark.parametrize(
    'metadata',
    [{'PhaseEncodingDirection': 'j-'}, {'TotalReadoutTime': 0.05}],
)
def test_resample_fieldmap_skipped_without_pe_info(inputs, tmp_path, monkeypatch, metadata):
    """Without a readout time or PE direction, the fieldmap is not applied, as in fMRIPrep."""
    monkeypatch.chdir(tmp_path)
    common = {
        'bold_file': inputs['bold'],
        'metadata': metadata,
        'target_ref': inputs['target'],
        'hmc_xfm': inputs['hmc'],
        'coreg_xfms': [inputs['coreg']],
        'anat2std_xfm': inputs['anat2std'],
    }
    plain = NiPostResample(**common).run()
    with_fieldmap = NiPostResample(
        **common,
        run2fmap_xfm=inputs['run2fmap'],
        fmap_coeffs=[inputs['coeffs']],
        jacobian=True,
    ).run()
    assert np.array_equal(
        nb.load(with_fieldmap.outputs.out_file).get_fdata(),
        nb.load(plain.outputs.out_file).get_fdata(),
    )


def test_resample_fallback_readout_time(inputs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = {
        'bold_file': inputs['bold'],
        'target_ref': inputs['target'],
        'run2fmap_xfm': inputs['run2fmap'],
        'fmap_coeffs': [inputs['coeffs']],
    }
    with_metadata = NiPostResample(**common, metadata=METADATA).run()
    with_fallback = NiPostResample(
        **common,
        metadata={'PhaseEncodingDirection': 'j-'},
        fallback_trt=0.05,
    ).run()
    assert np.array_equal(
        nb.load(with_metadata.outputs.out_file).get_fdata(),
        nb.load(with_fallback.outputs.out_file).get_fdata(),
    )


@requires_fmriprep_26_resampling
@pytest.mark.parametrize(
    'metadata',
    [{'PhaseEncodingDirection': 'j-'}, {'TotalReadoutTime': 0.05}],
)
def test_resample_fieldmap_without_pe_info(inputs, tmp_path, monkeypatch, metadata):
    """Without a readout time or PE direction, fMRIPrep resamples without SDC."""
    from fmriprep.interfaces.resampling import (
        DistortionParameters,
        ReconstructFieldmap,
        ResampleSeries,
    )

    monkeypatch.chdir(tmp_path)
    ours = NiPostResample(
        bold_file=inputs['bold'],
        metadata=metadata,
        target_ref=inputs['target'],
        hmc_xfm=inputs['hmc'],
        coreg_xfms=[inputs['coreg']],
        anat2std_xfm=inputs['anat2std'],
        run2fmap_xfm=inputs['run2fmap'],
        fmap_coeffs=[inputs['coeffs']],
    ).run()

    params = DistortionParameters(metadata=metadata, in_file=inputs['bold']).run().outputs
    fieldmap = ReconstructFieldmap(
        in_coeffs=[inputs['coeffs']],
        target_ref_file=inputs['target'],
        transforms=[inputs['run2fmap'], inputs['coreg'], inputs['anat2std']],
        inverse=[True, False, False],
    ).run()
    resample = ResampleSeries(
        in_file=inputs['bold'],
        ref_file=inputs['target'],
        transforms=[inputs['hmc'], inputs['coreg'], inputs['anat2std']],
        fieldmap=fieldmap.outputs.out_file,
    )
    if params.readout_time:
        resample.inputs.ro_time = params.readout_time

    if params.pe_direction:
        resample.inputs.pe_dir = params.pe_direction

    theirs = nb.load(resample.run().outputs.out_file)
    assert np.array_equal(nb.load(ours.outputs.out_file).get_fdata(), theirs.get_fdata())


def test_resample_fieldmap_requires_transform(inputs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='requires run2fmap_xfm'):
        NiPostResample(
            bold_file=inputs['bold'],
            metadata=METADATA,
            target_ref=inputs['target'],
            fmap_coeffs=[inputs['coeffs']],
        ).run()


def test_resample_image_identity(inputs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = NiPostResampleImage(in_file=inputs['mask'], target_ref=inputs['mask']).run()
    out = nb.load(result.outputs.out_file)

    assert out.get_data_dtype() == np.uint8
    assert np.array_equal(
        np.asanyarray(out.dataobj), np.asanyarray(nb.load(inputs['mask']).dataobj)
    )


def test_resample_image_matches_resample_chain(inputs, tmp_path, monkeypatch):
    """A mask follows the BOLD chain without head motion, and stays binary."""
    monkeypatch.chdir(tmp_path)
    result = NiPostResampleImage(
        in_file=inputs['mask'],
        target_ref=inputs['target'],
        transforms=[inputs['coreg'], inputs['anat2std']],
    ).run()
    out = np.asanyarray(nb.load(result.outputs.out_file).dataobj)

    assert out.shape == (17, 19, 15)
    assert set(np.unique(out)) == {0, 1}

    shifted = tmp_path / 'shift.txt'
    nt.linear.Affine(_rigid(translation=(3.0, 0.0, 0.0))).to_filename(shifted, fmt='itk')
    moved = NiPostResampleImage(
        in_file=inputs['mask'],
        target_ref=inputs['mask'],
        transforms=[str(shifted)],
    ).run()
    moved = np.asanyarray(nb.load(moved.outputs.out_file).dataobj)
    original = np.asanyarray(nb.load(inputs['mask']).dataobj)
    # A 3 mm shift along x moves the mask by one (LAS, 3 mm) voxel
    assert not np.array_equal(moved, original)
    assert moved.sum() == original.sum()


def test_resample_image_float_output(inputs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = NiPostResampleImage(
        in_file=inputs['mask'],
        target_ref=inputs['target'],
        transforms=[inputs['coreg']],
        order=1,
        output_dtype='float32',
    ).run()
    out = nb.load(result.outputs.out_file)
    assert out.get_data_dtype() == np.float32
    values = out.get_fdata()
    assert ((values > 0) & (values < 1)).any()


def test_estimate_resample_mem_gb():
    base = estimate_resample_mem_gb((64, 64, 32, 1000), (97, 115, 97))
    assert estimate_resample_mem_gb((64, 64, 32, 1000), (97, 115, 97), fieldmap=True) > base
    assert estimate_resample_mem_gb((64, 64, 32), (97, 115, 97)) < base
    # 1,000 volumes into a 2 mm template need several GB
    assert 4 < base < 6
