# fMRIPost-AROMA

[![PyPI - Version](https://img.shields.io/pypi/v/fmripost-aroma.svg)](https://pypi.org/project/fmripost-aroma/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fmripost-aroma.svg)](https://pypi.org/project/fmripost-aroma/)
[![Docker Image](https://img.shields.io/badge/docker-nipreps/fmripost--aroma-brightgreen.svg?logo=docker&style=flat)](https://hub.docker.com/r/nipreps/fmripost-aroma/tags)
[![Documentation](https://readthedocs.org/projects/fmripost-aroma/badge/?version=latest)](https://fmripost-aroma.readthedocs.io/en/latest/)
[![Test Status](https://github.com/nipreps/fmripost-aroma/actions/workflows/test.yml/badge.svg)](https://github.com/nipreps/fmripost-aroma/actions/workflows/test.yml)
[![Codecov](https://codecov.io/gh/nipreps/fmripost-aroma/branch/main/graph/badge.svg)](https://app.codecov.io/gh/nipreps/fmripost-aroma)
[![License](https://img.shields.io/github/license/nipreps/fmripost-aroma)](https://github.com/nipreps/fmripost-aroma/blob/main/LICENSE)

fMRIPost-AROMA is a BIDS App that runs ICA-AROMA on fMRI data preprocessed with
[fMRIPrep](https://fmriprep.org).
It replaces the ICA-AROMA workflow built into fMRIPrep 23.0 and earlier.

## What it does

For each BOLD run, fMRIPost-AROMA decomposes the series in MNI152NLin6Asym space at
2 mm with MELODIC independent component analysis, then classifies each component as
motion-related noise or signal with the ICA-AROMA features.
It writes the mixing matrix, the component maps and classifications,
and the time series of the noise components as confounds.
With `--denoising-method`, it also writes the denoised BOLD series,
in each space requested with `--output-spaces`.

## Inputs

fMRIPost-AROMA runs on fMRIPrep derivatives, in one of two ways:

- **Derivatives only.** Give the fMRIPrep derivatives as the BIDS directory.
  They must include the BOLD series resampled to MNI152NLin6Asym at 2 mm,
  which fMRIPrep writes when it is run with `--output-spaces MNI152NLin6Asym:res-2`.
- **Raw data and derivatives.** Give the raw BIDS dataset as the BIDS directory and the
  fMRIPrep derivatives with `--derivatives fmriprep=<path>`.
  fMRIPost-AROMA then generates any series it needs from the raw BOLD data,
  with the transforms fMRIPrep estimated.

## Installation

The Docker image includes every external tool fMRIPost-AROMA needs:

```console
docker pull nipreps/fmripost-aroma:main
```

The Python package is on PyPI, but the external tools it runs (such as FSL and ANTs)
must be installed separately:

```console
pip install fmripost-aroma
```

See the [installation guide](https://fmripost-aroma.readthedocs.io/en/latest/installation.html)
for details.

## Usage

fMRIPost-AROMA follows the [BIDS Apps](https://bids-apps.neuroimaging.io) command line:

```console
# Derivatives only
fmripost-aroma /data/derivatives/fmriprep /data/derivatives/fmripost-aroma participant

# Raw data and derivatives
fmripost-aroma /data/bids /data/derivatives/fmripost-aroma participant \
    --derivatives fmriprep=/data/derivatives/fmriprep
```

With Docker, mount the data folders into the container and pass the same arguments
after the image name.
See the [usage notes](https://fmripost-aroma.readthedocs.io/en/latest/usage.html)
for every option.

## Documentation

The documentation is at <https://fmripost-aroma.readthedocs.io>.

## Support

Report bugs and ask for features on the
[issue tracker](https://github.com/nipreps/fmripost-aroma/issues).
Ask questions about using fMRIPost-AROMA on [NeuroStars](https://neurostars.org).

## License

Copyright the NiPreps Developers.
fMRIPost-AROMA is distributed under the terms of the
[Apache License 2.0](https://github.com/nipreps/fmripost-aroma/blob/main/LICENSE);
see also the [NOTICE](https://github.com/nipreps/fmripost-aroma/blob/main/NOTICE) file.
