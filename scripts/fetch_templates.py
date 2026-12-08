#!/usr/bin/env python
"""
Standalone script to facilitate caching of required TemplateFlow templates.

To download and view how to use this script, run the following commands inside a terminal:
1. wget https://raw.githubusercontent.com/nipreps/fmripost-aroma/main/scripts/fetch_templates.py
2. python fetch_templates.py -h
"""

import argparse
import os


def fetch_MNI2009():
    """
    Expected templates:

    tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-01_desc-carpet_dseg.nii.gz
    """
    template = 'MNI152NLin2009cAsym'

    # Carpet-plot segmentation, used on every run
    tf.get(template, resolution=1, atlas=None, desc='carpet', suffix='dseg')


def fetch_MNI6():
    """
    Expected templates:

    tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-image_xfm.h5
    tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_desc-brain_T1w.nii.gz
    tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_T1w.nii.gz
    tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz
    """
    template = 'MNI152NLin6Asym'

    # Used on every run: the transform that moves the carpet-plot segmentation into
    # MNI152NLin6Asym, and the background of the EPI-to-MNI report
    tf.get(
        template, mode='image', suffix='xfm', extension='.h5', **{'from': 'MNI152NLin2009cAsym'}
    )
    tf.get(template, resolution=2, desc='brain', suffix='T1w')
    # Used to generate the MNI152NLin6Asym res-2 series from the raw BOLD series
    tf.get(template, resolution=2, desc=None, suffix='T1w')
    tf.get(template, resolution=2, desc='brain', suffix='mask')


def fetch_all():
    fetch_MNI2009()
    fetch_MNI6()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Helper script for pre-caching required templates to run fMRIPost-AROMA',
    )
    parser.add_argument(
        '--tf-dir',
        type=os.path.abspath,
        help='Directory to save templates in. If not provided, templates will be saved to'
        ' `${HOME}/.cache/templateflow`.',
    )
    opts = parser.parse_args()

    # set envvar (if necessary) prior to templateflow import
    if opts.tf_dir is not None:
        os.environ['TEMPLATEFLOW_HOME'] = opts.tf_dir

    import templateflow.api as tf

    fetch_all()
