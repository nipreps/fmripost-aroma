"""Utilities to handle BIDS inputs."""

from __future__ import annotations

import json
from pathlib import Path

from bids.utils import listify


def extract_entities(file_list: str | list[str]) -> dict:
    """Return a dictionary of common entities given a list of files.

    Parameters
    ----------
    file_list : str | list[str]
        File path or list of file paths.

    Returns
    -------
    entities : dict
        Dictionary of entities.

    Examples
    --------
    >>> extract_entities("sub-01/anat/sub-01_T1w.nii.gz")
    {'subject': '01', 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}
    >>> extract_entities(["sub-01/anat/sub-01_T1w.nii.gz"] * 2)
    {'subject': '01', 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}
    >>> extract_entities(["sub-01/anat/sub-01_run-1_T1w.nii.gz",
    ...                   "sub-01/anat/sub-01_run-2_T1w.nii.gz"])
    {'subject': '01', 'run': [1, 2], 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}

    """
    from collections import defaultdict

    from bids.layout import parse_file_entities

    entities = defaultdict(list)
    for e, v in [
        ev_pair for f in listify(file_list) for ev_pair in parse_file_entities(f).items()
    ]:
        entities[e].append(v)

    def _unique(inlist):
        inlist = sorted(set(inlist))
        if len(inlist) == 1:
            return inlist[0]
        return inlist

    return {k: _unique(v) for k, v in entities.items()}


def write_bidsignore(deriv_dir):
    bids_ignore = (
        '*.html',
        'logs/',
        'figures/',  # Reports
        '*_xfm.*',  # Unspecified transform files
        '*.surf.gii',  # Unspecified structural outputs
        # Unspecified functional outputs
        '*_boldref.nii.gz',
        '*_bold.func.gii',
        '*_timeseries.tsv',
        # BEP039 (dimensionality reduction-based networks) is not in BIDS yet
        'models.tsv',
        'model-*',
        '*_model-*',
    )
    ignore_file = Path(deriv_dir) / '.bidsignore'

    ignore_file.write_text('\n'.join(bids_ignore) + '\n')


def write_derivative_description(input_dir, output_dir, dataset_links=None):
    """Write dataset_description.json file for derivatives.

    Parameters
    ----------
    input_dir : :obj:`str`
        Path to the primary input dataset being ingested.
        This may be a raw BIDS dataset (in the case of raw+derivatives workflows)
        or a preprocessing derivatives dataset (in the case of derivatives-only workflows).
    output_dir : :obj:`str`
        Path to the output xcp-d dataset.
    dataset_links : :obj:`dict`, optional
        Dictionary of dataset links to include in the dataset description.
    """
    import json
    import os

    from packaging.version import Version

    from fmripost_aroma import __version__

    DOWNLOAD_URL = f'https://github.com/nipreps/fmripost_aroma/archive/{__version__}.tar.gz'

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    orig_dset_description = os.path.join(input_dir, 'dataset_description.json')
    if not os.path.isfile(orig_dset_description):
        raise FileNotFoundError(f'Dataset description does not exist: {orig_dset_description}')

    with open(orig_dset_description) as fobj:
        desc = json.load(fobj)

    # Update dataset description
    desc['Name'] = 'fMRIPost-AROMA- ICA-AROMA Postprocessing Outputs'
    desc['BIDSVersion'] = '1.9.0dev'
    desc['DatasetType'] = 'derivative'
    desc['HowToAcknowledge'] = 'Include the generated boilerplate in the methods section.'

    # Start with GeneratedBy from the primary input dataset's dataset_description.json
    desc['GeneratedBy'] = desc.get('GeneratedBy', [])

    # Add GeneratedBy from derivatives' dataset_description.jsons
    dataset_links = dict(dataset_links or {})
    for name, link in dataset_links.items():
        if name not in ('templateflow', 'input'):
            dataset_desc = Path(link) / 'dataset_description.json'
            if dataset_desc.is_file():
                with open(dataset_desc) as fobj:
                    dataset_desc_dict = json.load(fobj)

                if 'GeneratedBy' in dataset_desc_dict:
                    desc['GeneratedBy'].insert(0, dataset_desc_dict['GeneratedBy'][0])

    # Add GeneratedBy from fMRIPost-AROMA
    desc['GeneratedBy'].insert(
        0,
        {
            'Name': 'fMRIPost-AROMA',
            'Version': __version__,
            'CodeURL': DOWNLOAD_URL,
        },
    )

    # Keys that can only be set by environment
    if 'FMRIPOST_AROMA_DOCKER_TAG' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'docker',
            'Tag': f'nipreps/fmripost_aroma:{os.environ["FMRIPOST_AROMA__DOCKER_TAG"]}',
        }

    if 'FMRIPOST_AROMA__SINGULARITY_URL' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'singularity',
            'URI': os.getenv('FMRIPOST_AROMA__SINGULARITY_URL'),
        }

    # nipost resamples the BOLD series fMRIPost-AROMA generates
    desc['GeneratedBy'].insert(1, {'Name': 'nipost', 'Version': _nipost_version()})

    # Replace local templateflow path with URL
    dataset_links['templateflow'] = 'https://github.com/templateflow/templateflow'

    # Add DatasetLinks
    desc['DatasetLinks'] = desc.get('DatasetLinks', {})
    for k, v in dataset_links.items():
        if k in desc['DatasetLinks'].keys() and str(desc['DatasetLinks'][k]) != str(v):
            print(f'"{k}" is already a dataset link. Overwriting.')

        desc['DatasetLinks'][k] = str(v)

    out_desc = Path(output_dir / 'dataset_description.json')
    if out_desc.is_file():
        old_desc = json.loads(out_desc.read_text())
        old_version = old_desc['GeneratedBy'][0]['Version']
        if Version(__version__).public != Version(old_version).public:
            print(f'Previous output generated by version {old_version} found.')
    else:
        out_desc.write_text(json.dumps(desc, indent=4))


def write_model_files(output_dir, *, melodic_dim, melodic_seed, fsl_version=None):
    """Write the BEP039 description of the ICA-AROMA model at the dataset's root.

    ``models.tsv`` lists the model, ``model-AROMA_bold.json`` describes it, and
    ``model-AROMA_participants.tsv`` lists every participant with a mixing matrix in
    ``output_dir``, so runs on different participants add up.

    Parameters
    ----------
    output_dir : :obj:`str`
        Path to the fMRIPost-AROMA dataset.
    melodic_dim : :obj:`int`
        ``--melodic-dimensionality``: the exact (positive) or maximum (negative)
        number of components, or 0 for MELODIC to estimate it.
    melodic_seed : :obj:`int` or None
        Seed of MELODIC's random number generator.
    fsl_version : :obj:`str`, optional
        Version of FSL, if known.

    """
    import pandas as pd

    from fmripost_aroma import __version__
    from fmripost_aroma.workflows.aroma import MODEL_ID, SUSAN_FWHM

    output_dir = Path(output_dir)
    description = (
        'Spatial independent component analysis of the BOLD series of each run with '
        'FSL MELODIC, with the components classified as motion-related or not by '
        'ICA-AROMA.'
    )
    pd.DataFrame(
        {'model_id': [MODEL_ID], 'datatype': ['func'], 'description': [description]},
    ).to_csv(output_dir / 'models.tsv', sep='\t', index=False)

    model = {
        'ModelID': MODEL_ID,
        'ModelType': 'ICA',
        'ModelDescription': description,
        'Algorithm': 'MELODIC',
        'AlgorithmParams': {
            'dim': melodic_dim,
            'mmthresh': 0.5,
            'seed': melodic_seed,
        },
        'Mask': "fMRIPrep's brain mask of the BOLD series, in MNI152NLin6Asym at 2 mm resolution",
        'Software': f'FSL MELODIC@{fsl_version}' if fsl_version else 'FSL MELODIC',
        'SoftwareParameters': {
            'Classifier': 'ICA-AROMA',
            'Space': 'MNI152NLin6Asym',
            'Resolution': 2,
            'NonSteadyStateVolumesRemoved': True,
            'SpatialSmoothing': {'Method': 'SUSAN', 'FWHM': SUSAN_FWHM},
            'fMRIPostAROMAVersion': __version__,
        },
    }
    if melodic_dim > 0:
        model['NDimensions'] = melodic_dim

    (output_dir / f'model-{MODEL_ID}_bold.json').write_text(json.dumps(model, indent=4))

    participants = sorted(
        {
            path.name.split('_', 1)[0]
            for path in output_dir.glob(
                f'sub-*/**/sub-*_model-{MODEL_ID}_*param-mixing_timeseries.tsv'
            )
        }
    )
    pd.DataFrame({'participant_id': participants}).to_csv(
        output_dir / f'model-{MODEL_ID}_participants.tsv',
        sep='\t',
        index=False,
    )


def _nipost_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version('nipost')
    except PackageNotFoundError:  # pragma: no cover
        return 'unknown'


# Issues that should not stop a run. These are the codes of the legacy validator's
# ignore list that the BIDS validator still reports.
VALIDATOR_IGNORE = (
    'BVAL_MULTIPLE_ROWS',
    'BVEC_NUMBER_ROWS',
    'BVEC_ROW_LENGTH',
    'B_FILE',
    'DWI_MISSING_BVAL',
    'DWI_MISSING_BVEC',
    'EVENTS_TSV_MISSING',
    'MALFORMED_BVAL',
    'MALFORMED_BVEC',
    'MISSING_SESSION',
    'PARTICIPANT_ID_MISMATCH',
    'PHENOTYPE_SUBJECTS_MISSING',
    'STIMULUS_FILE_MISSING',
    'SUSPICIOUSLY_LONG_EVENT_DESIGN',
    'SUSPICIOUSLY_SHORT_EVENT_DESIGN',
    'TSV_EQUAL_ROWS',
    'UNUSED_STIMULUS',
    'VOLUME_COUNT_MISMATCH',
    'WRONG_NEW_LINE',
)


def validate_input_dir(exec_env, bids_dir, participant_label):
    """Check the raw BIDS dataset with the BIDS validator (``bids-validator-deno``).

    Only the data of the selected participants are checked. The validator cannot leave
    files out, so it checks a view of the dataset (a temporary directory of symbolic
    links) without the other participants. Issues that should not stop a run are
    ignored (see :data:`VALIDATOR_IGNORE`).

    Parameters
    ----------
    exec_env : :obj:`str`
        The execution environment (e.g., ``'docker'``), for the error messages.
    bids_dir : :obj:`str` or :obj:`os.PathLike`
        The raw BIDS dataset.
    participant_label : :obj:`list` of :obj:`str` or None
        The participants to check, with or without the ``sub-`` prefix. All of them if
        empty or None.

    Raises
    ------
    RuntimeError
        If a selected participant has no data.
    subprocess.CalledProcessError
        If the validator finds errors.
    """
    import subprocess
    import sys
    import tempfile

    bids_dir = Path(bids_dir).absolute()
    ignore = [{'code': code} for code in VALIDATOR_IGNORE]
    ignore += [{'location': '/dataset_description.json'}, {'location': '/participants.tsv'}]

    left_out = set()
    if participant_label:
        all_subs = {s.name[4:] for s in bids_dir.glob('sub-*')}
        selected_subs = {s[4:] if s.startswith('sub-') else s for s in participant_label}
        bad_labels = selected_subs.difference(all_subs)
        if bad_labels:
            error_msg = (
                'Data for requested participant(s) label(s) not found. Could '
                'not find data for participant(s): %s. Please verify the requested '
                'participant labels.'
            )
            if exec_env == 'docker':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the docker container. Please make sure all '
                    'volumes are mounted properly (see https://docs.docker.com/'
                    'engine/reference/commandline/run/#mount-volume--v---read-only)'
                )

            if exec_env == 'singularity':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the singularity container. Please make sure '
                    'all paths are mapped properly (see https://www.sylabs.io/'
                    'guides/3.0/user-guide/bind_paths_and_mounts.html)'
                )

            raise RuntimeError(error_msg % ','.join(sorted(bad_labels)))

        left_out = all_subs.difference(selected_subs)

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset = bids_dir
        if left_out:
            dataset = Path(tmpdir) / bids_dir.name
            dataset.mkdir()
            for entry in bids_dir.iterdir():
                if entry.name.startswith('sub-') and entry.name[4:] in left_out:
                    continue

                (dataset / entry.name).symlink_to(entry)

            # Top-level sidecars may only apply to the data of participants left out
            ignore += [
                {'code': 'SIDECAR_WITHOUT_DATAFILE', 'location': f'/{sidecar.name}'}
                for sidecar in bids_dir.glob('*.json')
            ]

        config_file = Path(tmpdir) / 'validator_config.json'
        config_file.write_text(json.dumps({'ignore': ignore}))
        try:
            subprocess.check_call(  # noqa: S603
                ['bids-validator-deno', str(dataset), '--config', str(config_file)],  # noqa: S607
            )
        except FileNotFoundError:
            print('bids-validator-deno does not appear to be installed', file=sys.stderr)


def check_pipeline_version(pipeline_name, cvers, data_desc):
    """Compare the current version with the one that wrote earlier output.

    Adapted from fMRIPrep's ``fmriprep.utils.bids.check_pipeline_version``.

    Parameters
    ----------
    pipeline_name : :obj:`str`
        Name of the pipeline, as written in ``GeneratedBy``.
    cvers : :obj:`str`
        Current pipeline version.
    data_desc : :obj:`str` or :obj:`os.PathLike`
        Path to the earlier output's ``dataset_description.json``.

    Returns
    -------
    message : :obj:`str` or :obj:`None`
        A warning if the public versions differ, otherwise ``None``.
        The earlier version is read from the ``GeneratedBy`` entry named
        ``pipeline_name``, or else from the deprecated ``PipelineDescription``.
    """
    from packaging.version import Version

    data_desc = Path(data_desc)
    if not data_desc.exists():
        return None

    desc = json.loads(data_desc.read_text())
    generators = {
        generator['Name']: generator.get('Version', '0+unknown')
        for generator in desc.get('GeneratedBy', [])
    }
    dvers = generators.get(pipeline_name)
    if dvers is None:
        # Very old style
        dvers = desc.get('PipelineDescription', {}).get('Version', '0+unknown')

    if Version(cvers).public != Version(dvers).public:
        return f'Previous output generated by version {dvers} found.'

    return None
