"""Tests for the version CLI helpers."""

from fmripost_aroma import __version__
from fmripost_aroma.cli import version as _version


class _Response:
    status_code = 200

    def __init__(self, flagged):
        self._flagged = flagged

    def json(self):
        return {'flagged': self._flagged}


def test_is_flagged_url(monkeypatch):
    """is_flagged reads .versions.json from the hyphenated GitHub repository."""
    urls = []

    def _get(url, timeout):
        urls.append(url)
        return _Response({__version__: 'Known bug'})

    monkeypatch.setattr(_version.requests, 'get', _get)

    assert _version.is_flagged() == (True, 'Known bug')
    repo = 'nipreps/fmripost-aroma'
    assert urls == [f'https://raw.githubusercontent.com/{repo}/main/.versions.json']
