"""Shared pathsec sandbox fixtures for the unit tests.

``sandbox`` / ``restricted_sandbox`` / ``pathsec_sandbox`` turn pathsec
enforcement on and pin ``nltk.data.path`` to one throwaway data root, so a
containment test behaves the same on Linux, macOS and Windows. Every directory
is created under the real ``$HOME``, never the system temp dir: on Linux
``/tmp`` is world-writable (never an allowed root), while on macOS the private
per-user temp dir *is* an allowed root, so a temp "outside" target would be a
false outside there. monkeypatch restores every mutated global at teardown.
"""

import collections
import os
import pathlib
import shutil
import tempfile

import pytest

import nltk.data
import nltk.pathsec as pathsec


def make_home_dir(prefix):
    """A fresh directory under the real ``$HOME`` (see the module docstring)."""
    return tempfile.mkdtemp(prefix=prefix, dir=str(pathlib.Path.home()))


def _make_outside_dir():
    return pathlib.Path(make_home_dir(".nltk_sandbox_outside_"))


def _enforce_single_root(monkeypatch):
    """Turn ENFORCE on, restrict the allowed roots to one fresh data root, and
    invalidate the cached roots. Returns the data-root path. monkeypatch restores
    every mutated global at teardown."""
    # realpath folds an 8.3 short component (a Windows runner's temp under
    # RUNNER~1) to long form, so an in-root path clears the short-name guard.
    data_root = os.path.realpath(make_home_dir(".nltk_sandbox_root_"))
    monkeypatch.setattr(pathsec, "ENFORCE", True)
    monkeypatch.setattr(nltk.data, "path", [data_root])
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)
    return data_root


@pytest.fixture
def sandbox(monkeypatch):
    """Enforced sandbox; yields a fresh directory OUTSIDE every allowed root."""
    cwd = os.getcwd()
    data_root = _enforce_single_root(monkeypatch)
    outside = _make_outside_dir()
    try:
        yield outside
    finally:
        os.chdir(cwd)
        shutil.rmtree(outside, ignore_errors=True)
        shutil.rmtree(data_root, ignore_errors=True)


@pytest.fixture
def restricted_sandbox(monkeypatch):
    """Enforced sandbox; yields the single allowed data root (a str)."""
    data_root = _enforce_single_root(monkeypatch)
    try:
        yield data_root
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


@pytest.fixture
def enforce_off(monkeypatch):
    """Turn pathsec enforcement off (warn-only) for one test."""
    monkeypatch.setattr(pathsec, "ENFORCE", False)
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)
    yield


PathsecSandbox = collections.namedtuple("PathsecSandbox", ["root", "outside"])


@pytest.fixture
def pathsec_sandbox(monkeypatch):
    """Enforced sandbox; yields ``(root, outside)`` as ``pathlib.Path`` objects."""
    cwd = os.getcwd()
    data_root = _enforce_single_root(monkeypatch)
    outside = _make_outside_dir()
    try:
        yield PathsecSandbox(root=pathlib.Path(data_root), outside=outside)
    finally:
        os.chdir(cwd)
        shutil.rmtree(outside, ignore_errors=True)
        shutil.rmtree(data_root, ignore_errors=True)
