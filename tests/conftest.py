# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixtures for all tests: no test may touch the user's files or need a display."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _private_home(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("SCOPESTUDIO_HOME", str(tmp_path_factory.mktemp("home")))
