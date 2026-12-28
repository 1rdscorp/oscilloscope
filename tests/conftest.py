# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixtures for all tests: no test may touch the user's files or need a display."""

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    # This Qt platform knows no fonts on Windows by itself; layouts would be tested with substitutes.
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["WINDIR"], "Fonts"))


@pytest.fixture(autouse=True)
def _private_home(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("SCOPESTUDIO_HOME", str(tmp_path_factory.mktemp("home")))
