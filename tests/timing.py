# SPDX-License-Identifier: GPL-3.0-or-later
"""Time limits of tests, wider on the slow and shared machines of a build service."""

import os

PATIENCE = 4.0 if os.environ.get("CI") else 1.0


def budget(seconds: float) -> float:
    """The time something may take here."""
    return seconds * PATIENCE
