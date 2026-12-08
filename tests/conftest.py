"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ezf_handbeispiel as HB  # noqa: E402


@pytest.fixture
def mini():
    """Fünf Gruppen (a 1, b 2, c 3, d 2 im Takt 0; e 1 im Takt 1), Fahrzeug mit 4 Sitzen; Handrechnung der Abfahrten in ezf_handbeispiel.ERWARTET."""
    return HB.ankuenfte()
