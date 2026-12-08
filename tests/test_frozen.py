"""Gefrorene Messreihen: die Dateien in data/ stimmen mit einer Neurechnung überein (Band, kein Bitvergleich) und haben die erwartete Gestalt.

Die Stichprobe rechnet die ersten Instanzen jeder Datei neu (Sekunden bis eine Minute); die vollständige Neurechnung ist `python tools/ezf_make_frozen.py --check --voll`."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import ezf_constants as C  # noqa: E402
import ezf_frozen as F  # noqa: E402
import ezf_make_frozen as M  # noqa: E402


def test_stichprobe_stimmt_mit_den_dateien_ueberein(capsys):
    assert M.kommando_check(False) == 0, capsys.readouterr().out


def test_gestalt_der_dateien():
    r = F.laden(F.DATEI_RASTER)
    assert r["seeds"] == list(C.SEED_RASTER) and r["n_je_teil"] == C.N_RASTER_TEIL and len(r["zeilen"]) == 2 * C.N_RASTER_TEIL * len(C.LASTEN_RASTER)
    assert {z["teil"] for z in r["zeilen"]} == {1, 2} and {z["rho"] for z in r["zeilen"]} == set(C.LASTEN_RASTER)
    g = F.laden(F.DATEI_GRENZEN)
    assert g["n"] == C.N_GRENZEN == len(g["zeilen"]) and len(g["ff_leer"]) == C.N_FF
    for datei, schluessel in ((F.DATEI_FENSTER, "lasten"), (F.DATEI_PFAD, "zeilen"), (F.DATEI_ASYNC, "pfad")):
        assert schluessel in F.laden(datei)
    assert len(F.laden(F.DATEI_PFAD)["zeilen"]) == C.N_PFAD and len(F.laden(F.DATEI_ASYNC)["pfad"]) == C.N_ASYNC_PFAD and len(F.laden(F.DATEI_ASYNC)["sat"]) == C.N_ASYNC_SAT


def test_dateien_sind_gueltiges_json_und_ohne_nan():
    for p in sorted((ROOT / "data").glob("*.json")):
        text = p.read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text, p.name
        assert isinstance(json.loads(text), dict)


def test_keine_zwischendateien_der_raster_teile():
    assert not list((ROOT / "data").glob("ezf_raster_teil*.json"))


@pytest.mark.parametrize("teil,idx", [(1, 0), (2, 7)])
def test_einzelne_instanz_neu_gerechnet_und_bandvergleich(teil, idx):
    fehler: list[str] = []
    neu = [F.raster_zelle(teil, idx, i) for i in range(len(C.LASTEN_RASTER))]
    alt = [z for z in F.laden(F.DATEI_RASTER)["zeilen"] if z["teil"] == teil and z["idx"] == idx]
    M._gleich(neu, alt, "zelle", fehler)
    assert not fehler, fehler[:5]
