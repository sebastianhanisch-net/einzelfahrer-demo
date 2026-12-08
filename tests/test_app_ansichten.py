"""Alle drei Ansichten (Reiter) mit allen Presets, allen Mischungen und beiden Zähleinheiten über AppTest: kein Python-Fehler, die Kernzahlen stehen auf der Seite,
die Adresszeile (Permalink) spiegelt und lädt die Konfiguration."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ezf_constants as C
import ezf_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**params) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _alle_texte(at) -> str:
    teile = [m.value for m in at.markdown] + [m.value for m in at.info] + [m.value for m in at.warning] + [m.value for m in at.success] + [c.value for c in at.caption]
    return "\n".join(teile)


@pytest.mark.parametrize("ansicht", C.ANSICHTEN)
@pytest.mark.parametrize("preset", list(C.PRESETS))
def test_jede_ansicht_mit_jedem_preset(ansicht, preset):
    at = _app(ansicht=ansicht)
    at.sidebar.button(key=f"preset_{preset}").click().run()
    assert not at.exception, (ansicht, preset, [str(e) for e in at.exception])
    assert at.metric, "keine Kennzahlen auf der Seite"


@pytest.mark.parametrize("ansicht", C.ANSICHTEN)
def test_jede_mischung_in_jeder_ansicht(ansicht):
    at = _app(ansicht=ansicht)
    for mix in C.MIX_KEYS:
        for s in (C.S_MIN, 8):
            at.sidebar.selectbox(key="mix_select").set_value(mix)
            at.sidebar.slider(key="s_slider").set_value(s).run()
            assert not at.exception, (ansicht, mix, s, [str(e) for e in at.exception])


def test_zaehleinheit_stetig_aendert_die_zahlen_und_nennt_die_einheit():
    at = _app()
    takt = [m.value for m in at.metric][:2]
    at.radio(key=P.EINHEIT_KEY).set_value("kont").run()
    assert not at.exception
    assert [m.value for m in at.metric][:2] != takt
    assert "stetig" in _alle_texte(at)
    assert at.session_state[P.EINHEIT_KEY] == "kont"


def test_ansichtswechsel_steht_in_der_adresszeile():
    at = _app()
    at.run()
    assert at.session_state[P.ANSICHT_KEY] == "regeln"
    at2 = _app(ansicht="gegenfall")
    assert at2.session_state[P.ANSICHT_KEY] == "gegenfall"
    assert any("Rechenzentrum" in t.value or "asynchron" in t.value.lower() for t in at2.markdown)


def test_permalink_laedt_die_konfiguration_begrenzt():
    at = _app(s="12", mix="familien", rho="0.8", sigma="0.5", d="5", seed="77")
    assert (at.session_state["s_slider"], at.session_state["mix_select"], at.session_state["rho_slider"], at.session_state["sigma_slider"],
            at.session_state["d_slider"], at.session_state["seed_input"]) == (12, "familien", 0.8, 0.5, 5, 77)
    at = _app(s="500", rho="9", mix="unsinn", seed="-3")
    assert at.session_state["s_slider"] == C.S_MAX and at.session_state["rho_slider"] == C.RHO_MAX
    assert at.session_state["mix_select"] == C.DEFAULT_MIX and at.session_state["seed_input"] == 0


def test_standardseed_liegt_innerhalb_der_grenzen_des_eingabefelds():
    spec = P.SETTING_SPECS["seed_input"]
    assert spec.lo <= spec.default <= spec.hi


def test_neuer_zufalls_seed_aendert_nur_den_seed():
    at = _app()
    vorher = {k: at.session_state[k] for k in P.SETTING_SPECS}
    at.sidebar.button[len(C.PRESETS)].click().run()
    nachher = {k: at.session_state[k] for k in P.SETTING_SPECS}
    assert not at.exception
    assert {k for k in vorher if vorher[k] != nachher[k]} <= {"seed_input"}


def test_gegenprobe_laeuft_auf_knopfdruck_im_zweiten_reiter():
    at = _app(ansicht="grenze")
    at.button(key="ezf_probe_start").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    zeilen = [d for d in at.dataframe if "Zuwachs im Lauf (Personen je Takt)" in list(d.value.columns)]
    assert zeilen, "Tabelle der Gegenprobe fehlt"
    assert len(zeilen[0].value) in (3, 4)


def test_methodenvergleich_enthaelt_das_handbeispiel_und_die_saetze():
    at = _app()
    text = _alle_texte(at)
    assert "Fünf Gruppen, vier Regeln" in text and "S1" in text and "Kein Satz" in text
