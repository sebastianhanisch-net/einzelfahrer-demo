"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Adressparameter werden auf die Reglergrenzen begrenzt."""

import pytest

import ezf_constants as C
import ezf_evaluation as ev
import ezf_presets as P
import ezf_scenario as SC


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.choices:
                assert preset[key] in spec.choices, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key)
        # die Mischung muss bei dieser Sitzzahl eine Gruppe enthalten
        assert SC.mischung(preset["mix"], preset["s"]).sum() == pytest.approx(1.0)


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS["Standardfall (Voreinstellung)"]) == ev.Settings()
    assert next(iter(C.PRESETS)) == "Standardfall (Voreinstellung)"


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_adresse_wird_auf_die_reglergrenzen_begrenzt_und_gerundet():
    s = P.SETTING_SPECS
    assert P.aus_adresse(s["s_slider"], "999") == C.S_MAX and P.aus_adresse(s["s_slider"], "-4") == C.S_MIN
    assert P.aus_adresse(s["rho_slider"], "0.7549") == 0.75 and P.aus_adresse(s["rho_slider"], "2") == C.RHO_MAX
    assert P.aus_adresse(s["mix_select"], "hand_b") == "hand_b" and P.aus_adresse(s["mix_select"], "unsinn") is None
    assert P.aus_adresse(s["seed_input"], "nan") is None and P.aus_adresse(s["seed_input"], "abc") is None
    assert P.aus_adresse(s["seed_input"], "-5") == 0 and P.aus_adresse(s["seed_input"], str(10**9)) == C.SEED_MAX
    assert P.aus_adresse(s["sigma_slider"], "nan") is None


def test_ansichten_und_einheiten_stehen_nicht_in_den_setting_specs():
    assert P.ANSICHT_KEY not in P.SETTING_SPECS and P.EINHEIT_KEY not in P.SETTING_SPECS
    assert set(C.ANSICHT_NAMEN) == set(C.ANSICHTEN) and set(C.EINHEIT_NAMEN) == set(C.EINHEITEN)


def test_jede_mischung_hat_einen_namen_und_normierte_gewichte():
    assert set(C.MIX_NAMEN) == set(C.MIXES) == set(C.MIX_KEYS)
    for key, w in C.MIXES.items():
        assert sum(w) == pytest.approx(1.0), key
