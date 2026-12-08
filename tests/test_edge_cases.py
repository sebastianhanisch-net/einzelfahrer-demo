"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste und größte Sitzzahl, Gruppe genau so groß wie das Fahrzeug,
Mischungen ohne Alleinreisende oder mit nur einer Größe, σ an den Reglergrenzen, leere Takte."""

import numpy as np
import pytest

import ezf_algorithm as A
import ezf_constants as C
import ezf_evaluation as E
import ezf_exakt as X
import ezf_scenario as SC
from ezf_scenario import Ankuenfte


def strom(slots, sizes, nsl, opt=None):
    n = len(slots)
    return Ankuenfte(np.array(slots, dtype=np.int64), np.array(sizes, dtype=np.int64), np.linspace(0.05, 0.95, n) if n else np.zeros(0),
                     np.array(opt if opt is not None else [True] * n, dtype=bool), nsl)


def test_gruppe_genau_so_gross_wie_das_fahrzeug_passt_inklusive():
    """Die Bedingung ist „Gruppe <= freie Sitze“: eine Gruppe von 4 füllt das Fahrzeug mit 4 Sitzen, und die nächste fährt im folgenden Takt."""
    ank = strom([0, 0, 0], [4, 4, 1], 5, [False, False, False])
    for regel in ("R1", "R2"):
        assert A.simulate(regel, 4, ank)[0].tolist() == [0, 1, 2]


def test_ein_fast_leeres_fahrzeug_faehrt_trotzdem():
    """Takt 0: eine einzelne Person fährt allein ab, auch wenn alle anderen Sitze leer bleiben (Abfahrt im festen Takt, nicht nach Füllstand)."""
    assert A.simulate("R1", 8, strom([0], [1], 3, [False]))[0].tolist() == [0]


def test_alleinreisende_fuellen_nur_uebrige_sitze_und_nie_vor_der_hauptschlange():
    """4 Sitze: Takt 0 kommen eine Gruppe von 3 und zwei Einzelfahrer. Die 3 fahren, ein Einzelfahrer füllt den vierten Sitz, der zweite fährt im Takt 1."""
    ank = strom([0, 0, 0], [3, 1, 1], 4)
    assert A.simulate("R3", 4, ank)[0].tolist() == [0, 0, 1]
    assert A.simulate("R4", 4, ank)[0].tolist() == [0, 0, 1]


def test_einzelfahrer_schlange_ohne_hauptschlange_laedt_bis_zur_sitzzahl():
    ank = strom([0] * 6, [1] * 6, 4)
    assert A.simulate("R3", 4, ank)[0].tolist() == [0, 0, 0, 0, 1, 1]


def test_leere_takte_dazwischen():
    ank = strom([0, 5], [2, 2], 10, [False, False])
    for regel in C.REGELN:
        dep, q = A.simulate(regel, 4, ank)
        assert dep.tolist() == [0, 5] and q.sum() == 0


@pytest.mark.parametrize("mix", C.MIX_KEYS)
@pytest.mark.parametrize("sitze", [C.S_MIN, C.S_MAX])
def test_jede_mischung_bei_kleinster_und_groesster_sitzzahl(mix, sitze):
    try:
        p = SC.mischung(mix, sitze)
    except ValueError:
        pytest.fail(f"{mix} hat bei {sitze} Sitzen keine passende Gruppe")
    assert p.sum() == pytest.approx(1.0) and len(p) <= sitze
    voll = X.nf_gesaettigt(sitze, p)
    assert 0.0 <= voll.leer_anteil < 0.5 and voll.personen <= sitze + 1e-9
    for sigma in (C.SIGMA_MIN, C.SIGMA_MAX):
        gr = X.grenzen(sitze, p, sigma)
        assert 0 < gr.rho1 <= gr.rho3 + 1e-12 <= 1.0 + 1e-12


def test_mischung_ohne_passende_gruppe_wird_abgelehnt():
    with pytest.raises(ValueError):
        SC.mischung("nur_paare", 1)


def test_gruppen_groesser_als_die_sitzzahl_werden_abgelehnt():
    with pytest.raises(ValueError):
        X.nf_gesaettigt(2, [0.2, 0.3, 0.5])


def test_nur_paare_hat_keine_einzelfahrer_schlange_und_r3_gleich_r1():
    p = SC.mischung("nur_paare", 8)
    gr = X.grenzen(8, p, 1.0)
    assert gr.rho3 == 1.0 and gr.anteil_einzel == 0.0 and not gr.haupt_setzt
    ank = SC.gen_strom(p, SC.gruppenrate(p, 8, 0.7), 1.0, 31, 2000)
    d = {r: A.simulate(r, 8, ank)[0].tolist() for r in C.REGELN}
    assert d["R1"] == d["R2"] == d["R3"] == d["R4"]


def test_gruppenrate_bei_kleinster_und_groesster_last():
    p = SC.mischung("ausgewogen", 8)
    for rho in (C.RHO_MIN, C.RHO_MAX):
        lam = SC.gruppenrate(p, 8, rho)
        assert lam * SC.mittlere_gruppe(p) == pytest.approx(rho * 8)


def test_sigma_untergrenze_haelt_die_einzelfahrer_schlange_stabil_und_gewinn_wird_kleiner():
    p = SC.mischung("ausgewogen", 8)
    klein, gross = X.grenzen(8, p, C.SIGMA_MIN), X.grenzen(8, p, C.SIGMA_MAX)
    assert klein.rho3 <= gross.rho3 + 1e-12 and klein.anteil_einzel < gross.anteil_einzel


def test_lauf_bei_den_reglergrenzen_wirft_nichts():
    for s, mix, rho, sigma, d in ((C.S_MIN, "hand_a", C.RHO_MAX, C.SIGMA_MIN, C.D_MIN), (C.S_MAX, "familien", C.RHO_MIN, C.SIGMA_MAX, C.D_MAX), (4, "hand_b", 0.9, 1.0, 3)):
        l = E.lauf(E.Settings(s, mix, rho, sigma, d, 5), nsl=4000)
        assert l.n_gruppen > 0 and np.isfinite(l.pakete("R4")).all()


def test_gegenprobe_laesst_laeufe_ueber_last_099_aus():
    probe = E.gegenprobe_grenze(E.Settings(s=8, mix="einzelne", rho=0.75, sigma=1.0), nsl=12000)   # Grenze von R3 ist 1: nur R1 und R3 darunter
    assert all(r["last"] <= 0.99 for r in probe) and ("R3", True) not in {(r["regel"], r["erwartet_waechst"]) for r in probe}
