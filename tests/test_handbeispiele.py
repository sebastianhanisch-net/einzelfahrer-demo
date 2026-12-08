"""Handbeispiele H1 bis H5 (von Hand gerechnet) als Tests: die App-Simulation und eine zweite, schlichte Umsetzung müssen sie treffen."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import ezf_algorithm as A
import ezf_constants as C
import ezf_exakt as X
import ezf_handbeispiel as HB
import ezf_scenario as SC
from test_oracle_einzelfahrer import nf_bruch


# ----------------------------------------------------------------------------------------------------------------------- H1: Next Fit gesättigt
def test_h1_next_fit_gesaettigt_sitze_3_einzelne_und_paare_je_halb():
    """Von Hand: Zustände A (Fahrzeug beginnt mit 1) und B (mit 2), stationär 2/7 und 5/7; leere Sitze 3/7 je Fahrzeug = 1/7 aller Sitze; Gruppen 12/7, Personen 18/7."""
    pa, pb = Fr(2, 7), Fr(5, 7)
    assert pa == pa * Fr(3, 8) + pb * Fr(1, 4) and pb == pa * Fr(5, 8) + pb * Fr(3, 4)
    assert pa * Fr(1, 4) + pb * Fr(1, 2) == Fr(3, 7)
    leer, personen, gruppen = nf_bruch(3, [Fr(1, 2), Fr(1, 2)])
    assert (leer, personen, gruppen) == (Fr(1, 7), Fr(18, 7), Fr(12, 7))
    g = X.nf_gesaettigt(3, SC.mischung("hand_a", 3))
    assert (g.leer_anteil, g.personen, g.gruppen) == pytest.approx((1 / 7, 18 / 7, 12 / 7), abs=1e-12)


# ----------------------------------------------------------------------------------------------------------------------- H2: fünf Gruppen, vier Regeln
def hand_sim(regel: str, sitze: int = 4) -> dict:
    """Zweite, bewusst schlichte Umsetzung mit Listen von Namen (unabhängig von ezf_algorithm)."""
    ff = regel in ("R2", "R4")
    mit_schlange = regel in ("R3", "R4")
    groesse = {n: g for n, g, _ in HB.GRUPPEN}
    haupt, schlange, dep = [], [], {}
    for t in range(6):
        for n, g, ta in HB.GRUPPEN:
            if ta == t:
                (schlange if (mit_schlange and g == 1) else haupt).append(n)
        rest, bleibt, stopp = sitze, [], False
        for n in haupt:
            if stopp:
                bleibt.append(n)
            elif groesse[n] <= rest:
                rest -= groesse[n]
                dep[n] = t
            else:
                bleibt.append(n)
                stopp = not ff
        haupt = bleibt
        while mit_schlange and rest > 0 and schlange:
            dep[schlange.pop(0)] = t
            rest -= 1
    return dep


@pytest.mark.parametrize("regel", C.REGELN)
def test_h2_abfahrten_von_hand_zweite_umsetzung_und_app_simulation(regel):
    assert hand_sim(regel) == HB.ERWARTET[regel]
    assert HB.abfahrten(regel) == HB.ERWARTET[regel]


def test_h2_mini_fixture_und_wartezeiten_in_takten():
    erwartet = {"R1": (Fr(1, 2), Fr(1)), "R2": (Fr(0), Fr(1)), "R3": (Fr(0), Fr(1)), "R4": (Fr(1), Fr(3, 7))}
    arr = {n: t for n, _, t in HB.GRUPPEN}
    gr = {n: g for n, g, _ in HB.GRUPPEN}
    for regel, (ws, wg) in erwartet.items():
        w = {n: HB.ERWARTET[regel][n] - arr[n] for n in arr}
        einzel = [w[n] for n in arr if gr[n] == 1]
        pers = sum(gr[n] for n in arr if gr[n] >= 2)
        assert Fr(sum(einzel), len(einzel)) == ws
        assert Fr(sum(w[n] * gr[n] for n in arr if gr[n] >= 2), pers) == wg
        assert HB.wartezeiten(HB.ERWARTET[regel]) == pytest.approx((float(ws), float(wg)))


def test_h2_pakete_summen_von_hand(mini):
    """R1: Alleinreisende a (0) und e (1): Summe 1 bei 2 Personen; Gruppen b (2 Personen, 0), c (3 Personen, 1), d (2 Personen, 2): Summe 7 bei 7 Personen."""
    dep, _ = A.simulate("R1", HB.SITZE, mini)
    b = A.pakete(mini, dep, warm=0, tail=0, nb=1)
    assert b[0].tolist()[:2] == [2.0, 1.0] and b[0, 3] == 7.0 and b[0, 4] == 7.0
    m = A.mittel_je_paket(b, "takt")
    assert (m["s"][0], m["g"][0], m["a"][0]) == pytest.approx((0.5, 1.0, 8 / 9))


# ----------------------------------------------------------------------------------------------------------------------- H3: Identität
def test_h3_r3_hauptschlange_ist_r1_ohne_einzelfahrer(mini):
    behalten = mini.size >= 2
    ohne = type(mini)(mini.slot[behalten], mini.size[behalten], mini.u[behalten], mini.opt[behalten], mini.nsl)
    d1 = A.simulate("R1", HB.SITZE, ohne)[0]
    d3 = A.simulate("R3", HB.SITZE, mini)[0]
    assert d1.tolist() == d3[behalten].tolist() == [0, 1, 2]       # b, c, d


# ----------------------------------------------------------------------------------------------------------------------- H4: Zähleinheit
def test_h4_zaehleinheit_stetig_ist_takt_plus_eins_minus_u(mini):
    """Eine Gruppe, die im Takt 3 zur Zeit 3,25 ankommt und im Takt 4 abfährt (Ende des Takts bei 5,0): 1 Takt und 1,75 Zeiteinheiten."""
    assert (4 - 3, (4 + 1) - (3 + 0.25)) == (1, 1.75) and 1.75 == (4 - 3) + (1 - 0.25)
    dep, _ = A.simulate("R2", HB.SITZE, mini)
    b = A.pakete(mini, dep, warm=0, tail=0, nb=1)
    # Alleinreisende a (Takt 0, u = 0,1, Abfahrt 0) und e (Takt 1, u = 0,5, Abfahrt 1): Takt 0 + 0, stetig 0,9 + 0,5
    assert b[0, 1] == 0.0 and b[0, 2] == pytest.approx(1.4)


# ----------------------------------------------------------------------------------------------------------------------- H5: Grenzen
def test_h5_grenzen_sitze_4_einzelne_ein_fuenftel_dreier_vier_fuenftel():
    """Next Fit bei Dauerandrang: Personen je Fahrzeug 4 · 442/549 (Brüche aus der Aufzählung); Hauptschlange von R3 besteht nur aus Dreiern, je Fahrzeug eine Gruppe: 13/16."""
    p = [Fr(1, 5), Fr(0), Fr(4, 5)]
    _, personen, _ = nf_bruch(4, p)
    assert personen / 4 == Fr(442, 549)
    gr = X.grenzen(4, [0.2, 0.0, 0.8], 1.0)
    assert gr.rho1 == pytest.approx(442 / 549, abs=1e-12)
    assert gr.rho3 == pytest.approx(13 / 16, abs=1e-12) and gr.haupt_setzt
    assert 100 * (gr.rho3 - gr.rho1) == pytest.approx(0.74, abs=0.005)
    assert gr.anteil_einzel == pytest.approx(0.2 / (0.2 + 3 * 0.8))


def test_h5_nur_paare_r1_und_r2_sind_gleich():
    """Bei einer einzigen Gruppengröße ist Lücken füllen dasselbe wie der Reihe nach."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(3, 30))
        slot = np.sort(rng.integers(0, 12, size=n)).astype(np.int64)
        ank = type(HB.ankuenfte())(slot, np.full(n, 2, dtype=np.int64), rng.random(n), np.zeros(n, bool), 20)
        assert A.simulate("R1", 6, ank)[0].tolist() == A.simulate("R2", 6, ank)[0].tolist()
