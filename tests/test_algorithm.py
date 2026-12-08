"""Einheiten des Kerns an der Mini-Instanz (fünf Gruppen, 4 Sitze, von Hand gerechnet): Simulator, Pakete, Mittel, Wachstumsprobe, Szenario."""

import numpy as np
import pytest

import ezf_algorithm as A
import ezf_constants as C
import ezf_handbeispiel as HB
import ezf_scenario as SC
from ezf_scenario import Ankuenfte


@pytest.mark.parametrize("regel", C.REGELN)
def test_abfahrten_an_der_mini_instanz(regel, mini):
    dep, _ = A.simulate(regel, HB.SITZE, mini)
    assert dep.tolist() == [HB.ERWARTET[regel][n] for n, _, _ in HB.GRUPPEN]


def test_personen_in_den_schlangen_nach_der_abfahrt(mini):
    """R1: nach Takt 0 warten c (3) und d (2): 5 Personen; nach Takt 1 (c fährt, e kommt) d und e: 3; danach leer."""
    _, q = A.simulate("R1", HB.SITZE, mini)
    assert q[:4].tolist() == [5.0, 3.0, 0.0, 0.0]


def test_unbekannte_regel_wird_abgelehnt(mini):
    with pytest.raises(ValueError):
        A.simulate("R9", 4, mini)
    with pytest.raises(ValueError):
        A.mittel_je_paket(np.zeros((1, 6)), "stunde")


def test_abschneidung_weist_ankuenfte_ab(mini):
    """Höchstens zwei Gruppen in der Hauptschlange (R1): von den vier Gruppen im Takt 0 bleiben a und b (fahren), c und d fahren nicht und d wird abgewiesen."""
    dep, _ = A.simulate("R1", HB.SITZE, mini, lmax=3)
    assert dep.tolist()[:4] == [0, 0, 1, -1]


def test_fenster_in_der_mini_instanz(mini):
    assert A.simulate_fenster(HB.SITZE, mini, 1).tolist() == A.simulate("R1", HB.SITZE, mini)[0].tolist()
    assert A.simulate_fenster(HB.SITZE, mini, None).tolist() == A.simulate("R2", HB.SITZE, mini)[0].tolist()
    # D = 2: Takt 0: a, b geladen (3 Sitze); die ersten zwei Wartenden c, d: c passt nicht, d (2) auch nicht (3 + 2 > 4); Takt 1: c (3) und e (1) wie bei R2
    assert A.simulate_fenster(HB.SITZE, mini, 2).tolist() == [0, 0, 1, 2, 1]


def test_pakete_nur_im_fenster_und_nur_abgefahrene(mini):
    dep, _ = A.simulate("R1", HB.SITZE, mini)
    b = A.pakete(mini, dep, warm=1, tail=0, nb=1)     # nur Ankünfte ab Takt 1: e (1 Person, Wartezeit 1)
    assert b[0].tolist() == [1.0, 1.0, pytest.approx(1.0 + (1 - 0.5)), 0.0, 0.0, 0.0]
    dep[4] = -1                                        # nicht abgefahren: nicht gewertet
    assert A.pakete(mini, dep, warm=1, tail=0, nb=1)[0, 0] == 0.0


def test_mittel_je_paket_gewichtet_nach_personen():
    b = np.zeros((2, 6))
    b[0] = [2, 2, 3, 5, 10, 12]       # Paket 0: 2 Alleinreisende (Summe 2 Takte), 5 Personen in Gruppen (Summe 10)
    b[1] = [0, 0, 0, 0, 0, 0]         # leeres Paket: keine Division durch null
    m = A.mittel_je_paket(b, "takt")
    assert m["s"].tolist() == [1.0, 0.0] and m["g"].tolist() == [2.0, 0.0] and m["a"][0] == pytest.approx(12 / 7)
    assert A.mittel_je_paket(b, "kont")["a"][0] == pytest.approx(15 / 7)


def test_waechst_erkennt_steigung_und_ruhe():
    n = 4000
    assert not A.waechst(np.full(n, 20.0), 400, 8)
    assert A.waechst(np.arange(n, dtype=float) ** 2, 400, 8)
    # Bekannte Schwäche (steht in „Annahmen, Grenzen und bekannte Probleme“): ein linearer Zuwachs bleibt unter der 1,5-fachen Schwelle (Verhältnis der Viertelmittel etwa 1,4)
    assert not A.waechst(np.arange(n, dtype=float), 400, 8)


def test_zuwachs_misst_die_steigung_je_takt():
    n = 4400
    assert A.zuwachs(np.full(n, 20.0), 400) == 0.0
    assert A.zuwachs(0.3 * np.arange(n, dtype=float), 400) == pytest.approx(0.3, rel=1e-9)


def test_mischung_wird_auf_die_sitzzahl_gekuerzt_und_normiert():
    p = SC.mischung("ausgewogen", 4)
    assert len(p) == 4 and p.sum() == pytest.approx(1.0) and p[0] / p[1] == pytest.approx(0.30 / 0.40)
    assert len(SC.mischung("ausgewogen", 24)) == 6
    assert SC.mischung("hand_a", 3).tolist() == [0.5, 0.5]
    assert SC.mittlere_gruppe([0.5, 0.5]) == 1.5
    assert SC.gruppenrate([0.5, 0.5], 3, 0.75) == pytest.approx(0.75 * 3 / 1.5)


def test_strom_ist_geordnet_und_reproduzierbar():
    p = SC.mischung("ausgewogen", 8)
    a1 = SC.gen_strom(p, 1.5, 1.0, 42, 500)
    a2 = SC.gen_strom(p, 1.5, 1.0, 42, 500)
    assert a1.slot.tolist() == a2.slot.tolist() and a1.size.tolist() == a2.size.tolist()
    assert (np.diff(a1.slot) >= 0).all()
    assert ((a1.u >= 0) & (a1.u < 1)).all() and a1.size.min() >= 1 and a1.size.max() <= len(p)
    # innerhalb eines Takts nach der Zeit u geordnet
    gleich = np.diff(a1.slot) == 0
    assert (np.diff(a1.u)[gleich] >= 0).all()
    # Mittel der Gruppen je Takt nahe der Rate (Poisson)
    assert len(a1.slot) / 500 == pytest.approx(1.5, rel=0.1)


def test_sigma_null_schickt_niemanden_in_die_einzelfahrer_schlange():
    p = SC.mischung("einzelne", 8)
    ank = SC.gen_strom(p, 2.0, 0.0, 7, 300)
    assert not ank.opt.any()
    dep3, _ = A.simulate("R3", 8, ank)
    dep1, _ = A.simulate("R1", 8, ank)
    assert dep3.tolist() == dep1.tolist()


def test_leere_ankuenfte():
    ank = Ankuenfte(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, bool), 10)
    for regel in C.REGELN:
        dep, q = A.simulate(regel, 4, ank)
        assert len(dep) == 0 and q.sum() == 0
