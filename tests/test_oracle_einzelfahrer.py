"""Orakel-Tests einzelfahrer-demo: jede Kernrechnung gegen einen anderen Rechenweg.

* Simulation (R1 bis R4) gegen die exakte Markow-Kette (`tests/kette.py`, Satz von Little) bei gleicher Abschneidung der Schlangen; ein Gegentest zeigt, dass die Abschneidung
  die Wartezeit spürbar ändert (der Orakel-Vergleich ist also empfindlich).
* Next Fit bei Dauerandrang (`ezf_exakt.nf_gesaettigt`) gegen eine Aufzählung in Brüchen (`fractions`) mit Gauß-Verfahren.
* Exakte Grenzen der Last gegen Läufe knapp darunter und knapp darüber (Steigung der Schlange, nicht die Wachstumsprobe der Demo).
* Asynchrones Gegenmodell gegen eine schlichte Listenfassung und gegen die Kette des Fahrzeugs bei fester Laufzeit.
* Sätze S1 und S2 auf zehntausend kleinen Zufallsströmen; R4 gegen R2 und R3 gegen R1 für Alleinreisende sind keine Sätze (Gegenbeispiele werden gefunden).
* Erhaltung: im stabilen Lauf ist die Auslastung gleich der Last."""

from __future__ import annotations

import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("scipy")

import ezf_algorithm as A  # noqa: E402
import ezf_async as AS  # noqa: E402
import ezf_exakt as X  # noqa: E402
import ezf_scenario as SC  # noqa: E402
from ezf_scenario import Ankuenfte  # noqa: E402
from ezf_zufall import strom_seed  # noqa: E402
from kette import kette  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------------- Kette gegen Simulation
def strom_aus_kette(p, pk, nsl, seed) -> Ankuenfte:
    """Ankünfte mit k = 0, 1, 2 Gruppen je Takt nach pk (eigene Zufallszahlen aus numpy, nicht die der Demo); alle Alleinreisenden wählen die Einzelfahrer-Schlange."""
    rng = np.random.default_rng(seed)
    cnt = rng.choice(len(pk), size=nsl, p=pk)
    slot = np.repeat(np.arange(nsl, dtype=np.int64), cnt)
    size = rng.choice(len(p), size=len(slot), p=p).astype(np.int64) + 1
    u = rng.random(len(slot))
    o = np.lexsort((u, slot))
    return Ankuenfte(slot[o], size[o], u[o], np.ones(len(slot), bool), nsl)


def messung(regel, sitze, ank, lmax, mmax, warm=500, tail=500, nb=10):
    """Mittlere Wartezeit in Takten (Hauptschlange nach Personen gewichtet, Einzelfahrer-Schlange) mit Standardfehler über zehn Zeitpakete."""
    dep, _ = A.simulate(regel, sitze, ank, lmax, mmax)
    ok = (ank.slot >= warm) & (ank.slot < ank.nsl - tail) & (dep >= 0)
    w = (dep - ank.slot).astype(float)
    mit = regel in ("R3", "R4")
    haupt = ok & ((ank.size >= 2) if mit else True)
    einz = ok & (ank.size == 1) if mit else None
    kanten = np.linspace(warm, ank.nsl - tail, nb + 1)
    paket = np.clip(np.searchsorted(kanten, ank.slot, side="right") - 1, 0, nb - 1)

    def batch(mask, gew):
        v = np.array([(w[mask & (paket == i)] * gew[mask & (paket == i)]).sum() / gew[mask & (paket == i)].sum() for i in range(nb)])
        return float(v.mean()), float(v.std(ddof=1) / np.sqrt(nb))

    return batch(haupt, ank.size.astype(float)), (batch(einz, np.ones(len(w))) if mit else None)


KETTEN_FAELLE = [   # (Sitze, p, pk, lmax, mmax)
    (3, [0.1, 0.1, 0.8], (0.3, 0.4, 0.3), 5, 5),          # abweisende Schlange (rund 5 % abgewiesen)
    (4, [0.4, 0.35, 0.25], (0.2, 0.4, 0.4), 4, 4),
    (3, [0.5, 0.5], (0.1, 0.4, 0.5), 6, 6),
    (4, [0.5, 0.0, 0.5, 0.0], (0.1, 0.3, 0.6), 5, 5),     # Lücken bei Gruppen der Größe 3 und Einzelnen
    (3, [0.5, 0.5], (0.0, 0.1, 0.9), 5, 5),               # überlastet: die Abschneidung bestimmt das Ergebnis
]


@pytest.mark.parametrize("fall", range(len(KETTEN_FAELLE)))
@pytest.mark.parametrize("regel", ["R1", "R2", "R3", "R4"])
def test_simulation_stimmt_mit_der_exakten_kette_ueberein(regel, fall):
    sitze, p, pk, lmax, mmax = KETTEN_FAELLE[fall]
    k = kette(regel, sitze, p, pk, lmax, mmax)
    ank = strom_aus_kette(p, pk, 200_000, 1000 + fall)
    (mh, sh), ei = messung(regel, sitze, ank, lmax, mmax)
    assert abs(mh - k["w_haupt"]) <= 5 * sh + 0.003 * max(1.0, k["w_haupt"]), (regel, fall, mh, sh, k["w_haupt"])
    if ei is not None:
        assert abs(ei[0] - k["w_einz"]) <= 5 * ei[1] + 0.003 * max(1.0, k["w_einz"]), (regel, fall, ei, k["w_einz"])


def test_die_abschneidung_der_kette_aendert_das_ergebnis_spuerbar():
    """Bei Überlast hängt die Wartezeit von der Länge der Schlange ab: der Vergleich oben prüft also die Abschneidung mit, nicht nur eine gleichgültige Größe."""
    sitze, p, pk = 3, [0.5, 0.5], (0.0, 0.1, 0.9)
    kurz = kette("R1", sitze, p, pk, 4, 4)["w_haupt"]
    lang = kette("R1", sitze, p, pk, 8, 8)["w_haupt"]
    assert abs(lang - kurz) / lang > 0.05, (kurz, lang)


def test_kette_ohne_einzelfahrer_schlange_ist_r1_und_r3_gleich_bei_nur_grossen_gruppen():
    """Ohne Alleinreisende (p[0] = 0) gibt es keine Einzelfahrer-Schlange: R3 = R1 und R4 = R2 in der Kette."""
    sitze, p, pk = 4, [0.0, 0.5, 0.5], (0.2, 0.4, 0.4)
    for a, b in (("R1", "R3"), ("R2", "R4")):
        assert kette(a, sitze, p, pk, 5, 5)["w_haupt"] == pytest.approx(kette(b, sitze, p, pk, 5, 5)["w_haupt"], rel=1e-9)


# ----------------------------------------------------------------------------------------------------------------------- Next Fit gesättigt in Brüchen
def nf_bruch(sitze: int, p: list[Fr]) -> tuple[Fr, Fr, Fr]:
    """Anderer Rechenweg: Aufzählung aller Wege eines Fahrzeugs in Brüchen, stationäre Verteilung per Gauß-Verfahren mit Brüchen. Rückgabe: leer, Personen, Gruppen je Fahrzeug."""
    gmax = len(p)
    uebergang = [[Fr(0)] * gmax for _ in range(gmax)]
    leer = [Fr(0)] * gmax
    gruppen = [Fr(0)] * gmax

    def gehe(c, rest, wahrsch, n):
        for g in range(1, gmax + 1):
            q = p[g - 1]
            if q == 0:
                continue
            if g <= rest:
                gehe(c, rest - g, wahrsch * q, n + 1)
            else:
                uebergang[c - 1][g - 1] += wahrsch * q
                leer[c - 1] += wahrsch * q * rest
                gruppen[c - 1] += wahrsch * q * n

    for c in range(1, gmax + 1):
        if p[c - 1] != 0:
            gehe(c, sitze - c, Fr(1), 1)
    akt = [c for c in range(gmax) if p[c] != 0]
    m = len(akt)
    # Gleichungen: für jede Spalte j: sum_i pi_i P_ij - pi_j = 0; die letzte ersetzt durch sum pi = 1
    a = [[uebergang[akt[i]][akt[j]] - (1 if i == j else 0) for i in range(m)] for j in range(m)]
    b = [Fr(0)] * m
    a[-1] = [Fr(1)] * m
    b[-1] = Fr(1)
    for s in range(m):
        piv = next(r for r in range(s, m) if a[r][s] != 0)
        a[s], a[piv], b[s], b[piv] = a[piv], a[s], b[piv], b[s]
        for r in range(m):
            if r != s and a[r][s] != 0:
                f = a[r][s] / a[s][s]
                a[r] = [x - f * y for x, y in zip(a[r], a[s])]
                b[r] -= f * b[s]
    pi = [b[i] / a[i][i] for i in range(m)]
    e = sum(pi[i] * leer[akt[i]] for i in range(m))
    n = sum(pi[i] * gruppen[akt[i]] for i in range(m))
    return e / sitze, sitze - e, n


BRUCH_FAELLE = [
    (3, [Fr(1, 2), Fr(1, 2)], Fr(1, 7)),
    (4, [Fr(1, 5), Fr(0), Fr(4, 5)], None),
    (5, [Fr(1, 4), Fr(1, 2), Fr(1, 4)], None),
    (6, [Fr(1, 2), Fr(1, 6), Fr(1, 6), Fr(1, 6)], None),
    (7, [Fr(3, 10), Fr(2, 5), Fr(1, 10), Fr(1, 5)], None),
]


@pytest.mark.parametrize("sitze,p,erwartet", BRUCH_FAELLE)
def test_next_fit_gesaettigt_stimmt_mit_der_bruchrechnung_ueberein(sitze, p, erwartet):
    leer, personen, gruppen = nf_bruch(sitze, p)
    if erwartet is not None:
        assert leer == erwartet
    g = X.nf_gesaettigt(sitze, [float(x) for x in p])
    assert g.leer_anteil == pytest.approx(float(leer), abs=1e-12)
    assert g.personen == pytest.approx(float(personen), abs=1e-11)
    assert g.gruppen == pytest.approx(float(gruppen), abs=1e-11)
    # Erhaltung: Personen je Fahrzeug = Gruppen je Fahrzeug mal mittlere Gruppe (Wald'sche Gleichung auf dem Fahrzeugstrom)
    eg = sum((i + 1) * float(x) for i, x in enumerate(p))
    assert g.personen == pytest.approx(g.gruppen * eg, abs=1e-11)


# ----------------------------------------------------------------------------------------------------------------------- Grenzen der Last gegen Läufe
def steigung(q: np.ndarray) -> float:
    """Zuwachs der Personen in den Schlangen je Takt: Mittel des letzten Viertels minus Mittel des dritten Viertels, geteilt durch den Abstand (ein Viertel des Laufs)."""
    n = len(q)
    return float((q[3 * n // 4:].mean() - q[n // 2: 3 * n // 4].mean()) / (n / 4))


GRENZ_FAELLE = [(8, "ausgewogen", 1.0), (4, "hand_b", 1.0), (6, "familien", 1.0), (8, "einzelne", 0.5), (3, "hand_a", 1.0)]


@pytest.mark.parametrize("sitze,mix,sigma", GRENZ_FAELLE)
@pytest.mark.parametrize("regel", ["R1", "R3"])
def test_grenze_der_last_trennt_wachsende_und_beschraenkte_schlange(regel, sitze, mix, sigma):
    abstand, nsl = 0.04, 40000
    p = SC.mischung(mix, sitze)
    gr = X.grenzen(sitze, p, sigma)
    grenze = gr.rho1 if regel == "R1" else gr.rho3
    for vorzeichen in (-1, 1):
        rho = grenze + vorzeichen * abstand
        if rho > 0.99:
            continue        # R3 mit Grenze 1: nur die untere Seite ist prüfbar
        ank = SC.gen_strom(p, SC.gruppenrate(p, sitze, rho), sigma, strom_seed(5, sitze), nsl)
        _, q = A.simulate(regel, sitze, ank)
        s = steigung(q)
        # R1: die Schlange wächst um (rho - Grenze) mal Sitze Personen je Takt; R3: nur die Hauptschlange wächst, die Einzelfahrer-Schlange nicht mit
        ueberlast = abstand * sitze * (1.0 if regel == "R1" else 1.0 - gr.anteil_einzel)
        if vorzeichen < 0:
            assert abs(s) < 0.05 * abstand * sitze, (regel, rho, s)
        else:
            assert 0.7 * ueberlast < s < 1.5 * ueberlast, (regel, rho, s, ueberlast)       # ein Lauf streut um etwa 20 %; das Mittel über Zufalls-Seeds prüft tests/test_verdicts.py enger


# ----------------------------------------------------------------------------------------------------------------------- asynchrones Gegenmodell
def start_schlicht(sitze: int, size, ta, dauer, fuellen: bool) -> list:
    """Schlichte Listenfassung (anderer Weg als ezf_async.starts_async): zu jedem Ereigniszeitpunkt die laufenden Aufträge neu zählen, dann starten."""
    n = len(size)
    start = [None] * n
    laufend: list[tuple[float, int]] = []
    warte: list[int] = []
    zeiten = sorted({*ta, *[0.0]})
    nxt = 0
    ereignisse = list(ta)
    while True:
        kandidaten = [t for t, _ in laufend] + [ta[nxt]] if nxt < n else [t for t, _ in laufend]
        if not kandidaten and not warte:
            break
        if not kandidaten:
            raise AssertionError("Schlange nicht leer, aber kein Ereignis mehr")
        jetzt = min(kandidaten)
        while nxt < n and ta[nxt] <= jetzt:
            warte.append(nxt)
            nxt += 1
        laufend = [(t, g) for t, g in laufend if t > jetzt]
        frei = sitze - sum(g for _, g in laufend)
        gestartet = True
        while gestartet and warte:
            gestartet = False
            sicht = warte if fuellen else warte[:1]
            for k in sicht:
                if size[k] <= frei:
                    frei -= size[k]
                    start[k] = jetzt
                    laufend.append((jetzt + dauer[k], size[k]))
                    warte.remove(k)
                    gestartet = True
                    break
        if nxt >= n and not warte and not laufend:
            break
    del zeiten, ereignisse
    return start


@pytest.mark.parametrize("fuellen", [False, True])
@pytest.mark.parametrize("art", ["fest", "exp"])
def test_asynchrones_modell_stimmt_mit_der_schlichten_fassung_ueberein(art, fuellen):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = 250
        sitze = int(rng.integers(3, 7))
        size = rng.integers(1, min(4, sitze) + 1, size=n).tolist()
        ta = np.cumsum(rng.exponential(0.5, size=n)).tolist()
        dauer = AS.laufzeiten(art, n, 777 + seed).tolist()
        neu = AS.starts_async(sitze, size, ta, dauer, fuellen)
        alt = start_schlicht(sitze, size, ta, dauer, fuellen)
        assert [None if np.isnan(x) else float(x) for x in neu] == pytest.approx(alt, abs=1e-9), (art, fuellen, seed)


def test_asynchrones_modell_im_handfall():
    """3 Plätze, drei Aufträge der Größe 2, 1, 2 (alle zur Zeit 0, 0,1 und 0,2), Laufzeit 1: der Reihe nach startet der dritte nach dem ersten (1,0), Lücken füllen startet den zweiten sofort."""
    size, ta, dauer = [2, 1, 2], [0.0, 0.1, 0.2], [1.0, 1.0, 1.0]
    assert AS.starts_async(3, size, ta, dauer, False).tolist() == pytest.approx([0.0, 0.1, 1.0])
    assert AS.starts_async(3, size, ta, dauer, True).tolist() == pytest.approx([0.0, 0.1, 1.0])
    size = [2, 2, 1]
    assert AS.starts_async(3, size, ta, dauer, False).tolist() == pytest.approx([0.0, 1.0, 1.0])
    assert AS.starts_async(3, size, ta, dauer, True).tolist() == pytest.approx([0.0, 1.0, 0.2])


@pytest.mark.parametrize("sitze,mix", [(3, "hand_a"), (4, "hand_b"), (8, "ausgewogen"), (6, "familien")])
def test_dauerrueckstand_asynchron_feste_laufzeit_liegt_nahe_an_der_exakten_kette(sitze, mix):
    """Bei fester Laufzeit 1 und Dauerrückstand ist das asynchrone Modell dem Fahrzeug im Takt sehr ähnlich: Auslastung innerhalb von einem Prozentpunkt der exakten Rechnung (Mittel über fünf Läufe)."""
    p = SC.mischung(mix, sitze)
    exakt = 1.0 - X.nf_gesaettigt(sitze, p).leer_anteil
    lauf = np.mean([AS.async_gesaettigt(sitze, p, "fest", 20 + s, 20000) for s in range(5)])
    assert abs(lauf - exakt) < 0.01, (lauf, exakt)


# ----------------------------------------------------------------------------------------------------------------------- Sätze S1 und S2
def zufallsstrom(rng, nsl=12, sitze=4, gmax=3) -> Ankuenfte:
    cnt = rng.integers(0, 4, size=nsl)
    slot = np.repeat(np.arange(nsl, dtype=np.int64), cnt)
    size = rng.integers(1, gmax + 1, size=len(slot)).astype(np.int64)
    u = np.sort(rng.random(len(slot)))
    o = np.lexsort((u, slot))
    return Ankuenfte(slot[o], size[o], u[o], rng.random(len(slot)) < 0.8, nsl)


def fahrt(dep: np.ndarray) -> np.ndarray:
    """Nicht gefahrene Gruppen als unendlich spät."""
    return np.where(dep < 0, np.inf, dep.astype(float))


def test_s1_und_s2_auf_zehntausend_kleinen_stroemen_und_gegenbeispiele():
    rng = np.random.default_rng(2026)
    n_r4_spaeter = n_r3_einzel_spaeter = 0
    beispiel_r4 = None
    for _ in range(10_000):
        ank = zufallsstrom(rng)
        d = {r: fahrt(A.simulate(r, 4, ank)[0]) for r in ("R1", "R2", "R3", "R4")}
        assert (d["R2"] <= d["R1"]).all()                         # S1: Lücken füllen fährt keine Gruppe später ab
        gruppe = ank.size >= 2
        assert (d["R3"][gruppe] <= d["R1"][gruppe]).all()         # S2: Hauptschlange von R3 = R1 ohne die Einzelfahrer
        spaeter = d["R4"][gruppe] > d["R2"][gruppe]
        n_r4_spaeter += int(spaeter.any())
        if spaeter.any() and beispiel_r4 is None:
            beispiel_r4 = (ank.slot.tolist(), ank.size.tolist(), ank.opt.tolist())
        einzel = (ank.size == 1) & ank.opt
        n_r3_einzel_spaeter += int((d["R3"][einzel] > d["R1"][einzel]).any())
    # Gegenbeispiele: R4 gegen R2 und R3 gegen R1 für Alleinreisende sind keine Sätze
    assert n_r4_spaeter > 0, "kein Strom gefunden, in dem eine Gruppe unter R4 später abfährt als unter R2"
    assert n_r3_einzel_spaeter > 0, "kein Strom gefunden, in dem ein Alleinreisender unter R3 später abfährt als unter R1"
    assert beispiel_r4 is not None


def test_r3_hauptschlange_ist_r1_ohne_die_einzelfahrer_gruppe_fuer_gruppe():
    rng = np.random.default_rng(99)
    for _ in range(300):
        ank = zufallsstrom(rng, nsl=15)
        d3 = A.simulate("R3", 4, ank)[0]
        behalten = ~((ank.size == 1) & ank.opt)
        ohne = Ankuenfte(ank.slot[behalten], ank.size[behalten], ank.u[behalten], ank.opt[behalten], ank.nsl)
        d1 = A.simulate("R1", 4, ohne)[0]
        assert (d3[behalten] == d1).all()


def test_fenster_d1_ist_r1_und_d_unendlich_ist_r2():
    rng = np.random.default_rng(5)
    for _ in range(200):
        ank = zufallsstrom(rng, nsl=14)
        assert (A.simulate_fenster(4, ank, 1) == A.simulate("R1", 4, ank)[0]).all()
        assert (A.simulate_fenster(4, ank, None) == A.simulate("R2", 4, ank)[0]).all()


# ----------------------------------------------------------------------------------------------------------------------- Erhaltung
@pytest.mark.parametrize("regel", ["R1", "R2", "R3", "R4"])
def test_im_stabilen_lauf_ist_die_auslastung_gleich_der_last(regel):
    sitze, mix, rho, nsl = 8, "ausgewogen", 0.70, 40000
    p = SC.mischung(mix, sitze)
    ank = SC.gen_strom(p, SC.gruppenrate(p, sitze, rho), 1.0, strom_seed(3, 8), nsl)
    dep, _ = A.simulate(regel, sitze, ank)
    im_fenster = (dep >= 5000) & (dep < nsl - 5000)
    auslastung = ank.size[im_fenster].sum() / (sitze * (nsl - 10000))
    assert auslastung == pytest.approx(rho, rel=0.02)
