"""Orakel: exakte Markow-Kette des Fahrzeugs im Takt (anderer Rechenweg als die Simulation in ezf_algorithm.py).

Annahmen der Kette (höchstens zwei Ankünfte je Takt, damit der Zustandsraum endlich bleibt): je Takt kommen k Gruppen an (k = 0, 1, 2 mit den Wahrscheinlichkeiten `pk`),
ihre Größen sind unabhängig nach p. Alleinreisende (g = 1) gehen bei R3 und R4 in die Einzelfahrer-Schlange (σ = 1), alle anderen in die Hauptschlange. Zustand nach der
Abfahrt: (Größen der wartenden Gruppen der Hauptschlange in Ankunftsfolge, Zahl der Wartenden in der Einzelfahrer-Schlange). Beide Schlangen sind abgeschnitten (`lmax` Gruppen,
`mmax` Einzelfahrer); eine Ankunft bei voller Schlange wird abgewiesen, genau wie in `ezf_algorithm.simulate(..., lmax, mmax)`. Die mittleren Wartezeiten kommen aus dem Satz
von Little (Mittel der Personen in der Schlange nach der Abfahrt geteilt durch die Rate der angenommenen Personen), nicht aus Wegen einzelner Ankünfte."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve


def _abfahrt(regel: str, sitze: int, haupt: tuple, einz: int) -> tuple[tuple, int]:
    rest = sitze
    if regel in ("R1", "R3"):
        i = 0
        while i < len(haupt) and haupt[i] <= rest:
            rest -= haupt[i]
            i += 1
        haupt = haupt[i:]
    else:
        bleibt = []
        for g in haupt:
            if g <= rest:
                rest -= g
            else:
                bleibt.append(g)
        haupt = tuple(bleibt)
    if regel in ("R3", "R4"):
        einz -= min(rest, einz)
    return haupt, einz


def ereignisse(p, pk) -> list[tuple[tuple, float]]:
    """Alle Ankunftsfolgen eines Takts (geordnete Tupel von Größen) mit ihrer Wahrscheinlichkeit."""
    aus = []
    for k, wk in enumerate(pk):
        if wk <= 0:
            continue
        for folge in itertools.product(range(1, len(p) + 1), repeat=k):
            w = wk
            for g in folge:
                w *= p[g - 1]
            if w > 0:
                aus.append((folge, w))
    return aus


def kette(regel: str, sitze: int, p, pk, lmax: int, mmax: int) -> dict:
    """Stationäre Größen: mittlere Personen in Haupt- und Einzelfahrer-Schlange nach der Abfahrt, Raten der angenommenen Personen, mittlere Wartezeiten in Takten."""
    mit_einz = regel in ("R3", "R4")
    start = ((), 0)
    index = {start: 0}
    zeilen = [start]
    eintraege = []          # (von, nach, Wahrscheinlichkeit)
    ev = ereignisse(p, pk)
    rate_h_je = []          # je Zustand: erwartete angenommene Personen der Hauptschlange je Takt
    rate_e_je = []
    i = 0
    while i < len(zeilen):
        haupt, einz = zeilen[i]
        r_h = r_e = 0.0
        for folge, w in ev:
            h2, e2 = haupt, einz
            for g in folge:
                if mit_einz and g == 1:
                    if e2 < mmax:
                        e2 += 1
                        r_e += w
                elif len(h2) < lmax:
                    h2 = h2 + (g,)
                    r_h += w * g
            ziel = _abfahrt(regel, sitze, h2, e2)
            if ziel not in index:
                index[ziel] = len(zeilen)
                zeilen.append(ziel)
            eintraege.append((i, index[ziel], w))
        rate_h_je.append(r_h)
        rate_e_je.append(r_e)
        i += 1
    n = len(zeilen)
    von, nach, wert = zip(*eintraege)
    pm = csr_matrix((wert, (von, nach)), shape=(n, n))
    # stationär: pi (P - I) = 0, Summe 1 (die letzte Gleichung wird durch die Normierung ersetzt)
    a_mat = (pm.T - identity(n)).tolil()
    a_mat[n - 1, :] = 1.0
    b = np.zeros(n)
    b[n - 1] = 1.0
    pi = spsolve(a_mat.tocsr(), b)
    q_haupt = np.array([sum(h) for h, _ in zeilen], dtype=float)
    q_einz = np.array([e for _, e in zeilen], dtype=float)
    rate_h = float(pi @ np.array(rate_h_je))
    rate_e = float(pi @ np.array(rate_e_je))
    eg = sum((g + 1) * q for g, q in enumerate(p))
    erwartet = sum(k * wk for k, wk in enumerate(pk)) * eg
    return {
        "zustaende": n,
        "q_haupt": float(pi @ q_haupt), "q_einz": float(pi @ q_einz),
        "rate_haupt": rate_h, "rate_einz": rate_e,
        "w_haupt": float(pi @ q_haupt) / rate_h if rate_h > 0 else float("nan"),
        "w_einz": float(pi @ q_einz) / rate_e if rate_e > 0 else float("nan"),
        "abgewiesen": 1.0 - (rate_h + rate_e) / erwartet,
    }
