"""Handbeispiel: fünf Gruppen, vier Regeln, ein Fahrzeug mit 4 Sitzen (von Hand nachrechenbar).

Gruppen in Ankunftsfolge: a (1 Person) im Takt 0, b (2) im Takt 0, c (3) im Takt 0, d (2) im Takt 0, e (1) im Takt 1. Je Takt fährt ein Fahrzeug mit 4 Sitzen ab.
Von Hand (Abfahrtstakt je Gruppe):
  R1 der Reihe nach: Takt 0: a und b (3 Sitze), c passt nicht mehr (3 + 3 > 4) -> Abfahrt. Takt 1: c, dann d passt nicht (3 + 2 > 4); e kommt an, steht hinter d. Takt 2: d, e.
  R2 Lücken füllen: Takt 0: a, b, dann c passt nicht, d passt nicht (3 + 2 > 4). Takt 1: c, e (3 + 1 = 4); d passt nicht. Takt 2: d.
  R3 der Reihe nach plus Einzelfahrer-Schlange (a und e wählen sie): Takt 0: Hauptschlange b (2 Sitze), c passt nicht; a füllt einen der 2 freien Sitze. Takt 1: c (3 Sitze), e füllt den vierten.
     Takt 2: d. Das ergibt dieselben Abfahrten wie R2.
  R4 Lücken füllen plus Einzelfahrer-Schlange: Takt 0: Hauptschlange b und d (4 Sitze, voll), c passt nicht; a muss warten. Takt 1: c (3 Sitze), a füllt den vierten (e steht hinter a). Takt 2: e.
     Gegenüber R2 fährt d zwei Takte früher (0 statt 2), a und e je einen Takt später.
  Die Zahlen unten stehen als feste Erwartung; `tests/test_handbeispiele.py` rechnet sie mit der App-Simulation und einer zweiten, schlichten Umsetzung nach."""

from __future__ import annotations

import numpy as np

import ezf_algorithm as A
from ezf_scenario import Ankuenfte

GRUPPEN = [("a", 1, 0), ("b", 2, 0), ("c", 3, 0), ("d", 2, 0), ("e", 1, 1)]   # (Name, Größe, Ankunftstakt) in Ankunftsfolge
SITZE = 4
NSL = 8
ERWARTET = {   # Abfahrtstakt je Gruppe, von Hand
    "R1": {"a": 0, "b": 0, "c": 1, "d": 2, "e": 2},
    "R2": {"a": 0, "b": 0, "c": 1, "d": 2, "e": 1},
    "R3": {"a": 0, "b": 0, "c": 1, "d": 2, "e": 1},
    "R4": {"a": 1, "b": 0, "c": 1, "d": 0, "e": 2},
}


def ankuenfte() -> Ankuenfte:
    """Die fünf Gruppen als Strom (alle Alleinreisenden wählen die Einzelfahrer-Schlange; die Zeit im Takt folgt der Reihenfolge)."""
    slot = np.array([t for _, _, t in GRUPPEN], dtype=np.int64)
    size = np.array([g for _, g, _ in GRUPPEN], dtype=np.int64)
    u = np.array([0.1 * (i + 1) for i in range(len(GRUPPEN))])
    return Ankuenfte(slot, size, u, np.ones(len(GRUPPEN), dtype=bool), NSL)


def abfahrten(regel: str) -> dict[str, int]:
    dep, _ = A.simulate(regel, SITZE, ankuenfte())
    return {name: int(d) for (name, _, _), d in zip(GRUPPEN, dep)}


def wartezeiten(abfahrt: dict[str, int]) -> tuple[float, float]:
    """Mittlere Wartezeit in Takten: Alleinreisende (g = 1) und Personen in Gruppen (g >= 2, nach Personen gewichtet)."""
    w = {n: abfahrt[n] - t for n, _, t in GRUPPEN}
    gr = {n: g for n, g, _ in GRUPPEN}
    einzel = [w[n] for n in w if gr[n] == 1]
    personen = sum(gr[n] for n in w if gr[n] >= 2)
    return sum(einzel) / len(einzel), sum(w[n] * gr[n] for n in w if gr[n] >= 2) / personen
