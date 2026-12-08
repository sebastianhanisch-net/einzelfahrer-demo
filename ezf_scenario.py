"""Szenario: Gruppenmischung, Last, Ankunftsströme.

Ein Park, ein Fahrgeschäft, ein Fahrzeug mit S Sitzen, das in jedem Takt als Ganzes abfährt. Besucher kommen in Gruppen der Größe g (die Gruppe fährt zusammen).
Je Takt kommen Poisson-verteilt viele Gruppen an; ihre Ankunftszeit liegt gleichverteilt im Takt. Alle Zahlen sind Modellannahmen."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import ezf_constants as C
from ezf_zufall import Strom, strom_seed


@dataclass(frozen=True)
class Ankuenfte:
    """Ein Ankunftsstrom: je Ankunft Takt, Größe, Ankunftszeit im Takt u und Wahl der Einzelfahrer-Schlange (nur für Alleinreisende gewertet)."""

    slot: np.ndarray
    size: np.ndarray
    u: np.ndarray
    opt: np.ndarray
    nsl: int


def mischung(key: str, sitze: int) -> np.ndarray:
    """Wahrscheinlichkeiten der Gruppengrößen 1..g_max für die benannte Mischung, auf Gruppen mit höchstens `sitze` Personen gekürzt und neu normiert."""
    w = np.array(C.MIXES[key], dtype=float)
    w = w[: max(1, sitze)]
    if w.sum() <= 0:
        raise ValueError(f"Mischung {key}: keine Gruppe passt in {sitze} Sitze")
    return w / w.sum()


def mittlere_gruppe(p) -> float:
    """Mittlere Gruppengröße (Personen je Gruppe)."""
    p = np.asarray(p, dtype=float)
    return float(sum((g + 1) * p[g] for g in range(len(p))))


def gruppenrate(p, sitze: int, rho: float) -> float:
    """Gruppen je Takt bei der Last rho: rho * Sitze / mittlere Gruppengröße."""
    return rho * sitze / mittlere_gruppe(p)


def gen_strom(p, lam: float, sigma: float, seed: int, nsl: int) -> Ankuenfte:
    """Poisson(lam) Ankünfte je Takt, Größen nach p, Ankunftszeit u im Takt, Einzelfahrer-Wahl mit Wahrscheinlichkeit sigma.

    Ein Zufallsstrom (SplitMix64) in fester Reihenfolge: erst die nsl Zahlen für die Anzahl, dann Größen, Zeiten, Wahl."""
    st = Strom(seed)
    counts = st.poisson(lam, nsl)
    n = int(counts.sum())
    size = st.gruppengroessen(p, n)
    u = st.uniform(n)
    opt = st.uniform(n) < sigma
    slot = np.repeat(np.arange(nsl, dtype=np.int64), counts)
    order = np.lexsort((u, slot))
    return Ankuenfte(slot[order], size[order], u[order], opt[order], nsl)


def strom_fuer(sitze: int, mix: str, rho: float, sigma: float, seed: int, nsl: int = C.NSL, zweck: int = 1) -> tuple[np.ndarray, Ankuenfte]:
    """Der Strom der Live-Rechnung: (Gruppenwahrscheinlichkeiten, Strom). `zweck` trennt Zufalls-Seeds verschiedener Verwendungen."""
    p = mischung(mix, sitze)
    lam = gruppenrate(p, sitze, rho)
    return p, gen_strom(p, lam, sigma, strom_seed(seed, zweck, sitze), nsl)
