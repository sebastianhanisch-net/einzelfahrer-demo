"""Kern der Demo (numpy/Standardbibliothek): das Fahrzeug im Takt mit den vier Beladungsregeln R1 bis R4 und dem Fenster D.

Modell (alle Zahlen Modellannahmen): Ein Fahrzeug mit S Sitzen fährt in jedem Takt als Ganzes ab, auch fast leer. Gruppen der Größe g fahren zusammen.
  R1  der Reihe nach (Next Fit): vom Kopf der Schlange laden, solange die nächste Gruppe passt; passt sie nicht, fährt das Fahrzeug.
  R2  Lücken füllen (First Fit): jede Gruppe in Ankunftsfolge, die in die Restsitze passt.
  R3  R1 plus Einzelfahrer-Schlange: Alleinreisende, die sie wählen, füllen nur Sitze, die die Hauptschlange übrig lässt.
  R4  R2 plus Einzelfahrer-Schlange.
  Fenster D: das Personal sieht nur die ersten D wartenden Gruppen (D = 1 ist R1, D unendlich ist R2).
Wartezeit in zwei Zähleinheiten: „takt“ = Abfahrtstakt minus Ankunftstakt; „kont“ = Ende des Abfahrtstakts minus Ankunftszeit = takt + (1 - u).

Jede Regel ist eine eigene, einfache Umsetzung; `tests/` prüft sie gegen eine schlichte Listenfassung und gegen eine exakte Kette."""

from __future__ import annotations

import numpy as np

import ezf_constants as C
from ezf_scenario import Ankuenfte


def simulate(regel: str, sitze: int, ank: Ankuenfte, lmax: int | None = None, mmax: int | None = None):
    """Ein Lauf über ank.nsl Takte. Rückgabe: (dep, qpers).

    dep: Abfahrtstakt je Ankunft (-1 = bis zum Ende nicht gefahren); qpers: Personen in den Schlangen nach der Abfahrt je Takt.
    lmax / mmax: höchstens so viele Gruppen in der Hauptschlange bzw. Alleinreisende in der Einzelfahrer-Schlange; weitere Ankünfte werden abgewiesen
    (dep bleibt -1), wie in der abgeschnittenen exakten Kette der Tests."""
    if regel not in C.REGELN:
        raise ValueError(f"unbekannte Regel {regel}")
    ff = regel in ("R2", "R4")
    mit_schlange = regel in ("R3", "R4")
    nsl = ank.nsl
    dep = np.full(len(ank.slot), -1, dtype=np.int64)
    starts = np.searchsorted(ank.slot, np.arange(nsl + 1)).tolist()
    sz = ank.size.tolist()
    wahl = ank.opt.tolist()
    haupt: list[int] = []     # Indizes der wartenden Gruppen der Hauptschlange (ab Position kopf)
    kopf = 0
    einz: list[int] = []      # Alleinreisende der Einzelfahrer-Schlange (ab Position ei)
    ei = 0
    pers_haupt = 0
    qpers = np.zeros(nsl)
    for t in range(nsl):
        for k in range(starts[t], starts[t + 1]):
            if mit_schlange and sz[k] == 1 and wahl[k]:
                if mmax is None or len(einz) - ei < mmax:
                    einz.append(k)
            elif lmax is None or len(haupt) - kopf < lmax:
                haupt.append(k)
                pers_haupt += sz[k]
        rest = sitze
        if not ff:
            n_h = len(haupt)
            while kopf < n_h and sz[haupt[kopf]] <= rest:
                g = haupt[kopf]
                rest -= sz[g]
                dep[g] = t
                kopf += 1
            if kopf > 4096 and 2 * kopf > len(haupt):
                haupt = haupt[kopf:]
                kopf = 0
        else:
            bleibt: list[int] = []
            i = kopf
            n_h = len(haupt)
            while i < n_h:
                g = haupt[i]
                i += 1
                if sz[g] <= rest:
                    rest -= sz[g]
                    dep[g] = t
                    if rest == 0:
                        break
                else:
                    bleibt.append(g)
            bleibt.extend(haupt[i:])
            haupt = bleibt
            kopf = 0
        pers_haupt -= sitze - rest
        if mit_schlange and rest > 0 and ei < len(einz):
            m = min(rest, len(einz) - ei)
            for q in range(ei, ei + m):
                dep[einz[q]] = t
            ei += m
            if ei > 4096:
                einz = einz[ei:]
                ei = 0
        qpers[t] = pers_haupt + (len(einz) - ei)
    return dep, qpers


def simulate_fenster(sitze: int, ank: Ankuenfte, d: int | None):
    """R1/R2 mit Fenster: je Schritt die erste Gruppe unter den ersten d wartenden laden, die passt; wiederholt, bis keine der ersten d passt. d = None: unendlich."""
    nsl = ank.nsl
    dep = np.full(len(ank.slot), -1, dtype=np.int64)
    starts = np.searchsorted(ank.slot, np.arange(nsl + 1)).tolist()
    sz = ank.size.tolist()
    schlange: list[int] = []
    for t in range(nsl):
        schlange.extend(range(starts[t], starts[t + 1]))
        rest = sitze
        while schlange and rest > 0:
            sicht = len(schlange) if d is None else min(d, len(schlange))
            treffer = -1
            for j in range(sicht):
                if sz[schlange[j]] <= rest:
                    treffer = j
                    break
            if treffer < 0:
                break
            k = schlange.pop(treffer)
            rest -= sz[k]
            dep[k] = t
    return dep


def waechst(qpers: np.ndarray, warm: int, sitze: int) -> bool:
    """Die Schlange wächst im Lauf: Mittel im letzten Viertel über 1,5-mal dem Mittel im dritten Viertel plus zweimal der Sitzzahl S. Das ist ein Hinweis aus dem Lauf, kein Beweis
    (die exakte Grenze steht in ezf_exakt.grenzen)."""
    n = len(qpers) - warm
    q3 = float(qpers[warm + n // 2: warm + 3 * n // 4].mean())
    q4 = float(qpers[warm + 3 * n // 4:].mean())
    return q4 > 1.5 * q3 + 2 * sitze


def zuwachs(qpers: np.ndarray, warm: int) -> float:
    """Zuwachs der Personen in den Schlangen je Takt: Mittel des letzten Viertels minus Mittel des dritten Viertels des gewerteten Laufs, geteilt durch den Abstand
    (ein Viertel des Laufs). Bei einer stabilen Schlange nahe null, bei Überlast von R1 gleich (Last minus Grenze) mal Sitze, bei R3 um den Personenanteil der
    Einzelfahrer-Schlange kleiner (nur die Hauptschlange wächst)."""
    n = len(qpers) - warm
    q3 = float(qpers[warm + n // 2: warm + 3 * n // 4].mean())
    q4 = float(qpers[warm + 3 * n // 4:].mean())
    return (q4 - q3) / (n / 4)


def pakete(ank: Ankuenfte, dep: np.ndarray, warm: int = C.WARM, tail: int = C.TAIL, nb: int = C.NPAKETE) -> np.ndarray:
    """Summen je Zeitpaket (nach Ankunftstakt) für Alleinreisende (g = 1) und Personen in Gruppen (g >= 2), beide Zähleinheiten.

    Spalten: s_n, s_takt, s_kont, g_n (Personen), g_takt, g_kont. Nur Ankünfte im Fenster [warm, nsl - tail), die abgefahren sind."""
    nsl = ank.nsl
    sel = (ank.slot >= warm) & (ank.slot < nsl - tail) & (dep >= 0)
    w_takt = (dep - ank.slot).astype(float)
    w_kont = w_takt + (1.0 - ank.u)
    kanten = np.linspace(warm, nsl - tail, nb + 1)
    paket = np.clip(np.searchsorted(kanten, ank.slot, side="right") - 1, 0, nb - 1)
    b = np.zeros((nb, 6))
    for i in range(nb):
        m = sel & (paket == i)
        ms = m & (ank.size == 1)
        mg = m & (ank.size >= 2)
        b[i, 0] = ms.sum()
        b[i, 1] = w_takt[ms].sum()
        b[i, 2] = w_kont[ms].sum()
        b[i, 3] = ank.size[mg].sum()
        b[i, 4] = (w_takt[mg] * ank.size[mg]).sum()
        b[i, 5] = (w_kont[mg] * ank.size[mg]).sum()
    return b


def mittel_je_paket(b: np.ndarray, einheit: str) -> dict[str, np.ndarray]:
    """Mittlere Wartezeit je Zeitpaket: Alleinreisende "s", Personen in Gruppen "g", alle Personen "a" (nach Personen gewichtet)."""
    if einheit not in C.EINHEITEN:
        raise ValueError(einheit)
    ci, cg = (1, 4) if einheit == "takt" else (2, 5)
    return {
        "s": b[:, ci] / np.maximum(b[:, 0], 1),
        "g": b[:, cg] / np.maximum(b[:, 3], 1),
        "a": (b[:, ci] + b[:, cg]) / np.maximum(b[:, 0] + b[:, 3], 1),
    }
