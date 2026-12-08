"""Exakte Rechnungen: „der Reihe nach“ (Next Fit) bei Dauerandrang und die Grenzen der Last.

Bei Dauerandrang (unendlich lange Schlange, Gruppengrößen unabhängig nach p) ist der Zustand des Fahrzeugs die Größe der ersten Gruppe des nächsten
Fahrzeugs: ein Fahrzeug, das mit der Gruppe c beginnt, lädt weiter, bis die nächste Gruppe nicht mehr passt; diese Gruppe beginnt das folgende Fahrzeug.
Aus den Übergängen folgt die stationäre Verteilung der Startgruppe und daraus leere Sitze, Personen und Gruppen je Fahrzeug.

Grenzen (eigene Herleitung, nicht aus der Literatur; durch Läufe gestützt, siehe README):
  rho1  Next Fit auf der vollen Verteilung ist stabil unterhalb von (Personen je Fahrzeug bei Dauerandrang) / S und instabil oberhalb (durch Läufe gestützt).
  rho3  Die Hauptschlange von R3 ist Next Fit auf der Verteilung ohne die Alleinreisenden der Einzelfahrer-Schlange (Identität, in den Tests geprüft); sie ist
        stabil, wenn die Gruppen je Takt in die Hauptschlange unter den Gruppen je Fahrzeug bei Dauerandrang (dort) liegen. Die Einzelfahrer-Schlange selbst
        ist bei Last unter 1 stabil. Also rho3 = min(1, Gruppen je Fahrzeug · mittlere Gruppe / (S · Anteil der Gruppen in der Hauptschlange))."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ezf_scenario import mittlere_gruppe


@dataclass(frozen=True)
class Gesaettigt:
    leer_anteil: float        # Anteil leerer Sitze
    personen: float           # Personen je Fahrzeug
    gruppen: float            # Gruppen je Fahrzeug


def nf_gesaettigt(sitze: int, p) -> Gesaettigt:
    """Next Fit bei Dauerandrang mit unabhängigen Gruppengrößen p[g-1] (Größen größer als `sitze` haben keine Wahrscheinlichkeit)."""
    p = np.asarray(p, dtype=float)
    gmax = len(p)
    if gmax > sitze and p[sitze:].sum() > 0:
        raise ValueError("Gruppen größer als die Sitzzahl")
    uebergang = np.zeros((gmax, gmax))     # [c-1, g-1]: Fahrzeug beginnt mit c, das nächste beginnt mit g
    leer = np.zeros(gmax)                  # erwartete leere Sitze eines Fahrzeugs, das mit c beginnt
    gruppen = np.zeros(gmax)               # erwartete Zahl der Gruppen
    for c in range(1, gmax + 1):
        if p[c - 1] == 0.0:
            continue
        # masse[r]: Wahrscheinlichkeit, bei r freien Sitzen weiterzuladen; zaehl[r]: Summe über die Wege von Wahrscheinlichkeit mal Zahl der geladenen Gruppen
        masse = np.zeros(sitze + 1)
        zaehl = np.zeros(sitze + 1)
        masse[sitze - c] = 1.0
        zaehl[sitze - c] = 1.0
        for r in range(sitze - c, -1, -1):
            if masse[r] == 0.0:
                continue
            for g in range(1, gmax + 1):
                q = p[g - 1]
                if q == 0.0:
                    continue
                if g <= r:
                    masse[r - g] += masse[r] * q
                    zaehl[r - g] += (zaehl[r] + masse[r]) * q
                else:
                    uebergang[c - 1, g - 1] += masse[r] * q
                    leer[c - 1] += masse[r] * q * r
                    gruppen[c - 1] += q * zaehl[r]
    # stationäre Verteilung der Startgruppe: pi (P - I) = 0, Summe 1; nur Startgruppen mit p > 0 (sonst sind die Zeilen leer)
    aktiv = [c for c in range(gmax) if p[c] > 0.0]
    pm = uebergang[np.ix_(aktiv, aktiv)]
    a = np.vstack([pm.T - np.eye(len(aktiv)), np.ones(len(aktiv))])
    b = np.zeros(len(aktiv) + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(a, b, rcond=None)
    e = float(pi @ leer[aktiv])
    return Gesaettigt(e / sitze, sitze - e, float(pi @ gruppen[aktiv]))


@dataclass(frozen=True)
class Grenzen:
    rho1: float               # Grenze von R1
    rho3: float               # Grenze von R3 (höchstens 1)
    haupt_setzt: bool         # die Hauptschlange von R3 setzt die Grenze (rho3 < 1)
    anteil_einzel: float      # Anteil der Personen, die die Einzelfahrer-Schlange wählen


def grenzen(sitze: int, p, sigma: float) -> Grenzen:
    """Exakte Stabilitätsgrenzen der Last (Personen je Takt / Sitze) für R1 und R3."""
    p = np.asarray(p, dtype=float)
    eg = mittlere_gruppe(p)
    voll = nf_gesaettigt(sitze, p)
    rho1 = voll.personen / sitze
    wm = p.copy()
    wm[0] = p[0] * (1.0 - sigma)
    anteil_haupt = float(wm.sum())
    if anteil_haupt <= 1e-12:
        rho3 = 1.0
    else:
        haupt = nf_gesaettigt(sitze, wm / anteil_haupt)
        rho3 = min(1.0, haupt.gruppen * eg / (sitze * anteil_haupt))
    return Grenzen(rho1, rho3, rho3 < 1.0 - 1e-12, sigma * p[0] / eg)
