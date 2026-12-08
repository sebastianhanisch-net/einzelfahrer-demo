"""Zufallsströme aus SplitMix64, vektorisiert: gleiche Zufalls-Seeds geben auf jeder Plattform dieselben Zahlen.

Die k-te Ausgabe von `ezf_rng.SplitMix64(seed)` ist `mix(seed + k * GAMMA)`. Ein ganzes Feld von Ausgaben lässt sich deshalb mit `uint64`-Feldern rechnen
(die Überläufe sind Absicht und entsprechen der Rechnung modulo 2^64). `Strom.uniform(n)` liefert dieselben Zahlen wie n Aufrufe von `SplitMix64.random()`
(geprüft in `tests/test_zufall.py`). Poisson-Zahlen kommen durch Umkehrung der Verteilungsfunktion; deren Tafel entsteht aus `decimal` (kein `math.exp`
der C-Bibliothek), damit Windows und Linux dieselben Bits liefern."""

from __future__ import annotations

import decimal

import numpy as np

from ezf_rng import MASK

GAMMA = 0x9E3779B97F4A7C15
_G = np.uint64(GAMMA)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_ZWEI53 = float(1 << 53)
_CTX = decimal.Context(prec=45)


def mischen(z: np.ndarray) -> np.ndarray:
    """Die Mischfunktion von SplitMix64 auf einem uint64-Feld."""
    with np.errstate(over="ignore"):
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def mische_zahl(z: int) -> int:
    """Dieselbe Mischfunktion auf einer Python-Zahl (modulo 2^64)."""
    z &= MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def strom_seed(*teile: int) -> int:
    """Ein 64-Bit-Zufalls-Seed aus mehreren ganzen Zahlen (Zufalls-Seed der Demo, Zweck, Wiederholung): kein hash(), auf jeder Plattform gleich."""
    z = 0x1234567
    for t in teile:
        z = mische_zahl(z + (int(t) & MASK) * GAMMA + 1)
    return z


def exact_exp(x: float) -> float:
    """e^x auf jeder Plattform bitgleich (45 Stellen, einmal auf double gerundet)."""
    return float(_CTX.exp(decimal.Decimal(x)))


def poisson_cdf_tafel(mu: float) -> np.ndarray:
    """Verteilungsfunktion F[k] = P(D <= k) einer Poisson(mu)-Zahl, hinten abgeschnitten, sobald 1 - F unter 1e-15 liegt; das letzte Element ist genau 1."""
    if mu < 0:
        raise ValueError("mu muss >= 0 sein")
    p = exact_exp(-mu)
    acc = p
    cdf = [acc]
    k = 0
    while acc < 1.0 - 1e-15 and k < 1000:
        k += 1
        p = p * mu / k
        acc += p
        cdf.append(acc)
    cdf[-1] = 1.0
    return np.array(cdf)


class Strom:
    """Ein Zufallsstrom: die Folge von `SplitMix64(seed)`, in Stücken beliebiger Länge abgerufen."""

    def __init__(self, seed: int):
        self.seed = seed & MASK
        self.zaehler = 0

    def uniform(self, n: int) -> np.ndarray:
        """n gleichverteilte Zahlen in [0, 1) mit 53 Bit; die nächsten Ausgaben der Folge."""
        start = (self.seed + (self.zaehler + 1) * GAMMA) & MASK
        with np.errstate(over="ignore"):
            zustand = np.uint64(start) + np.arange(n, dtype=np.uint64) * _G
        self.zaehler += n
        return (mischen(zustand) >> _S11).astype(np.float64) / _ZWEI53

    def poisson(self, mu: float, n: int) -> np.ndarray:
        """n Poisson(mu)-Zahlen: kleinster Wert k mit F(k) > u."""
        return np.searchsorted(poisson_cdf_tafel(mu), self.uniform(n), side="right").astype(np.int64)

    def exponential(self, mean: float, n: int) -> np.ndarray:
        """n Exponentialzahlen mit dem Mittel `mean` (Umkehrung; exact_log aus ezf_rng, damit plattformfest)."""
        from ezf_rng import exact_log

        u = self.uniform(n)
        return np.array([-mean * exact_log(1.0 - x) for x in u.tolist()])

    def gruppengroessen(self, p, n: int) -> np.ndarray:
        """n Gruppengrößen 1..len(p) nach p (Umkehrung der Verteilungsfunktion)."""
        cum = np.cumsum(np.asarray(p, dtype=float))
        cum[-1] = 1.0
        return (np.searchsorted(cum, self.uniform(n), side="right") + 1).astype(np.int64)
