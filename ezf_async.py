"""Gegenmodell für Reiter 3: ein Auftrag hält seine Plätze über die Laufzeit (asynchron), statt dass das Fahrzeug als Ganzes abfährt.

Das ist das Modell einer Mehrplatz-Schlange (Sitze = Server, Gruppe = Auftrag, der g Server gleichzeitig braucht): Die Plätze werden einzeln frei, sobald der
zugehörige Auftrag fertig ist. Ein Fahrzeug im Takt gibt dagegen alle Sitze gemeinsam frei. Verglichen werden dieselben Ankünfte und Größen unter beiden Modellen und
den Regeln „der Reihe nach“ (R1) und „Lücken füllen“ (R2). Alle Zahlen sind Modellannahmen."""

from __future__ import annotations

import heapq
from collections import deque

import numpy as np

import ezf_algorithm as A
import ezf_constants as C
import ezf_evaluation as E
import ezf_scenario as SC
from ezf_zufall import Strom, strom_seed


def starts_async(sitze: int, size, ta, dauer, luecken_fuellen: bool) -> np.ndarray:
    """Startzeit je Auftrag. Ankünfte (ta aufsteigend), Größen und Laufzeiten sind gegeben; frei werdende Plätze nehmen sofort neue Gruppen auf.

    luecken_fuellen=False: der Reihe nach (nur der Kopf der Schlange darf starten); True: jede wartende Gruppe in Ankunftsfolge, die in die freien Plätze passt."""
    n = len(size)
    start = np.full(n, np.nan)
    frei = sitze
    fertig: list[tuple[float, int]] = []       # (Endzeit, Plätze)
    warte: deque[int] = deque()
    i = 0
    unendlich = float("inf")
    while i < n or warte:
        t_an = ta[i] if i < n else unendlich
        t_fertig = fertig[0][0] if fertig else unendlich
        if t_an <= t_fertig:
            jetzt = t_an
            warte.append(i)
            i += 1
        else:
            jetzt, plaetze = heapq.heappop(fertig)
            frei += plaetze
            while fertig and fertig[0][0] == jetzt:      # gleichzeitig endende Aufträge (feste Laufzeit) geben ihre Plätze gemeinsam frei
                frei += heapq.heappop(fertig)[1]
        if not warte or frei <= 0:
            continue
        if not luecken_fuellen:
            while warte and size[warte[0]] <= frei:
                k = warte.popleft()
                frei -= size[k]
                start[k] = jetzt
                heapq.heappush(fertig, (jetzt + dauer[k], size[k]))
        else:
            bleibt: deque[int] = deque()
            for k in warte:
                if size[k] <= frei:
                    frei -= size[k]
                    start[k] = jetzt
                    heapq.heappush(fertig, (jetzt + dauer[k], size[k]))
                else:
                    bleibt.append(k)
            warte = bleibt
    return start


def laufzeiten(art: str, n: int, seed: int) -> np.ndarray:
    """Laufzeiten je Auftrag: „fest“ (alle 1, gleich dem Takt) oder „exp“ (exponentiell mit Mittel 1)."""
    if art == "fest":
        return np.ones(n)
    if art == "exp":
        return Strom(seed).exponential(1.0, n)
    raise ValueError(art)


def spaeter_anteile(sitze: int, p, lam: float, seed: int, nsl: int, warm: int, tail: int):
    """Anteil der Gruppen (g >= 2), die unter R2 später abfahren/starten als unter R1, im Takt-Modell und im asynchronen Modell (feste und exponentielle Laufzeit).

    Dieselben Ankünfte (Takt + Zeit im Takt) und Größen in allen drei Fällen, dieselben Laufzeiten unter R1 und R2. Gewertet werden Gruppen mit Ankunft im
    Fenster [warm, nsl - tail). Rückgabe: ezf_evaluation.Spaeter mit je einem Anteil und der größten Verspätung; zusätzlich der Anteil früherer Starts."""
    ank = SC.gen_strom(p, lam, 0.0, strom_seed(seed, 2, sitze), nsl)
    sel = (ank.slot >= warm) & (ank.slot < nsl - tail) & (ank.size >= 2)
    d1, _ = A.simulate("R1", sitze, ank)
    d2, _ = A.simulate("R2", sitze, ank)
    ok = sel & (d1 >= 0) & (d2 >= 0)
    spaet_takt = float((d2[ok] > d1[ok]).mean()) if ok.any() else 0.0
    frueh_takt = float((d2[ok] < d1[ok]).mean()) if ok.any() else 0.0
    max_takt = float(max(0, (d2[ok] - d1[ok]).max())) if ok.any() else 0.0
    ta = (ank.slot + ank.u).tolist()
    sz = ank.size.tolist()
    n_takt = int(ok.sum())
    ergebnis = {"takt": (spaet_takt, frueh_takt, max_takt)}
    for art in ("fest", "exp"):
        dauer = laufzeiten(art, len(sz), strom_seed(seed, 3, sitze)).tolist()
        s1 = starts_async(sitze, sz, ta, dauer, False)
        s2 = starts_async(sitze, sz, ta, dauer, True)
        ok = sel & ~np.isnan(s1) & ~np.isnan(s2)
        diff = s2[ok] - s1[ok]
        ergebnis[art] = (float((diff > 1e-9).mean()), float((diff < -1e-9).mean()), float(max(0.0, diff.max())))
    sp = E.Spaeter(ergebnis["takt"][0], ergebnis["fest"][0], ergebnis["exp"][0], n_takt,
                   {k: v[2] for k, v in ergebnis.items()})
    frueher = {k: v[1] for k, v in ergebnis.items()}
    return sp, frueher


def live_spaeter(settings: E.Settings, ziel: int = C.NSL_ASYNC_ZIEL):
    """Live-Rechnung für Reiter 3 bei den Reglern der App: so viele Takte, dass etwa `ziel` Gruppen ankommen."""
    p = SC.mischung(settings.mix, settings.s)
    lam = SC.gruppenrate(p, settings.s, settings.rho)
    nsl = int(np.ceil(ziel / lam)) + C.WARM // 10 + C.TAIL // 10
    return spaeter_anteile(settings.s, p, lam, settings.seed, nsl, C.WARM // 10, C.TAIL // 10)


def async_gesaettigt(sitze: int, p, art: str, seed: int, nautos: int = 15000) -> float:
    """Dauerrückstand, „der Reihe nach“, asynchron: Anteil belegter Plätze im zweiten Teil des Laufs (Einschwingzeit ausgenommen).

    Gegenstück zur exakten Kette des Takt-Modells (ezf_exakt.nf_gesaettigt): bei fester Laufzeit stimmen beide nahezu überein."""
    n = nautos * 3
    st = Strom(seed)
    size = st.gruppengroessen(p, n).tolist()
    dauer = laufzeiten(art, n, strom_seed(seed, 9)).tolist()
    frei = sitze
    fertig: list[tuple[float, int]] = []
    t = 0.0
    k = 0
    gestartet = 0
    ziel = 2 * nautos // 3
    flaeche = 0.0
    zeit = 0.0
    while gestartet < ziel:
        while size[k] <= frei:
            frei -= size[k]
            heapq.heappush(fertig, (t + dauer[k], size[k]))
            k += 1
            gestartet += 1
        te, plaetze = heapq.heappop(fertig)
        if gestartet > ziel // 2:
            flaeche += (sitze - frei) * (te - t)
            zeit += te - t
        t = te
        frei += plaetze
    return flaeche / (zeit * sitze)
