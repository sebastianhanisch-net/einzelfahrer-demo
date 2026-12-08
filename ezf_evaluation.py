"""Kennzahlen, Vergleiche und Verdikte. Die Verdikte sind reine Funktionen (Art, Text); die App ruft st.<Art>(Text), die Tests prüfen Schwellen und jede Zahl im Text.

Zähleinheiten (immer beide benannt): „Takt“ = Abfahrtstakt minus Ankunftstakt, „stetig“ = Abfahrtszeit minus Ankunftszeit = Takt + (1 - u).
Alle Zahlen sind Modellannahmen (erfundene Instanzen)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import ezf_algorithm as A
import ezf_constants as C
import ezf_exakt as X
import ezf_scenario as SC


# ----------------------------------------------------------------------------------------------------------------------- Einstellungen
@dataclass(frozen=True)
class Settings:
    s: int = C.DEFAULT_S
    mix: str = C.DEFAULT_MIX
    rho: float = 0.75
    sigma: float = C.DEFAULT_SIGMA
    d: int = C.DEFAULT_D
    seed: int = C.DEFAULT_SEED


# ----------------------------------------------------------------------------------------------------------------------- Zahlenformat
def z(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float, stellen: int = 1) -> str:
    """Anteil (0 bis 1) als Prozentzahl mit Dezimalkomma, ohne Zeichen."""
    return z(100.0 * x, stellen)


# ----------------------------------------------------------------------------------------------------------------------- Vergleiche
@dataclass(frozen=True)
class Vergleich:
    """Gepaarter Vergleich zweier Regeln (a gegen b) in einer Zähleinheit und einer Klasse, über die Zeitpakete."""

    ma: float            # Mittel von a
    mb: float            # Mittel von b
    diff: float          # ma - mb
    se: float            # Standardfehler der gepaarten Differenz
    verhaeltnis: float   # ma / mb (nan, wenn mb = 0)
    flag: int            # +1: a länger (mehr als 3 Standardfehler und mehr als 5 %), -1: b länger, 0: kein klarer Unterschied


def mittel_se(werte: np.ndarray) -> tuple[float, float]:
    """Mittel der Zeitpakete und sein Standardfehler (Streuung der Paketmittel durch Wurzel aus der Paketzahl)."""
    werte = np.asarray(werte, dtype=float)
    return float(werte.mean()), float(werte.std(ddof=1) / np.sqrt(len(werte)))


def vergleich(ba: np.ndarray, bb: np.ndarray, einheit: str, klasse: str) -> Vergleich:
    """a gegen b, gepaart über die Zeitpakete (gleiche Ankünfte)."""
    xa = A.mittel_je_paket(ba, einheit)[klasse]
    xb = A.mittel_je_paket(bb, einheit)[klasse]
    ma, mb = float(xa.mean()), float(xb.mean())
    dd = xa - xb
    se = float(dd.std(ddof=1) / np.sqrt(len(dd)))
    flag = 0
    if se > 0 and ma > 1.05 * mb and dd.mean() / se > 3:
        flag = 1
    elif se > 0 and mb > 1.05 * ma and dd.mean() / se < -3:
        flag = -1
    return Vergleich(ma, mb, ma - mb, se, ma / mb if mb > 1e-9 else float("nan"), flag)


# ----------------------------------------------------------------------------------------------------------------------- Live-Lauf
@dataclass(frozen=True)
class Lauf:
    settings: Settings
    p: tuple
    lam: float                      # Gruppen je Takt
    n_gruppen: int
    grenzen: X.Grenzen
    b: dict                         # Regel (R1..R4, "RD") -> Pakete (8 x 6) als verschachtelte Listen
    waechst: dict                   # Regel -> Lauf zeigt wachsende Schlange
    spur: dict                      # Regel -> Personen in den Schlangen, in 300 Blöcken gemittelt
    unter: bool                     # Last mindestens 5 % (relativ) unter der kleineren der beiden exakten Grenzen

    def pakete(self, regel: str) -> np.ndarray:
        return np.array(self.b[regel])


def spur_bloecke(qpers: np.ndarray, n: int = 300) -> list[float]:
    teile = np.array_split(qpers, n)
    return [float(t.mean()) for t in teile]


def unter_den_grenzen(rho: float, g: X.Grenzen) -> bool:
    return rho <= C.GRENZE_ABSTAND * min(g.rho1, g.rho3)


def lauf(settings: Settings, nsl: int = C.NSL) -> Lauf:
    """Vier Regeln und das Fenster D auf demselben Strom (gleiche Ankünfte)."""
    p, ank = SC.strom_fuer(settings.s, settings.mix, settings.rho, settings.sigma, settings.seed, nsl)
    gr = X.grenzen(settings.s, p, settings.sigma)
    b, w, sp = {}, {}, {}
    for regel in C.REGELN:
        dep, q = A.simulate(regel, settings.s, ank)
        b[regel] = A.pakete(ank, dep, C.WARM, C.TAIL).tolist()
        w[regel] = A.waechst(q, C.WARM, settings.s)
        sp[regel] = spur_bloecke(q)
    dep = A.simulate_fenster(settings.s, ank, settings.d)
    b["RD"] = A.pakete(ank, dep, C.WARM, C.TAIL).tolist()
    return Lauf(settings, tuple(float(x) for x in p), SC.gruppenrate(p, settings.s, settings.rho), len(ank.slot), gr, b, w, sp, unter_den_grenzen(settings.rho, gr))


def tabelle(l: Lauf, einheit: str) -> list[dict]:
    """Mittlere Wartezeit je Regel und Klasse mit Standardfehler (Zeitpakete)."""
    zeilen = []
    for regel in (*C.REGELN, "RD"):
        m = A.mittel_je_paket(l.pakete(regel), einheit)
        zeile = {"regel": regel}
        for k in C.KLASSEN:
            zeile[k], zeile[k + "_se"] = mittel_se(m[k])
        zeilen.append(zeile)
    return zeilen


def anteil_fenster(l: Lauf, einheit: str = "kont") -> float | None:
    """Anteil der Verbesserung von R1 zu R2 (alle Personen), den das Fenster D erreicht; None ohne Verbesserung."""
    w = {r: A.mittel_je_paket(l.pakete(r), einheit)["a"].mean() for r in ("R1", "R2", "RD")}
    gewinn = w["R1"] - w["R2"]
    return None if gewinn <= 1e-9 else float((w["R1"] - w["RD"]) / gewinn)


# ----------------------------------------------------------------------------------------------------------------------- Verdikte
def einheit_wort(einheit: str) -> str:
    return "Takten" if einheit == "takt" else "Zeiteinheiten (stetig)"


def _wort_flag(flag: int, a: str, b: str) -> str:
    return f"{a} länger" if flag > 0 else (f"{b} länger" if flag < 0 else "kein klarer Unterschied")


def verdikt_r4_gegen_r2(unter: bool, rho: float, g: X.Grenzen, einheit: str, vs: Vergleich, vg: Vergleich) -> tuple[str, str]:
    """E2: Wer wartet länger, wenn zur Lückenfüllung eine Einzelfahrer-Schlange kommt (R4 gegen R2)?"""
    if not unter:
        return "warning", (f"Bei Last {prozent(rho, 0)} % liegt die Last nicht mehr mindestens 5 % unter beiden exakten Grenzen (R1: {z(g.rho1, 3)}, R3: {z(g.rho3, 3)}). "
                           "Dann kann die Wartezeit einer Regel mit der Laufzeit wachsen, und ein Vergleich der Mittel ist keine Aussage über die Regeln. Last senken oder die Gruppenmischung ändern.")
    e = einheit_wort(einheit)
    text = (f"Alleinreisende warten unter R4 im Mittel {z(vs.ma)} statt {z(vs.mb)} {e} unter R2 (Unterschied {z(vs.diff)}, {_wort_flag(vs.flag, 'R4', 'R2')}); "
            f"Personen in Gruppen {z(vg.ma)} statt {z(vg.mb)} (Unterschied {z(vg.diff)}, {_wort_flag(vg.flag, 'R4', 'R2')}). "
            "„Länger“ heißt: mehr als 3 Standardfehler der gepaarten Differenz und mehr als 5 %.")
    return "info", text


def verdikt_r3_gegen_r1(unter: bool, rho: float, g: X.Grenzen, einheit: str, vs: Vergleich, vg: Vergleich) -> tuple[str, str]:
    """E2, zweiter Vergleich: Bringt die Einzelfahrer-Schlange den Alleinreisenden etwas (R3 gegen R1)?"""
    if not unter:
        return "warning", (f"Bei Last {prozent(rho, 0)} % liegt R1 (Grenze {z(g.rho1, 3)}) oder R3 (Grenze {z(g.rho3, 3)}) zu nah an der Grenze oder darüber: kein Vergleich der Mittel.")
    e = einheit_wort(einheit)
    if vs.flag > 0:
        satz = f"Alleinreisende warten unter R3 länger als unter R1 ({z(vs.ma)} gegen {z(vs.mb)} {e})"
    elif vs.flag < 0:
        satz = f"Alleinreisende warten unter R3 kürzer als unter R1 ({z(vs.ma)} gegen {z(vs.mb)} {e})"
    else:
        satz = f"Für Alleinreisende ist hier kein klarer Unterschied zwischen R3 und R1 messbar ({z(vs.ma)} gegen {z(vs.mb)} {e})"
    if vg.flag < 0:
        satz2 = f"; Personen in Gruppen warten unter R3 kürzer ({z(vg.ma)} gegen {z(vg.mb)})"
    elif vg.flag > 0:
        satz2 = f"; Personen in Gruppen warten unter R3 länger ({z(vg.ma)} gegen {z(vg.mb)})"
    else:
        satz2 = f"; für Personen in Gruppen ist kein klarer Unterschied messbar ({z(vg.ma)} gegen {z(vg.mb)})"
    return "info", satz + satz2 + "."


def verdikt_leere_sitze(sitze: int, leer: float, personen: float, gruppen: float) -> tuple[str, str]:
    """E1: Wie viele Sitze gehen bei „der Reihe nach“ bei Dauerandrang verloren?"""
    art = "success" if leer < 0.05 else "info"
    return art, (f"Bei Dauerandrang bleiben unter „der Reihe nach“ bei {sitze} Sitzen **{prozent(leer)} %** der Sitze leer: {z(personen)} Personen und {z(gruppen)} Gruppen je Fahrzeug. "
                 "Lücken füllen würde diese Sitze mit späteren Gruppen belegen.")


def verdikt_grenzen(sitze: int, g: X.Grenzen) -> tuple[str, str]:
    """E3: Bis wohin hält die Schlange, mit und ohne Einzelfahrer-Schlange?"""
    gewinn = 100.0 * (g.rho3 - g.rho1)
    if g.haupt_setzt:
        zusatz = "die Hauptschlange von R3 setzt die Grenze (sie ist „der Reihe nach“ ohne die Einzelfahrer der Schlange)"
    else:
        zusatz = "die Einzelfahrer-Schlange hebt die Grenze bis zur vollen Auslastung"
    return "info", (f"Bei {sitze} Sitzen hält R1 bis zur Last {z(g.rho1, 3)}, R3 bis {z(g.rho3, 3)}: die Einzelfahrer-Schlange hebt die Grenze um {z(gewinn, 2)} Prozentpunkte; {zusatz}. "
                    "Darüber wächst die Schlange mit der Laufzeit.")


def verdikt_fenster(d: int, anteil: float | None) -> tuple[str, str]:
    """Reicht ein kurzer Blick nach vorn? Anteil der Verbesserung von R1 zu R2, den das Fenster erreicht (ein Strom, eine Instanz)."""
    if anteil is None:
        return "info", "Hier verbessert Lückenfüllen die Wartezeit nicht gegenüber „der Reihe nach“: es gibt keinen Gewinn, den ein Fenster erreichen könnte."
    return "info", (f"Mit einem Blick auf die ersten {d} Gruppen erreicht das Personal {prozent(anteil, 0)} % der Verbesserung, die Lückenfüllen über die ganze Schlange gegenüber „der Reihe nach“ bringt "
                    "(alle Personen, stetig, dieser eine Strom).")


@dataclass(frozen=True)
class Spaeter:
    """Anteil der Gruppen (g >= 2), die unter R2 später abfahren als unter R1, bei gleichen Ankünften, Größen und Laufzeiten."""

    takt: float
    fest: float
    exp: float
    n_gruppen: int
    max_verspaetung: dict = field(default_factory=dict)


def verdikt_spaeter(sp: Spaeter, nur_gleiche_groesse: bool = False) -> tuple[str, str]:
    """E4: Schadet Lückenfüllen jemandem?"""
    if sp.takt > 0:
        return "error", "Im Fahrzeug darf unter R2 keine Gruppe später abfahren als unter R1: dieses Ergebnis widerspricht dem Satz und ist ein Fehler."
    if sp.fest <= 0 and sp.exp <= 0:
        return "info", ("Hier startet unter Lückenfüllen auch im asynchronen Modell keine Gruppe später: "
                        + ("alle Gruppen haben dieselbe Größe, dann ist Lückenfüllen dasselbe wie „der Reihe nach“." if nur_gleiche_groesse else "kein Fall mit späterem Start in diesem Strom."))
    return "warning", (f"Im Fahrzeug fährt unter R2 keine Gruppe später ab als unter R1 (**0,0 %** von {sp.n_gruppen} Gruppen). Im asynchronen Modell, in dem ein Auftrag seine Plätze über die Laufzeit hält, "
                       f"starten **{prozent(sp.fest)} %** der Gruppen später (feste Laufzeit) bzw. **{prozent(sp.exp)} %** (exponentielle Laufzeit).")


# ----------------------------------------------------------------------------------------------------------------------- Reiter 2: Grenzen über die Sitzzahl, Gegenprobe im Lauf
def grenzen_ueber_s(mix: str, sigma: float) -> list[dict]:
    """Exakte Grenzen und Anteil leerer Sitze bei Dauerandrang für S = S_MIN bis S_MAX bei der gewählten Mischung (auf g <= S gekürzt)."""
    zeilen = []
    for s in range(C.S_MIN, C.S_MAX + 1):
        p = SC.mischung(mix, s)
        gr = X.grenzen(s, p, sigma)
        voll = X.nf_gesaettigt(s, p)
        zeilen.append({"s": s, "rho1": gr.rho1, "rho3": gr.rho3, "leer": voll.leer_anteil})
    return zeilen


def gegenprobe_grenze(settings: Settings, abstand: float = 0.03, nsl: int = C.NSL) -> list[dict]:
    """Läufe knapp unter und knapp über der exakten Grenze: R1 bei rho1 -/+ abstand, R3 bei rho3 -/+ abstand (nur wenn rho3 + abstand höchstens 0,99 ist).

    Rückgabe je Lauf: Regel, Last, Erwartung aus der Grenze („wächst“ über der Grenze), Aussage der Wachstumsprobe des Laufs, Personen in den Schlangen (300 Blöcke).
    Erwarteter Zuwachs der Personen in den Schlangen je Takt über der Grenze: (Last minus Grenze) mal Sitze bei R1; bei R3 wächst nur die Hauptschlange, die Einzelfahrer-Schlange
    nicht mit, deshalb zusätzlich mal (1 minus Anteil der Personen, die die Einzelfahrer-Schlange wählen)."""
    p = SC.mischung(settings.mix, settings.s)
    gr = X.grenzen(settings.s, p, settings.sigma)
    aus = []
    for regel, grenze, haupt_anteil in (("R1", gr.rho1, 1.0), ("R3", gr.rho3, 1.0 - gr.anteil_einzel)):
        for vorzeichen in (-1, 1):
            last = grenze + vorzeichen * abstand
            if last > 0.99 or last < C.RHO_MIN - 0.2:
                continue
            ank = SC.strom_fuer(settings.s, settings.mix, last, settings.sigma, settings.seed, nsl, zweck=4)[1]
            _, q = A.simulate(regel, settings.s, ank)
            aus.append({"regel": regel, "last": last, "grenze": grenze, "erwartet_waechst": vorzeichen > 0, "lauf_waechst": bool(A.waechst(q, C.WARM, settings.s)), "zuwachs": A.zuwachs(q, C.WARM),
                        "erwartet_zuwachs": max(0.0, last - grenze) * settings.s * haupt_anteil,
                        "spur": spur_bloecke(q), "ende": float(q[-1])})
    return aus
