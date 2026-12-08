"""Gefrorene Messreihen: Zufallsinstanzen, Raster der vier Regeln, exakte Grenzen, Fenster D, asynchrones Gegenmodell.

Erzeugt von `tools/ezf_make_frozen.py` (`--check` rechnet nach und vergleicht innerhalb eines Bandes). Die App liest nur die JSON-Dateien unter `data/`.
Alle Zahlen sind Modellannahmen: erfundene Instanzen (S 6 bis 24, größte Gruppe 4 bis 8, Anteil der Alleinreisenden 0,10 bis 0,40, Anteil der Paare 0,25 bis 0,50,
sonst 1/g² mit zufälligem Faktor 0,5 bis 1,5, Anteil σ 0,5 oder 1). Die Prozentzahlen hängen an dieser Instanzverteilung: sie sind Häufigkeiten über gezogene
Instanzen, keine Wahrscheinlichkeiten und keine Häufigkeiten in echten Parks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import ezf_algorithm as A
import ezf_async as AS
import ezf_constants as C
import ezf_evaluation as E
import ezf_exakt as X
import ezf_scenario as SC
from ezf_zufall import Strom, strom_seed

HIER = Path(__file__).resolve().parent
DATEN = HIER / "data"
DATEI_RASTER = DATEN / "ezf_raster.json"
DATEI_GRENZEN = DATEN / "ezf_grenzen.json"
DATEI_FENSTER = DATEN / "ezf_fenster.json"
DATEI_ASYNC = DATEN / "ezf_async.json"
PAARE = (("R3", "R1"), ("R2", "R1"), ("R4", "R2"), ("R4", "R3"))
SITZE_WAHL = (6, 8, 10, 12, 16, 20, 24)
GMAX_WAHL = (4, 5, 6, 8)


# ----------------------------------------------------------------------------------------------------------------------- Zufallsinstanzen
def zufallsinstanz(seed: int) -> tuple[int, int, np.ndarray, float]:
    """Eine Zufallsinstanz aus festen 11 Zufallszahlen: (S, G, p, sigma)."""
    u = Strom(seed).uniform(11)
    s = SITZE_WAHL[int(u[0] * len(SITZE_WAHL))]
    g = min(s, GMAX_WAHL[int(u[1] * len(GMAX_WAHL))])
    p1 = 0.10 + 0.30 * u[2]
    p2 = 0.25 + 0.25 * u[3]
    rest = 1.0 - p1 - p2
    w = np.array([1.0 / (k * k) * (0.5 + u[4 + k - 3]) for k in range(3, g + 1)])
    w = w / w.sum() * rest
    p = np.array([p1, p2, *w])
    p = p / p.sum()
    sigma = 0.5 if u[10] < 0.5 else 1.0
    return s, g, p, sigma


def nr(x: float, stellen: int = 4):
    """Rundung für die JSON-Datei."""
    return None if x is None or x != x else round(float(x), stellen)


# ----------------------------------------------------------------------------------------------------------------------- Raster der vier Regeln
def raster_zelle(teil: int, idx: int, rho_idx: int) -> dict:
    """Eine Instanz bei einer Last: vier Regeln gepaart (gleiche Ankünfte), Mittel je Klasse und Zähleinheit, gepaarte Vergleiche, exakte Grenzen."""
    s, g, p, sigma = zufallsinstanz(strom_seed(C.SEED_RASTER[teil - 1], idx))
    rho = C.LASTEN_RASTER[rho_idx]
    eg = SC.mittlere_gruppe(p)
    gr = X.grenzen(s, p, sigma)
    lam = SC.gruppenrate(p, s, rho)
    ank = SC.gen_strom(p, lam, sigma, strom_seed(C.SEED_RASTER[teil - 1], idx, 100 + rho_idx), C.NSL)
    b, stabil = {}, {}
    for regel in C.REGELN:
        dep, q = A.simulate(regel, s, ank)
        b[regel] = A.pakete(ank, dep, C.WARM, C.TAIL)
        stabil[regel] = not A.waechst(q, C.WARM, s)
    w = {r: {e: [nr(A.mittel_je_paket(b[r], e)[k].mean()) for k in C.KLASSEN] for e in C.EINHEITEN} for r in C.REGELN}
    vgl = {}
    for a_, b_ in PAARE:
        vgl[f"{a_}/{b_}"] = {e: [[nr(100 * v.verhaeltnis, 2), v.flag] for v in (E.vergleich(b[a_], b[b_], e, k) for k in C.KLASSEN)] for e in C.EINHEITEN}
    return {"teil": teil, "idx": idx, "S": s, "G": g, "sigma": sigma, "eg": nr(eg, 5), "rho": rho, "rho1": nr(gr.rho1, 5), "rho3": nr(gr.rho3, 5),
            "leer": nr(X.nf_gesaettigt(s, p).leer_anteil, 5), "unter": bool(E.unter_den_grenzen(rho, gr)), "stabil": stabil, "w": w, "vgl": vgl}


def raster_teil(teil: int, n: int = C.N_RASTER_TEIL, ab: int = 0) -> list[dict]:
    return [raster_zelle(teil, idx, r) for idx in range(ab, ab + n) for r in range(len(C.LASTEN_RASTER))]


# ----------------------------------------------------------------------------------------------------------------------- exakte Grenzen, Dauerandrang
def ff_gesaettigt(sitze: int, p, seed: int, nautos: int) -> float:
    """First Fit über die ganze (lange) Schlange bei Dauerandrang: mittlere Personen je Fahrzeug (Simulation; die Schlange wird auf 4 S + 10 Gruppen aufgefüllt)."""
    st = Strom(seed)
    pool = st.gruppengroessen(p, nautos * (sitze + 2) + 100).tolist()
    pos = 0
    schlange: list[int] = []
    benutzt = 0
    for _ in range(nautos):
        while len(schlange) < 4 * sitze + 10:
            schlange.append(pool[pos])
            pos += 1
        rest = sitze
        bleibt: list[int] = []
        for j, g in enumerate(schlange):
            if g <= rest:
                rest -= g
                if rest == 0:
                    bleibt.extend(schlange[j + 1:])
                    break
            else:
                bleibt.append(g)
        schlange = bleibt
        benutzt += sitze - rest
    return benutzt / nautos


def grenzen_messung(n: int = C.N_GRENZEN, n_ff: int = C.N_FF, nautos: int = 8000) -> dict:
    zeilen = []
    for k in range(n):
        s, g, p, sigma = zufallsinstanz(strom_seed(C.SEED_GRENZEN, k))
        gr = X.grenzen(s, p, sigma)
        zeilen.append([s, sigma, nr(gr.rho1, 5), nr(gr.rho3, 5), int(gr.haupt_setzt)])
    ff = []
    for k in range(n_ff):
        s, g, p, sigma = zufallsinstanz(strom_seed(C.SEED_FF, k))
        ff.append(nr(s - ff_gesaettigt(s, p, strom_seed(C.SEED_FF, k, 1), nautos), 5))
    return {"seed": C.SEED_GRENZEN, "n": n, "spalten": ["S", "sigma", "rho1", "rho3", "haupt_setzt"], "zeilen": zeilen, "seed_ff": C.SEED_FF, "ff_leer": ff, "ff_nautos": nautos}


# ----------------------------------------------------------------------------------------------------------------------- Fenster D
def fenster_messung(n: int = C.N_FENSTER, nsl: int = C.NSL) -> dict:
    """Last 75 und 90 %: n Instanzen unter beiden Grenzen. Auswahl des kleinsten D mit mindestens 95 % des Gewinns auf Strom A, Bewertung auf Strom B."""
    ergebnis = {"seed": C.SEED_FENSTER, "n": n, "lasten": {}}
    for ri, rho in enumerate((0.75, 0.90)):
        zeilen, versuche = [], 0
        while len(zeilen) < n and versuche < 400:
            versuche += 1
            s, g, p, sigma = zufallsinstanz(strom_seed(C.SEED_FENSTER, ri, versuche))
            gr = X.grenzen(s, p, sigma)
            if rho > C.GRENZE_ABSTAND * min(gr.rho1, gr.rho3):
                continue
            lam = SC.gruppenrate(p, s, rho)
            ank_a = SC.gen_strom(p, lam, sigma, strom_seed(C.SEED_FENSTER, ri, versuche, 1), nsl)
            ank_b = SC.gen_strom(p, lam, sigma, strom_seed(C.SEED_FENSTER, ri, versuche, 2), nsl)

            def mw(ank, dep):
                return float(A.mittel_je_paket(A.pakete(ank, dep, C.WARM, C.TAIL), "kont")["a"].mean())

            wa = {d: mw(ank_a, A.simulate_fenster(s, ank_a, d)) for d in C.FENSTER_D}
            wb = {d: mw(ank_b, A.simulate_fenster(s, ank_b, d)) for d in C.FENSTER_D}
            gewinn_a = wa[1] - wa[None]
            wahl = 99
            for d in C.FENSTER_D:
                if gewinn_a <= 0 or (wa[1] - wa[d]) >= 0.95 * gewinn_a:
                    wahl = 99 if d is None else d
                    break
            gewinn_b = wb[1] - wb[None]
            zeile = {"S": s, "wahl": wahl}
            for d in C.FENSTER_D:
                zeile[f"d{d if d is not None else 'inf'}"] = nr((wb[1] - wb[d]) / gewinn_b, 4) if gewinn_b > 1e-9 else None
            for regel in ("R3", "R4"):
                dep, _ = A.simulate(regel, s, ank_b)
                zeile[regel] = nr((wb[1] - mw(ank_b, dep)) / gewinn_b, 4) if gewinn_b > 1e-9 else None
            zeilen.append(zeile)
        ergebnis["lasten"][str(rho)] = {"versuche": versuche, "zeilen": zeilen}
    return ergebnis


# ----------------------------------------------------------------------------------------------------------------------- asynchrones Gegenmodell
def async_messung(n_pfad: int = C.N_ASYNC_PFAD, n_sat: int = C.N_ASYNC_SAT, nsl: int = C.NSL, nautos: int = 15000) -> dict:
    pfad = []
    for k in range(n_pfad):
        s, g, p, sigma = zufallsinstanz(strom_seed(C.SEED_ASYNC_PFAD, k))
        lam = SC.gruppenrate(p, s, 0.75)
        sp, frueher = AS.spaeter_anteile(s, p, lam, strom_seed(C.SEED_ASYNC_PFAD, k, 1), nsl, C.WARM, C.TAIL)
        pfad.append({"S": s, "n": sp.n_gruppen, "spaet": {"takt": nr(sp.takt, 5), "fest": nr(sp.fest, 5), "exp": nr(sp.exp, 5)},
                     "frueh": {k_: nr(v, 5) for k_, v in frueher.items()}, "max": {k_: nr(v, 3) for k_, v in sp.max_verspaetung.items()}})
    sat = []
    for k in range(n_sat):
        s, g, p, sigma = zufallsinstanz(strom_seed(C.SEED_ASYNC_SAT, k))
        exakt = X.nf_gesaettigt(s, p).personen / s
        fest = AS.async_gesaettigt(s, p, "fest", strom_seed(C.SEED_ASYNC_SAT, k, 1), nautos)
        exp = AS.async_gesaettigt(s, p, "exp", strom_seed(C.SEED_ASYNC_SAT, k, 2), nautos)
        sat.append({"S": s, "takt": nr(exakt, 5), "fest": nr(fest, 5), "exp": nr(exp, 5)})
    return {"seed_pfad": C.SEED_ASYNC_PFAD, "seed_sat": C.SEED_ASYNC_SAT, "nsl": nsl, "nautos": nautos, "pfad": pfad, "sat": sat}


# ----------------------------------------------------------------------------------------------------------------------- Ein-/Ausgabe
def schreiben(pfad: Path, daten: dict) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    pfad.write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def laden(pfad: Path) -> dict:
    return json.loads(pfad.read_text(encoding="utf-8"))


def laden_raster() -> list[dict]:
    return laden(DATEI_RASTER)["zeilen"]


# ----------------------------------------------------------------------------------------------------------------------- Auswertung der gefrorenen Daten
def quantile(werte, qs=(10, 50, 90)) -> list[float]:
    x = np.asarray([v for v in werte if v is not None and v == v], dtype=float)
    return [float(np.percentile(x, q)) for q in qs] if len(x) else [float("nan")] * len(qs)


def raster_je_last(zeilen: list[dict]) -> dict[float, list[dict]]:
    return {rho: [r for r in zeilen if r["rho"] == rho] for rho in C.LASTEN_RASTER}


def instanzen_leer(zeilen: list[dict]) -> list[dict]:
    """Je Instanz eine Zeile (Last 0,60 genügt): S und der Anteil leerer Sitze bei Dauerandrang."""
    return [r for r in zeilen if r["rho"] == C.LASTEN_RASTER[0]]


def vergleich_je_last(zeilen: list[dict], paar: str, einheit: str, klasse: str, nur_unter: bool = True) -> dict:
    """Verhältnis a/b in Prozent (10/50/90 %) und Zahl der Instanzen mit a länger bzw. b länger, je Last (nur Instanzen unter den Grenzen)."""
    ki = C.KLASSEN.index(klasse)
    aus = {}
    for rho, rs in raster_je_last(zeilen).items():
        sel = [r for r in rs if r["unter"] or not nur_unter]
        verh, a_lang, b_lang, n = [], 0, 0, 0
        for r in sel:
            v, flag = r["vgl"][paar][einheit][ki]
            if v is None:
                continue
            n += 1
            verh.append(v)
            a_lang += flag > 0
            b_lang += flag < 0
        aus[rho] = {"n": n, "n_alle": len(rs), "q": quantile(verh), "a_laenger": int(a_lang), "b_laenger": int(b_lang)}
    return aus


def abs_differenz(zeilen: list[dict], a: str, b: str, einheit: str, klasse: str, rho: float, sigma: float | None = None) -> list[float]:
    """Absolute Differenz der mittleren Wartezeit a minus b (in der Zähleinheit) über die Instanzen unter den Grenzen bei der Last rho."""
    ki = C.KLASSEN.index(klasse)
    return [r["w"][a][einheit][ki] - r["w"][b][einheit][ki] for r in zeilen if r["rho"] == rho and r["unter"] and (sigma is None or r["sigma"] == sigma)]


# ----------------------------------------------------------------------------------------------------------------------- Pfadvergleich (gleiche Ankünfte)
DATEI_PFAD = DATEN / "ezf_pfad.json"
PFAD_PAARE = (("R2", "R1"), ("R3", "R1"), ("R4", "R2"))


def pfad_messung(n: int = C.N_PFAD, nsl: int = 20000) -> dict:
    """Last 75 %: je Paar (zweite Regel gegen die erste) der Anteil der Gruppen (g >= 2) und der Alleinreisenden, die unter der zweiten SPÄTER bzw. FRÜHER abfahren
    als unter der ersten, bei gleichen Ankünften. Nur Ankünfte im Fenster, die in beiden Läufen abgefahren sind."""
    zeilen = []
    for k in range(n):
        s, g, p, sigma = zufallsinstanz(strom_seed(C.SEED_PFAD, k))
        lam = SC.gruppenrate(p, s, 0.75)
        ank = SC.gen_strom(p, lam, sigma, strom_seed(C.SEED_PFAD, k, 1), nsl)
        dep = {r: A.simulate(r, s, ank)[0] for r in C.REGELN}
        zeile = {"S": s, "sigma": sigma}
        for a_, b_ in PFAD_PAARE:
            ok = (ank.slot >= C.WARM) & (ank.slot < nsl - C.TAIL) & (dep[a_] >= 0) & (dep[b_] >= 0)
            erg = {}
            for name, m in (("g", ok & (ank.size >= 2)), ("s", ok & (ank.size == 1))):
                d = dep[a_][m] - dep[b_][m]
                erg[name] = [nr(float((d > 0).mean()), 5), nr(float((d < 0).mean()), 5), int(m.sum())]
            zeile[f"{a_}/{b_}"] = erg
        zeilen.append(zeile)
    return {"seed": C.SEED_PFAD, "n": n, "nsl": nsl, "lastnominal": 0.75, "zeilen": zeilen}


# ----------------------------------------------------------------------------------------------------------------------- Kennzahlen aus den gefrorenen Dateien
class Kennzahlen:
    """Alle Zahlen, die Texte der App und der README aus den gefrorenen Messreihen zitieren. Eine Quelle für beide: `tests/test_claims.py` prüft die README gegen diese Klasse."""

    def __init__(self):
        self.raster = laden_raster()
        self.g = laden(DATEI_GRENZEN)
        self.f = laden(DATEI_FENSTER)
        self.a = laden(DATEI_ASYNC)
        self.p = laden(DATEI_PFAD)
        self.je_last = raster_je_last(self.raster)

    # --- Raster
    @property
    def n_inst(self) -> int:
        return len(instanzen_leer(self.raster))

    def leer_q(self) -> list[float]:
        """Anteil leerer Sitze bei Dauerandrang (Prozent), 10/50/90 % über die Raster-Instanzen."""
        return quantile([100 * r["leer"] for r in instanzen_leer(self.raster)])

    def unter(self, rho: float) -> int:
        return sum(r["unter"] for r in self.je_last[rho])

    def theoretisch_instabil(self, rho: float) -> tuple[int, int]:
        rs = self.je_last[rho]
        return sum(1 for r in rs if rho >= r["rho1"]), sum(1 for r in rs if rho >= r["rho3"])

    def lauf_erkennt(self, rho: float) -> tuple[int, int]:
        """Instanzen mit Last über der exakten Grenze (R1, R3), in denen die Wachstumsprobe des Laufs anschlägt (nicht: Anschläge über alle Instanzen)."""
        rs = self.je_last[rho]
        return sum(1 for r in rs if rho >= r["rho1"] and not r["stabil"]["R1"]), sum(1 for r in rs if rho >= r["rho3"] and not r["stabil"]["R3"])

    def r1_ueber_grenze(self) -> dict:
        """Last 90 %, Instanzen mit R1 über seiner exakten Grenze: Alleinreisende R3 gegen R1 (stetig): Zahl der Instanzen mit R3 kürzer und Median des Verhältnisses (Prozent)."""
        rs = [r for r in self.je_last[0.9] if r["rho"] >= r["rho1"]]
        v = [r["vgl"]["R3/R1"]["kont"][0] for r in rs]
        return {"n": len(rs), "kuerzer": sum(1 for x in v if x[1] < 0), "median": float(np.median([x[0] for x in v]))}

    def vgl(self, paar: str, einheit: str, klasse: str) -> dict:
        return vergleich_je_last(self.raster, paar, einheit, klasse)

    def abs_median(self, a: str, b: str, einheit: str, klasse: str, rho: float, sigma: float | None = None) -> tuple[float, int]:
        d = abs_differenz(self.raster, a, b, einheit, klasse, rho, sigma)
        return (float(np.median(d)) if d else float("nan")), len(d)

    # --- Grenzen
    def grenzen(self) -> dict:
        z = self.g["zeilen"]
        r1 = np.array([x[2] for x in z])
        r3 = np.array([x[3] for x in z])
        gew = 100 * (r3 - r1)
        return {"n": len(z), "r1_q": quantile(r1), "r3_q": quantile(r3), "r3_hoeher": int((r3 > r1 + 1e-9).sum()), "haupt": int(sum(x[4] for x in z)),
                "gewinn_median": float(np.median(gew[r3 > r1 + 1e-9])), "gewinn_max": float(gew.max()), "gewinn_min": float(gew.min())}

    def ff(self) -> dict:
        ff = np.array(self.g["ff_leer"])
        return {"n": len(ff), "max": float(ff.max()), "mittel": float(ff.mean()), "ueber_001": int((ff > 0.01).sum())}

    # --- Fenster
    def fenster(self, rho: float) -> dict:
        d = self.f["lasten"][str(rho)]
        namen = {1: "d1", 2: "d2", 3: "d3", 5: "d5", 8: "d8", None: "dinf"}
        q = {dd: quantile([r[k] for r in d["zeilen"]]) for dd, k in namen.items()}
        q["R3"] = quantile([r["R3"] for r in d["zeilen"]])
        q["R4"] = quantile([r["R4"] for r in d["zeilen"]])
        wahl = {}
        for r in d["zeilen"]:
            wahl[r["wahl"]] = wahl.get(r["wahl"], 0) + 1
        return {"n": len(d["zeilen"]), "versuche": d["versuche"], "q": q, "wahl": wahl}

    # --- Pfadvergleich bei gleichen Ankünften
    def pfad(self, paar: str, klasse: str) -> dict:
        zs = self.p["zeilen"]
        spaet = [z[paar][klasse][0] for z in zs]
        frueh = [z[paar][klasse][1] for z in zs]
        return {"n": len(zs), "spaet_mittel": float(np.mean(spaet)), "spaet_max": float(max(spaet)), "inst_spaet": int(sum(1 for x in spaet if x > 0)), "frueh_mittel": float(np.mean(frueh))}

    # --- asynchrones Gegenmodell
    def async_pfad(self) -> dict:
        zs = self.a["pfad"]
        aus = {"n": len(zs)}
        for m in ("takt", "fest", "exp"):
            sp = [z["spaet"][m] for z in zs]
            aus[m] = {"mittel": float(np.mean(sp)), "max": float(max(sp)), "inst": int(sum(1 for x in sp if x > 0)), "max_verspaetung": float(max(z["max"][m] for z in zs))}
        return aus

    def async_sat(self) -> dict:
        zs = self.a["sat"]
        d_fest = [100 * (z["fest"] - z["takt"]) for z in zs]
        d_exp = [100 * (z["exp"] - z["takt"]) for z in zs]
        return {"n": len(zs), "fest": (min(d_fest), float(np.median(d_fest)), max(d_fest)), "exp": (min(d_exp), float(np.median(d_exp)), max(d_exp))}
