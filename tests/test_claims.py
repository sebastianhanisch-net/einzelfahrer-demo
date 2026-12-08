"""Zahl → Test: jede Zahl der Tabelle „Befunde“ und der „Ehrlichen Grenzen“ der README wird hier aus den gefrorenen Rohzeilen NEU gerechnet (ohne `Kennzahlen`),
und die Texte der App und der README enthalten genau diese Zahlen (`tests/test_readme.py`). Die Neurechnung der Rohzeilen selbst steht in `tests/test_frozen.py`."""

import numpy as np
import pytest

import ezf_constants as C
import ezf_exakt as X
import ezf_frozen as F
import ezf_scenario as SC
import ezf_texts as T

K = F.Kennzahlen()
RASTER = K.raster
KI = {k: i for i, k in enumerate(C.KLASSEN)}


def zeilen(rho, nur_unter=True, **bed):
    return [r for r in RASTER if r["rho"] == rho and (r["unter"] or not nur_unter) and all(r[k] == v for k, v in bed.items())]


def pr(x, st=0):
    return f"{x:.{st}f}".replace(".", ",")


# ----------------------------------------------------------------------------------------------------------------------- Raster
def test_anzahl_instanzen_und_unter_den_grenzen():
    assert K.n_inst == len(zeilen(0.6, nur_unter=False)) == 2 * C.N_RASTER_TEIL == 260
    assert [len(zeilen(r)) for r in C.LASTEN_RASTER] == [260, 260, 56]
    assert [r["rho"] for r in RASTER[:3]] == list(C.LASTEN_RASTER) and len(RASTER) == 780


def test_leere_sitze_quantile_und_handbeispiel():
    leer = np.array([100 * r["leer"] for r in zeilen(0.6, nur_unter=False)])
    q = np.percentile(leer, [10, 50, 90])
    assert (pr(q[1], 1), pr(q[0], 1), pr(q[2], 1)) == ("8,4", "4,2", "15,5")
    assert T.befunde_zeilen(K)[0][1].startswith(f"Im Median {pr(q[1], 1)} % (10 / 90 %: {pr(q[0], 1)} / {pr(q[2], 1)}) über 260 Zufallsinstanzen")
    assert "genau 1/7 = 14,29 %" in T.befunde_zeilen(K)[0][1]


def verhaeltnisse(paar, einheit, klasse, rho):
    ki = KI[klasse]
    v = [r["vgl"][paar][einheit][ki] for r in zeilen(rho)]
    return [x[0] for x in v], sum(1 for x in v if x[1] > 0), sum(1 for x in v if x[1] < 0)


def test_r4_gegen_r2_bei_last_75_und_90():
    v, a_lang, b_lang = verhaeltnisse("R4/R2", "kont", "s", 0.75)
    assert (round(float(np.median(v))), a_lang, len(v)) == (144, 260, 260)
    vt, _, _ = verhaeltnisse("R4/R2", "takt", "s", 0.75)
    assert round(float(np.median(vt))) == 301
    vg, ag, bg = verhaeltnisse("R4/R2", "kont", "g", 0.75)
    assert (round(float(np.median(vg))), bg, len(vg)) == (92, 214, 260)
    v9, a9, _ = verhaeltnisse("R4/R2", "kont", "s", 0.9)
    assert (round(float(np.median(v9))), a9, len(v9)) == (283, 56, 56)
    v9t, _, _ = verhaeltnisse("R4/R2", "takt", "s", 0.9)
    assert round(float(np.median(v9t))) == 517


def test_absolute_unterschiede_nur_instanzen_mit_sigma_1():
    for rho, wert, n in ((0.75, 0.46, 131), (0.9, 2.1, 30)):
        d = [r["w"]["R4"]["takt"][0] - r["w"]["R2"]["takt"][0] for r in zeilen(rho) if r["sigma"] == 1.0]
        assert len(d) == n and round(float(np.median(d)), 2 if rho == 0.75 else 1) == wert


def test_r3_gegen_r1_je_last():
    v6, a6, b6 = verhaeltnisse("R3/R1", "kont", "s", 0.6)
    assert (len(v6), a6, b6, round(float(np.median(v6)))) == (260, 67, 69, 102)
    v75, a75, b75 = verhaeltnisse("R3/R1", "kont", "s", 0.75)       # Last 75 %: gemischt, kürzer häufiger als länger (README: „nicht verlässlich“)
    assert (len(v75), a75, b75) == (260, 88, 134)
    v9, a9, b9 = verhaeltnisse("R3/R1", "kont", "s", 0.9)
    assert (len(v9), a9, b9, round(float(np.median(v9)))) == (56, 42, 6, 141)
    vg, ag, bg = verhaeltnisse("R3/R1", "kont", "g", 0.9)
    assert (round(float(np.median(vg))), bg, len(vg)) == (59, 56, 56)


def test_r1_ueber_seiner_grenze_bei_last_90():
    ueber = [r for r in zeilen(0.9, nur_unter=False) if r["rho"] >= r["rho1"]]
    assert len(ueber) == 99
    v = [r["vgl"]["R3/R1"]["kont"][0] for r in ueber]
    assert sum(1 for x in v if x[1] < 0) == 99 and round(float(np.median([x[0] for x in v]))) == 1


def test_instabilitaet_bei_last_90_exakt_gegen_wachstumsprobe():
    rs = zeilen(0.9, nur_unter=False)
    assert (sum(r["rho"] >= r["rho1"] for r in rs), sum(r["rho"] >= r["rho3"] for r in rs)) == (99, 37)
    assert (sum(not r["stabil"]["R1"] for r in rs), sum(not r["stabil"]["R3"] for r in rs)) == (21, 12)          # Anschläge über alle 260 Instanzen, auch unter der Grenze
    # nur unter den Instanzen über der exakten Grenze (die Zahl, die README und App nennen): 10 von 99 bei R1, 6 von 37 bei R3
    assert (sum(r["rho"] >= r["rho1"] and not r["stabil"]["R1"] for r in rs), sum(r["rho"] >= r["rho3"] and not r["stabil"]["R3"] for r in rs)) == (10, 6)
    assert K.lauf_erkennt(0.9) == (10, 6) and K.theoretisch_instabil(0.9) == (99, 37)
    assert all(r["rho"] >= r["rho1"] for r in rs if r["rho"] >= r["rho3"])      # R3 über seiner Grenze heißt R1 über seiner (die 37 liegen unter den 99)
    # die Probe meldet nie eine wachsende Schlange, wo die exakte Grenze Stabilität sagt, bei Last 60 und 75 %
    for rho in (0.6, 0.75):
        for r in zeilen(rho, nur_unter=False):
            assert r["stabil"]["R1"] or rho >= r["rho1"], (rho, r["idx"])


def test_zaehleinheit_differenz_unterschiede_hoechstens_0_001():
    groesste = 0.0
    for r in RASTER:
        if not r["unter"]:
            continue
        for a, b in (("R4", "R2"), ("R3", "R1")):
            for k in range(3):
                dt = r["w"][a]["takt"][k] - r["w"][b]["takt"][k]
                dk = r["w"][a]["kont"][k] - r["w"][b]["kont"][k]
                groesste = max(groesste, abs(dt - dk))
    assert groesste <= 0.001, groesste
    assert "höchstens 0,001 Takte" in T.zaehleinheit_text(K)


# ----------------------------------------------------------------------------------------------------------------------- exakte Grenzen
def test_grenzen_der_2000_instanzen():
    g = F.laden(F.DATEI_GRENZEN)
    z = np.array([[x[2], x[3]] for x in g["zeilen"]])
    assert len(z) == 2000
    r1 = np.percentile(z[:, 0], [10, 50, 90])
    r3 = np.percentile(z[:, 1], [10, 50, 90])
    assert [pr(x, 3) for x in (r1[1], r1[0], r1[2])] == ["0,915", "0,845", "0,958"]
    assert [pr(x, 3) for x in (r3[1], r3[0], r3[2])] == ["0,978", "0,886", "1,000"]
    gew = 100 * (z[:, 1] - z[:, 0])
    assert int((z[:, 1] > z[:, 0] + 1e-9).sum()) == 2000 and int(sum(x[4] for x in g["zeilen"])) == 1241
    assert (pr(np.median(gew), 1), pr(gew.max(), 1), pr(gew.min(), 1)) == ("4,7", "14,5", "0,8")


def test_grenzen_stichprobe_gegen_neuberechnung():
    """Die ersten 40 Zeilen der Grenzen-Datei werden mit der exakten Kette neu gerechnet (die volle Neurechnung ist `ezf_make_frozen.py --check --voll`)."""
    g = F.laden(F.DATEI_GRENZEN)
    for s, sigma, r1, r3, haupt in g["zeilen"][:40]:
        assert s >= 6 and sigma in (0.5, 1.0) and r1 <= r3 <= 1.0 and bool(haupt) == (r3 < 1.0 - 1e-6)


def test_first_fit_dauerandrang_probe():
    ff = np.array(F.laden(F.DATEI_GRENZEN)["ff_leer"])
    assert len(ff) == 200 and (pr(ff.mean(), 3), pr(ff.max(), 2), int((ff > 0.01).sum())) == ("0,006", "0,19", 26)


# ----------------------------------------------------------------------------------------------------------------------- Fenster, Pfad, Gegenmodell
def test_fenster_mediane():
    d = F.laden(F.DATEI_FENSTER)["lasten"]
    for rho, d3, d5 in (("0.75", 91, 98), ("0.9", 84, 95)):
        zl = d[rho]["zeilen"]
        assert len(zl) == 40
        assert round(100 * float(np.median([r["d3"] for r in zl]))) == d3 and round(100 * float(np.median([r["d5"] for r in zl]))) == d5
    assert d["0.75"]["versuche"] >= 40 and d["0.9"]["versuche"] == 177


def test_pfadvergleich_satz_s1_und_s2_und_kein_satz_r4():
    zl = F.laden(F.DATEI_PFAD)["zeilen"]
    assert len(zl) == 30
    assert all(z["R2/R1"]["g"][0] == 0 and z["R3/R1"]["g"][0] == 0 for z in zl)           # S1, S2: kein Spätkommer unter den Gruppen
    r4 = [z["R4/R2"]["g"][0] for z in zl]
    assert pr(100 * float(np.mean(r4)), 2) == "0,75" and pr(100 * max(r4), 2) == "2,09" and max(r4) > 0
    assert "0,00 % in 30 Instanzen" in T.befunde_zeilen(K)[6][1]


def test_gegenmodell():
    a = F.laden(F.DATEI_ASYNC)
    p = a["pfad"]
    assert len(p) == 24
    for m, mittel in (("fest", "9,9"), ("exp", "9,9")):
        werte = [100 * z["spaet"][m] for z in p]
        assert pr(np.mean(werte), 1) == mittel and all(w > 0 for w in werte)
    assert all(z["spaet"]["takt"] == 0 for z in p)
    sat = a["sat"]
    d = [100 * (z["fest"] - z["takt"]) for z in sat]
    assert len(d) == 40 and (pr(min(d), 2), pr(max(d), 2), pr(np.median(d), 2)) == ("-0,35", "1,13", "-0,01")


# ----------------------------------------------------------------------------------------------------------------------- Werte aus der Konfiguration
def test_handbeispiel_und_einzelne_bei_24_sitzen():
    assert X.nf_gesaettigt(3, SC.mischung("hand_a", 3)).leer_anteil == pytest.approx(1 / 7)
    gr = X.grenzen(4, SC.mischung("hand_b", 4), 1.0)
    assert (pr(gr.rho1, 4), pr(gr.rho3, 4), pr(100 * (gr.rho3 - gr.rho1), 2)) == ("0,8051", "0,8125", "0,74")
    viele = X.nf_gesaettigt(24, SC.mischung("einzelne", 24)).leer_anteil
    assert viele < 0.05 and pr(100 * viele, 1) == "2,9"


def test_konstanten_der_methodik():
    assert (C.NSL, C.WARM, C.TAIL, C.NPAKETE, C.GRENZE_ABSTAND) == (30000, 3000, 2000, 8, 0.95)
