"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede genannte Zahl steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Seeds."""

import numpy as np
import pytest

import ezf_algorithm as A
import ezf_evaluation as E
import ezf_exakt as X
import ezf_scenario as SC


def vgl(ma, mb, flag=0):
    return E.Vergleich(ma, mb, ma - mb, 0.01, ma / mb if mb > 1e-9 else float("nan"), flag)


GR = X.Grenzen(0.875, 0.988, True, 0.3)


# ----------------------------------------------------------------------------------------------------------------------- Zahlenformat
def test_zahlenformat_mit_dezimalkomma():
    assert E.z(1.2345) == "1,23" and E.z(1.2345, 3) == "1,234" or E.z(1.2345, 3) == "1,235"
    assert E.prozent(0.125) == "12,5" and E.prozent(0.0, 2) == "0,00" and E.prozent(1 / 7, 2) == "14,29"
    assert E.einheit_wort("takt") == "Takten" and "stetig" in E.einheit_wort("kont")


# ----------------------------------------------------------------------------------------------------------------------- R4 gegen R2, R3 gegen R1
def test_r4_gegen_r2_ausserhalb_der_grenzen_ist_eine_warnung_ohne_vergleich():
    art, text = E.verdikt_r4_gegen_r2(False, 0.9, GR, "takt", vgl(1.0, 0.5), vgl(0.4, 0.5))
    assert art == "warning" and "Last 90 %" in text and "0,875" in text and "0,988" in text and "1,00" not in text


def test_r4_gegen_r2_nennt_beide_klassen_und_die_flags():
    art, text = E.verdikt_r4_gegen_r2(True, 0.75, GR, "kont", vgl(0.97, 0.31, +1), vgl(0.50, 0.70, -1))
    assert art == "info"
    assert "0,97 statt 0,31" in text and "Unterschied 0,66" in text and "R4 länger" in text
    assert "0,50 statt 0,70" in text and "Unterschied -0,20" in text and "R2 länger" in text
    assert "Zeiteinheiten (stetig)" in text and "3 Standardfehler" in text and "5 %" in text
    assert "kein klarer Unterschied" in E.verdikt_r4_gegen_r2(True, 0.75, GR, "takt", vgl(1.0, 1.0), vgl(1.0, 1.0))[1]


def test_r3_gegen_r1_alle_zweige():
    f = E.verdikt_r3_gegen_r1
    assert f(False, 0.95, GR, "takt", vgl(1, 1), vgl(1, 1))[0] == "warning"
    t = f(True, 0.75, GR, "takt", vgl(1.5, 1.0, +1), vgl(0.5, 1.0, -1))[1]
    assert "unter R3 länger als unter R1 (1,50 gegen 1,00 Takten)" in t and "Personen in Gruppen warten unter R3 kürzer (0,50 gegen 1,00)" in t
    t = f(True, 0.75, GR, "takt", vgl(0.5, 1.0, -1), vgl(1.5, 1.0, +1))[1]
    assert "kürzer als unter R1 (0,50 gegen 1,00" in t and "unter R3 länger (1,50 gegen 1,00)" in t
    t = f(True, 0.75, GR, "takt", vgl(1.0, 1.0), vgl(1.0, 1.0))[1]
    assert t.count("kein klarer Unterschied") == 2


# ----------------------------------------------------------------------------------------------------------------------- leere Sitze, Grenzen
def test_leere_sitze_schwelle_bei_fuenf_prozent():
    assert E.verdikt_leere_sitze(8, 0.0499, 7.6, 3.0)[0] == "success"
    assert E.verdikt_leere_sitze(8, 0.05, 7.6, 3.0)[0] == "info"
    art, text = E.verdikt_leere_sitze(3, 1 / 7, 18 / 7, 12 / 7)
    assert "bei 3 Sitzen **14,3 %**" in text and "2,57 Personen und 1,71 Gruppen" in text


def test_grenzen_text_nennt_gewinn_und_ursache():
    art, text = E.verdikt_grenzen(8, X.Grenzen(0.875, 0.988, True, 0.3))
    assert "hält R1 bis zur Last 0,875" in text and "R3 bis 0,988" in text and "11,30 Prozentpunkte" in text and "Hauptschlange von R3 setzt" in text
    text = E.verdikt_grenzen(8, X.Grenzen(0.9, 1.0, False, 0.3))[1]
    assert "bis zur vollen Auslastung" in text and "10,00 Prozentpunkte" in text


# ----------------------------------------------------------------------------------------------------------------------- Fenster, später
def test_fenster_verdikt():
    art, text = E.verdikt_fenster(3, 0.934)
    assert art == "info" and "ersten 3 Gruppen" in text and "93 %" in text
    assert "keinen Gewinn" in E.verdikt_fenster(3, None)[1]


def test_spaeter_verdikt_zweige():
    f = E.verdikt_spaeter
    assert f(E.Spaeter(0.01, 0.0, 0.0, 100))[0] == "error"                             # im Fahrzeug darf es nie vorkommen
    art, text = f(E.Spaeter(0.0, 0.0, 0.0, 100), nur_gleiche_groesse=True)
    assert art == "info" and "dieselbe Größe" in text
    assert "kein Fall" in f(E.Spaeter(0.0, 0.0, 0.0, 100))[1]
    art, text = f(E.Spaeter(0.0, 0.129, 0.076, 5639))
    assert art == "warning" and "**0,0 %** von 5639" in text and "**12,9 %**" in text and "**7,6 %**" in text
    assert f(E.Spaeter(0.0, 0.0, 0.01, 10))[0] == "warning"                            # schon eines der beiden Gegenmodelle genügt


# ----------------------------------------------------------------------------------------------------------------------- Vergleiche
def test_vergleich_flag_schwellen():
    """Länger heißt: mehr als 3 Standardfehler der gepaarten Differenz UND mehr als 5 %."""
    nb = 8
    def pakete(wert_s, rauschen):
        b = np.zeros((nb, 6))
        b[:, 0] = 100.0
        b[:, 1] = 100.0 * (wert_s + rauschen)
        b[:, 2] = b[:, 1]
        b[:, 3] = 1.0
        return b
    rausch = np.array([0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01])
    gleich = pakete(1.0, -rausch)
    v = E.vergleich(pakete(1.10, rausch), gleich, "takt", "s")
    assert v.flag == 1 and v.verhaeltnis == pytest.approx(1.10) and v.diff == pytest.approx(0.10)
    assert E.vergleich(gleich, pakete(1.10, rausch), "takt", "s").flag == -1
    assert E.vergleich(pakete(1.04, rausch), gleich, "takt", "s").flag == 0              # unter 5 %, obwohl weit über drei Standardfehler
    rausch2 = np.array([0.3, -0.3, 0.3, -0.3, 0.3, -0.3, 0.3, -0.3])
    assert E.vergleich(pakete(1.10, rausch2), pakete(1.0, -rausch2), "takt", "s").flag == 0   # Differenz im Rauschen
    assert E.vergleich(pakete(1.10, rausch), pakete(1.10, rausch), "takt", "s").flag == 0     # gleiche Pakete: Standardfehler null, kein Befund


def test_mittel_se():
    m, se = E.mittel_se(np.array([1.0, 2.0, 3.0, 4.0]))
    assert m == 2.5 and se == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2)


def test_unter_den_grenzen_ist_inklusive_bei_95_prozent_der_kleineren_grenze():
    g = X.Grenzen(0.80, 0.90, True, 0.3)
    assert E.unter_den_grenzen(0.76, g) and not E.unter_den_grenzen(0.7601, g)


def test_anteil_fenster_und_tabelle_im_lauf():
    l = E.lauf(E.Settings(rho=0.6, seed=11), nsl=6000)
    zeilen = E.tabelle(l, "kont")
    assert [z["regel"] for z in zeilen] == ["R1", "R2", "R3", "R4", "RD"]
    assert all(z["a_se"] >= 0 for z in zeilen)
    anteil = E.anteil_fenster(l, "kont")
    assert anteil is None or anteil == pytest.approx(anteil)
    assert l.unter == E.unter_den_grenzen(0.6, l.grenzen) and set(l.b) == {"R1", "R2", "R3", "R4", "RD"}
    assert len(l.spur["R1"]) == 300 and l.n_gruppen > 1000


def test_grenzen_ueber_s_deckt_alle_sitzzahlen_und_kuerzt_die_mischung():
    zeilen = E.grenzen_ueber_s("ausgewogen", 1.0)
    assert [z["s"] for z in zeilen] == list(range(3, 25))
    assert all(0 < z["leer"] < 1 and z["rho1"] <= z["rho3"] + 1e-12 and z["rho3"] <= 1 for z in zeilen)


def test_gegenprobe_zeigt_zuwachs_nahe_null_darunter_und_nahe_erwartung_darueber():
    probe = E.gegenprobe_grenze(E.Settings(s=4, mix="hand_b", rho=0.75, sigma=1.0), nsl=40000)
    assert {(r["regel"], r["erwartet_waechst"]) for r in probe} == {("R1", False), ("R1", True), ("R3", False), ("R3", True)}
    for r in probe:
        if r["erwartet_waechst"]:
            assert r["zuwachs"] > 0.6 * r["erwartet_zuwachs"] > 0
        else:
            assert abs(r["zuwachs"]) < 0.05 * 0.04 * 4 + 0.01 and r["erwartet_zuwachs"] == 0.0
    assert A.zuwachs(np.zeros(100), 10) == 0.0


def test_erwarteter_zuwachs_bei_r3_rechnet_den_anteil_der_einzelfahrer_schlange_heraus():
    s = 3
    st = E.Settings(s=s, mix="ausgewogen", rho=0.75, sigma=1.0)
    gr = X.grenzen(s, SC.mischung(st.mix, s), st.sigma)
    assert 0.15 < gr.anteil_einzel < 0.25
    probe = E.gegenprobe_grenze(st, nsl=4000)
    for r in probe:
        faktor = 1.0 if r["regel"] == "R1" else 1.0 - gr.anteil_einzel
        assert r["erwartet_zuwachs"] == pytest.approx(max(0.0, r["last"] - r["grenze"]) * s * faktor, rel=1e-12)
    assert max(r["erwartet_zuwachs"] for r in probe if r["regel"] == "R3") < 0.85 * 0.03 * s   # deutlich unter dem Wert „Last minus Grenze mal Sitze“


def test_gemessener_zuwachs_ueber_der_grenze_trifft_den_erwarteten_wert_bei_r1_und_r3():
    """Mittel über 12 Zufalls-Seeds (je Lauf streut der Zuwachs um etwa 20 %): innerhalb von drei Standardfehlern des Mittels um den erwarteten Wert, und bei R3 weit
    genug vom Wert ohne die Korrektur entfernt (Last minus Grenze mal Sitze), den die frühere Fassung zeigte."""
    s = 3
    gemessen = {"R1": [], "R3": []}
    erwartet, ohne_korrektur = {}, {}
    for seed in range(1, 13):
        for r in E.gegenprobe_grenze(E.Settings(s=s, mix="ausgewogen", rho=0.75, sigma=1.0, seed=seed), nsl=40000):
            if r["erwartet_waechst"]:
                gemessen[r["regel"]].append(r["zuwachs"])
                erwartet[r["regel"]] = r["erwartet_zuwachs"]
                ohne_korrektur[r["regel"]] = (r["last"] - r["grenze"]) * s
    for regel, werte in gemessen.items():
        mittel, se = float(np.mean(werte)), float(np.std(werte, ddof=1) / np.sqrt(len(werte)))
        assert abs(mittel - erwartet[regel]) < 3 * se, (regel, mittel, erwartet[regel], se)
    assert erwartet["R1"] == pytest.approx(ohne_korrektur["R1"], rel=1e-12)
    assert erwartet["R3"] < 0.85 * ohne_korrektur["R3"]
    mittel3 = float(np.mean(gemessen["R3"]))
    assert abs(mittel3 - ohne_korrektur["R3"]) > abs(mittel3 - erwartet["R3"])
