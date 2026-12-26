"""Einzelfahrer: Wer wartet, wenn Lücken gefüllt werden? – interaktive Fall-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein erfundenes Fahrgeschäft: Ein Fahrzeug mit S Sitzen fährt in jedem Takt als Ganzes ab, Besucher kommen in Gruppen. Verglichen werden „der Reihe nach“ (Next Fit),
„Lücken füllen“ (First Fit) und je eine Einzelfahrer-Schlange für Alleinreisende, dazu die exakten Grenzen der Last und ein Gegenmodell (Rechenzentrum), in dem
Lücken füllen manchen Gruppen schadet. Anwendungsbeispiel, keine Beratung; alle Daten sind erfunden.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import numpy as np
import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import ezf_algorithm as A
import ezf_async as AS
import ezf_constants as C
import ezf_evaluation as E
import ezf_exakt as X
import ezf_frozen as F
import ezf_handbeispiel as HB
import ezf_presets as P
import ezf_scenario as SC
import ezf_texts as T
import ezf_visualization as V
from ezf_layout import dunkles_design, kopf_css

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Einzelfahrer – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=24)
def _lauf(settings):
    return E.lauf(settings)


@st.cache_data(show_spinner=False, max_entries=16)
def _grenzen_s(mix, sigma):
    return E.grenzen_ueber_s(mix, sigma)


@st.cache_data(show_spinner=False, max_entries=8)
def _gegenprobe(settings):
    return E.gegenprobe_grenze(settings)


@st.cache_data(show_spinner=False, max_entries=16)
def _spaeter(settings):
    return AS.live_spaeter(settings)


@st.cache_resource(show_spinner=False)
def _kennzahlen():
    return F.Kennzahlen()


def sv(x, stellen=2):
    """Zahl mit Vorzeichen und Dezimalkomma (für Deltas; ASCII-Minus, damit Streamlit die Farbe richtig wählt)."""
    return f"{x:+.{stellen}f}".replace(".", ",")


def zeige(verdikt):
    """Ein Verdikt (Art, Text) als Streamlit-Hinweis."""
    getattr(st, verdikt[0])(verdikt[1])


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ezf_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎢 Einzelfahrer: Wer wartet, wenn Lücken gefüllt werden?")
st.markdown(T.EINLEITUNG)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/einzelfahrer-in-der-schlange-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Fahrzeug fährt in gleichen Abständen ab, ob voll oder nicht. Gruppen wollen zusammen fahren, und manchmal passt die nächste nicht mehr in die freien Sitze. Dann kann das Personal eine spätere, kleinere Gruppe vorziehen (Lücken füllen), oder Alleinreisende warten in einer eigenen Schlange und füllen nur die Restsitze.

Lücken füllen verzögert im Fahrzeug bei gleichen Ankünften keine Gruppe. Mit einer eigenen Schlange für Alleinreisende verkraftet das Laden der Reihe nach etwas mehr Andrang, bevor die Warteschlange immer länger wird. Für die Alleinreisenden selbst ist sie aber kein sicherer Vorteil, denn sie bekommen nur Sitze, die die anderen übrig lassen. Alles beruht auf erfundenen Annahmen und sagt nichts über echte Anlagen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/einzelfahrer-in-der-schlange-erklaert.html)
        """
    )
# erklaerseite:einfach:end

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

P.load_permalink_settings()
P.init_session_state_defaults()

with st.sidebar:
    P.sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Fahrzeug und Besucher**")
    s_wert = st.slider("Sitze S", *P.bounds("s_slider"), key="s_slider",
                       help="Sitze des Fahrzeugs; es fährt in jedem Takt als Ganzes ab. Gruppen über S Personen gibt es nicht (die Mischung wird gekürzt).")
    mix = st.selectbox("Gruppenmischung", C.MIX_KEYS, key="mix_select", format_func=C.MIX_NAMEN.get,
                       help="Wie sich die Besucher auf Gruppengrößen verteilen (erfundene Anteile). Die Handbeispiele und der Gegenfall „nur Paare“ sind feste Fälle für die Nachrechnung.")
    rho = st.slider("Last ρ (Personen je Takt / Sitze)", *P.bounds("rho_slider"), step=0.01, format="%.2f", key="rho_slider",
                    help="Wirkt in den Reitern 1 und 3. 0,75 heißt: im Mittel kommen je Takt 75 % der Sitzzahl an Personen an.")
    st.markdown("**Regeln**")
    sigma = st.slider("Anteil σ der Alleinreisenden in der Einzelfahrer-Schlange", *P.bounds("sigma_slider"), step=0.25, format="%.2f", key="sigma_slider",
                      help="Wirkt in den Reitern 1 und 2 (R3 und R4). Die Alleinreisenden wählen die Schlange mit dieser festen Wahrscheinlichkeit, nicht nach der Wartezeit.")
    d_wert = st.slider("Fenster D (wartende Gruppen im Blick)", *P.bounds("d_slider"), key="d_slider",
                       help="Wirkt in Reiter 1: Das Personal sieht nur die ersten D wartenden Gruppen und lädt die erste, die passt.")
    st.markdown("**Zufall**")
    seed = st.number_input("Zufalls-Seed", *P.bounds("seed_input"), key="seed_input", step=1, help="Startwert der Zufallszahlen für die Ankünfte.")
    st.button("🎲 Neue Zufallszahlen", width="stretch", on_click=P.randomize_seed)

st.segmented_control("Ansicht", C.ANSICHTEN, key=P.ANSICHT_KEY, format_func=C.ANSICHT_NAMEN.get, label_visibility="collapsed")
ansicht = st.session_state.get(P.ANSICHT_KEY) or C.ANSICHTEN[0]
P.sync_query_params()

settings = E.Settings(int(s_wert), str(mix), float(rho), float(sigma), int(d_wert), int(seed))
K = _kennzahlen()
p_mix = SC.mischung(settings.mix, settings.s)


def _mix_caption():
    anteile = ", ".join(f"{g + 1}: {E.prozent(x, 0)} %" for g, x in enumerate(p_mix) if x > 0)
    eg = SC.mittlere_gruppe(p_mix)
    st.caption(f"Gruppenmischung (Anteil der Gruppen je Größe): {anteile}. Mittlere Gruppe {E.z(eg)} Personen; bei Last {E.z(settings.rho)} kommen "
               f"{E.z(SC.gruppenrate(p_mix, settings.s, settings.rho))} Gruppen und {E.z(settings.rho * settings.s)} Personen je Takt an.")


def _vgl_tabelle(paar, einheit):
    """Zeilen der gefrorenen Vergleichstabelle (Verhältnis in Prozent, 10 / 50 / 90 %) je Last."""
    a, b = paar.split("/")
    zeilen = []
    vs, vg = K.vgl(paar, einheit, "s"), K.vgl(paar, einheit, "g")
    for rho_ in C.LASTEN_RASTER:
        zeile = {"Last": f"{int(round(rho_ * 100))} %", "Instanzen unter den Grenzen": f"{vs[rho_]['n']} von {vs[rho_]['n_alle']}"}
        for name, d in (("Alleinreisende", vs[rho_]), ("Personen in Gruppen", vg[rho_])):
            zeile[f"{name}: {a} in % von {b} (10 / 50 / 90 %)"] = " / ".join(E.z(x, 0) for x in d["q"])
            zeile[f"{name}: {a} länger / {b} länger"] = f"{d['a_laenger']} / {d['b_laenger']}"
        zeilen.append(zeile)
    return zeilen


# ----------------------------------------------------------------------------------------------------------------------- Reiter 1
def _tab_regeln():
    st.caption("Reiter 1: Wer wartet wie lange, wenn Lücken gefüllt werden und Alleinreisende eine eigene Schlange bekommen? Dieselben Ankünfte laufen durch alle vier Regeln (gepaarter Vergleich).")
    einheit = st.radio("Zähleinheit der Wartezeit", C.EINHEITEN, key=P.EINHEIT_KEY, format_func=C.EINHEIT_NAMEN.get, horizontal=True,
                       help="„Takt“: Abfahrtstakt minus Ankunftstakt. „stetig“: Ende des Abfahrtstakts minus Ankunftszeit (= Takt plus 1 minus Ankunftszeit im Takt). "
                            "Die Differenz der Regeln bleibt gleich, der Prozentwert nicht.")
    _mix_caption()
    l = _lauf(settings)
    b = l.pakete
    r4s, r4g = E.vergleich(b("R4"), b("R2"), einheit, "s"), E.vergleich(b("R4"), b("R2"), einheit, "g")
    r3s, r3g = E.vergleich(b("R3"), b("R1"), einheit, "s"), E.vergleich(b("R3"), b("R1"), einheit, "g")
    gr = l.grenzen

    st.markdown("## 🎯 Ergebnis: Wer wartet länger, wenn Lücken gefüllt werden?")
    m1, m2, m3, m4 = st.columns(4)
    # Delta immer als „mein Wert minus Referenz“; die Farbe regelt delta_color="inverse" (kürzere Wartezeit ist besser).
    m1.metric("Alleinreisende unter R4", E.z(r4s.ma), delta=f"{sv(r4s.diff)} gegen R2 ({E.z(r4s.mb)})", delta_color="inverse")
    m2.metric("Personen in Gruppen unter R4", E.z(r4g.ma), delta=f"{sv(r4g.diff)} gegen R2 ({E.z(r4g.mb)})", delta_color="inverse")
    m3.metric("Grenze der Last, R1 (exakt)", E.z(gr.rho1, 3), delta=f"Last {E.z(settings.rho)}", delta_color="off")
    m4.metric("Grenze der Last, R3 (exakt)", E.z(gr.rho3, 3), delta=f"{sv(100 * (gr.rho3 - gr.rho1), 1)} Prozentpunkte gegen R1", delta_color="off")
    zeige(E.verdikt_r4_gegen_r2(l.unter, settings.rho, gr, einheit, r4s, r4g))
    zeige(E.verdikt_r3_gegen_r1(l.unter, settings.rho, gr, einheit, r3s, r3g))

    st.plotly_chart(V.build_wartezeiten(E.tabelle(l, einheit), einheit), width="stretch", key="chart_wartezeiten")
    st.caption(f"Mittlere Wartezeit je Person in {E.einheit_wort(einheit)}; Balken: Mittel über acht Zeitpakete, Strich: Standardfehler. "
               f"Lauf mit {C.NSL:,} Takten und {l.n_gruppen:,} Gruppen (Zufalls-Seed {settings.seed}).".replace(",", "."))
    tab = []
    for z_ in E.tabelle(l, einheit):
        regel = z_["regel"]
        if regel in ("R1", "R3"):
            grenze = gr.rho1 if regel == "R1" else gr.rho3
            stab = f"exakte Grenze {E.z(grenze, 3)}: " + ("Last darunter" if settings.rho < grenze else "Last darüber, die Schlange wächst")
        elif regel == "RD":
            stab = "nicht bestimmt"
        else:
            zw = A.zuwachs(np.array(l.spur[regel]), 30) / 100       # 300 Blöcke von je 100 Takten, davon 30 Einschwingzeit
            stab = f"Lauf: Zuwachs {E.z(zw)} Personen je Takt (stabil: nahe null; kein Beweis)"
        tab.append({"Regel": C.REGEL_NAMEN.get(regel, f"Fenster D = {settings.d}"),
                    **{C.KLASSEN_NAMEN[k]: f"{E.z(z_[k])} ± {E.z(z_[k + '_se'])}" for k in C.KLASSEN}, "Schlange stabil?": stab})
    st.dataframe(tab, hide_index=True, width="stretch")
    st.caption("Zahl ± Standardfehler. „Schlange stabil?“ für R1 und R3 stammt aus der exakten Grenze, nicht aus dem Lauf; für R2 und R4 gibt es keine exakte Grenze (siehe Reiter 2), dort zeigt nur der Lauf, ob die Schlange wächst.")
    with st.expander("Personen in den Schlangen im Lauf"):
        st.plotly_chart(V.build_spur(l.spur), width="stretch", key="chart_spur")
        st.caption("Eine wachsende Schlange steigt über den Lauf an, eine stabile bleibt flach. 300 Blöcke von je 100 Takten, Mittel der Personen in beiden Schlangen nach der Abfahrt.")

    st.markdown("### Reicht ein kurzer Blick nach vorn? (Fenster D)")
    zeige(E.verdikt_fenster(settings.d, E.anteil_fenster(l, "kont")))
    cols = st.columns(2)
    for col, rho_ in zip(cols, (0.75, 0.9)):
        fk = K.fenster(rho_)
        q = {("∞" if d is None else d): fk["q"][d] for d in (1, 2, 3, 5, 8, None)}
        with col:
            st.plotly_chart(V.build_fenster(q), width="stretch", key=f"chart_fenster_{int(round(rho_ * 100))}")
            wahl = ", ".join((f"D = {d} in {n}" if d != 99 else f"keins in {n}") for d, n in sorted(fk["wahl"].items()))
            st.caption(f"Last {int(round(rho_ * 100))} % ({fk['n']} Zufallsinstanzen unter den Grenzen, gefroren). D = 1 ist R1 (Anteil 0), D = ∞ ist R2 (Anteil 1). "
                       f"Kleinstes D mit mindestens 95 % auf einem Zufallsstrom: {wahl} Instanzen. R3 erreicht im Median {E.z(100 * fk['q']['R3'][1], 0)} %, R4 {E.z(100 * fk['q']['R4'][1], 0)} %.")

    st.markdown(f"### Über {K.n_inst} Zufallsinstanzen (gefrorene Messreihe)")
    st.markdown("**R4 gegen R2** (zu „Lücken füllen“ kommt die Einzelfahrer-Schlange): Wartezeit unter R4 in Prozent der Wartezeit unter R2, nur Instanzen, deren Last mindestens 5 % (relativ) unter der kleineren der beiden exakten Grenzen liegt.")
    st.dataframe(_vgl_tabelle("R4/R2", einheit), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(V.build_verhaeltnis({r: K.vgl("R4/R2", einheit, "s")[r]["q"] for r in C.LASTEN_RASTER}, "Alleinreisende: R4 in % von R2"), width="stretch", key="chart_vgl_s")
    c2.plotly_chart(V.build_verhaeltnis({r: K.vgl("R4/R2", einheit, "g")[r]["q"] for r in C.LASTEN_RASTER}, "Personen in Gruppen: R4 in % von R2"), width="stretch", key="chart_vgl_g")
    st.markdown("**R3 gegen R1** (zu „der Reihe nach“ kommt die Einzelfahrer-Schlange):")
    st.dataframe(_vgl_tabelle("R3/R1", einheit), hide_index=True, width="stretch")
    ui = K.r1_ueber_grenze()
    r60 = K.vgl("R3/R1", "kont", "s")[0.6]
    r75 = K.vgl("R3/R1", "kont", "s")[0.75]
    r90 = K.vgl("R3/R1", "kont", "s")[0.9]
    st.info(f"Gegenfälle: Bei Last 60 % warten Alleinreisende unter R3 in {r60['a_laenger']} von {r60['n']} Instanzen länger als unter R1 und in {r60['b_laenger']} kürzer (stetig), "
            f"bei Last 75 % in {r75['a_laenger']} von {r75['n']} länger und in {r75['b_laenger']} kürzer: der Effekt ist nicht verlässlich. "
            f"Bei Last 90 % sind es {r90['a_laenger']} länger und {r90['b_laenger']} kürzer ({r90['n']} Instanzen unter den Grenzen). Besonders deutlich ist der Gewinn dort, wo R1 über seiner Grenze liegt "
            f"({ui['kuerzer']} von {ui['n']} Instanzen bei Last 90 %); dort ist der Mittelwert kein gültiger Vergleichswert.")
    st.markdown(T.zaehleinheit_text(K))


# ----------------------------------------------------------------------------------------------------------------------- Reiter 2
def _tab_grenze():
    st.caption("Reiter 2: Wie viele Sitze gehen bei „der Reihe nach“ verloren, und bis zu welcher Last hält die Schlange? Beides exakt gerechnet, als Gegenprobe ein Lauf knapp unter und knapp über der Grenze.")
    _mix_caption()
    voll = X.nf_gesaettigt(settings.s, p_mix)
    gr = X.grenzen(settings.s, p_mix, settings.sigma)
    st.markdown("## 🎯 Ergebnis: Sitze und Grenzen")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Leere Sitze bei Dauerandrang (R1)", f"{E.prozent(voll.leer_anteil)} %", delta=f"{E.z(settings.s * voll.leer_anteil)} von {settings.s} Sitzen je Fahrzeug", delta_color="off")
    m2.metric("Gruppen je Fahrzeug (R1)", E.z(voll.gruppen), delta=f"{E.z(voll.personen)} Personen", delta_color="off")
    m3.metric("Grenze der Last, R1", E.z(gr.rho1, 3), delta=f"Last {E.z(settings.rho)}", delta_color="off")
    m4.metric("Grenze der Last, R3", E.z(gr.rho3, 3), delta=f"{sv(100 * (gr.rho3 - gr.rho1), 1)} Prozentpunkte gegen R1", delta_color="off")
    zeige(E.verdikt_leere_sitze(settings.s, voll.leer_anteil, voll.personen, voll.gruppen))
    zeige(E.verdikt_grenzen(settings.s, gr))
    zeilen = _grenzen_s(settings.mix, settings.sigma)
    c1, c2 = st.columns(2)
    c1.plotly_chart(V.build_leer_ueber_s(zeilen, settings.s), width="stretch", key="chart_leer_s")
    c1.caption("Anteil leerer Sitze bei Dauerandrang über die Sitzzahl (gewählte Mischung, auf g ≤ S gekürzt; die gewählte Sitzzahl ist farbig).")
    c2.plotly_chart(V.build_grenzen_ueber_s(zeilen, settings.rho), width="stretch", key="chart_grenzen_s")
    c2.caption("Exakte Grenzen über die Sitzzahl; die gepunktete Linie ist die gewählte Last.")
    hb = X.grenzen(4, SC.mischung("hand_b", 4), 1.0)
    viele = X.nf_gesaettigt(C.S_MAX, SC.mischung("einzelne", C.S_MAX))
    st.info(f"Gegenfälle: Im Handbeispiel B (Sitze 4, Einzelne 1/5, Dreier 4/5; Preset „Handbeispiel B“) hebt die Einzelfahrer-Schlange die Grenze nur von {E.z(hb.rho1, 4)} auf {E.z(hb.rho3, 4)} "
            f"({E.z(100 * (hb.rho3 - hb.rho1), 2)} Prozentpunkte). Bei {C.S_MAX} Sitzen und der Mischung „Viele Einzelne“ bleiben bei Dauerandrang nur {E.prozent(viele.leer_anteil)} % der Sitze leer: "
            "dort gibt es wenig Lücken, die ein Einzelfahrer füllen könnte.")

    st.markdown("### Gegenprobe im Lauf")
    if st.button("Läufe knapp unter und knapp über den Grenzen starten", key="ezf_probe_start"):
        st.session_state["ezf_probe_settings"] = settings
    if st.session_state.get("ezf_probe_settings") == settings:
        with st.spinner("Rechne Läufe mit 30 000 Takten …"):
            probe = _gegenprobe(settings)
        st.dataframe([{"Regel": r["regel"], "Last": E.z(r["last"], 3), "exakte Grenze": E.z(r["grenze"], 3), "exakt erwartet": "wächst" if r["erwartet_waechst"] else "bleibt begrenzt",
                       "Zuwachs im Lauf (Personen je Takt)": E.z(r["zuwachs"]), "Zuwachs nach exakter Grenze": E.z(r["erwartet_zuwachs"]), "Personen in den Schlangen am Ende": E.z(r["ende"], 0)} for r in probe],
                     hide_index=True, width="stretch")
        st.plotly_chart(V.build_probe(probe), width="stretch", key="chart_probe")
        st.caption("Durchgezogen: Last 3 Prozentpunkte unter der Grenze, gepunktet: 3 Prozentpunkte darüber. Der Zuwachs ist das Mittel des letzten Viertels minus das des dritten Viertels des Laufs, je Takt; über der Grenze bei R1 gleich (Last minus Grenze) mal Sitze, bei R3 um den Personenanteil der Einzelfahrer-Schlange kleiner (nur die Hauptschlange wächst), "
                   "darunter nahe null (ein Hinweis aus dem Lauf, kein Beweis). Läufe über Last 0,99 werden ausgelassen.")

    st.markdown("### Über viele Zufallsinstanzen (gefrorene Messreihen)")
    g = K.grenzen()
    lq = K.leer_q()
    st.markdown(f"**Leere Sitze bei Dauerandrang** ({K.n_inst} Zufallsinstanzen): Median {E.z(lq[1], 1)} %, 10 / 90 %: {E.z(lq[0], 1)} / {E.z(lq[2], 1)}.")
    st.plotly_chart(V.build_leer_streu([(r["S"], r["leer"]) for r in F.instanzen_leer(K.raster)]), width="stretch", key="chart_leer_streu")
    st.markdown(f"**Grenzen der Last** ({g['n']} Zufallsinstanzen, exakt): R1 im Median {E.z(g['r1_q'][1], 3)} (10 / 90 %: {E.z(g['r1_q'][0], 3)} / {E.z(g['r1_q'][2], 3)}), "
                f"R3 {E.z(g['r3_q'][1], 3)} ({E.z(g['r3_q'][0], 3)} / {E.z(g['r3_q'][2], 3)}); R3 höher in {g['r3_hoeher']} von {g['n']}, in {g['haupt']} von {g['n']} setzt die Hauptschlange von R3 die Grenze.")
    st.plotly_chart(V.build_grenzen_streu(K.g["zeilen"]), width="stretch", key="chart_grenzen_streu")
    st.caption("Jeder Punkt eine Zufallsinstanz; oberhalb der gepunkteten Diagonale hält R3 länger als R1. Für R2 und R4 gibt es keine exakte Grenze (siehe Annahmen, Grenzen und bekannte Probleme).")


# ----------------------------------------------------------------------------------------------------------------------- Reiter 3
def _tab_gegenfall():
    st.caption("Reiter 3: Im Fahrzeug fährt keine Gruppe unter „Lücken füllen“ später ab als unter „der Reihe nach“. Gilt das auch, wenn Plätze einzeln frei werden, sobald ein Auftrag fertig ist?")
    _mix_caption()
    with st.spinner("Rechne die drei Modelle …"):
        sp, frueher = _spaeter(settings)
    st.markdown("## 🎯 Ergebnis: Schadet Lückenfüllen jemandem?")
    m1, m2, m3 = st.columns(3)
    m1.metric("Fahrzeug im Takt: später unter R2", f"{E.prozent(sp.takt, 2)} %", delta=f"{sp.n_gruppen} Gruppen gewertet", delta_color="off")
    m2.metric("Asynchron, feste Laufzeit: später unter R2", f"{E.prozent(sp.fest, 1)} %", delta=f"größte Verspätung {E.z(sp.max_verspaetung['fest'], 1)} Zeiteinheiten", delta_color="off")
    m3.metric("Asynchron, exponentielle Laufzeit: später unter R2", f"{E.prozent(sp.exp, 1)} %", delta=f"größte Verspätung {E.z(sp.max_verspaetung['exp'], 1)} Zeiteinheiten", delta_color="off")
    zeige(E.verdikt_spaeter(sp, nur_gleiche_groesse=int((p_mix > 1e-12).sum()) == 1))
    st.plotly_chart(V.build_spaeter({"takt": sp.takt, "fest": sp.fest, "exp": sp.exp}), width="stretch", key="chart_spaeter")
    st.caption(f"Anteil der Gruppen (g ≥ 2) mit Ankunft im gewerteten Bereich, die unter R2 später abfahren bzw. starten als unter R1; dieselben Ankünfte und Größen, dieselben Laufzeiten unter R1 und R2. "
               f"Live-Rechnung mit etwa {C.NSL_ASYNC_ZIEL:,} Gruppen bei Last {E.z(settings.rho)} (Zufalls-Seed {settings.seed}).".replace(",", ".")
               + f" Früher starten unter R2: {E.prozent(frueher['takt'], 0)} % (Takt), {E.prozent(frueher['fest'], 0)} % (fest), {E.prozent(frueher['exp'], 0)} % (exponentiell).")
    st.markdown("**Warum?** Im Fahrzeug werden alle Sitze gemeinsam frei, und alle Gruppen, die R1 lädt, lädt R2 auch (Satz S1). Im asynchronen Modell hält ein Auftrag seine Plätze über seine Laufzeit: "
                "eine vorgezogene kleine Gruppe kann Plätze belegen, die ein früherer, größerer Auftrag sonst bald bekommen hätte. Das Fahrzeug im Takt gibt alle Sitze auf einmal frei; "
                "daran hängt die Aussage, nicht an der Regel allein.")
    ap = K.async_pfad()
    st.markdown(f"### Über {ap['n']} Zufallsinstanzen (gefrorene Messreihe, Last 75 %)")
    st.plotly_chart(V.build_spaeter_streu(K.a["pfad"]), width="stretch", key="chart_spaeter_streu")
    st.caption(f"Im Mittel später: Fahrzeug {E.prozent(ap['takt']['mittel'], 2)} %, asynchron fest {E.prozent(ap['fest']['mittel'], 1)} % (höchstens {E.prozent(ap['fest']['max'], 1)} % in einer Instanz; "
               f"größte Verspätung einer Gruppe {E.z(ap['fest']['max_verspaetung'], 1)} Zeiteinheiten), asynchron exponentiell {E.prozent(ap['exp']['mittel'], 1)} % (höchstens {E.prozent(ap['exp']['max'], 1)} %; "
               f"{E.z(ap['exp']['max_verspaetung'], 1)} Zeiteinheiten). Mindestens eine später startende Gruppe: Fahrzeug in {ap['takt']['inst']}, fest in {ap['fest']['inst']}, "
               f"exponentiell in {ap['exp']['inst']} von {ap['n']} Instanzen.")
    sat = K.async_sat()
    st.markdown(f"**Grenze von „der Reihe nach“ im Gegenmodell:** Bei Dauerrückstand weicht die Auslastung des asynchronen Modells in {sat['n']} Instanzen bei fester Laufzeit um {E.z(sat['fest'][0], 2)} bis "
                f"{E.z(sat['fest'][2], 2)} Prozentpunkte (Median {E.z(sat['fest'][1], 2)}) von der exakten Rechnung des Fahrzeugs ab, bei exponentieller Laufzeit um {E.z(sat['exp'][0], 2)} bis "
                f"{E.z(sat['exp'][2], 2)} (Median {E.z(sat['exp'][1], 2)}). Die Messung selbst streut (nicht eigens bestimmt).")
    st.info("Gegenfall: Bei nur einer Gruppengröße (Preset „Gegenfall: nur Paare“) sind „Lücken füllen“ und „der Reihe nach“ dasselbe: dann startet in keinem der drei Modelle eine Gruppe später.")


{"regeln": _tab_regeln, "grenze": _tab_grenze, "gegenfall": _tab_gegenfall}[ansicht]()

# ----------------------------------------------------------------------------------------------------------------------- Expander
with st.expander("🔧 Wie wir das erreichen – vollständiger Methodenvergleich"):
    tab_regeln, tab_exakt, tab_sim, tab_hand = st.tabs(["Regeln", "🧮 Exakt", "Simulation", "Handbeispiel"])
    with tab_regeln:
        st.markdown(T.REGELN_TABELLE)
        st.markdown(T.SAETZE)
    with tab_exakt:
        st.markdown(T.EXAKT_TEXT)
        st.caption(f"Bei Ihrer Einstellung (Sitze {settings.s}, Mischung „{C.MIX_NAMEN[settings.mix]}“) lässt „der Reihe nach“ bei Dauerandrang {E.prozent(X.nf_gesaettigt(settings.s, p_mix).leer_anteil)} % der Sitze leer.")
    with tab_sim:
        st.markdown(T.SIM_TEXT)
    with tab_hand:
        a3 = X.nf_gesaettigt(3, SC.mischung("hand_a", 3))
        st.markdown(f"**Fünf Gruppen, vier Regeln, {HB.SITZE} Sitze, von Hand.** Gruppen in Ankunftsfolge: a (1 Person), b (2), c (3), d (2), alle im Takt 0; e (1) im Takt 1. a und e sind Alleinreisende und wählen die "
                    "Einzelfahrer-Schlange. Abfahrtstakt je Gruppe:")
        st.dataframe([{"Gruppe": n, "Größe": g_, "Ankunftstakt": t_, **{r: HB.abfahrten(r)[n] for r in C.REGELN}} for n, g_, t_ in HB.GRUPPEN], hide_index=True, width="stretch")
        wz = {r: HB.wartezeiten(HB.abfahrten(r)) for r in C.REGELN}
        st.dataframe([{"Regel": C.REGEL_NAMEN[r], "Alleinreisende (Takte)": E.z(wz[r][0]), "Personen in Gruppen (Takte)": E.z(wz[r][1])} for r in C.REGELN], hide_index=True, width="stretch")
        st.caption("Gegenüber R2 fährt unter R4 die Gruppe d zwei Takte früher (0 statt 2); die Alleinreisenden a und e fahren je einen Takt später. R3 und R2 fahren in diesem Beispiel gleich ab; bei anderen Strömen unterscheiden sie sich. "
                   f"Zweites Handbeispiel (Next Fit bei Dauerandrang, Sitze 3, Einzelne und Paare je 1/2): leere Sitze {E.z(a3.leer_anteil * 7, 4)}/7, also genau 1/7 aller Sitze ({E.z(100 * a3.leer_anteil, 2)} %).")

with st.expander("🚧 Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(T.grenzen_text(K))
    st.markdown("**Quellen und Lesestufe**")
    st.markdown(T.QUELLEN)

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/einzelfahrer-in-der-schlange-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Sitzzahl $S$, die Verteilung $p_g$ der Gruppengrößen, die Last $\rho$ und der Anteil $\sigma$ der Alleinreisenden mit eigener Schlange. Gesucht sind die mittlere Wartezeit unter jeder Regel und die Grenzen der Last.

| Symbol | Bedeutung |
|---|---|
| $S$ | Sitze des Fahrzeugs, das in jedem Takt als Ganzes abfährt |
| $p_g$, $\bar g$ | Wahrscheinlichkeit einer Gruppe der Größe $g$ und mittlere Gruppengröße |
| $\lambda$, $\rho$ | ankommende Gruppen je Takt und Last (Personen je Takt geteilt durch $S$) |
| $\sigma$ | Anteil der Alleinreisenden, die die Einzelfahrer-Schlange wählen |
| $c$, $\pi_c$ | Größe der ersten Gruppe des nächsten Fahrzeugs bei Dauerandrang und ihre stationäre Wahrscheinlichkeit |
| $e$ | erwartete leere Sitze je Fahrzeug bei Dauerandrang |
| $n_m$, $w_m$ | Gruppen je Fahrzeug auf der Verteilung der Hauptschlange; Anteil der Gruppen in der Hauptschlange |
| $\rho_1$, $\rho_3$ | Grenze der Last der Regel „der Reihe nach“ ohne bzw. mit Einzelfahrer-Schlange |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/einzelfahrer-in-der-schlange-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Sitzzahl $S$, die Verteilung $p_g$ der Gruppengrößen und die Last $\rho$. Gesucht sind die mittlere Wartezeit je Klasse unter jeder Regel und die Grenzen der Last.

| Symbol | Bedeutung |
|---|---|
| $S$ | Sitze des Fahrzeugs, das in jedem Takt als Ganzes abfährt |
| $p_g$, $\bar g = \sum_g g\,p_g$ | Wahrscheinlichkeit einer Gruppe der Größe $g$ und mittlere Gruppengröße |
| $\lambda$ | Gruppen je Takt (Poisson), $\lambda = \rho S / \bar g$ |
| $\rho$ | Last: Personen je Takt geteilt durch $S$ |
| $\sigma$ | Anteil der Alleinreisenden, die die Einzelfahrer-Schlange wählen |
| $c$, $\pi_c$ | Größe der ersten Gruppe des nächsten Fahrzeugs bei Dauerandrang und ihre stationäre Wahrscheinlichkeit |
| $e$ | erwartete leere Sitze je Fahrzeug bei Dauerandrang (Next Fit) |
| $n_m$, $w_m$ | Gruppen je Fahrzeug bei Next Fit auf der Hauptverteilung; Anteil der Gruppen in der Hauptschlange |
| $\rho_1$, $\rho_3$ | Grenze der Last von R1 bzw. R3 |
        """
    )
    st.markdown("**Next Fit bei Dauerandrang.** Ein Fahrzeug, das mit einer Gruppe der Größe $c$ beginnt, lädt unabhängig gezogene Gruppen, solange die Summe höchstens $S$ ist; die erste Gruppe, die nicht mehr passt, beginnt das nächste Fahrzeug. Mit den Übergangswahrscheinlichkeiten $P_{c \\to g}$:")
    st.markdown("$$\\pi_g = \\sum_c \\pi_c\\, P_{c \\to g}, \\qquad \\sum_c \\pi_c = 1$$")
    st.markdown("**Grenzen der Last** (Personen je Fahrzeug $S - e$, Gruppen je Fahrzeug $n_m$ auf der Hauptverteilung ohne die Einzelfahrer der Schlange):")
    st.markdown("$$\\rho_1 = \\frac{S - e}{S}, \\qquad \\rho_3 = \\min\\!\\Big(1,\\ \\frac{n_m\\,\\bar g}{S\\, w_m}\\Big)$$")
    st.markdown("**Wartezeit.** Eine Gruppe, die im Takt $a$ zur Zeit $u \\in [0,1)$ im Takt ankommt und im Takt $d$ abfährt, wartet $d - a$ Takte (Zähleinheit „Takt“) oder $d - a + 1 - u$ (stetig). "
                "Die Prozentzahlen in den Tabellen sind Verhältnisse zweier mittlerer Wartezeiten.")
    st.caption(T.FORMEL_HINWEIS)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zum Thema: [Freizeit und Veranstaltungen](https://sebastianhanisch.net/freizeit-veranstaltungen.html)."
)
