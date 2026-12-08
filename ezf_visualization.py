"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

from __future__ import annotations

import plotly.graph_objects as go

import ezf_constants as C

REGEL_KURZ = {"R1": "R1 der Reihe nach", "R2": "R2 Lücken füllen", "R3": "R3 R1 + Einzelfahrer", "R4": "R4 R2 + Einzelfahrer"}


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_wartezeiten(zeilen: list[dict], einheit: str, mit_fenster: bool = True):
    """Mittlere Wartezeit je Klasse und Regel mit Standardfehler. `zeilen` aus ezf_evaluation.tabelle."""
    fig = go.Figure()
    for z in zeilen:
        regel = z["regel"]
        if regel == "RD" and not mit_fenster:
            continue
        name = REGEL_KURZ.get(regel, "Fenster D (nur Blick auf wenige Gruppen)")
        fig.add_trace(go.Bar(
            name=name, x=[C.KLASSEN_NAMEN[k] for k in C.KLASSEN], y=[z[k] for k in C.KLASSEN],
            error_y=dict(type="data", array=[z[k + "_se"] for k in C.KLASSEN], visible=True), marker_color=C.COLOR_R[regel],
            hovertemplate="%{x}: %{y:.2f}<extra>" + name + "</extra>",
        ))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="mittlere Wartezeit in Takten" if einheit == "takt" else "mittlere Wartezeit (stetig)")
    return _base(fig, 380)


def build_spur(spur: dict):
    """Personen in den Schlangen im Lauf (in 300 Blöcken gemittelt): eine wachsende Schlange steigt, eine stabile bleibt flach."""
    fig = go.Figure()
    for regel in C.REGELN:
        y = spur[regel]
        fig.add_trace(go.Scatter(x=list(range(1, len(y) + 1)), y=y, mode="lines", name=REGEL_KURZ[regel], line=dict(color=C.COLOR_R[regel], width=2)))
    fig.update_xaxes(title_text="Lauf (300 Blöcke von je 100 Takten)")
    fig.update_yaxes(title_text="Personen in der Schlange")
    return _base(fig, 300)


def build_grenzen_ueber_s(zeilen: list[dict], rho: float):
    """Exakte Grenzen der Last über die Sitzzahl für die gewählte Mischung (R1 und R3); die gewählte Last als Linie."""
    xs = [z["s"] for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[z["rho1"] for z in zeilen], mode="lines+markers", name="R1 der Reihe nach", line=dict(color=C.COLOR_R["R1"], width=3),
                             hovertemplate="S = %{x}: %{y:.3f}<extra>R1</extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[z["rho3"] for z in zeilen], mode="lines+markers", name="R3 mit Einzelfahrer-Schlange", line=dict(color=C.COLOR_R["R3"], width=3),
                             hovertemplate="S = %{x}: %{y:.3f}<extra>R3</extra>"))
    fig.add_hline(y=rho, line=dict(color="rgba(120,120,120,0.9)", dash="dot"), annotation_text="gewählte Last", annotation_position="bottom right")
    fig.update_xaxes(title_text="Sitze S", dtick=2)
    fig.update_yaxes(title_text="Grenze der Last", range=[0.5, 1.02])
    return _base(fig)


def build_leer_ueber_s(zeilen: list[dict], sitze: int):
    """Anteil leerer Sitze bei Dauerandrang über die Sitzzahl (gewählte Mischung); die gewählte Sitzzahl ist farbig."""
    xs = [z["s"] for z in zeilen]
    farben = [C.COLOR_R["R1"] if s == sitze else C.COLOR_GRAU for s in xs]
    fig = go.Figure(go.Bar(x=xs, y=[100 * z["leer"] for z in zeilen], marker_color=farben, hovertemplate="S = %{x}: %{y:.1f} % leer<extra></extra>"))
    fig.update_xaxes(title_text="Sitze S", dtick=2)
    fig.update_yaxes(title_text="leere Sitze bei Dauerandrang (%)")
    return _base(fig, 300)


def build_grenzen_streu(zeilen: list[list]):
    """Gefroren: Grenze von R3 gegen Grenze von R1 je Zufallsinstanz (Zeilen: S, sigma, rho1, rho3, haupt_setzt); oberhalb der Diagonale ist R3 besser."""
    r1 = [z[2] for z in zeilen]
    r3 = [z[3] for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.75, 1.0], y=[0.75, 1.0], mode="lines", line=dict(color="rgba(120,120,120,0.8)", dash="dot"), name="gleiche Grenze", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=r1, y=r3, mode="markers", marker=dict(size=4, color="rgba(76,120,168,0.45)"), name="Zufallsinstanz",
                             hovertemplate="R1 %{x:.3f}, R3 %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Grenze von R1", range=[0.75, 1.0])
    fig.update_yaxes(title_text="Grenze von R3", range=[0.75, 1.02])
    return _base(fig)


def build_leer_streu(paare: list[tuple[int, float]]):
    """Gefroren: Anteil leerer Sitze bei Dauerandrang je Zufallsinstanz über der Sitzzahl."""
    fig = go.Figure(go.Scatter(x=[s for s, _ in paare], y=[100 * v for _, v in paare], mode="markers", marker=dict(size=6, color="rgba(192,80,77,0.45)"),
                               hovertemplate="S = %{x}: %{y:.1f} %<extra></extra>"))
    fig.update_xaxes(title_text="Sitze S", dtick=2)
    fig.update_yaxes(title_text="leere Sitze bei Dauerandrang (%)")
    return _base(fig, 300)


def build_verhaeltnis(daten: dict, titel_y: str):
    """Gefroren: Verhältnis der mittleren Wartezeit (Prozent) je Last als Kastendiagramm aus den Quantilen 10/50/90 %; daten: {Last: [q10, q50, q90]}."""
    fig = go.Figure()
    for rho, q in daten.items():
        fig.add_trace(go.Box(name=f"Last {int(round(rho * 100))} %", q1=[q[0]], median=[q[1]], q3=[q[2]], lowerfence=[q[0]], upperfence=[q[2]], x=[f"Last {int(round(rho * 100))} %"],
                             marker_color=C.COLOR_R["R4"], showlegend=False,
                             hovertemplate="10 %: %{q1:.0f}, Median: %{median:.0f}, 90 %: %{q3:.0f}<extra></extra>"))
    fig.add_hline(y=100, line=dict(color="rgba(120,120,120,0.9)", dash="dot"), annotation_text="gleich", annotation_position="top right")
    fig.update_yaxes(title_text=titel_y)
    return _base(fig, 320)


def build_fenster(zeilen: list[dict], d_live: int | None = None):
    """Gefroren: Anteil des Gewinns von R1 zu R2, den das Fenster D erreicht (Median und 10/90 %); `zeilen`: {D: [q10, q50, q90]}."""
    ds = list(zeilen)
    x = [str(d) for d in ds]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x + x[::-1], y=[zeilen[d][2] for d in ds] + [zeilen[d][0] for d in ds][::-1], fill="toself", fillcolor="rgba(142,107,179,0.18)",
                             line=dict(width=0), hoverinfo="skip", name="10 bis 90 %"))
    fig.add_trace(go.Scatter(x=x, y=[zeilen[d][1] for d in ds], mode="lines+markers", line=dict(color=C.COLOR_R["RD"], width=3), name="Median",
                             hovertemplate="D = %{x}: %{y:.2f}<extra></extra>"))
    fig.add_hline(y=0.95, line=dict(color="rgba(120,120,120,0.9)", dash="dot"), annotation_text="95 %", annotation_position="bottom right")
    fig.update_xaxes(title_text="Fenster D (so viele wartende Gruppen sieht das Personal)", type="category")
    fig.update_yaxes(title_text="Anteil der Verbesserung von R1 zu R2", range=[-0.05, 1.3])
    return _base(fig)


def build_spaeter(anteile: dict[str, float], titel: str = "Anteil später startender Gruppen (%)"):
    """Anteil der Gruppen, die unter R2 später abfahren als unter R1, je Modell."""
    namen = {"takt": "Fahrzeug im Takt", "fest": "asynchron, feste Laufzeit", "exp": "asynchron, exponentielle Laufzeit"}
    fig = go.Figure(go.Bar(x=[namen[k] for k in namen], y=[100 * anteile[k] for k in namen], marker_color=[C.COLOR_R["R4"], C.COLOR_R["R1"], C.COLOR_R["R1"]],
                           hovertemplate="%{x}: %{y:.2f} %<extra></extra>"))
    fig.update_yaxes(title_text=titel, rangemode="tozero")
    return _base(fig, 320)


def build_spaeter_streu(zeilen: list[dict]):
    """Gefroren: Anteil später startender Gruppen je Zufallsinstanz und Modell (Punkte) mit Median."""
    namen = {"takt": "Fahrzeug im Takt", "fest": "asynchron, feste Laufzeit", "exp": "asynchron, exponentielle Laufzeit"}
    fig = go.Figure()
    for i, k in enumerate(namen):
        werte = [100 * z["spaet"][k] for z in zeilen]
        fig.add_trace(go.Scatter(x=[i + 0.3 * ((j % 9) / 8 - 0.5) for j in range(len(werte))], y=werte, mode="markers", marker=dict(size=7, color=C.COLOR_R["R4"] if k == "takt" else C.COLOR_R["R1"], opacity=0.55),
                                 name=namen[k], hovertemplate="%{y:.1f} %<extra>" + namen[k] + "</extra>"))
    fig.update_xaxes(tickmode="array", tickvals=[0, 1, 2], ticktext=list(namen.values()), range=[-0.5, 2.5])
    fig.update_yaxes(title_text="später startende Gruppen (%)", rangemode="tozero")
    return _base(fig, 320)


def build_probe(probe: list[dict]):
    """Gegenprobe im Lauf: Personen in den Schlangen für Läufe knapp unter (durchgezogen) und knapp über (gepunktet) der exakten Grenze."""
    fig = go.Figure()
    for r in probe:
        y = r["spur"]
        fig.add_trace(go.Scatter(x=list(range(1, len(y) + 1)), y=y, mode="lines", name=f"{r['regel']} bei Last {r['last']:.3f}".replace(".", ","),
                                 line=dict(color=C.COLOR_R[r["regel"]], dash="dot" if r["erwartet_waechst"] else "solid", width=2)))
    fig.update_xaxes(title_text="Lauf (300 Blöcke von je 100 Takten)")
    fig.update_yaxes(title_text="Personen in der Schlange")
    return _base(fig, 320)
