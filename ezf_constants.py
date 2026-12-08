"""Konstanten: Regler-Grenzen, feste Annahmen, Gruppenmischungen, Presets, Farben.

Alle Zahlen sind Modellannahmen (erfundene Instanzen). „Takt“ ist ein Abfertigungsabstand; wie viele Minuten das sind, wird nirgends festgelegt."""

# ----------------------------------------------------------------------------------------------------------------------- Regler
S_MIN, S_MAX, DEFAULT_S = 3, 24, 8                 # Sitze je Fahrzeug
RHO_MIN, RHO_MAX, DEFAULT_RHO = 0.30, 0.95, 0.75   # Last: Personen je Takt geteilt durch Sitze
SIGMA_MIN, SIGMA_MAX, DEFAULT_SIGMA = 0.25, 1.0, 1.0   # Anteil der Alleinreisenden, die die Einzelfahrer-Schlange wählen
D_MIN, D_MAX, DEFAULT_D = 2, 8, 3                  # Fenster: so viele wartende Gruppen sieht das Personal
SEED_MAX, DEFAULT_SEED = 99999999, 20261207
DEFAULT_MIX = "ausgewogen"

# ----------------------------------------------------------------------------------------------------------------------- Läufe
NSL = 30000          # Takte je Lauf (Messreihe und Live-Rechnung)
WARM = 3000          # Einschwingzeit (Takte, nicht gewertet)
TAIL = 2000          # letzte Takte (nicht gewertet: dort sind Ankünfte noch nicht abgefahren)
NPAKETE = 8          # Zeitpakete für Mittel und Standardfehler
GRENZE_ABSTAND = 0.95   # „unter den Grenzen“: Last mindestens 5 % (relativ) unter der kleineren der beiden exakten Grenzen
NSL_ASYNC_ZIEL = 8000   # Aufträge je Live-Lauf im Reiter 3 (die gefrorene Messreihe nutzt 30000 Aufträge)

# ----------------------------------------------------------------------------------------------------------------------- Messreihe (gefroren)
SEED_RASTER = (20261401, 20261402)      # zwei Teile à 130 Instanzen (Zufalls-Seeds der Instanzen und Ströme)
N_RASTER_TEIL = 130
LASTEN_RASTER = (0.60, 0.75, 0.90)
SEED_GRENZEN, N_GRENZEN = 20261601, 2000
SEED_FF, N_FF = 20262401, 200
SEED_FENSTER, N_FENSTER = 20262201, 40
FENSTER_D = (1, 2, 3, 5, 8, None)       # None = unendlich (Lücken füllen über die ganze Schlange)
SEED_ASYNC_PFAD, N_ASYNC_PFAD = 20262101, 24
SEED_PFAD, N_PFAD = 20261901, 30
SEED_ASYNC_SAT, N_ASYNC_SAT = 20261501, 40

# ----------------------------------------------------------------------------------------------------------------------- Ansichten (Reiter)
ANSICHTEN = ("regeln", "grenze", "gegenfall")
ANSICHT_NAMEN = {"regeln": "Regeln im Vergleich", "grenze": "Grenze der Last", "gegenfall": "Gegenfall: Lücken füllen im Rechenzentrum"}

# ----------------------------------------------------------------------------------------------------------------------- Gruppenmischungen
# Gewichte je Gruppengröße 1, 2, 3, ...; nach dem Normieren die Wahrscheinlichkeiten. Rezept „ausgewogen“ usw.: Einzelne und Paare feste Anteile,
# der Rest auf die Größen ab 3 im Verhältnis 1/g². Gruppen größer als die Sitzzahl gibt es nicht (die Mischung wird auf g <= S gekürzt).
def rezept(p1: float, p2: float, gmax: int) -> tuple[float, ...]:
    rest = 1.0 - p1 - p2
    w = [1.0 / (g * g) for g in range(3, gmax + 1)]
    s = sum(w)
    return (p1, p2) + tuple(rest * x / s for x in w)


MIXES = {
    "ausgewogen": rezept(0.30, 0.40, 6),
    "einzelne": rezept(0.45, 0.30, 4),
    "familien": rezept(0.10, 0.30, 6),
    "vormessung": (0.35, 0.40, 0.25),
    "hand_a": (0.5, 0.5),
    "hand_b": (0.2, 0.0, 0.8),
    "nur_paare": (0.0, 1.0),
}
MIX_NAMEN = {
    "ausgewogen": "Ausgewogen (Einzelne 30 %, Paare 40 %, größere Gruppen bis 6)",
    "einzelne": "Viele Einzelne (45 %, Paare 30 %, größere bis 4)",
    "familien": "Viele größere Gruppen (Einzelne 10 %, Paare 30 %, bis 6)",
    "vormessung": "Dreiergruppen (Einzelne 35 %, Paare 40 %, Dreier 25 %)",
    "hand_a": "Handbeispiel A: Einzelne und Paare je 1/2",
    "hand_b": "Handbeispiel B: Einzelne 1/5, Dreier 4/5",
    "nur_paare": "Gegenfall: nur Paare",
}
MIX_KEYS = tuple(MIXES)

# ----------------------------------------------------------------------------------------------------------------------- Regeln
REGELN = ("R1", "R2", "R3", "R4")
REGEL_NAMEN = {
    "R1": "R1 der Reihe nach (Next Fit)",
    "R2": "R2 Lücken füllen (First Fit)",
    "R3": "R3 der Reihe nach + Einzelfahrer-Schlange",
    "R4": "R4 Lücken füllen + Einzelfahrer-Schlange",
}
EINHEITEN = ("takt", "kont")
EINHEIT_NAMEN = {"takt": "Takt (Abfahrtstakt minus Ankunftstakt)", "kont": "stetig (Abfahrtszeit minus Ankunftszeit)"}
KLASSEN = ("s", "g", "a")
KLASSEN_NAMEN = {"s": "Alleinreisende", "g": "Personen in Gruppen (g ≥ 2)", "a": "alle Personen"}

# ----------------------------------------------------------------------------------------------------------------------- Farben
COLOR_R = {"R1": "#c0504d", "R2": "#4c78a8", "R3": "#e39b3b", "R4": "#2F6B65", "RD": "#8e6bb3"}
COLOR_GRAU = "rgba(150,150,150,0.55)"

# ----------------------------------------------------------------------------------------------------------------------- Presets
PRESETS = {
    "Standardfall (Voreinstellung)": {"s": DEFAULT_S, "mix": DEFAULT_MIX, "rho": 0.75, "sigma": 1.0, "d": DEFAULT_D, "seed": DEFAULT_SEED},
    "Last 60 %: kein klarer Effekt": {"s": DEFAULT_S, "mix": DEFAULT_MIX, "rho": 0.60, "sigma": 1.0, "d": DEFAULT_D, "seed": DEFAULT_SEED},
    "Nahe der Grenze (Last 90 %)": {"s": DEFAULT_S, "mix": DEFAULT_MIX, "rho": 0.90, "sigma": 1.0, "d": DEFAULT_D, "seed": DEFAULT_SEED},
    "Handbeispiel A (S = 3)": {"s": 3, "mix": "hand_a", "rho": 0.75, "sigma": 1.0, "d": DEFAULT_D, "seed": DEFAULT_SEED},
    "Handbeispiel B (S = 4)": {"s": 4, "mix": "hand_b", "rho": 0.75, "sigma": 1.0, "d": DEFAULT_D, "seed": DEFAULT_SEED},
    "Gegenfall: nur Paare": {"s": DEFAULT_S, "mix": "nur_paare", "rho": 0.75, "sigma": 1.0, "d": DEFAULT_D, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Standardfall (Voreinstellung)": "Acht Sitze, ausgewogene Gruppenmischung, Last 75 %: die Regeln liegen unter ihren Grenzen, der Vergleich gilt.",
    "Last 60 %: kein klarer Effekt": "Bei Last 60 % ändert die Einzelfahrer-Schlange für Alleinreisende nichts Eindeutiges (Gegenfall zu E2).",
    "Nahe der Grenze (Last 90 %)": "Last 90 %: „der Reihe nach“ liegt oft schon über seiner exakten Grenze; die App sagt, wann ein Vergleich nicht gilt.",
    "Handbeispiel A (S = 3)": "Drei Sitze, Einzelne und Paare je 1/2: Next Fit lässt 1/7 der Sitze leer (von Hand nachrechenbar).",
    "Handbeispiel B (S = 4)": "Vier Sitze, Einzelne 1/5 und Dreier 4/5: die Einzelfahrer-Schlange hebt die Grenze nur um 0,74 Prozentpunkte (Gegenfall zu E3).",
    "Gegenfall: nur Paare": "Nur Paare: Lücken füllen und „der Reihe nach“ sind gleich, nichts kann später abfahren (Gegenfall zu E4).",
}
