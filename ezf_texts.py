"""Texte der App und der README (eine Quelle für beide, damit sich zwei Fassungen nicht auseinanderentwickeln).

Zahlen stehen hier nie von Hand: Texte mit Messzahlen sind Funktionen von `ezf_frozen.Kennzahlen` (gefrorene Messreihen). `tests/test_claims.py` prüft jede Zahl
der README und der App-Texte gegen diese Funktionen und gegen eine Neuberechnung der Messreihen."""

from __future__ import annotations

from ezf_evaluation import prozent, z

EINLEITUNG = """
Ein **erfundenes Fahrgeschäft**: Das Fahrzeug mit **S Sitzen** fährt in **jedem Takt** als Ganzes ab, auch fast leer. Besucher kommen in **Gruppen** und fahren zusammen.
Passt die nächste Gruppe der Schlange nicht mehr in die freien Sitze, bleiben Sitze leer, **oder** das Personal zieht eine spätere, kleinere Gruppe vor („Lücken füllen“),
**oder** Alleinreisende aus einer eigenen **Einzelfahrer-Schlange** füllen die Reste: *Eine Gruppe von drei passt nicht mehr in die Reihe, ein Sitz bleibt leer: wer darf ihn füllen, und wer zahlt dafür?*

Drei Reiter: **Regeln im Vergleich** (wer wartet wie lange), **Grenze der Last** (bis wohin die Schlange hält) und **Gegenfall: Lücken füllen im Rechenzentrum**
(dort schadet Lückenfüllen bei gemischten Gruppengrößen manchen Gruppen, im Fahrzeug nicht). Alle Zahlen sind **Modellannahmen** (erfundene Instanzen, Poisson-Ankünfte); „Takt“ ist ein Abfertigungsabstand
ohne Minutenangabe. Anwendungsbeispiel, keine Beratung; keine Aussage über reale Parks. Abgrenzung: `mehrplatz-auftraege-demo` (Aufträge halten ihre Server über die Laufzeit) und
`holding-demo` (wann fährt ein nicht volles Fahrzeug ab) rechnen verwandte Fragen; hier fährt das Fahrzeug im festen Takt als Ganzes.

Weiter unten: der Expander **🔧 Wie wir das erreichen – vollständiger Methodenvergleich**, **🚧 Annahmen, Grenzen und bekannte Probleme** und **📐 Mathematische Formulierung**.
"""

REGELN_TABELLE = """
| Regel | Was das Personal tut | Wer kann warten |
|---|---|---|
| **R1** der Reihe nach (Next Fit) | lädt vom Kopf der Schlange, solange die nächste Gruppe passt; passt sie nicht, fährt das Fahrzeug mit den freien Sitzen ab | jeder hinter einer Gruppe, die nicht mehr passt |
| **R2** Lücken füllen (First Fit) | geht die ganze Schlange in Ankunftsfolge durch und lädt jede Gruppe, die in die freien Sitze passt | große Gruppen, die von kleinen überholt werden |
| **R3** R1 plus Einzelfahrer-Schlange | Alleinreisende, die die Einzelfahrer-Schlange wählen (Anteil σ), warten dort und füllen nur Sitze, die die Hauptschlange übrig lässt | die Alleinreisenden der Einzelfahrer-Schlange |
| **R4** R2 plus Einzelfahrer-Schlange | wie R3, aber die Hauptschlange füllt Lücken | die Alleinreisenden der Einzelfahrer-Schlange |
| **Fenster D** | wie R2, aber das Personal sieht nur die ersten D wartenden Gruppen (D = 1 ist R1, D unendlich ist R2) | wer weiter hinten steht als D |
"""

EXAKT_TEXT = """
**Bei Dauerandrang rechnet die Demo „der Reihe nach“ exakt.** Zustand ist die Größe der ersten Gruppe des nächsten Fahrzeugs: Ein Fahrzeug, das mit einer Gruppe der Größe c beginnt, lädt
weiter, bis die nächste Gruppe nicht mehr passt; diese Gruppe beginnt das folgende Fahrzeug. Aus den Übergängen folgt die stationäre Verteilung der Startgruppe und daraus der Anteil
leerer Sitze sowie Personen und Gruppen je Fahrzeug.

**Grenzen der Last** (eigene Herleitung, nicht aus der Literatur): R1 ist stabil, wenn die Last unter (Personen je Fahrzeug bei Dauerandrang) / S liegt. Die Hauptschlange von R3 ist „der
Reihe nach“ ohne die Alleinreisenden der Einzelfahrer-Schlange; sie ist stabil, wenn die Gruppen je Takt, die in sie kommen, unter den Gruppen je Fahrzeug bei Dauerandrang (dieser
Verteilung) liegen. Die Einzelfahrer-Schlange selbst ist bei einer Last unter 1 stabil, solange die Hauptschlange stabil ist. Für R2 und R4 gibt es hier **keine exakte Grenze**: In der Messreihe (Last bis 90 %)
zeigte die Wachstumsprobe des Laufs, die für einen Beweis zu schwach ist, bei keinem Lauf von R2 oder R4 eine wachsende Schlange.
"""

SIM_TEXT = """
Je Lauf 30 000 Takte (die ersten 3 000 als Einschwingzeit und die letzten 2 000 nicht gewertet). Je Takt kommen Poisson-verteilt viele Gruppen an, ihre Ankunftszeit liegt gleichverteilt im Takt; die
vier Regeln sehen **dieselben Ankünfte** (gepaarte Vergleiche). Die Zufallszahlen kommen aus SplitMix64 (plattformfest). Die Wartezeit wird in acht Zeitpaketen gemittelt; der **Standardfehler**
ist die Streuung der Paketmittel geteilt durch die Wurzel aus acht, bei Vergleichen die der gepaarten Differenz. „Länger“ heißt: mehr als 3 Standardfehler und mehr als 5 %.
**Zähleinheiten:** „Takt“ = Abfahrtstakt minus Ankunftstakt; „stetig“ = Ende des Abfahrtstakts minus Ankunftszeit, das ist die Taktzahl plus (1 − u) mit der Ankunftszeit u im Takt. Die Differenz der
Regeln ist in beiden Zähleinheiten nahezu gleich, der Prozentwert nicht.
"""

FORMEL_HINWEIS = ("Das ist eine **Skizze des Ablaufs**, kein Optimierungsmodell: Es gibt keine Zielfunktion und keine Entscheidungsvariable außer der Regel. Nicht aufgeschrieben sind die Beladungsregeln als "
                  "Programm (siehe Tabelle im Methodenvergleich) und die Messgrößen der Simulation (Mittel über Zeitpakete).")

QUELLEN = """
* **Next Fit und First Fit** (Packen in Behälter) sind Lehrbuchstoff; die Demo `online-packen-demo` zeigt sie ohne Wartezeit. Hier wurde kein Original gelesen.
* **Einzelfahrer-Schlangen:** Zu ihnen wurde keine Quelle mit Zahlen gefunden (laut Planung nur ein Wikipedia-Artikel „Single rider“ ohne belastbare Zahlen, ein Patent als Verfahrensbeschreibung und ein
  Abstract, dessen Volltext nicht gelesen wurde). Die Sätze und Zahlen der Demo sind eigene Herleitungen und eigene Messungen. **Eine Aussage der Art „Einzelfahrer füllen 80 % der leeren Sitze“ steht hier
  nirgends und wird nicht gestützt.**
* **Neuheit:** Es wird nicht behauptet, dass etwas hier neu wäre; ob die Sätze in der Literatur stehen, wurde nicht gesucht.
"""

SAETZE = """
**Sätze** (selbst bewiesen, durch Läufe gestützt):

* **S1.** Bei gleichen Ankünften fährt jede Gruppe unter R2 nicht später ab als unter R1. *Beweis in Kürze:* Induktion über die Takte; die Schlange unter R2 ist eine Teilfolge der Schlange unter R1,
  und R2 lädt alle Gruppen, die R1 lädt, soweit R2 sie noch hat, plus eventuell mehr.
* **S2.** Die Hauptschlange von R3 ist R1 ohne die Alleinreisenden der Einzelfahrer-Schlange; jede Gruppe der Hauptschlange (Gruppen ab 2 Personen und Alleinreisende, die die Einzelfahrer-Schlange nicht wählen) fährt unter R3 nicht später ab als unter R1. *Beweis wie S1* (Entfernen von Gruppen schiebt bei
  „der Reihe nach“ keine Gruppe nach hinten).
* **Kein Satz:** R4 gegen R2 (in der Messreihe fahren einige Gruppen später ab) und R3 gegen R1 für die Alleinreisenden der Einzelfahrer-Schlange.
"""


# ----------------------------------------------------------------------------------------------------------------------- Texte mit Messzahlen
def grenzen_punkte(k) -> list[str]:
    """Die Punkte „Annahmen, Grenzen und bekannte Probleme“ (App und README wortgleich). `k`: ezf_frozen.Kennzahlen."""
    n = k.n_inst
    s75 = k.vgl("R4/R2", "kont", "s")[0.75]
    s75t = k.vgl("R4/R2", "takt", "s")[0.75]
    th1, th3 = k.theoretisch_instabil(0.9)
    e1, e3 = k.lauf_erkennt(0.9)      # Anschläge der Wachstumsprobe unter den th1 bzw. th3 Instanzen über der exakten Grenze
    r60 = k.vgl("R3/R1", "kont", "s")[0.6]
    r75 = k.vgl("R3/R1", "kont", "s")[0.75]
    r90 = k.vgl("R3/R1", "kont", "s")[0.9]
    ui = k.r1_ueber_grenze()
    pf = k.pfad("R4/R2", "g")
    ff = k.ff()
    sat = k.async_sat()
    return [
        "**Alle Zahlen sind Modellannahmen.** Erfundene Instanzen, Poisson-Ankünfte, ein Fahrgeschäft mit festem Takt; keine Park- oder Marktdaten, keine Aussage über reale Parks, keine Sicherheits- oder "
        "Gedränge-Empfehlung, keine Rechtsaussage. Anwendungsbeispiel, keine Beratung.",
        "**Der Takt ist kein Messwert.** Wie viele Minuten ein Takt dauert, ist nicht festgelegt; alle Wartezeiten stehen in Takten.",
        f"**Die Prozentzahlen hängen an der Instanzverteilung und an der Zähleinheit.** Die Messreihe zieht {n} Zufallsinstanzen (Sitze 6 bis 24, größte Gruppe 4 bis 8, Anteil der Alleinreisenden 0,10 bis 0,40, "
        f"Anteil der Paare 0,25 bis 0,50, Anteil σ der Einzelfahrer 0,5 oder 1) und liest Häufigkeiten über diese Instanzen, keine Wahrscheinlichkeiten und keine Häufigkeiten in echten Parks. Dieselben {n} Instanzen "
        f"geben für Alleinreisende unter R4 gegen R2 bei Last 75 % im Median {z(s75['q'][1], 0)} % (stetig) bzw. {z(s75t['q'][1], 0)} % (Takt) der Wartezeit unter R2.",
        f"**Vergleiche gelten nur unter den Grenzen.** Bei nomineller Last 90 % liegt R1 in {th1} von {n} Instanzen über seiner exakten Grenze (R3: {th3}); die Wachstumsprobe des Laufs erkennt davon nur {e1} bzw. {e3}. "
        f"Ausgewertet werden deshalb nur Instanzen, deren Last mindestens 5 % (relativ) unter der kleineren der beiden Grenzen liegt: bei Last 90 % sind das {k.unter(0.9)} von {n}.",
        f"**Die Einzelfahrer-Schlange verkürzt die Wartezeit der Alleinreisenden nicht verlässlich.** Unter den Grenzen warten Alleinreisende unter R3 bei Last 60 % in {r60['a_laenger']} von {r60['n']} Instanzen länger als unter R1 und in {r60['b_laenger']} kürzer "
        f"(Median {z(r60['q'][1], 0)} %, stetig), bei Last 75 % in {r75['a_laenger']} von {r75['n']} länger und in {r75['b_laenger']} kürzer, bei Last 90 % (nur {r90['n']} Instanzen unter den Grenzen) in {r90['a_laenger']} länger und in {r90['b_laenger']} kürzer. "
        f"Besonders deutlich ist der Gewinn dort, wo R1 über seiner Grenze liegt: in den {ui['n']} Instanzen bei Last 90 % warten Alleinreisende unter R3 in {ui['kuerzer']} kürzer (Median {z(ui['median'], 0)} % der Wartezeit unter R1); dort wächst die Wartezeit unter R1 mit der Laufzeit (exakte Grenze), und das gemessene Mittel ist kein gültiger Vergleichswert. "
        f"In {th3} dieser Instanzen liegt auch R3 über seiner Grenze, dort gilt das ebenso für R3.",
        f"**R4 gegen R2 ist kein Satz.** Im Pfadvergleich bei gleichen Ankünften (Last 75 %, {pf['n']} Instanzen) fahren unter R4 im Mittel {z(100 * pf['spaet_mittel'], 2)} % der Personen in Gruppen später ab als unter R2 "
        f"(höchstens {z(100 * pf['spaet_max'], 2)} % in einer Instanz).",
        "**S1 und S2 gelten für das Fahrzeug im Takt**, nicht für ein Modell, in dem Plätze einzeln frei werden (Reiter 3).",
        f"**Für R2 und R4 gibt es keine exakte Grenze.** Die Dauerandrang-Probe von First Fit ({ff['n']} Instanzen) lässt im Mittel {z(ff['mittel'], 3)} Sitze je Fahrzeug leer, höchstens {z(ff['max'], 2)} (endliche Schlange von "
        f"4 S + 10 Gruppen); in {ff['ueber_001']} Instanzen sind es mehr als 0,01 Sitze. Das ist keine Grenze, nur eine Probe.",
        "**Die Wahl der Schlange ist fest** (Anteil σ), nicht nach der Wartezeit; ein Spiel, in dem Besucher die kürzere Schlange wählen, ist nicht gerechnet. Auch keine Abfahrt nach Zeit oder Füllstand, keine "
        "Trennung von Gruppen, keine Laufwege.",
        "**Nur Mittelwerte.** Wartezeit-Tails (seltene sehr lange Wartezeiten) sind nicht gemessen; die Gruppenverteilung stammt aus keiner gelesenen Quelle und ist nicht „typisch“ für irgendeinen Park.",
        "**Fenster D:** Das kleinste D mit mindestens 95 % des Gewinns wird auf einem Zufallsstrom gewählt und auf einem anderen bewertet; die Zahlen gelten für die gezogenen Instanzen und die mittlere Wartezeit aller Personen, nicht für Tails.",
        f"**Reiter 3 ist eine eigene Umsetzung eines Gegenmodells.** Ob es dem Modell von `mehrplatz-auftraege-demo` im Einzelnen entspricht, wurde nicht Zeile für Zeile verglichen. Bei Dauerrückstand und fester Laufzeit weicht "
        f"die Auslastung des Gegenmodells in {sat['n']} Instanzen um {z(sat['fest'][0], 2)} bis {z(sat['fest'][2], 2)} Prozentpunkte von der exakten Rechnung des Fahrzeugs ab (Median {z(sat['fest'][1], 2)}); die Messung selbst streut (nicht eigens bestimmt).",
    ]


def grenzen_text(k) -> str:
    return "\n".join(f"* {p}" for p in grenzen_punkte(k)) + "\n"


def befunde_zeilen(k) -> list[tuple[str, str]]:
    """Frage / Befund der README (jede Zahl steht in tests/test_claims.py)."""
    n = k.n_inst
    lq = k.leer_q()
    g = k.grenzen()
    s75 = k.vgl("R4/R2", "kont", "s")[0.75]
    g75 = k.vgl("R4/R2", "kont", "g")[0.75]
    s75t = k.vgl("R4/R2", "takt", "s")[0.75]
    s90 = k.vgl("R4/R2", "kont", "s")[0.9]
    d75, n75 = k.abs_median("R4", "R2", "takt", "s", 0.75, 1.0)
    d90, n90 = k.abs_median("R4", "R2", "takt", "s", 0.9, 1.0)
    r60 = k.vgl("R3/R1", "kont", "s")[0.6]
    r75 = k.vgl("R3/R1", "kont", "s")[0.75]
    r90 = k.vgl("R3/R1", "kont", "s")[0.9]
    r90g =k.vgl("R3/R1", "kont", "g")[0.9]
    f75, f90 = k.fenster(0.75), k.fenster(0.9)
    ap = k.async_pfad()
    pf3 = k.pfad("R3/R1", "g")
    pf2 = k.pfad("R2/R1", "g")
    return [
        ("Wie viele Sitze lässt „der Reihe nach“ bei Dauerandrang leer?",
         f"Im Median {z(lq[1], 1)} % (10 / 90 %: {z(lq[0], 1)} / {z(lq[2], 1)}) über {n} Zufallsinstanzen; Handbeispiel Sitze 3, Einzelne und Paare je 1/2: genau 1/7 = {z(100 / 7, 2)} % (E1)."),
        (f"Bis zu welcher Last hält die Schlange? ({g['n']} Zufallsinstanzen, exakt)",
         f"Grenze von R1 im Median {z(g['r1_q'][1], 3)} (10 / 90 %: {z(g['r1_q'][0], 3)} / {z(g['r1_q'][2], 3)}), mit Einzelfahrer-Schlange (R3) {z(g['r3_q'][1], 3)} ({z(g['r3_q'][0], 3)} / {z(g['r3_q'][2], 3)}); "
         f"R3 höher in {g['r3_hoeher']} von {g['n']}, Gewinn im Median {z(g['gewinn_median'], 1)} Prozentpunkte, höchstens {z(g['gewinn_max'], 1)}, mindestens {z(g['gewinn_min'], 1)} (E3)."),
        (f"Wer wartet länger unter R4 als unter R2? (Last 75 %, {s75['n']} Instanzen unter den Grenzen)",
         f"Alleinreisende im Median {z(s75['q'][1], 0)} % der Wartezeit unter R2 (stetig; in Takten {z(s75t['q'][1], 0)} %), länger in {s75['a_laenger']} von {s75['n']}; absolut im Median {z(d75, 2)} Takte mehr ({n75} Instanzen mit σ = 1). "
         f"Personen in Gruppen im Median {z(g75['q'][1], 0)} % (stetig), unter R2 länger in {g75['b_laenger']} von {g75['n']} (E2)."),
        (f"Dasselbe bei Last 90 % ({s90['n']} Instanzen unter den Grenzen)",
         f"Alleinreisende im Median {z(s90['q'][1], 0)} % (stetig), absolut {z(d90, 1)} Takte mehr ({n90} Instanzen mit σ = 1), länger in {s90['a_laenger']} von {s90['n']}."),
        ("Bringt die Einzelfahrer-Schlange den Alleinreisenden etwas? (R3 gegen R1)",
         f"Bei Last 90 % nein (nur {r90['n']} Instanzen unter den Grenzen): Alleinreisende warten im Median {z(r90['q'][1], 0)} % der Zeit unter R1, länger in {r90['a_laenger']}, kürzer in {r90['b_laenger']}; "
         f"Personen in Gruppen {z(r90g['q'][1], 0)} %, kürzer in {r90g['b_laenger']} von {r90g['n']}. Bei Last 60 % und 75 % gemischt: Alleinreisende länger in {r60['a_laenger']} bzw. {r75['a_laenger']}, kürzer in {r60['b_laenger']} bzw. {r75['b_laenger']} "
         f"{'je von ' + str(r60['n']) if r60['n'] == r75['n'] else 'von ' + str(r60['n']) + ' bzw. ' + str(r75['n'])} Instanzen (siehe Grenzen) (E2)."),
        ("Reicht ein kurzer Blick nach vorn? (Fenster D)",
         f"Last 75 % ({f75['n']} Instanzen): D = 3 erreicht im Median {z(100 * f75['q'][3][1], 0)} % der Verbesserung von R1 zu R2, D = 5 {z(100 * f75['q'][5][1], 0)} %. "
         f"Last 90 % ({f90['n']} Instanzen): D = 3 {z(100 * f90['q'][3][1], 0)} %, D = 5 {z(100 * f90['q'][5][1], 0)} % (E2, Fenster)."),
        ("Schadet Lückenfüllen im Fahrzeug jemandem?",
         f"Bei gleichen Ankünften fährt unter R2 keine Gruppe später ab als unter R1: {z(100 * pf2['spaet_mittel'], 2)} % in {pf2['n']} Instanzen (Satz S1). Unter R3 gegen R1 gilt dasselbe für Gruppen "
         f"({z(100 * pf3['spaet_mittel'], 2)} %; Satz S2) (E4)."),
        (f"… und im Rechenzentrum-Modell? (Last 75 %, {ap['n']} Instanzen)",
         f"Später starten im Mittel {z(100 * ap['fest']['mittel'], 1)} % der Gruppen (feste Laufzeit) bzw. {z(100 * ap['exp']['mittel'], 1)} % (exponentielle Laufzeit), in {ap['fest']['inst']} bzw. {ap['exp']['inst']} von {ap['n']} Instanzen "
         f"mindestens eine Gruppe; Fahrzeug im Takt: {z(100 * ap['takt']['mittel'], 1)} % (E4)."),
    ]


def befunde_tabelle(k) -> str:
    kopf = "| Frage | Befund |\n|---|---|\n"
    return kopf + "\n".join(f"| {f} | {b} |" for f, b in befunde_zeilen(k)) + "\n"


def zaehleinheit_text(k) -> str:
    """Absatz zur Zähleinheit: dieselben Instanzen, zwei Prozentzahlen."""
    s_k = k.vgl("R4/R2", "kont", "s")
    s_t = k.vgl("R4/R2", "takt", "s")
    return (f"**Dieselbe Messung, zwei Prozentzahlen.** Alleinreisende warten unter R4 im Median {z(s_k[0.75]['q'][1], 0)} % der Zeit unter R2 (stetig) oder {z(s_t[0.75]['q'][1], 0)} % (Takt) bei Last 75 %, "
            f"{z(s_k[0.9]['q'][1], 0)} % oder {z(s_t[0.9]['q'][1], 0)} % bei Last 90 %: dieselben Instanzen, nur die Zähleinheit ist eine andere. Die Differenz zweier Regeln ist in beiden Zähleinheiten nahezu gleich (Unterschied je Instanz höchstens 0,001 Takte); verändert wird nur die Bezugsgröße, durch die geteilt wird.")
