# Einzelfahrer: Wer wartet, wenn Lücken gefüllt werden? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-einzelfahrer-demo.streamlit.app/)**

Fall-Demo für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (`demos.html`). *Anwendungsbeispiel, keine Beratung; alle Daten sind erfunden.*

Ein **erfundenes Fahrgeschäft**: Das Fahrzeug mit **S Sitzen** fährt in **jedem Takt** als Ganzes ab, auch fast leer. Besucher kommen in **Gruppen** und fahren zusammen. Passt die nächste Gruppe der
Schlange nicht mehr in die freien Sitze, bleiben Sitze leer (Regel **R1 „der Reihe nach“**, englisch Next Fit), oder das Personal zieht eine spätere, kleinere Gruppe vor (**R2 „Lücken füllen“**,
First Fit), und Alleinreisende können in eine eigene **Einzelfahrer-Schlange** (englisch single-rider line) gehen, die nur die übrigen Sitze füllt (**R3** = R1 plus Einzelfahrer-Schlange, **R4** = R2 plus
Einzelfahrer-Schlange). Drei Reiter: *Regeln im Vergleich* (wer wartet wie lange), *Grenze der Last* (wie viele Sitze „der Reihe nach“ leer lässt und bis zu welcher Last die Schlange hält; beides
**exakt** gerechnet) und *Gegenfall: Lücken füllen im Rechenzentrum* (dort schadet Lückenfüllen bei gemischten Gruppengrößen manchen Gruppen, im Fahrzeug nicht). Die Läufe sind Simulationen mit plattformfestem Zufall (SplitMix64; die Tests sind unter Windows und Linux (Python 3.12) grün, für andere Bibliotheksstände nicht geprüft).

## Warum dieses Problem

Eine Gruppe von drei passt nicht mehr in die Reihe, ein Sitz bleibt leer: Wer darf ihn füllen, und wer zahlt dafür? Die Kernfragen: **Wie viele Sitze gehen bei „der Reihe nach“ verloren? Wer wartet länger,
wenn Lücken gefüllt werden, und wer kürzer? Bis zu welcher Last hält die Schlange, mit und ohne Einzelfahrer-Schlange? Schadet Lückenfüllen jemandem?** Die Demo zeigt auch die Fälle, in denen die einfache
Antwort („Einzelfahrer füllen die Lücken, alle gewinnen“) nicht stimmt.

## Befunde und Korrekturen

Die Zahlen unten stammen aus dem Code dieser Demo (gefrorene Messreihen mit Erzeuger und `--check`), nicht aus der Planung. Abweichungen der gebauten Demo vom Plan:

* **Die Wachstumsprobe des Laufs ist schwächer als die exakte Grenze.** Die eigene Probe (Schlange im letzten Viertel über 1,5-mal dem dritten Viertel plus 2 Sitze) erkennt bei Last 90 % von 99 Instanzen
  über der exakten Grenze von R1 nur 10 (R3: 6 von 37), weil ein gleichmäßiges Wachstum das Verhältnis 1,5 nicht erreicht. Für Aussagen über Stabilität gilt deshalb die exakte Grenze; die App zeigt
  zusätzlich den **Zuwachs** der Schlange je Takt, der über der Grenze bei R1 gleich (Last minus Grenze) mal Sitze ist; bei R3 ist er um den Personenanteil der Einzelfahrer-Schlange kleiner, weil nur die Hauptschlange wächst.
* **Vergleiche nur unter den Grenzen.** Mittelwerte einer Schlange, die über ihrer Grenze liegt, hängen von der Laufzeit ab; die Demo vergleicht nur Läufe, deren Last mindestens 5 % (relativ) unter der kleineren der beiden exakten Grenzen liegt.
* **Gleichzeitig endende Aufträge im Gegenmodell.** Die erste Fassung gab Plätze gleichzeitig endender Aufträge einzeln frei; dann konnte bei fester Laufzeit ein späterer, kleinerer Auftrag vor einem
  früheren, größeren starten, obwohl beide Plätze im selben Augenblick frei wurden. Jetzt werden sie gemeinsam freigegeben, und die Messreihe des Gegenmodells wurde danach noch einmal gerechnet.
* **Gruppen nur bis zur Sitzzahl.** Die Mischungen werden auf Gruppen mit höchstens S Personen gekürzt und neu normiert; bei kleinen Sitzzahlen ändert das die Mischung.
* **„Gewinn für Alleinreisende nur dort, wo R1 über seiner Grenze liegt“** stand so im Plan; die Demo formuliert es als Messbefund über die 260 Instanzen (siehe „Ehrliche Grenzen“), nicht als Satz: unter den Grenzen ist der Effekt je nach Last gemischt, besonders deutlich ist der Gewinn über der Grenze von R1.

## Modell

Je Takt kommen Poisson-verteilt viele Gruppen an (Mittel λ), ihre Größe g folgt einer **Gruppenmischung** (feste, erfundene Anteile), die Ankunftszeit u liegt gleichverteilt im Takt. Die **Last** ρ ist die
Zahl der Personen je Takt geteilt durch S; λ = ρ·S / (mittlere Gruppe). Ein Fahrzeug mit S Sitzen fährt in **jedem** Takt als Ganzes ab. Alleinreisende wählen die Einzelfahrer-Schlange mit der festen Wahrscheinlichkeit σ.
Die **Wartezeit** gibt es in zwei Zähleinheiten, beide immer benannt: „Takt“ = Abfahrtstakt minus Ankunftstakt, „stetig“ = Ende des Abfahrtstakts minus Ankunftszeit = Taktzahl plus (1 − u). Gewertet wird nach
Personen (eine Gruppe von drei zählt dreifach), getrennt nach **Alleinreisenden**, **Personen in Gruppen** (g ≥ 2) und allen Personen. „Takt“ ist ein Abfertigungsabstand; wie viele Minuten das sind, ist nicht festgelegt.

**Exakt gerechnet** wird „der Reihe nach“ bei **Dauerandrang** (unendlich lange Schlange): Zustand ist die Größe der ersten Gruppe des nächsten Fahrzeugs, daraus folgen die stationäre Verteilung, der Anteil leerer Sitze
sowie Personen und Gruppen je Fahrzeug. Daraus kommen die **Grenzen der Last**: ρ₁ = Personen je Fahrzeug / S; die Hauptschlange von R3 ist R1 ohne die Alleinreisenden der Einzelfahrer-Schlange (Identität, getestet),
ρ₃ = min(1, Gruppen je Fahrzeug · mittlere Gruppe / (S · Anteil der Gruppen in der Hauptschlange)); die Einzelfahrer-Schlange selbst ist bei Last unter 1 stabil. Herleitung und Formeln stehen im Expander 📐 der App,
mit Lesehilfe (eine Skizze des Ablaufs, kein Optimierungsmodell). Für R2 und R4 gibt es **keine exakte Grenze**.

**Sätze** (selbst bewiesen, durch Läufe gestützt, kein Literaturwert): **S1** Bei gleichen Ankünften fährt jede Gruppe unter R2 nicht später ab als unter R1. **S2** Jede Gruppe der Hauptschlange (Gruppen ab 2 Personen und Alleinreisende, die die Einzelfahrer-Schlange nicht wählen) fährt unter R3 nicht später ab als unter R1.
Dagegen ist **R4 gegen R2 kein Satz**, und für die Alleinreisenden der Einzelfahrer-Schlange ist **R3 gegen R1 kein Satz** (Gegenbeispiele sind im Test gefunden).

## Methodik

| Regel | Was das Personal tut | Wer kann warten |
|---|---|---|
| **R1** der Reihe nach (Next Fit) | lädt vom Kopf der Schlange, solange die nächste Gruppe passt; passt sie nicht, fährt das Fahrzeug mit den freien Sitzen ab | jeder hinter einer Gruppe, die nicht mehr passt |
| **R2** Lücken füllen (First Fit) | geht die ganze Schlange in Ankunftsfolge durch und lädt jede Gruppe, die in die freien Sitze passt | große Gruppen, die von kleinen überholt werden |
| **R3** R1 plus Einzelfahrer-Schlange | Alleinreisende, die die Einzelfahrer-Schlange wählen (Anteil σ), warten dort und füllen nur Sitze, die die Hauptschlange übrig lässt | die Alleinreisenden der Einzelfahrer-Schlange |
| **R4** R2 plus Einzelfahrer-Schlange | wie R3, aber die Hauptschlange füllt Lücken | die Alleinreisenden der Einzelfahrer-Schlange |
| **Fenster D** | wie R2, aber das Personal sieht nur die ersten D wartenden Gruppen (D = 1 ist R1, D unendlich ist R2) | wer weiter hinten steht als D |

Alle Regeln sehen **dieselben Ankünfte** (gepaarte Vergleiche). Je Lauf 30 000 Takte, davon die ersten 3 000 als Einschwingzeit und die letzten 2 000 nicht gewertet (dort sind Ankünfte noch nicht abgefahren);
die Wartezeit wird in 8 Zeitpaketen gemittelt, der **Standardfehler** ist die Streuung der Paketmittel geteilt durch die Wurzel aus 8, bei Vergleichen die der gepaarten Differenz. „Länger“ heißt:
mehr als 3 Standardfehler und mehr als 5 %. Die **gefrorenen Messreihen** (`data/`) sind 260 Zufallsinstanzen (Sitze 6 bis 24, Gruppenmischungen und σ gezogen) bei den Lasten 60, 75 und 90 %
(Raster), 2000 Zufallsinstanzen für die exakten Grenzen, 200 für die Dauerandrang-Probe von First Fit, je 40 Instanzen unter den Grenzen für das Fenster D, 30 für den Pfadvergleich und 24 bzw. 40 für das
Gegenmodell; `tools/ezf_make_frozen.py` erzeugt sie und prüft sie mit `--check`. Reiter 3 rechnet live mit etwa 8 000 Gruppen.

## Befunde (gemessen, keine Behauptungen)

| Frage | Befund |
|---|---|
| Wie viele Sitze lässt „der Reihe nach“ bei Dauerandrang leer? | Im Median 8,4 % (10 / 90 %: 4,2 / 15,5) über 260 Zufallsinstanzen; Handbeispiel Sitze 3, Einzelne und Paare je 1/2: genau 1/7 = 14,29 % (E1). |
| Bis zu welcher Last hält die Schlange? (2000 Zufallsinstanzen, exakt) | Grenze von R1 im Median 0,915 (10 / 90 %: 0,845 / 0,958), mit Einzelfahrer-Schlange (R3) 0,978 (0,886 / 1,000); R3 höher in 2000 von 2000, Gewinn im Median 4,7 Prozentpunkte, höchstens 14,5, mindestens 0,8 (E3). |
| Wer wartet länger unter R4 als unter R2? (Last 75 %, 260 Instanzen unter den Grenzen) | Alleinreisende im Median 144 % der Wartezeit unter R2 (stetig; in Takten 301 %), länger in 260 von 260; absolut im Median 0,46 Takte mehr (131 Instanzen mit σ = 1). Personen in Gruppen im Median 92 % (stetig), unter R2 länger in 214 von 260 (E2). |
| Dasselbe bei Last 90 % (56 Instanzen unter den Grenzen) | Alleinreisende im Median 283 % (stetig), absolut 2,1 Takte mehr (30 Instanzen mit σ = 1), länger in 56 von 56. |
| Bringt die Einzelfahrer-Schlange den Alleinreisenden etwas? (R3 gegen R1) | Bei Last 90 % nein (nur 56 Instanzen unter den Grenzen): Alleinreisende warten im Median 141 % der Zeit unter R1, länger in 42, kürzer in 6; Personen in Gruppen 59 %, kürzer in 56 von 56. Bei Last 60 % und 75 % gemischt: Alleinreisende länger in 67 bzw. 88, kürzer in 69 bzw. 134 je von 260 Instanzen (siehe Grenzen) (E2). |
| Reicht ein kurzer Blick nach vorn? (Fenster D) | Last 75 % (40 Instanzen): D = 3 erreicht im Median 91 % der Verbesserung von R1 zu R2, D = 5 98 %. Last 90 % (40 Instanzen): D = 3 84 %, D = 5 95 % (E2, Fenster). |
| Schadet Lückenfüllen im Fahrzeug jemandem? | Bei gleichen Ankünften fährt unter R2 keine Gruppe später ab als unter R1: 0,00 % in 30 Instanzen (Satz S1). Unter R3 gegen R1 gilt dasselbe für Gruppen (0,00 %; Satz S2) (E4). |
| … und im Rechenzentrum-Modell? (Last 75 %, 24 Instanzen) | Später starten im Mittel 9,9 % der Gruppen (feste Laufzeit) bzw. 9,9 % (exponentielle Laufzeit), in 24 bzw. 24 von 24 Instanzen mindestens eine Gruppe; Fahrzeug im Takt: 0,0 % (E4). |

**Dieselbe Messung, zwei Prozentzahlen.** Alleinreisende warten unter R4 im Median 144 % der Zeit unter R2 (stetig) oder 301 % (Takt) bei Last 75 %, 283 % oder 517 % bei Last 90 %: dieselben Instanzen, nur die Zähleinheit ist eine andere. Die Differenz zweier Regeln ist in beiden Zähleinheiten nahezu gleich (Unterschied je Instanz höchstens 0,001 Takte); verändert wird nur die Bezugsgröße, durch die geteilt wird.

Jede Zahl der Tabelle steht in `tests/test_claims.py`; die Zahlen sind Häufigkeiten über erfundene Zufallsinstanzen, keine Wahrscheinlichkeiten und keine Häufigkeiten in echten Parks.

## Ehrliche Grenzen

* **Alle Zahlen sind Modellannahmen.** Erfundene Instanzen, Poisson-Ankünfte, ein Fahrgeschäft mit festem Takt; keine Park- oder Marktdaten, keine Aussage über reale Parks, keine Sicherheits- oder Gedränge-Empfehlung, keine Rechtsaussage. Anwendungsbeispiel, keine Beratung.
* **Der Takt ist kein Messwert.** Wie viele Minuten ein Takt dauert, ist nicht festgelegt; alle Wartezeiten stehen in Takten.
* **Die Prozentzahlen hängen an der Instanzverteilung und an der Zähleinheit.** Die Messreihe zieht 260 Zufallsinstanzen (Sitze 6 bis 24, größte Gruppe 4 bis 8, Anteil der Alleinreisenden 0,10 bis 0,40, Anteil der Paare 0,25 bis 0,50, Anteil σ der Einzelfahrer 0,5 oder 1) und liest Häufigkeiten über diese Instanzen, keine Wahrscheinlichkeiten und keine Häufigkeiten in echten Parks. Dieselben 260 Instanzen geben für Alleinreisende unter R4 gegen R2 bei Last 75 % im Median 144 % (stetig) bzw. 301 % (Takt) der Wartezeit unter R2.
* **Vergleiche gelten nur unter den Grenzen.** Bei nomineller Last 90 % liegt R1 in 99 von 260 Instanzen über seiner exakten Grenze (R3: 37); die Wachstumsprobe des Laufs erkennt davon nur 10 bzw. 6. Ausgewertet werden deshalb nur Instanzen, deren Last mindestens 5 % (relativ) unter der kleineren der beiden Grenzen liegt: bei Last 90 % sind das 56 von 260.
* **Die Einzelfahrer-Schlange verkürzt die Wartezeit der Alleinreisenden nicht verlässlich.** Unter den Grenzen warten Alleinreisende unter R3 bei Last 60 % in 67 von 260 Instanzen länger als unter R1 und in 69 kürzer (Median 102 %, stetig), bei Last 75 % in 88 von 260 länger und in 134 kürzer, bei Last 90 % (nur 56 Instanzen unter den Grenzen) in 42 länger und in 6 kürzer. Besonders deutlich ist der Gewinn dort, wo R1 über seiner Grenze liegt: in den 99 Instanzen bei Last 90 % warten Alleinreisende unter R3 in 99 kürzer (Median 1 % der Wartezeit unter R1); dort wächst die Wartezeit unter R1 mit der Laufzeit (exakte Grenze), und das gemessene Mittel ist kein gültiger Vergleichswert. In 37 dieser Instanzen liegt auch R3 über seiner Grenze, dort gilt das ebenso für R3.
* **R4 gegen R2 ist kein Satz.** Im Pfadvergleich bei gleichen Ankünften (Last 75 %, 30 Instanzen) fahren unter R4 im Mittel 0,75 % der Personen in Gruppen später ab als unter R2 (höchstens 2,09 % in einer Instanz).
* **S1 und S2 gelten für das Fahrzeug im Takt**, nicht für ein Modell, in dem Plätze einzeln frei werden (Reiter 3).
* **Für R2 und R4 gibt es keine exakte Grenze.** Die Dauerandrang-Probe von First Fit (200 Instanzen) lässt im Mittel 0,006 Sitze je Fahrzeug leer, höchstens 0,19 (endliche Schlange von 4 S + 10 Gruppen); in 26 Instanzen sind es mehr als 0,01 Sitze. Das ist keine Grenze, nur eine Probe.
* **Die Wahl der Schlange ist fest** (Anteil σ), nicht nach der Wartezeit; ein Spiel, in dem Besucher die kürzere Schlange wählen, ist nicht gerechnet. Auch keine Abfahrt nach Zeit oder Füllstand, keine Trennung von Gruppen, keine Laufwege.
* **Nur Mittelwerte.** Wartezeit-Tails (seltene sehr lange Wartezeiten) sind nicht gemessen; die Gruppenverteilung stammt aus keiner gelesenen Quelle und ist nicht „typisch“ für irgendeinen Park.
* **Fenster D:** Das kleinste D mit mindestens 95 % des Gewinns wird auf einem Zufallsstrom gewählt und auf einem anderen bewertet; die Zahlen gelten für die gezogenen Instanzen und die mittlere Wartezeit aller Personen, nicht für Tails.
* **Reiter 3 ist eine eigene Umsetzung eines Gegenmodells.** Ob es dem Modell von `mehrplatz-auftraege-demo` im Einzelnen entspricht, wurde nicht Zeile für Zeile verglichen. Bei Dauerrückstand und fester Laufzeit weicht die Auslastung des Gegenmodells in 40 Instanzen um -0,35 bis 1,13 Prozentpunkte von der exakten Rechnung des Fahrzeugs ab (Median -0,01); die Messung selbst streut (nicht eigens bestimmt).

## Verifikation

* **Kern (exakt):** Next Fit bei Dauerandrang gegen eine **Aufzählung in Brüchen** mit Gauß-Verfahren (`tests/test_oracle_einzelfahrer.py`, `tests/test_handbeispiele.py`); Handbeispiel Sitze 3: genau 1/7;
  Sitze 4, Einzelne 1/5 und Dreier 4/5: Grenzen 442/549 und 13/16.
* **Orakel-Tests** (`tests/test_oracle_einzelfahrer.py`): die Simulation aller vier Regeln gegen eine **exakte Markow-Kette** mit abgeschnittenen Schlangen (`tests/kette.py`, Wartezeit über den Satz von Little,
  fünf Fälle, jeweils innerhalb von 5 Standardfehlern); ein Gegentest zeigt, dass die Abschneidung die Wartezeit spürbar ändert; die exakten Grenzen gegen Läufe 4 Prozentpunkte darunter und darüber (Steigung der Schlange);
  das Gegenmodell gegen eine **schlichte Listenfassung**; Sätze S1 und S2 auf 10 000 kleinen Zufallsströmen mit gefundenen Gegenbeispielen für R4 gegen R2 und R3 gegen R1; Erhaltung (Auslastung gleich Last).
* **Handbeispiele H1 bis H5** (`tests/test_handbeispiele.py`): Next Fit gesättigt in Brüchen; fünf Gruppen, vier Regeln, von Hand und in einer zweiten Umsetzung; die Identität R3 = R1 ohne Einzelfahrer; die Zähleinheit; die Grenzen.
* **Zufall:** `ezf_rng.py` ist eine Kopie der Vorlage des Portfolios (SplitMix64); `ezf_zufall.py` zieht daraus Poisson (Umkehrung der Verteilungsfunktion mit einer Tafel aus `decimal`), Exponential- und Gruppengrößen;
  Anker, Häufigkeiten gegen scipy (`tests/test_zufall.py`).
* **Claims:** jede Zahl der Tabelle „Befunde“ in `tests/test_claims.py`; die Grenzen und die Befunde der App stehen wortgleich in der README (`tests/test_readme.py`); `tests/test_frozen.py` rechnet die gefrorenen Dateien nach.
* **Verdikte** (`tests/test_verdicts.py`): jede Schwelle und jede genannte Zahl an von Hand gesetzten Werten.
* **Presets, Layout, Oberfläche:** vollständig, innerhalb der Reglergrenzen; Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben; AppTest-Rauchtest in allen drei Ansichten mit allen Presets und Mischungen.
* **Nicht geprüft:** ein Lauf im Browser, andere Bibliotheksstände als beim Linux-Lauf (Python 3.12, Neu-Rechnen als Band), die Erklärseite und die Quellen im Original.

## Tests

239 Tests (ein Rechenkern, die Messreihen werden nur stichprobenweise nachgerechnet), darunter:

- **Orakel** (`tests/test_oracle_einzelfahrer.py`, jeweils ein anderer Rechenweg): Kette gegen Simulation, Aufzählung in Brüchen, Grenzen gegen Läufe, Gegenmodell gegen Listenfassung, Sätze S1 und S2, Erhaltung.
- **Handbeispiele** (`tests/test_handbeispiele.py`): H1 bis H5.
- **Kern** (`tests/test_algorithm.py`, `tests/test_edge_cases.py`, `tests/test_zufall.py`): Einheiten an der Mini-Instanz, Randfälle (kleinste und größte Sitzzahl, Gruppe so groß wie das Fahrzeug, σ an den Grenzen), Zufall.
- **Zahl → Test** (`tests/test_claims.py`, `tests/test_frozen.py`): jede Zahl der Tabelle „Befunde“, die gefrorenen Dateien gegen eine Neurechnung.
- **Verdikte** (`tests/test_verdicts.py`): jede Schwelle und jede genannte Zahl.
- **Oberfläche:** Presets (`tests/test_presets.py`), Layout (`tests/test_layout.py`), AppTest (`tests/test_app.py`, `tests/test_app_ansichten.py`), Footer, Laufzeit-Importe, `modul_frisch`, README (`tests/test_readme.py`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: drei Reiter, Expander „Wie wir das erreichen“, „Annahmen, Grenzen und bekannte Probleme“, „Mathematische Formulierung“ |
| `data/` | gefrorene Messreihen (Raster, Grenzen, Fenster D, Pfadvergleich, Gegenmodell) als JSON |
| `ezf_algorithm.py` | Simulation: vier Regeln und Fenster D, Zeitpakete, Zuwachs und Wachstumsprobe |
| `ezf_async.py` | Gegenmodell für Reiter 3: Aufträge halten ihre Plätze über die Laufzeit |
| `ezf_constants.py` | Regler-Grenzen, feste Annahmen, Gruppenmischungen, Farben, Presets |
| `ezf_evaluation.py` | Kennzahlen, gepaarte Vergleiche, Live-Lauf und Verdikte |
| `ezf_exakt.py` | exakte Kette: Next Fit bei Dauerandrang und Grenzen der Last |
| `ezf_frozen.py` | gefrorene Messungen und ihre Auswertung (`Kennzahlen`) |
| `ezf_handbeispiel.py` | das Handbeispiel mit fünf Gruppen |
| `ezf_layout.py` | fester Kopf (Stylesheet) |
| `ezf_presets.py` | Permalink, Presets (Schnellstart, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `ezf_rng.py` | SplitMix64 (Kopie der Vorlage des Portfolios) |
| `ezf_scenario.py` | Gruppenmischungen, Last, Ankunftsströme |
| `ezf_texts.py` | Texte der App und der README (Einleitung, Erklärtabellen, Befunde, Grenzen) |
| `ezf_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `ezf_zufall.py` | Zufallsströme (Poisson, Exponential, Gruppengrößen) aus SplitMix64 |
| `modul_frisch.py` | lädt Hilfsmodule nach einem Update neu (Streamlit Cloud) |
| `README.md` | diese Datei |
| `BAUSTAND.md` | Bauprotokoll: gebaute Teile, Abweichungen, Befehle zum Neurechnen |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (Orakel-Tests) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/ezf_make_frozen.py` | erzeugt und prüft die gefrorenen Dateien |
| `tests/` | Kern, Orakel, Handbeispiele, Claims, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe, README |

## Bewusst nicht umgesetzt

* **Nachbar-Demos, die verwandte Fragen rechnen:** `mehrplatz-auftraege-demo` (Aufträge halten mehrere Server über ihre Laufzeit; hier nur als Gegenmodell in Reiter 3, eigene Umsetzung), `holding-demo` (wann fährt ein
  nicht volles Fahrzeug ab), `priority-queue-demo` (Vorrang in Warteschlangen), `restaurant-tischmix-demo` (Gruppen und Tische) und `online-packen-demo` (Next Fit und First Fit ohne Wartezeit).
* **Die Wahl der Schlange als Spiel:** die Besucher wählen nach der Wartezeit; hier ist σ fest.
* **Abfahrt nach Zeit oder Füllstand:** das Fahrzeug fährt in jedem Takt.
* **Reservierung und Schnellpass, Gruppen trennen, Laufwege, Störungen und Ausfälle, mehrere Fahrgeschäfte:** nicht modelliert.
* **Der Takt in Minuten:** nicht festgelegt, nicht gerechnet.
* **Echte Daten, Aussagen über reale Parks, Sicherheits- oder Gedränge-Empfehlungen, Rechtsaussagen:** nicht Teil dieser Demo.
* **Wartezeit-Tails:** nur Mittelwerte.
* **PDF-Export und Rückmeldungs-Knöpfe:** keine; die Adresszeile spiegelt die Konfiguration.

## Quellen

| Quelle | Gelesen | Verwendet für |
|---|---|---|
| Next Fit und First Fit (Packen in Behälter), Lehrbuchstoff | kein Original gelesen | Namen der Regeln; die Demo `online-packen-demo` zeigt sie ohne Wartezeit |
| Einzelfahrer-Schlangen (englisch single-rider line) | Planung: ein Wikipedia-Artikel „Single rider“ ohne belastbare Zahlen, ein Patent als Verfahrensbeschreibung, ein Abstract (Volltext nicht gelesen) | nur der Begriff; keine Zahl der Demo stammt daraus |
| Sätze S1 und S2, Grenzen ρ₁ und ρ₃, das Gegenmodell | eigene Herleitung und eigene Messung, **kein** Literaturwert | alle Sätze und Zahlen der Demo |

Eine Aussage der Art „Einzelfahrer füllen 80 % der leeren Sitze“ steht hier nirgends und wird nicht gestützt. Ob die Sätze in der Literatur stehen, wurde nicht gesucht; es wird keine Neuheit behauptet.
Literaturwert-Tests gibt es nicht (keine Quelle mit einem Wert zu genau diesem Modell im Volltext); das ist offen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Gefrorene Messungen neu erzeugen oder prüfen (einzelner Rechenkern):

```bash
python tools/ezf_make_frozen.py raster 1            # Teil 1 des Rasters (je Teil rund 1,5 Minuten); danach Teil 2 und `raster-zusammen`
python tools/ezf_make_frozen.py grenzen             # exakte Grenzen und Dauerandrang-Probe
python tools/ezf_make_frozen.py fenster             # Fenster D
python tools/ezf_make_frozen.py pfad                # Pfadvergleich
python tools/ezf_make_frozen.py async               # Gegenmodell (rund 3 Minuten)
python tools/ezf_make_frozen.py --check             # Stichprobe nachrechnen und mit den Dateien vergleichen (--voll: alles)
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Orakel-Tests brauchen zusätzlich `scipy` (steht in `requirements-dev.txt`, nicht in `requirements.txt`); ohne scipy werden sie übersprungen.

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zum Thema: [Freizeit und Veranstaltungen](https://sebastianhanisch.net/freizeit-veranstaltungen.html).
