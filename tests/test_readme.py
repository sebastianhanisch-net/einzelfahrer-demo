"""README: Aufbau, Testverweise, Dateistruktur; dieselben Befunde und Grenzen wie in der App (zwei Fassungen werden verglichen, nicht von Hand synchron gehalten)."""

import re
from pathlib import Path

import ezf_frozen as F
import ezf_texts as T

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
K = F.Kennzahlen()
ABSCHNITTE = ["Warum dieses Problem", "Befunde und Korrekturen", "Modell", "Methodik", "Befunde (gemessen, keine Behauptungen)", "Ehrliche Grenzen", "Verifikation", "Tests",
              "Dateistruktur", "Bewusst nicht umgesetzt", "Quellen", "Lokal ausführen", "Tests ausführen"]


def _glatt(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_readme_hat_alle_abschnitte_in_dieser_reihenfolge():
    titel = re.findall(r"^## (.+)$", README, flags=re.M)
    positionen = [titel.index(a) for a in ABSCHNITTE]
    assert positionen == sorted(positionen)


def test_readme_ohne_platzhalter_und_verbotene_woerter():
    for wort in ("TO" + "DO", "__TESTS__", "geplant", "Saatwert", "Schwanz", "garantiert", "optimal"):
        assert wort not in README, wort
    assert not re.search(r"\bträgt\b|\btragen\b", README)


def test_readme_beginnt_mit_titel_und_live_link_und_endet_mit_dem_footer():
    zeilen = README.splitlines()
    assert zeilen[0].startswith("# Einzelfahrer: Wer wartet, wenn Lücken gefüllt werden?")
    assert zeilen[2] == "**[→ Demo live ausprobieren](https://sebastianhanisch-einzelfahrer-demo.streamlit.app/)**"
    assert "Anwendungsbeispiel, keine Beratung; alle Daten sind erfunden" in README


def test_befunde_und_grenzen_der_app_stehen_wortgleich_in_der_readme():
    glatt = _glatt(README)
    for frage, befund in T.befunde_zeilen(K):
        assert _glatt(f"| {frage} | {befund} |") in glatt, frage
    abschnitt = _glatt(README.split("## Ehrliche Grenzen", 1)[1].split("\n## ", 1)[0])
    punkte = T.grenzen_punkte(K)
    assert len(punkte) >= 12
    for p in punkte:
        assert _glatt(f"* {p}") in abschnitt, p[:60]
    assert _glatt(T.zaehleinheit_text(K)) in glatt
    assert _glatt(T.REGELN_TABELLE) in glatt


def test_die_app_zeigt_dieselben_texte():
    assert "T.grenzen_text(K)" in APP and "T.REGELN_TABELLE" in APP and "T.zaehleinheit_text(K)" in APP


def test_jeder_testverweis_der_readme_gibt_es():
    namen_dateien = {p.name for p in (ROOT / "tests").glob("*.py")}
    for datei in set(re.findall(r"`tests/(\w+\.py)`", README)):
        assert datei in namen_dateien, datei
    for datei in set(re.findall(r"`(tools/\w+\.py)`", README)):
        assert (ROOT / datei).exists(), datei


def test_jede_datei_und_jedes_verzeichnis_steht_in_der_dateistruktur():
    ignoriert = {".git", "__pycache__", ".ruff_cache", ".pytest_cache", "venv", ".venv"}
    tabelle = README.split("## Dateistruktur", 1)[1].split("\n## ", 1)[0]
    fehlend = [p.name for p in sorted(ROOT.iterdir()) if p.name not in ignoriert and f"`{p.name}`" not in tabelle and f"`{p.name}/" not in tabelle]
    assert not fehlend, fehlend
    assert "`.github/workflows/tests.yml`" in tabelle and "`tools/ezf_make_frozen.py`" in tabelle
    for p in ROOT.glob("ezf_*.py"):
        assert f"`{p.name}`" in tabelle, p.name


def test_nachbardemos_sind_abgegrenzt_in_readme_und_app():
    for name in ("mehrplatz-auftraege-demo", "holding-demo", "priority-queue-demo", "restaurant-tischmix-demo", "online-packen-demo"):
        assert name in README, name
    assert "mehrplatz-auftraege-demo" in T.EINLEITUNG
    bewusst = README.split("## Bewusst nicht umgesetzt", 1)[1].split("\n## ", 1)[0]
    for wort in ("Wahl der Schlange als Spiel", "Abfahrt nach Zeit oder Füllstand", "Reservierung", "Gruppen trennen", "Laufwege", "Störungen", "mehrere Fahrgeschäfte", "Takt in Minuten"):
        assert wort in bewusst, wort


def test_quellen_mit_lesestufe_und_ohne_unbelegte_behauptung():
    quellen = README.split("## Quellen", 1)[1].split("\n## ", 1)[0]
    assert quellen.count("keine Quelle verwendet |") == 2 and "kein** Literaturwert" in quellen
    assert "Abstract" not in quellen and "Abstract" not in T.QUELLEN      # nichts, das nur aus einer Zusammenfassung bekannt ist
    assert "nirgends und wird nicht gestützt" in quellen and "Einzelfahrer füllen 80 % der leeren Sitze" in quellen
    # die Aussage selbst steht nur als ausdrücklich nicht gestützt da
    for text in (README, APP, T.QUELLEN):
        for treffer in re.finditer(r"80 %", text):
            assert "nicht gestützt" in text[treffer.start() - 150: treffer.end() + 150] or "nirgends" in text[treffer.start() - 150: treffer.end() + 150]


def test_keine_zahl_zum_takt_in_minuten_keine_beratung_und_keine_neuheit():
    for text in (README, APP, T.EINLEITUNG, T.grenzen_text(K)):
        assert not re.search(r"Takt\s*(?:=|von|dauert)\s*\d+\s*(?:Minuten|min|Sekunden)", text)
        assert "ist neu" not in text and "erstmals" not in text
    assert "Anwendungsbeispiel, keine Beratung" in T.EINLEITUNG and "Anwendungsbeispiel, keine Beratung" in T.grenzen_text(K)


def test_footer_der_app_gleich_dem_letzten_absatz_der_readme():
    # test_footer.py prüft die Struktur über AppTest; hier der Wortlaut im Quelltext
    letzter = [p.strip() for p in re.split(r"\n\s*\n", README) if p.strip()][-1]
    assert "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net)" in letzter and "freizeit-veranstaltungen.html" in letzter
