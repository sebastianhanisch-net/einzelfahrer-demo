"""Erzeugt und prüft die gefrorenen Messreihen unter data/ (Rechenkern: ezf_frozen.py).

  ezf_make_frozen.py raster 1        # Teil 1 des Rasters (130 Instanzen x 3 Lasten x 4 Regeln, rund 3 bis 5 Minuten)
  ezf_make_frozen.py raster 2        # Teil 2
  ezf_make_frozen.py raster-zusammen # beide Teile zu data/ezf_raster.json
  ezf_make_frozen.py grenzen         # exakte Grenzen (2000 Instanzen) und Dauerandrang von First Fit (200 Instanzen)
  ezf_make_frozen.py fenster         # Fenster D (40 Instanzen je Last)
  ezf_make_frozen.py pfad            # Pfadvergleich bei gleichen Ankünften (30 Instanzen)
  ezf_make_frozen.py async           # asynchrones Gegenmodell (24 Instanzen Pfadvergleich, 40 Instanzen Dauerrückstand)
  ezf_make_frozen.py --check [--voll]  # rechnet nach und vergleicht mit den Dateien (ohne --voll: die ersten Instanzen jeder Datei)

Der Vergleich ist ein Band (Toleranz 1e-9 absolut für Rechnungen aus den Grundrechenarten plus 1e-6 für exakte Ketten), kein Bitvergleich: unter Linux können
numpy und BLAS die letzte Binärstelle ändern."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HIER))

import ezf_constants as C  # noqa: E402
import ezf_frozen as F  # noqa: E402

TEIL_DATEI = HIER / "data"


def _teil_pfad(teil: int) -> Path:
    return TEIL_DATEI / f"ezf_raster_teil{teil}.json"


def kommando_raster(teil: int) -> None:
    t0 = time.time()
    zeilen = F.raster_teil(teil)
    F.schreiben(_teil_pfad(teil), {"teil": teil, "seed": C.SEED_RASTER[teil - 1], "zeilen": zeilen})
    print(f"Raster Teil {teil}: {len(zeilen)} Zellen in {time.time() - t0:.0f} s")


def kommando_zusammen() -> None:
    zeilen = []
    for teil in (1, 2):
        zeilen += F.laden(_teil_pfad(teil))["zeilen"]
    F.schreiben(F.DATEI_RASTER, {"seeds": list(C.SEED_RASTER), "n_je_teil": C.N_RASTER_TEIL, "lasten": list(C.LASTEN_RASTER), "nsl": C.NSL, "warm": C.WARM,
                                 "tail": C.TAIL, "zeilen": zeilen})
    for teil in (1, 2):
        _teil_pfad(teil).unlink()
    print(f"Raster: {len(zeilen)} Zellen")


def kommando_grenzen() -> None:
    t0 = time.time()
    F.schreiben(F.DATEI_GRENZEN, F.grenzen_messung())
    print(f"Grenzen: {time.time() - t0:.0f} s")


def kommando_fenster() -> None:
    t0 = time.time()
    F.schreiben(F.DATEI_FENSTER, F.fenster_messung())
    print(f"Fenster: {time.time() - t0:.0f} s")


def kommando_pfad() -> None:
    t0 = time.time()
    F.schreiben(F.DATEI_PFAD, F.pfad_messung())
    print(f"Pfad: {time.time() - t0:.0f} s")


def kommando_async() -> None:
    t0 = time.time()
    F.schreiben(F.DATEI_ASYNC, F.async_messung())
    print(f"Async: {time.time() - t0:.0f} s")


def _gleich(a, b, pfad: str, fehler: list[str], tol: float = 1e-6) -> None:
    """Vergleicht verschachtelte Daten: Zahlen im Band, alles andere gleich."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            fehler.append(f"{pfad}: Schlüssel {sorted(set(a) ^ set(b))}")
            return
        for k in a:
            _gleich(a[k], b[k], f"{pfad}/{k}", fehler, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            fehler.append(f"{pfad}: Länge {len(a)} gegen {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _gleich(x, y, f"{pfad}[{i}]", fehler, tol)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        if a != b:
            fehler.append(f"{pfad}: {a!r} gegen {b!r}")
    else:
        if abs(a - b) > tol * max(1.0, abs(b)):
            fehler.append(f"{pfad}: {a} gegen {b}")


def kommando_check(voll: bool) -> int:
    fehler: list[str] = []
    gespeichert = F.laden(F.DATEI_RASTER)
    n = C.N_RASTER_TEIL if voll else 3
    for teil in (1, 2):
        alt = [r for r in gespeichert["zeilen"] if r["teil"] == teil and r["idx"] < n]
        neu = F.raster_teil(teil, n)
        _gleich(neu, alt, f"raster/teil{teil}", fehler)
    g = F.laden(F.DATEI_GRENZEN)
    n_g = C.N_GRENZEN if voll else 100
    neu = F.grenzen_messung(n_g, 0)
    _gleich(neu["zeilen"], g["zeilen"][:n_g], "grenzen/zeilen", fehler)
    n_ff = C.N_FF if voll else 5
    neu_ff = F.grenzen_messung(0, n_ff, g["ff_nautos"])
    _gleich(neu_ff["ff_leer"], g["ff_leer"][:n_ff], "grenzen/ff", fehler)
    pf = F.laden(F.DATEI_PFAD)
    n_p = C.N_PFAD if voll else 3
    _gleich(F.pfad_messung(n_p)["zeilen"], pf["zeilen"][:n_p], "pfad", fehler)
    if voll:
        _gleich(F.fenster_messung(), F.laden(F.DATEI_FENSTER), "fenster", fehler)
        _gleich(F.async_messung(), F.laden(F.DATEI_ASYNC), "async", fehler)
    else:
        a = F.laden(F.DATEI_ASYNC)
        neu_a = F.async_messung(2, 2)
        _gleich(neu_a["pfad"], a["pfad"][:2], "async/pfad", fehler)
        _gleich(neu_a["sat"], a["sat"][:2], "async/sat", fehler)
    if fehler:
        print("ABWEICHUNGEN:")
        for f in fehler[:30]:
            print("  ", f)
        return 1
    print("check ok" + (" (voll)" if voll else " (Stichprobe: die ersten Instanzen jeder Datei)"))
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "--check":
        return kommando_check("--voll" in argv)
    if argv[0] == "raster":
        kommando_raster(int(argv[1]))
    elif argv[0] == "raster-zusammen":
        kommando_zusammen()
    elif argv[0] == "grenzen":
        kommando_grenzen()
    elif argv[0] == "fenster":
        kommando_fenster()
    elif argv[0] == "pfad":
        kommando_pfad()
    elif argv[0] == "async":
        kommando_async()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
