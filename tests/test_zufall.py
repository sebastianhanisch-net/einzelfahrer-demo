"""Zufallsströme: die vektorisierte Fassung gibt dieselben Zahlen wie SplitMix64 Schritt für Schritt, Poisson gegen seine Tafel und gegen scipy."""

import math

import numpy as np
import pytest

import ezf_zufall as Z
from ezf_rng import SplitMix64


def test_anker_splitmix64_seed_0():
    """Die ersten Ausgaben von SplitMix64 mit Seed 0 (bekannte Folge aus der Literatur zum Verfahren)."""
    g = SplitMix64(0)
    assert g.next_u64() == 0xE220A8397B1DCDAF
    assert g.next_u64() == 0x6E789E6AA1B965F4


@pytest.mark.parametrize("seed", [0, 1, 20261207, 2**63 + 5])
def test_uniform_ist_die_splitmix_folge(seed):
    g = SplitMix64(seed)
    erwartet = [g.random() for _ in range(257)]
    assert Z.Strom(seed).uniform(257).tolist() == erwartet


def test_uniform_in_stuecken_ist_dieselbe_folge():
    s = Z.Strom(9)
    a = np.concatenate([s.uniform(5), s.uniform(1), s.uniform(40)])
    assert a.tolist() == Z.Strom(9).uniform(46).tolist()


def test_poisson_tafel_gegen_scipy_und_summe():
    stats = pytest.importorskip("scipy.stats")
    for mu in (0.3, 1.5, 6.0, 12.0):
        cdf = Z.poisson_cdf_tafel(mu)
        assert cdf[-1] == 1.0
        k = np.arange(len(cdf) - 1)
        assert cdf[:-1] == pytest.approx(stats.poisson.cdf(k, mu), abs=1e-13)


def test_poisson_nullrate_und_negative_rate():
    assert Z.Strom(1).poisson(0.0, 50).tolist() == [0] * 50
    with pytest.raises(ValueError):
        Z.poisson_cdf_tafel(-1.0)


def test_poisson_mittel_und_streuung():
    x = Z.Strom(3).poisson(3.0, 200_000)
    assert x.mean() == pytest.approx(3.0, abs=0.03) and x.var() == pytest.approx(3.0, abs=0.06)


def test_exponential_mittel_und_gruppengroessen_haeufigkeiten():
    assert Z.Strom(4).exponential(1.0, 100_000).mean() == pytest.approx(1.0, abs=0.02)
    p = [0.2, 0.3, 0.5]
    g = Z.Strom(5).gruppengroessen(p, 100_000)
    assert [(g == k).mean() for k in (1, 2, 3)] == pytest.approx(p, abs=0.01)
    assert set(g.tolist()) == {1, 2, 3}


def test_exact_exp_gegen_math_und_strom_seed():
    for x in (-5.0, -0.1, 0.0, 2.5):
        assert Z.exact_exp(x) == pytest.approx(math.exp(x), rel=1e-14)
    assert Z.strom_seed(1, 2, 3) == Z.strom_seed(1, 2, 3)
    assert len({Z.strom_seed(1, k) for k in range(100)}) == 100
    assert Z.strom_seed(1, 2) != Z.strom_seed(2, 1)
