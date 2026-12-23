"""Prédiction conforme (L2, P2) : la garantie tient sur des données échangeables et casse sous décalage."""

import numpy as np
import pytest

from satseg import conforme as C
from satseg import metriques as M

ALPHA = 0.1


def tuiles(n_groupes, par_groupe, rng, decalage=0.0):
    """Score ~ U(0, 1) ; tuile mauvaise avec probabilité score² (+ décalage)."""
    n = n_groupes * par_groupe
    s = rng.random(n)
    return s, rng.random(n) < np.clip(s ** 2 + decalage, 0, 1), np.repeat(np.arange(n_groupes), par_groupe)


def test_seuil_tuiles_exemple_a_la_main():
    s = np.arange(1, 20) / 20                           # 19 tuiles, n + 1 = 20
    m = np.zeros(19, bool)
    m[[5, 10]] = True                                    # scores 0,30 et 0,55
    # (#mauvaises gardées + 1) / 20 ≤ 0,1  ⇔  au plus 1 mauvaise gardée : seuil = 0,50 (dernier avant 0,55)
    assert C.seuil_tuiles(s, m, 0.1) == pytest.approx(0.50)


def test_trop_peu_de_calibration_ne_garde_rien():
    assert C.seuil_tuiles(np.array([0.1, 0.2, 0.3]), np.zeros(3, bool), 0.1) == float("-inf")
    assert C.risque_tuiles(np.array([0.1]), np.array([True]), float("-inf"))["part_gardee"] == 0.0


def test_garantie_tient_sur_donnees_echangeables():
    s, m, g = tuiles(300, 4, np.random.default_rng(0))
    r = C.evaluer_tuiles(s, m, g, ALPHA, n_tirages=200)
    assert r["risque"].mean() <= ALPHA + 0.01          # contrôle (i) de P2
    assert r["risque"].mean() >= ALPHA - 0.03          # pas trivialement prudent
    assert r["part_gardee"].mean() > 0.5


def test_garantie_casse_sous_decalage():
    rng = np.random.default_rng(1)
    s, m, _ = tuiles(300, 4, rng)
    seuil = C.seuil_tuiles(s, m, ALPHA)
    s2, m2, _ = tuiles(300, 4, rng, decalage=0.3)
    assert C.risque_tuiles(s2, m2, seuil)["risque"] > ALPHA + 0.05


def test_tirages_gardent_les_groupes_entiers():
    g = np.repeat(np.arange(10), 3)
    for cal, test in C.tirages_par_groupe(g, 0.4, 20, graine=2):
        assert set(g[cal]).isdisjoint(g[test])
        assert len(cal) + len(test) == g.size and len(set(g[cal])) == 4
    with pytest.raises(ValueError):
        next(C.tirages_par_groupe(g, 0.0))


def test_fnr_par_tuile_bornes():
    h = np.array([[2, 0, 2], [0, 0, 0]])
    f = C.fnr_par_tuile(h)
    assert f[0].tolist() == [0.0, 0.5, 0.5, 1.0] and f[1].tolist() == [0.0] * 4


def test_crc_fnr_pixel_tient_alpha():
    """Probabilités de la classe d'intérêt pour les vrais positifs ~ Beta(a, 1.5), a variable par tuile."""
    rng = np.random.default_rng(3)

    def histos(n):
        out = []
        for a in rng.uniform(1.5, 6, n):
            p = rng.beta(a, 1.5, rng.integers(50, 400))
            out.append(M.histogramme_proba(p, np.ones(p.size, bool), np.ones(p.size, bool))[1])
        return np.array(out)

    risques = []
    for _ in range(100):
        cal, test = histos(150), histos(150)
        risques.append(C.fnr_moyen(test, C.seuil_fnr(cal, ALPHA)))
    assert np.mean(risques) <= ALPHA + 0.01
    assert np.mean(risques) >= ALPHA - 0.03


def test_fnr_moyen_refuse_un_seuil_hors_grille():
    with pytest.raises(ValueError):
        C.fnr_moyen(np.ones((2, 100)), 0.123)
