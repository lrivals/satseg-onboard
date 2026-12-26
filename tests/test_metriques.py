"""Métriques communes (L2) : cas synthétiques à valeur connue, et accord avec un calcul direct."""

import itertools

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from satseg import metriques as M

RNG = np.random.default_rng(0)


def aurc_force_brute(score, erreur):
    """AURC par tri explicite, scores tous distincts."""
    o = np.argsort(score, kind="stable")
    e = np.asarray(erreur, float)[o]
    return float(np.mean(np.cumsum(e) / np.arange(1, e.size + 1)))


# ---------------------------------------------------------------- segmentation

def test_confusion_et_miou_connus():
    cible = np.array([[0, 0, 1, 1], [0, 0, 1, -1]])
    pred = np.array([[0, 1, 1, 1], [0, 0, 0, 0]])
    cm = M.matrice_confusion(pred, cible, 2, masque=cible >= 0)
    assert cm.tolist() == [[3, 1], [1, 2]]
    assert M.iou_par_classe(cm) == pytest.approx([3 / 5, 2 / 4])
    assert M.miou(cm) == pytest.approx((3 / 5 + 2 / 4) / 2)


def test_pixel_sans_label_non_masque_refuse():
    with pytest.raises(ValueError, match="masque"):
        M.matrice_confusion(np.zeros(3, int), np.array([0, -1, 1]), 2)


def test_classe_absente_ignoree_par_miou():
    cm = M.matrice_confusion(np.zeros(4, int), np.zeros(4, int), 3)
    assert M.miou(cm) == 1.0 and np.isnan(M.iou_par_classe(cm)[1:]).all()


def test_binariser_nuage_epais_plus_fin():
    # classes : 0 clair, 1 épais, 2 fin, 3 ombre ; intérêt = {1, 2}
    cible = np.array([0, 1, 2, 3, 1])
    pred = np.array([0, 2, 1, 0, 0])
    cm2 = M.binariser(M.matrice_confusion(pred, cible, 4), [1, 2])
    assert cm2.tolist() == [[2, 0], [1, 2]]
    assert M.f1_binaire(cm2) == pytest.approx(2 * 2 / (2 * 2 + 1))


# ---------------------------------------------------------------- calibration

def test_ece_modele_calibre_proche_de_zero():
    conf = RNG.uniform(0.5, 1.0, 400_000)
    assert M.ece(conf, RNG.random(conf.size) < conf) < 0.005


def test_ece_modele_trop_confiant():
    conf = RNG.uniform(0.7, 1.0, 400_000)
    assert M.ece(conf, RNG.random(conf.size) < conf - 0.2) == pytest.approx(0.2, abs=0.005)


def test_ece_confiance_un_dans_la_derniere_case():
    cases = M.cases_calibration(np.array([1.0, 0.0]), np.array([True, False]))
    assert cases[0, -1] == 1 and cases[0, 0] == 1 and M.ece_depuis_cases(cases) == 0.0


# ---------------------------------------------------------------- détection d'erreurs

def test_detecteur_parfait():
    erreur = RNG.random(5000) < 0.2
    score = np.where(erreur, 0.9, 0.1) + RNG.uniform(-0.05, 0.05, erreur.size)
    assert M.eaurc(score, erreur) == pytest.approx(0.0, abs=1e-12)
    assert M.auroc(score, erreur) == 1.0
    h = M.histogramme_score(score, erreur)
    assert M.eaurc_depuis_comptes(*h) == pytest.approx(0.0, abs=1e-12)


def test_detecteur_inverse_et_constant():
    erreur = RNG.random(2000) < 0.3
    assert M.auroc(np.where(erreur, 0.1, 0.9), erreur) == 0.0
    constant = np.full(erreur.size, 0.5)
    assert M.auroc(constant, erreur) == 0.5
    # tout ex æquo : chaque couverture a pour risque espéré le taux d'erreur
    assert M.aurc(constant, erreur) == pytest.approx(erreur.mean(), rel=1e-12)


def test_aurc_egale_le_tri_explicite():
    score = RNG.random(3000)
    erreur = RNG.random(score.size) < score
    assert M.aurc(score, erreur) == pytest.approx(aurc_force_brute(score, erreur), rel=1e-10)


def test_aurc_ex_aequo_moyenne_des_ordres():
    score = np.array([0.2, 0.2, 0.2, 0.7, 0.7, 0.7])
    erreur = np.array([1, 0, 0, 1, 1, 0], bool)
    vals = []
    for p1 in itertools.permutations(range(3)):
        for p2 in itertools.permutations(range(3, 6)):
            e = erreur[list(p1 + p2)].astype(float)
            vals.append(np.mean(np.cumsum(e) / np.arange(1, 7)))
    assert M.aurc(score, erreur) == pytest.approx(np.mean(vals), rel=1e-12)


def test_aurc_optimale_force_brute():
    for n_j, n_e in [(10, 0), (0, 4), (7, 3), (500, 37)]:
        e = np.r_[np.zeros(n_j), np.ones(n_e)]
        assert M.aurc_optimale(n_j, n_e) == pytest.approx(np.mean(np.cumsum(e) / np.arange(1, e.size + 1)))


def test_auroc_egale_sklearn_avec_ex_aequo():
    score = np.round(RNG.random(4000), 2)
    erreur = RNG.random(score.size) < score
    assert M.auroc(score, erreur) == pytest.approx(roc_auc_score(erreur, score), rel=1e-12)


def test_histogramme_egal_au_calcul_exact_sur_la_grille():
    score = M.centre_case(RNG.integers(0, M.N_CASES_SCORE, 20_000))
    erreur = RNG.random(score.size) < score
    h = M.histogramme_score(score, erreur)
    assert M.aurc_depuis_comptes(*h) == pytest.approx(M.aurc(score, erreur), rel=1e-10)
    assert M.auroc_depuis_comptes(*h) == pytest.approx(M.auroc(score, erreur), rel=1e-12)


def test_cases_du_score_separent_les_petits_scores():
    """Les scores des pixels justes, très petits, ne sont pas confondus dans une même case."""
    i = M.case_score(np.array([0.0, 1e-9, 1e-7, 1e-6, 1.1e-6, 1e-3, 0.5, 1.0]))
    assert (np.diff(i) > 0).all() and i[0] == 0 and i[-1] == M.N_CASES_SCORE - 1
    assert (M.case_score(M.centre_case(np.arange(M.N_CASES_SCORE))) == np.arange(M.N_CASES_SCORE)).all()


def test_score_hors_bornes_refuse():
    with pytest.raises(ValueError):
        M.histogramme_score(np.array([0.5, 1.2]), np.array([True, False]))


def test_courbe_risque_couverture():
    cov, risque = M.courbe_risque_couverture(np.array([2, 0, 1]), np.array([0, 0, 1]))
    # 4 pixels : 2 justes sûrs, puis 1 juste et 1 erreur incertains (case vide sautée)
    assert cov.tolist() == [0.5, 1.0] and risque.tolist() == [0.0, 0.25]


# ---------------------------------------------------------------- tuiles

def _tuile(cible, pred, k=2):
    proba = np.eye(k)[pred].transpose(2, 0, 1) * 0.8 + 0.2 / k
    return proba, cible


def test_comptes_additifs():
    a = _tuile(RNG.integers(0, 3, (8, 8)), RNG.integers(0, 3, (8, 8)), 3)
    b = _tuile(RNG.integers(0, 3, (8, 8)), RNG.integers(0, 3, (8, 8)), 3)
    inc = RNG.random((8, 8))
    m = RNG.random((8, 8)) > 0.2
    somme = M.comptes_tuile(*a, m, inc) + M.comptes_tuile(*b, m, inc)
    tout = M.comptes_tuile(np.concatenate([a[0], b[0]], 2), np.concatenate([a[1], b[1]], 1), np.tile(m, 2),
                           np.tile(inc, 2))
    for champ in ("confusion", "calibration", "score"):
        assert np.allclose(getattr(somme, champ), getattr(tout, champ))
    assert somme.resume()["miou"] == pytest.approx(M.miou(tout.confusion))


def test_regle_tuile_mauvaise():
    cible = np.zeros((20, 20), int)
    cible[:4, :5] = 1                                   # 5 % d'eau
    sans_eau = M.metriques_tuile(*_tuile(np.zeros((20, 20), int), np.zeros((20, 20), int)), np.ones((20, 20)),
                                 np.zeros((20, 20)), [1])
    assert not sans_eau["mauvaise"] and np.isnan(sans_eau["f1"])
    ratee = M.metriques_tuile(*_tuile(cible, np.zeros((20, 20), int)), np.ones((20, 20)), np.zeros((20, 20)), [1])
    assert ratee["mauvaise"] and ratee["f1"] == 0.0 and ratee["part_interet"] == pytest.approx(0.05)
    bonne = M.metriques_tuile(*_tuile(cible, cible), np.ones((20, 20)), np.zeros((20, 20)), [1])
    assert not bonne["mauvaise"] and bonne["f1"] == 1.0
    # sous le seuil de 0,5 % de pixels valides, la classe ne compte pas
    trace = np.zeros((20, 20), int)
    trace[0, 0] = 1
    assert not M.metriques_tuile(*_tuile(trace, np.zeros((20, 20), int)), np.ones((20, 20)), np.zeros((20, 20)),
                                 [1])["mauvaise"]


def test_masque_exclut_la_bordure_de_remplissage():
    cible = np.zeros((12, 12), int)
    pred = np.zeros((12, 12), int)
    pred[9:, :] = 1                                     # erreurs seulement dans la bordure
    m = np.zeros((12, 12), bool)
    m[:9, :9] = True
    r = M.metriques_tuile(*_tuile(cible, pred), m, np.zeros((12, 12)), [1])
    assert r["n_valides"] == 81 and r["taux_erreur"] == 0.0


def test_histogramme_proba():
    h = M.histogramme_proba(np.array([0.0, 0.005, 0.5, 1.0]), np.array([1, 0, 1, 1], bool), np.ones(4, bool))
    assert h[1, 0] == 1 and h[0, 0] == 1 and h[1, 50] == 1 and h[1, -1] == 1 and h.sum() == 4


# ---------------------------------------------------------------- bootstrap

def test_bootstrap_par_groupe_plus_large_que_par_tuile():
    # 20 groupes de 50 tuiles très corrélées dans le groupe
    effet = np.repeat(RNG.normal(0, 1, 20), 50)
    x = effet + RNG.normal(0, 0.1, effet.size)
    groupes = np.repeat(np.arange(20), 50)
    est, bas, haut = M.bootstrap_groupes(lambda i: x[i].mean(), groupes, 500, graine=1)
    _, bas_t, haut_t = M.bootstrap_groupes(lambda i: x[i].mean(), np.arange(x.size), 500, graine=1)
    assert est == pytest.approx(x.mean())
    assert bas < est < haut
    assert (haut - bas) > 5 * (haut_t - bas_t)
    assert M.bootstrap_groupes(lambda i: x[i].mean(), groupes, 50, graine=3) == \
        M.bootstrap_groupes(lambda i: x[i].mean(), groupes, 50, graine=3)
