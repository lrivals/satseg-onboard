"""Métriques communes de l'axe A (T21) : segmentation, calibration, détection d'erreurs, tuiles, intervalles.

Tout se calcule à partir de **comptes additifs** : matrice de confusion, cases de calibration, histogrammes du score
d'incertitude pour les pixels justes et faux. On les accumule tuile par tuile, on les somme sur n'importe quel
ensemble de tuiles (un split, un tirage bootstrap), et on en tire les métriques sans garder les cartes de pixels.

Conventions :

- ``proba`` : probabilités par classe, forme ``(K, H, W)`` ; ``cible`` : classes ``(H, W)`` ; ``masque`` : pixels
  valides ``(H, W)`` (les pixels sans label et la bordure de remplissage sont exclus).
- Score d'incertitude dans ``[0, 1]``, plus grand = plus incertain (MSP = 1 − probabilité maximale, entropie
  normalisée par ``log K``…). Une erreur est un pixel dont la classe prédite (argmax) diffère de la cible.
- ECE : confiance = probabilité maximale, ``N_CASES_ECE`` intervalles de même largeur sur ``[0, 1]``.
- Histogrammes du score : ``N_CASES_SCORE`` cases **logarithmiques** près de 0 (``case_score``). Les pixels justes
  ont des scores très petits (1e-5 et moins) : en cases de même largeur, la moitié d'entre eux tombaient dans la
  première case après temperature scaling, et ces ex æquo sous-estimaient l'E-AURC de 40 % sur le test officiel de
  Sen1Floods11 (0,0025 au lieu de 0,0042, mesuré le 24/12/2026). Seul l'ordre des cases compte pour l'AURC et
  l'AUROC.
- AURC : aire sous la courbe risque-couverture, les pixels étant acceptés du moins au plus incertain ; à score égal,
  on prend l'espérance sur un ordre aléatoire (les ex æquo n'avantagent ni ne pénalisent la méthode).
- E-AURC : AURC moins celle d'un détecteur parfait qui ferait les mêmes erreurs (Geifman et al., arXiv:1805.08206).
- AUROC : probabilité qu'un pixel faux ait un score plus haut qu'un pixel juste (ex æquo comptés pour moitié).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.special import digamma

N_CASES_ECE = 15
N_CASES_SCORE = 2000
EPS_SCORE = 1e-12  # en dessous, cases quasi linéaires ; au-dessus, 1,4 % d'écart relatif entre deux cases
N_CASES_PROBA = 100
# Tuile « mauvaise » (P2, docs/protocoles-experimentaux.md) : F1 de la classe d'intérêt < SEUIL_F1_TUILE, calculé
# seulement si cette classe couvre au moins PART_MIN_CLASSE des pixels valides dans la vérité ou la prédiction.
SEUIL_F1_TUILE = 0.5
PART_MIN_CLASSE = 0.005


# ---------------------------------------------------------------- segmentation

def matrice_confusion(pred: np.ndarray, cible: np.ndarray, n_classes: int, masque: np.ndarray | None = None) -> np.ndarray:
    """Matrice ``(K, K)`` : ligne = vérité, colonne = prédiction, sur les pixels valides."""
    pred, cible = np.asarray(pred).ravel(), np.asarray(cible).ravel()
    if masque is not None:
        m = np.asarray(masque, dtype=bool).ravel()
        pred, cible = pred[m], cible[m]
    if cible.size and (cible.min() < 0 or cible.max() >= n_classes or pred.min() < 0 or pred.max() >= n_classes):
        raise ValueError("classe hors de [0, n_classes) parmi les pixels valides : masque incomplet ?")
    return np.bincount(cible.astype(np.int64) * n_classes + pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes)


def iou_par_classe(cm: np.ndarray) -> np.ndarray:
    """IoU de chaque classe ; ``nan`` si la classe n'apparaît ni dans la vérité ni dans la prédiction."""
    cm = np.asarray(cm, dtype=np.float64)
    vp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - vp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, vp / union, np.nan)


def miou(cm: np.ndarray) -> float:
    """Moyenne des IoU des classes présentes (vérité ou prédiction)."""
    iou = iou_par_classe(cm)
    return float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")


def binariser(cm: np.ndarray, classes_interet: Sequence[int]) -> np.ndarray:
    """Matrice 2 × 2 (autre, intérêt) : par exemple nuage = nuage épais + nuage fin."""
    k = np.asarray(cm).shape[0]
    g = np.isin(np.arange(k), list(classes_interet)).astype(int)
    out = np.zeros((2, 2), dtype=np.asarray(cm).dtype)
    np.add.at(out, (g[:, None].repeat(k, 1), g[None, :].repeat(k, 0)), cm)
    return out


def f1_binaire(cm2: np.ndarray) -> float:
    """F1 (Dice) de la classe 1 d'une matrice 2 × 2 ; ``nan`` si elle est absente de la vérité et de la prédiction."""
    vp, fn, fp = cm2[1, 1], cm2[1, 0], cm2[0, 1]
    d = 2 * vp + fn + fp
    return float(2 * vp / d) if d > 0 else float("nan")


# ---------------------------------------------------------------- calibration

def cases_calibration(confiance: np.ndarray, juste: np.ndarray, n_cases: int = N_CASES_ECE) -> np.ndarray:
    """Comptes additifs ``(3, n_cases)`` : effectif, somme des confiances, somme des prédictions justes."""
    c = np.asarray(confiance, dtype=np.float64).ravel()
    j = np.asarray(juste, dtype=np.float64).ravel()
    i = np.clip((c * n_cases).astype(np.int64), 0, n_cases - 1)
    return np.stack([np.bincount(i, minlength=n_cases), np.bincount(i, c, n_cases), np.bincount(i, j, n_cases)])


def ece_depuis_cases(cases: np.ndarray) -> float:
    """ECE = Σ (n_b / n) |exactitude_b − confiance_b|."""
    n, sc, sj = np.asarray(cases, dtype=np.float64)
    tot = n.sum()
    return float(np.abs(sj - sc).sum() / tot) if tot > 0 else float("nan")


def ece(confiance: np.ndarray, juste: np.ndarray, n_cases: int = N_CASES_ECE) -> float:
    return ece_depuis_cases(cases_calibration(confiance, juste, n_cases))


# ---------------------------------------------------------------- détection d'erreurs

def histogramme_score(score: np.ndarray, erreur: np.ndarray, n_cases: int = N_CASES_SCORE) -> np.ndarray:
    """Comptes additifs ``(2, n_cases)`` du score d'incertitude dans ``[0, 1]`` : ligne 0 justes, ligne 1 erreurs."""
    s = np.asarray(score, dtype=np.float64).ravel()
    if s.size and (np.isnan(s).any() or s.min() < 0 or s.max() > 1):
        raise ValueError("score d'incertitude hors de [0, 1]")
    e = np.asarray(erreur, dtype=bool).ravel()
    i = case_score(s, n_cases)
    return np.stack([np.bincount(i[~e], minlength=n_cases), np.bincount(i[e], minlength=n_cases)])


def case_score(score: np.ndarray, n_cases: int = N_CASES_SCORE, eps: float = EPS_SCORE) -> np.ndarray:
    """Case de chaque score de ``[0, 1]`` : ``floor(n · log(1 + s/eps) / log(1 + 1/eps))``, croissante en s."""
    g = np.log1p(np.asarray(score, dtype=np.float64) / eps) / np.log1p(1.0 / eps)
    return np.clip((g * n_cases).astype(np.int64), 0, n_cases - 1)


def centre_case(i: np.ndarray, n_cases: int = N_CASES_SCORE, eps: float = EPS_SCORE) -> np.ndarray:
    """Score au milieu (dans l'échelle de ``case_score``) de la case ``i`` : réciproque de ``case_score``."""
    return eps * np.expm1((np.asarray(i, dtype=np.float64) + 0.5) / n_cases * np.log1p(1.0 / eps))


def _harmonique(n: np.ndarray) -> np.ndarray:
    """H(n) = 1 + 1/2 + … + 1/n, avec H(0) = 0."""
    return digamma(np.asarray(n, dtype=np.float64) + 1) + np.euler_gamma


def aurc_depuis_comptes(justes: np.ndarray, erreurs: np.ndarray) -> float:
    """AURC exacte, groupes d'ex æquo pris dans l'ordre aléatoire moyen.

    Les groupes (cases d'histogramme ou valeurs distinctes) sont rangés du moins au plus incertain. Pour un groupe de
    m pixels dont e faux, précédé de B pixels dont E faux, l'espérance des risques sélectifs est
    Σ_{j=1..m} (E + e j / m) / (B + j) = (E − e B / m) (H(B + m) − H(B)) + e.
    """
    justes = np.asarray(justes, dtype=np.float64)
    erreurs = np.asarray(erreurs, dtype=np.float64)
    m = justes + erreurs
    n = m.sum()
    if n == 0:
        return float("nan")
    garde = m > 0
    m, e = m[garde], erreurs[garde]
    b = np.concatenate([[0.0], np.cumsum(m)[:-1]])
    eb = np.concatenate([[0.0], np.cumsum(e)[:-1]])
    somme = (eb - e * b / m) * (_harmonique(b + m) - _harmonique(b)) + e
    return float(somme.sum() / n)


def aurc_optimale(n_justes: float, n_erreurs: float) -> float:
    """AURC d'un détecteur parfait : tous les justes d'abord, puis les erreurs."""
    n = n_justes + n_erreurs
    if n == 0:
        return float("nan")
    return float((n_erreurs - n_justes * (_harmonique(n) - _harmonique(n_justes))) / n)


def eaurc_depuis_comptes(justes: np.ndarray, erreurs: np.ndarray) -> float:
    return aurc_depuis_comptes(justes, erreurs) - aurc_optimale(float(np.sum(justes)), float(np.sum(erreurs)))


def auroc_depuis_comptes(justes: np.ndarray, erreurs: np.ndarray) -> float:
    """AUROC « erreur contre juste », ex æquo (même case) comptés pour moitié ; ``nan`` sans erreur ou sans juste."""
    justes = np.asarray(justes, dtype=np.float64)
    erreurs = np.asarray(erreurs, dtype=np.float64)
    nj, ne = justes.sum(), erreurs.sum()
    if nj == 0 or ne == 0:
        return float("nan")
    justes_avant = np.concatenate([[0.0], np.cumsum(justes)[:-1]])
    return float((erreurs * (justes_avant + 0.5 * justes)).sum() / (nj * ne))


def courbe_risque_couverture(justes: np.ndarray, erreurs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Couverture et risque sélectif à chaque fin de groupe (pixels acceptés du moins au plus incertain)."""
    m = np.cumsum(np.asarray(justes, dtype=np.float64) + erreurs)
    e = np.cumsum(np.asarray(erreurs, dtype=np.float64))
    garde = np.diff(np.concatenate([[0.0], m])) > 0
    m, e = m[garde], e[garde]
    return m / m[-1], e / m


def _comptes_exacts(score: np.ndarray, erreur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(score, dtype=np.float64).ravel()
    e = np.asarray(erreur, dtype=bool).ravel()
    _, inv = np.unique(s, return_inverse=True)
    k = inv.max() + 1 if inv.size else 0
    return np.bincount(inv[~e], minlength=k), np.bincount(inv[e], minlength=k)


def aurc(score: np.ndarray, erreur: np.ndarray) -> float:
    """AURC sur les valeurs exactes du score (pour les petits jeux et les tests)."""
    return aurc_depuis_comptes(*_comptes_exacts(score, erreur))


def eaurc(score: np.ndarray, erreur: np.ndarray) -> float:
    return eaurc_depuis_comptes(*_comptes_exacts(score, erreur))


def auroc(score: np.ndarray, erreur: np.ndarray) -> float:
    return auroc_depuis_comptes(*_comptes_exacts(score, erreur))


# ---------------------------------------------------------------- accumulation par tuile

@dataclass
class Comptes:
    """Comptes additifs d'un ensemble de pixels ; ``a + b`` réunit deux ensembles."""

    n_classes: int
    confusion: np.ndarray = field(default=None)  # type: ignore[assignment]
    calibration: np.ndarray = field(default=None)  # type: ignore[assignment]
    score: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self):
        if self.confusion is None:
            self.confusion = np.zeros((self.n_classes, self.n_classes), np.int64)
        if self.calibration is None:
            self.calibration = np.zeros((3, N_CASES_ECE))
        if self.score is None:
            self.score = np.zeros((2, N_CASES_SCORE), np.int64)

    def __add__(self, autre: "Comptes") -> "Comptes":
        if autre.n_classes != self.n_classes:
            raise ValueError("nombres de classes différents")
        return Comptes(self.n_classes, self.confusion + autre.confusion, self.calibration + autre.calibration,
                       self.score + autre.score)

    def resume(self) -> dict[str, float]:
        return dict(miou=miou(self.confusion), ece=ece_depuis_cases(self.calibration),
                    auroc=auroc_depuis_comptes(*self.score), aurc=aurc_depuis_comptes(*self.score),
                    eaurc=eaurc_depuis_comptes(*self.score),
                    exactitude=float(np.trace(self.confusion) / max(self.confusion.sum(), 1)))


def comptes_tuile(proba: np.ndarray, cible: np.ndarray, masque: np.ndarray, incertitude: np.ndarray) -> Comptes:
    """Comptes d'une tuile : ``proba (K, H, W)``, ``cible (H, W)``, ``masque (H, W)``, ``incertitude (H, W)``."""
    proba = np.asarray(proba)
    m = np.asarray(masque, dtype=bool)
    pred = proba.argmax(0)
    c = np.asarray(cible)
    juste = (pred == c)[m]
    return Comptes(proba.shape[0], matrice_confusion(pred, c, proba.shape[0], m),
                   cases_calibration(proba.max(0)[m], juste), histogramme_score(np.asarray(incertitude)[m], ~juste))


def histogramme_proba(proba_interet: np.ndarray, positif: np.ndarray, masque: np.ndarray,
                      n_cases: int = N_CASES_PROBA) -> np.ndarray:
    """Comptes ``(2, n_cases)`` de la probabilité de la classe d'intérêt : ligne 0 vrais négatifs, ligne 1 vrais
    positifs (selon la vérité). Case j = ``[j / n, (j + 1) / n)``, la dernière fermée à droite. Sert au CRC du taux de
    faux négatifs au pixel (``satseg.conforme``) sans garder les cartes."""
    m = np.asarray(masque, dtype=bool)
    p = np.asarray(proba_interet, dtype=np.float64)[m]
    pos = np.asarray(positif, dtype=bool)[m]
    i = np.clip((p * n_cases).astype(np.int64), 0, n_cases - 1)
    return np.stack([np.bincount(i[~pos], minlength=n_cases), np.bincount(i[pos], minlength=n_cases)])


def metriques_tuile(proba: np.ndarray, cible: np.ndarray, masque: np.ndarray, incertitude: np.ndarray,
                    classes_interet: Sequence[int]) -> dict[str, float | bool]:
    """Métriques d'une tuile pour les décisions à l'échelle de l'image (P1, P2).

    ``mauvaise`` suit la règle fixée avant la mesure : F1 de la classe d'intérêt < ``SEUIL_F1_TUILE``, calculé si
    cette classe couvre au moins ``PART_MIN_CLASSE`` des pixels valides dans la vérité ou la prédiction ; sinon la
    tuile est bonne (``f1`` vaut alors ``nan``).
    """
    proba = np.asarray(proba)
    m = np.asarray(masque, dtype=bool)
    n = int(m.sum())
    pred = proba.argmax(0)
    cm2 = binariser(matrice_confusion(pred, np.asarray(cible), proba.shape[0], m), classes_interet)
    part = max(cm2[1].sum(), cm2[:, 1].sum()) / n if n else 0.0
    f1 = f1_binaire(cm2) if part >= PART_MIN_CLASSE else float("nan")
    return dict(n_valides=n, taux_erreur=float((cm2[0, 1] + cm2[1, 0]) / n) if n else float("nan"),
                part_interet=float(part), f1=f1, mauvaise=bool(np.isfinite(f1) and f1 < SEUIL_F1_TUILE),
                score_moyen=float(np.asarray(incertitude)[m].mean()) if n else float("nan"))


# ---------------------------------------------------------------- intervalles par groupe

def bootstrap_groupes(stat: Callable[[np.ndarray], float], groupes: Sequence, n_tirages: int = 1000,
                      niveau: float = 0.95, graine: int = 0) -> tuple[float, float, float]:
    """Intervalle percentile par bootstrap **sur les groupes** (sites, événements, scènes), jamais sur les tuiles.

    ``stat(indices)`` reçoit les indices des tuiles retenues (avec répétitions : un groupe tiré deux fois compte deux
    fois) et renvoie un nombre ; il somme en général des comptes par tuile. Renvoie (estimation, borne basse, borne
    haute). Les tirages non définis (``nan``) sont écartés.
    """
    groupes = np.asarray(groupes)
    noms, inv = np.unique(groupes, return_inverse=True)
    membres = [np.flatnonzero(inv == k) for k in range(len(noms))]
    rng = np.random.default_rng(graine)
    valeurs = []
    for _ in range(n_tirages):
        tirage = rng.integers(0, len(noms), len(noms))
        v = stat(np.concatenate([membres[k] for k in tirage]))
        if np.isfinite(v):
            valeurs.append(v)
    a = (1 - niveau) / 2
    bas, haut = np.quantile(valeurs, [a, 1 - a]) if valeurs else (float("nan"), float("nan"))
    return float(stat(np.arange(len(groupes)))), float(bas), float(haut)
