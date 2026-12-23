"""Prédiction conforme pour la décision à bord (protocole P2, ``docs/protocoles-experimentaux.md``).

Conformal risk control (CRC, Angelopoulos et al., arXiv:2208.02814) : pour une perte L_i(λ) dans ``[0, B]``,
monotone en λ, on choisit sur n exemples de calibration le λ le plus permissif tel que
``(Σ_i L_i(λ) + B) / (n + 1) ≤ α``. Si calibration et test sont échangeables, E[L_test(λ)] ≤ α.

Deux pertes :

- **Tuile** : on garde (descend comme fiable) une tuile si son score d'incertitude moyen est ≤ s. Perte
  ``1[tuile gardée et mauvaise]`` (« mauvaise » : ``satseg.metriques.metriques_tuile``), croissante en s. Le risque
  contrôlé est P(tuile gardée et mauvaise) ≤ α.
- **Pixel** : la classe d'intérêt (eau, nuage) est prédite quand sa probabilité est ≥ t. Perte = taux de faux
  négatifs de la tuile (0 si la tuile n'a aucun pixel positif), croissante en t ; calculée depuis les histogrammes
  par tuile de ``satseg.metriques.histogramme_proba``.

Les seuils retenus sont des valeurs de la calibration (score d'une tuile, bord de case) : c'est un peu plus prudent
que la borne exacte, donc la garantie tient toujours. Les tirages calibration / test se font **par groupe** (site,
événement) : plusieurs dates d'un même site ne sont pas échangeables avec le reste.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np


def seuil_tuiles(scores: np.ndarray, mauvaises: np.ndarray, alpha: float, borne: float = 1.0) -> float:
    """Plus grand seuil s (valeur de score de la calibration) tel que (#{score ≤ s et mauvaise} + B) / (n + 1) ≤ α.

    Renvoie ``-inf`` (ne rien garder) si aucun seuil ne convient, ce qui arrive dès que (B / (n + 1)) > α.
    """
    s = np.asarray(scores, dtype=np.float64)
    m = np.asarray(mauvaises, dtype=bool)
    n = s.size
    valeurs, inv = np.unique(s, return_inverse=True)
    cumul = np.cumsum(np.bincount(inv, weights=m, minlength=valeurs.size))
    ok = (cumul + borne) / (n + 1) <= alpha
    return float(valeurs[np.flatnonzero(ok)[-1]]) if ok.any() else float("-inf")


def risque_tuiles(scores: np.ndarray, mauvaises: np.ndarray, seuil: float) -> dict[str, float]:
    """Risque contrôlé P(gardée et mauvaise), part de tuiles gardées, et risque parmi les gardées."""
    g = np.asarray(scores, dtype=np.float64) <= seuil
    m = np.asarray(mauvaises, dtype=bool)
    return dict(risque=float((g & m).mean()), part_gardee=float(g.mean()),
                risque_parmi_gardees=float((g & m).sum() / g.sum()) if g.any() else float("nan"))


def fnr_par_tuile(hist_positifs: np.ndarray) -> np.ndarray:
    """``(n_tuiles, n_cases + 1)`` : FNR de chaque tuile pour t = k / n_cases, k = 0..n_cases.

    ``hist_positifs`` est la ligne 1 (vrais positifs) des histogrammes de ``histogramme_proba``, une ligne par tuile.
    À t = k / n, les pixels de probabilité < t sont exactement ceux des cases 0..k − 1.
    """
    h = np.atleast_2d(np.asarray(hist_positifs, dtype=np.float64))
    cumul = np.concatenate([np.zeros((h.shape[0], 1)), np.cumsum(h, axis=1)], axis=1)
    tot = cumul[:, -1:]
    return np.divide(cumul, tot, out=np.zeros_like(cumul), where=tot > 0)


def seuil_fnr(hist_positifs: np.ndarray, alpha: float) -> float:
    """Plus grand seuil t = k / n_cases tel que (Σ_i FNR_i(t) + 1) / (n + 1) ≤ α ; 0 (tout prédire positif) sinon."""
    f = fnr_par_tuile(hist_positifs)
    n, k = f.shape[0], f.shape[1] - 1
    ok = (f.sum(0) + 1.0) / (n + 1) <= alpha
    return float(np.flatnonzero(ok)[-1] / k) if ok.any() else 0.0


def fnr_moyen(hist_positifs: np.ndarray, seuil: float) -> float:
    """Moyenne sur les tuiles du FNR au seuil t (le risque que contrôle ``seuil_fnr``) ; t doit être un bord de case."""
    f = fnr_par_tuile(hist_positifs)
    k = f.shape[1] - 1
    j = int(round(seuil * k))
    if not np.isclose(j / k, seuil):
        raise ValueError("le seuil doit être un bord de case (k / n_cases)")
    return float(f[:, j].mean())


def tirages_par_groupe(groupes: Sequence, part_calibration: float = 0.5, n_tirages: int = 200,
                       graine: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Partitions aléatoires (indices de calibration, indices de test), les groupes restant entiers."""
    g = np.asarray(groupes)
    noms, inv = np.unique(g, return_inverse=True)
    n_cal = int(round(part_calibration * len(noms)))
    if not 0 < n_cal < len(noms):
        raise ValueError("il faut au moins un groupe de chaque côté")
    rng = np.random.default_rng(graine)
    for _ in range(n_tirages):
        cal = np.zeros(len(noms), bool)
        cal[rng.choice(len(noms), n_cal, replace=False)] = True
        yield np.flatnonzero(cal[inv]), np.flatnonzero(~cal[inv])


def evaluer_tuiles(scores: np.ndarray, mauvaises: np.ndarray, groupes: Sequence, alpha: float,
                   part_calibration: float = 0.5, n_tirages: int = 200, graine: int = 0) -> dict[str, np.ndarray]:
    """Contrôle (i) de P2 : risque et part gardée sur le test de chaque tirage, seuil calé sur la calibration."""
    s = np.asarray(scores, dtype=np.float64)
    m = np.asarray(mauvaises, dtype=bool)
    risques, parts = [], []
    for cal, test in tirages_par_groupe(groupes, part_calibration, n_tirages, graine):
        r = risque_tuiles(s[test], m[test], seuil_tuiles(s[cal], m[cal], alpha))
        risques.append(r["risque"])
        parts.append(r["part_gardee"])
    return dict(risque=np.array(risques), part_gardee=np.array(parts))
