"""Protocole P2 : une garantie de risque à bord survit-elle au décalage (et, plus tard, à la quantification) ?

    .venv/bin/python tools/p2_conforme.py --nom unet_s1f11_officiel_g0
    .venv/bin/python tools/p2_conforme.py --nom <modele_int4> --seuils-depuis unet_s1f11_officiel_g0   # critère (iii)

Lit les sorties par tuile de ``experiments/<nom>/sorties/`` ; si elles manquent, les produit d'abord avec
``satseg.incertitude`` (inférence sur val, test et split hors distribution). Écrit ``experiments/<nom>/p2_conforme.json``.
Règles fixées avant la mesure dans ``docs/protocoles-experimentaux.md`` (P2) :

- **tuile** : gardée si son score moyen ≤ s ; s calé par CRC sur la **val** pour P(gardée et mauvaise) ≤ α ; une
  tuile est mauvaise si le F1 de la classe d'intérêt < 0,5 (0,3 et 0,7 en annexe) ;
- **pixel** : classe d'intérêt prédite si sa probabilité ≥ t ; t calé par CRC sur la val pour un taux moyen de
  faux négatifs ≤ α ; avec et sans temperature scaling ;
- contrôle (i) : sur 200 tirages calibration / test par groupe dans val ∪ test, risque moyen ≤ α + 0,01 ;
- (ii) la garantie casse hors distribution si la borne basse de l'intervalle à 95 % (bootstrap par groupe) dépasse α ;
- (iii) avec ``--seuils-depuis`` : seuils calés sur un autre modèle (le FP32) appliqués à celui-ci.

Avec un seul groupe hors distribution (la Bolivie, schéma officiel), l'intervalle par groupe n'existe pas : il vaut
``nan`` et le critère (ii) n'est pas tranché.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from satseg import conforme as C
from satseg import metriques as M
from satseg.incertitude import SCORES, charger_sorties, produire

ALPHAS = (0.05, 0.10)
SEUILS_F1 = (0.3, 0.5, 0.7)
PRINCIPAL = 0.5
RACINE = Path(__file__).resolve().parent.parent


def _intervalle(valeur_par_tuile: np.ndarray, groupes: np.ndarray, graine: int) -> tuple[float, float, float]:
    """Moyenne et intervalle à 95 % par bootstrap sur les groupes ; ``nan`` avec moins de deux groupes."""
    if len(np.unique(groupes)) < 2:
        return float(np.mean(valeur_par_tuile)), float("nan"), float("nan")
    return M.bootstrap_groupes(lambda i: float(valeur_par_tuile[i].mean()), groupes, 1000, graine=graine)


def _mauvaises(s: dict, seuil_f1: float) -> np.ndarray:
    return np.isfinite(s["f1"]) & (s["f1"] < seuil_f1)


def _casse(ic_bas: float, alpha: float) -> bool | None:
    return None if not np.isfinite(ic_bas) else bool(ic_bas > alpha)


def analyser(sorties: dict[str, dict[str, np.ndarray]], hors_distribution: str, n_tirages: int = 200,
             graine: int = 0, seuils: dict | None = None) -> dict:
    """Résultats de P2 à partir des sorties ``val``, ``test`` et ``hors_distribution`` (``satseg.incertitude``).

    ``seuils`` (clé ``seuils`` d'un autre résultat) remplace les seuils calés sur la val de ce modèle.
    """
    val, test = sorties["val"], sorties["test"]
    evalues = {"test": test, hors_distribution: sorties[hors_distribution]}
    res: dict = dict(hors_distribution=hors_distribution, tuile={}, pixel={}, controle={},
                     seuils=dict(tuile={}, pixel={}))

    for sc in SCORES:
        for a in ALPHAS:
            for sf in SEUILS_F1:
                cle = f"{sc}|alpha={a}|f1<{sf}"
                s_star = (seuils["tuile"][cle] if seuils is not None
                          else C.seuil_tuiles(val[f"moyen_{sc}"], _mauvaises(val, sf), a))
                res["seuils"]["tuile"][cle] = s_star
                ligne = {}
                for nom, s in evalues.items():
                    m = _mauvaises(s, sf)
                    gardee_mauvaise = ((s[f"moyen_{sc}"] <= s_star) & m).astype(float)
                    _, bas, haut = _intervalle(gardee_mauvaise, s["groupes"], graine)
                    ligne[nom] = C.risque_tuiles(s[f"moyen_{sc}"], m, s_star) | dict(
                        ic_bas=bas, ic_haut=haut, n_tuiles=int(len(m)), n_groupes=int(len(np.unique(s["groupes"]))))
                ligne["garantie_casse_hors_distribution"] = _casse(ligne[hors_distribution]["ic_bas"], a)
                res["tuile"][cle] = ligne
            if seuils is None:
                # contrôle (i) : dans la distribution, tirages calibration / test par groupe dans val ∪ test
                cle = f"{sc}|alpha={a}|f1<{PRINCIPAL}"
                e = C.evaluer_tuiles(np.concatenate([val[f"moyen_{sc}"], test[f"moyen_{sc}"]]),
                                     np.concatenate([_mauvaises(val, PRINCIPAL), _mauvaises(test, PRINCIPAL)]),
                                     np.concatenate([val["groupes"], test["groupes"]]), a,
                                     n_tirages=n_tirages, graine=graine)
                res["controle"][cle] = dict(risque_moyen=float(e["risque"].mean()),
                                            part_gardee_moyenne=float(e["part_gardee"].mean()),
                                            ok=bool(e["risque"].mean() <= a + 0.01))
    for calib in ("brut", "temp"):
        for a in ALPHAS:
            cle = f"{calib}|alpha={a}"
            t = seuils["pixel"][cle] if seuils is not None else C.seuil_fnr(val[f"hist_proba_{calib}"][:, 1], a)
            res["seuils"]["pixel"][cle] = t
            ligne = {}
            for nom, s in evalues.items():
                h = s[f"hist_proba_{calib}"]
                fnr = C.fnr_par_tuile(h[:, 1])[:, int(round(t * h.shape[-1]))]
                _, bas, haut = _intervalle(fnr, s["groupes"], graine)
                ligne[nom] = dict(fnr_moyen=float(fnr.mean()), ic_bas=bas, ic_haut=haut)
            ligne["garantie_casse_hors_distribution"] = _casse(ligne[hors_distribution]["ic_bas"], a)
            res["pixel"][cle] = ligne
    return res


def main(argv: list[str] | None = None) -> int:
    from satseg import entrainer as E

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nom", required=True)
    p.add_argument("--seuils-depuis", default=None, help="nom d'un autre modèle dont on applique les seuils")
    p.add_argument("--tirages", type=int, default=200)
    p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    p.add_argument("--experiences", type=Path, default=RACINE / "experiments")
    p.add_argument("--checkpoints", type=Path, default=RACINE / "checkpoints")
    a = p.parse_args(argv)

    exp = a.experiences / a.nom
    config = json.loads((exp / "resultats.json").read_text())["config"]
    schema = config["schema"]
    splits = E.SPLITS_EVAL_JEU[config.get("jeu", "sen1floods11")][schema]
    if splits[-1] in ("val", "test"):
        raise SystemExit(f"{a.nom} : aucun split hors distribution dans le schéma {schema!r}, P2 ne s'applique pas")
    if not all((exp / "sorties" / f"{s}.npz").is_file() for s in splits):
        produire(a.nom, a.checkpoints, a.experiences, threads=a.threads)
    sorties = {s: charger_sorties(exp / "sorties" / f"{s}.npz") for s in splits}
    seuils = None
    if a.seuils_depuis:
        seuils = json.loads((a.experiences / a.seuils_depuis / "p2_conforme.json").read_text())["seuils"]
    hd = splits[-1]
    r = analyser(sorties, hd, a.tirages, seuils=seuils) | dict(nom=a.nom, schema=schema,
                                                                 seuils_depuis=a.seuils_depuis)
    (exp / "p2_conforme.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))

    print(f"P2, {a.nom} (seuils : {a.seuils_depuis or 'val de ce modèle'}) ; tuile mauvaise si F1 < {PRINCIPAL}")
    for cle, v in r["tuile"].items():
        if cle.endswith(f"f1<{PRINCIPAL}"):
            ctl = r["controle"].get(cle, {})
            print(f"{cle:28s} test risque {v['test']['risque']:.3f} gardées {v['test']['part_gardee']:.2f} | "
                  f"{hd} risque {v[hd]['risque']:.3f} [{v[hd]['ic_bas']:.3f}, {v[hd]['ic_haut']:.3f}] "
                  f"casse={v['garantie_casse_hors_distribution']} | contrôle (i) "
                  f"{ctl.get('risque_moyen', float('nan')):.3f} ok={ctl.get('ok')}")
    for cle, v in r["pixel"].items():
        print(f"FNR {cle:16s} test {v['test']['fnr_moyen']:.3f} | {hd} {v[hd]['fnr_moyen']:.3f} "
              f"[{v[hd]['ic_bas']:.3f}, {v[hd]['ic_haut']:.3f}] casse={v['garantie_casse_hors_distribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
