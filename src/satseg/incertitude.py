"""Scores d'incertitude sans réentraînement et temperature scaling (T22), sorties par tuile (lot L4).

    python -m satseg.incertitude --nom unet_s1f11_officiel_g0      # après l'entraînement (satseg.entrainer)

Scores (``SCORES``), tous dans ``[0, 1]``, plus grand = plus incertain :

- ``msp`` : 1 − probabilité maximale ;
- ``entropie`` : entropie normalisée par ``log K`` ;
- ``msp_temp`` : 1 − probabilité maximale après temperature scaling.

La température est calée sur la **val seule**, en minimisant la NLL sur un échantillon de ses pixels valides. Une
température positive ne change pas l'argmax : la segmentation et ses erreurs sont les mêmes, seules la confiance et
la calibration changent.

Pour chaque split évalué, ``experiments/<nom>/sorties/<split>.npz`` garde, **par tuile**, des comptes additifs
(``satseg.metriques``) au lieu des cartes de pixels :

- ``ids``, ``groupes`` ;
- ``confusion`` ``(n, K, K)`` ;
- ``calib_brut`` et ``calib_temp`` ``(n, 3, 15)`` : cases ECE avant et après température ;
- ``score_<s>`` ``(n, 2, 1000)`` : histogrammes du score ``s`` pour les pixels justes et faux ;
- ``moyen_<s>`` ``(n,)`` : score moyen de la tuile ;
- ``hist_proba_brut`` et ``hist_proba_temp`` ``(n, 2, 100)`` : probabilité de la classe d'intérêt, pour le CRC au
  pixel ;
- ``f1``, ``mauvaise``, ``part_interet``, ``taux_erreur``, ``n_valides`` ``(n,)`` : règle de la tuile mauvaise (P2).

``incertitude.json`` résume ces sorties par split et par score.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from torch import nn

from satseg import metriques as M
from satseg.data import jeux as J
from satseg.data.splits import FuiteDeSplit

SCORES = ("msp", "entropie", "msp_temp")
BORNES_TEMPERATURE = (0.05, 20.0)


# ---------------------------------------------------------------- scores

def msp(proba: np.ndarray) -> np.ndarray:
    """1 − probabilité maximale ; ``proba`` de forme ``(K, …)``."""
    return 1.0 - np.asarray(proba).max(axis=0)


def entropie(proba: np.ndarray) -> np.ndarray:
    """Entropie normalisée par ``log K``, dans ``[0, 1]`` ; ``proba`` de forme ``(K, …)``."""
    p = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    h = -(p * np.log(p)).sum(axis=0) / np.log(p.shape[0])
    return np.clip(h, 0.0, 1.0)


@torch.no_grad()
def logits_tuile(modele: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Logits ``(K, H, W)`` d'une tuile ``(C, H, W)``."""
    modele.eval()
    return modele(image[None])[0]


# ---------------------------------------------------------------- temperature scaling

def calibrer_temperature(modele: nn.Module, jeu: J.JeuTuiles, pixels_par_tuile: int = 20_000,
                         graine: int = 0) -> float:
    """Température T > 0 qui minimise la NLL de ``softmax(logits / T)`` sur des pixels valides de la **val**."""
    if jeu.split != "val":
        raise FuiteDeSplit(f"température calée sur le split {jeu.split!r} : seule la val est permise")
    rng = np.random.default_rng(graine)
    lots_z, lots_y = [], []
    for i in range(len(jeu)):
        x = jeu[i]
        z = logits_tuile(modele, x["image"]).reshape(jeu.n_classes, -1)
        valides = np.flatnonzero(x["masque"].numpy().ravel())
        if valides.size == 0:
            continue
        choix = torch.from_numpy(rng.choice(valides, min(pixels_par_tuile, valides.size), replace=False))
        lots_z.append(z[:, choix].T)
        lots_y.append(x["cible"].reshape(-1)[choix])
    z, y = torch.cat(lots_z).double(), torch.cat(lots_y)

    def nll(log_t: float) -> float:
        return float(nn.functional.cross_entropy(z / np.exp(log_t), y))

    r = minimize_scalar(nll, bounds=tuple(np.log(BORNES_TEMPERATURE)), method="bounded",
                        options=dict(xatol=1e-4))
    return float(np.exp(r.x))


# ---------------------------------------------------------------- sorties par tuile

def sorties_tuiles(modele: nn.Module, jeu: J.JeuTuiles, temperature: float) -> dict[str, np.ndarray]:
    """Comptes et métriques de chaque tuile du jeu, pour les trois scores et les deux calibrations."""
    k = jeu.n_classes
    champs: dict[str, list] = {c: [] for c in ("ids", "groupes", "confusion", "calib_brut", "calib_temp",
                                               "hist_proba_brut", "hist_proba_temp", "f1", "mauvaise",
                                               "part_interet", "taux_erreur", "n_valides")}
    for s in SCORES:
        champs[f"score_{s}"], champs[f"moyen_{s}"] = [], []
    interet = list(jeu.classes_interet)
    for i in range(len(jeu)):
        x = jeu[i]
        z = logits_tuile(modele, x["image"])
        brut = torch.softmax(z, 0).double().numpy()
        temp = torch.softmax(z / temperature, 0).double().numpy()
        cible, masque = x["cible"].numpy(), x["masque"].numpy()
        pred = brut.argmax(0)
        juste = (pred == cible)[masque]
        scores = dict(msp=msp(brut), entropie=entropie(brut), msp_temp=msp(temp))
        tuile = M.metriques_tuile(brut, cible, masque, scores["msp"], interet)
        champs["ids"].append(x["id"])
        champs["groupes"].append(x["groupe"])
        champs["confusion"].append(M.matrice_confusion(pred, cible, k, masque))
        champs["calib_brut"].append(M.cases_calibration(brut.max(0)[masque], juste))
        champs["calib_temp"].append(M.cases_calibration(temp.max(0)[masque], juste))
        positif = np.isin(cible, interet) & masque
        champs["hist_proba_brut"].append(M.histogramme_proba(brut[interet].sum(0), positif, masque))
        champs["hist_proba_temp"].append(M.histogramme_proba(temp[interet].sum(0), positif, masque))
        for c in ("f1", "mauvaise", "part_interet", "taux_erreur", "n_valides"):
            champs[c].append(tuile[c])
        for s, v in scores.items():
            champs[f"score_{s}"].append(M.histogramme_score(v[masque], ~juste))
            champs[f"moyen_{s}"].append(float(v[masque].mean()) if masque.any() else float("nan"))
    out = {c: np.asarray(v) for c, v in champs.items()}
    out["n_classes"] = np.asarray(k)
    out["temperature"] = np.asarray(temperature)
    return out


def ecrire_sorties(chemin: Path, sorties: dict[str, np.ndarray]) -> Path:
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(chemin, **sorties)
    return chemin


def charger_sorties(chemin: Path) -> dict[str, np.ndarray]:
    with np.load(chemin, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def resumer(sorties: dict[str, np.ndarray], score: str, indices: np.ndarray | None = None) -> dict[str, float]:
    """Métriques au pixel et à la tuile d'un ensemble de tuiles, pour un score ; ECE avant et après température."""
    i = np.arange(len(sorties["ids"])) if indices is None else np.asarray(indices)
    k = int(sorties["n_classes"])
    calib = "calib_temp" if score.endswith("_temp") else "calib_brut"
    c = M.Comptes(k, sorties["confusion"][i].sum(0), sorties[calib][i].sum(0), sorties[f"score_{score}"][i].sum(0))
    r = c.resume()
    r["iou_par_classe"] = M.iou_par_classe(c.confusion).tolist()
    r["ece_brut"] = M.ece_depuis_cases(sorties["calib_brut"][i].sum(0))
    r["ece_temp"] = M.ece_depuis_cases(sorties["calib_temp"][i].sum(0))
    moyen, mauvaise = sorties[f"moyen_{score}"][i], sorties["mauvaise"][i].astype(bool)
    ok = np.isfinite(moyen)
    r["auroc_tuile"] = M.auroc(moyen[ok], mauvaise[ok]) if ok.any() else float("nan")
    rho = spearmanr(moyen[ok], sorties["taux_erreur"][i][ok]).statistic if ok.sum() > 2 else float("nan")
    r["spearman_tuile"] = float(rho)
    r["part_mauvaises"] = float(mauvaise.mean()) if mauvaise.size else float("nan")
    return r


# ---------------------------------------------------------------- à partir d'un entraînement

def produire(nom: str, dossier_checkpoints: Path | None = None, dossier_experiences: Path | None = None,
             threads: int = 4) -> dict:
    """Charge ``checkpoints/<nom>/meilleur.pt`` et la configuration de ``experiments/<nom>/resultats.json``, cale
    la température sur la val, écrit les sorties de chaque split évalué et ``incertitude.json``."""
    from satseg import entrainer as E
    from satseg.modeles.unet import UNetCompact

    torch.set_num_threads(threads)
    ck = Path(dossier_checkpoints or E.RACINE / "checkpoints") / nom
    exp = Path(dossier_experiences or E.RACINE / "experiments") / nom
    r = json.loads((exp / "resultats.json").read_text())
    cfg = E.Config(**r["config"])
    norm = J.Normalisation.depuis_dict(r["normalisation"])
    donnees = E._chemins(cfg)
    val = J.Sen1Floods11("val", norm, cfg.schema, cfg.bandes, **donnees)
    modele = UNetCompact(len(cfg.bandes), val.n_classes, cfg.largeurs)
    modele.load_state_dict(torch.load(ck / "meilleur.pt", weights_only=True))
    t = calibrer_temperature(modele, val, graine=cfg.graine)
    resume = dict(nom=nom, schema=cfg.schema, temperature=t, splits={})
    for s in E.SPLITS_EVAL[cfg.schema]:
        jeu = val if s == "val" else J.Sen1Floods11(s, norm, cfg.schema, cfg.bandes, **donnees)
        so = sorties_tuiles(modele, jeu, t)
        ecrire_sorties(exp / "sorties" / f"{s}.npz", so)
        resume["splits"][s] = {sc: resumer(so, sc) for sc in SCORES}
    (exp / "incertitude.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False))
    return resume


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nom", required=True)
    p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    a = p.parse_args(argv)
    r = produire(a.nom, threads=a.threads)
    print(f"température (val) : {r['temperature']:.3f}")
    for s, par_score in r["splits"].items():
        for sc, v in par_score.items():
            print(f"{s:12s} {sc:9s} mIoU {v['miou']:.3f}  ECE {v['ece_brut']:.4f} -> {v['ece_temp']:.4f}  "
                  f"AUROC {v['auroc']:.3f}  E-AURC {v['eaurc']:.4f}  AUROC tuile {v['auroc_tuile']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
