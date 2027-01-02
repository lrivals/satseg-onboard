"""Scores d'incertitude sans réentraînement et temperature scaling (T22), sorties par tuile (lots L4 et L5).

    python -m satseg.incertitude --nom unet_s1f11_officiel_g0      # après l'entraînement (satseg.entrainer)
    python -m satseg.incertitude --nom unet_s1f11_region_ssn_g0    # méthode de T23 : lue dans la configuration
    python -m satseg.incertitude --ensemble unet_s1f11_region_g0 unet_s1f11_region_g1 … unet_s1f11_region_g4  # T24

Scores (``SCORES``), tous dans ``[0, 1]``, plus grand = plus incertain :

- ``msp`` : 1 − probabilité maximale ;
- ``entropie`` : entropie normalisée par ``log K`` ;
- ``msp_temp`` : 1 − probabilité maximale après temperature scaling.

Chaque méthode de ``satseg.modeles.methodes`` (L5) ajoute ses scores (``SCORES_METHODE``), eux aussi dans
``[0, 1]`` :

- ``evidentielle`` : ``vacuite`` = K / S de la Dirichlet ; ``msp`` et ``entropie`` portent sur sa moyenne α / S ;
- ``ssn``, ``multi`` et ``ensemble`` : ``info_mutuelle`` (H de la moyenne − moyenne des H, / log K) et
  ``desaccord`` (part des tirages, têtes ou modèles en désaccord avec la moyenne) ; ``msp`` et ``entropie`` portent
  sur la probabilité moyenne des membres.

Hors ``base``, les « logits » sont le log de la probabilité finale, et la température s'applique à eux :
softmax(log p / T). Pour ``base`` c'est exactement softmax(z / T) ; pour un ensemble, c'est la calibration de la
moyenne (« pool then calibrate »). Les tirages du SSN sont réensemencés par tuile (graine de l'expérience et
identifiant de la tuile) : une passe redonne les mêmes sorties.

La température est calée sur la **val seule**, en minimisant la NLL sur un échantillon de ses pixels valides. Une
température positive ne change pas l'argmax : la segmentation et ses erreurs sont les mêmes, seules la confiance et
la calibration changent.

Pour chaque split évalué, ``experiments/<nom>/sorties/<split>.npz`` garde, **par tuile**, des comptes additifs
(``satseg.metriques``) au lieu des cartes de pixels :

- ``ids``, ``groupes`` ;
- ``confusion`` ``(n, K, K)`` ;
- ``calib_brut`` et ``calib_temp`` ``(n, 3, 15)`` : cases ECE avant et après température ;
- ``score_<s>`` ``(n, 2, 2000)`` : histogrammes du score ``s`` pour les pixels justes et faux, en cases
  logarithmiques près de 0 (``satseg.metriques.case_score``) ;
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
import zlib
from collections.abc import Callable, Sequence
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
SCORES_METHODE = {"base": (), "evidentielle": ("vacuite",), "ssn": ("info_mutuelle", "desaccord"),
                  "multi": ("info_mutuelle", "desaccord"), "ensemble": ("info_mutuelle", "desaccord")}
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
def _appareil(modele: nn.Module) -> torch.device:
    """Appareil des paramètres du modèle (CPU s'il n'en a pas)."""
    return next(modele.parameters(), torch.empty(0)).device


def logits_tuile(modele: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Logits ``(K, H, W)`` d'une tuile ``(C, H, W)``."""
    modele.eval()
    return modele(image[None].to(_appareil(modele)))[0].cpu()


class Predicteur:
    """Prédiction d'une tuile pour une méthode : ``predicteur(image, cle)`` → (logits ``(K, H, W)``, scores
    propres ``{nom: (H, W)}``). ``cle`` (identifiant de la tuile) réensemence les tirages du SSN."""

    def __init__(self, methode: str, modele: nn.Module, options: dict | None = None, graine: int = 0):
        from satseg.modeles import methodes as MT

        self.methode, self.modele, self.graine = methode, modele, graine
        self.options = MT.options_completes(methode, options)
        self.scores_sup = SCORES_METHODE[methode]

    def _generateur(self, cle: str) -> torch.Generator:
        return torch.Generator().manual_seed(self.graine * 1_000_003 + zlib.crc32(cle.encode()))

    @torch.no_grad()
    def __call__(self, image: torch.Tensor, cle: str = "") -> tuple[torch.Tensor, dict[str, np.ndarray]]:
        from satseg.modeles import methodes as MT

        if self.methode == "base":
            return logits_tuile(self.modele, image), {}
        image = image[None].to(_appareil(self.modele))
        r = {k: v.cpu() for k, v in MT.predire(self.methode, self.modele, image, self.options,
                                              self._generateur(cle)).items()}
        if "membres" in r:
            a = MT.agreger_membres(r["membres"][:, 0])
            sup = {k: a[k].numpy() for k in self.scores_sup}
            return a["proba"].log(), sup
        proba = r["proba"][0].double().clamp_min(1e-12)
        return proba.log(), {"vacuite": r["vacuite"][0].double().clamp(0, 1).numpy()}


class PredicteurEnsemble:
    """Ensemble de modèles ``base`` (T24) : chacun applique **sa** normalisation (calculée sur le train avec sa
    graine) à l'image brute, puis les probabilités sont réunies par ``agreger_membres``."""

    scores_sup = SCORES_METHODE["ensemble"]

    def __init__(self, membres: Sequence[tuple[nn.Module, J.Normalisation]]):
        if len(membres) < 2:
            raise ValueError("un ensemble demande au moins deux modèles")
        self.membres = list(membres)

    @torch.no_grad()
    def __call__(self, image: torch.Tensor, cle: str = "") -> tuple[torch.Tensor, dict[str, np.ndarray]]:
        from satseg.modeles import methodes as MT

        brut = image.numpy()
        probas = [torch.softmax(logits_tuile(m, torch.from_numpy(n.appliquer(brut))), 0) for m, n in self.membres]
        a = MT.agreger_membres(torch.stack(probas))
        return a["proba"].log(), {k: a[k].numpy() for k in self.scores_sup}


def _en_predicteur(p: nn.Module | Callable) -> Callable:
    """Un ``nn.Module`` nu est un modèle ``base`` (comportement de L4)."""
    return Predicteur("base", p) if isinstance(p, nn.Module) else p


# ---------------------------------------------------------------- temperature scaling

def calibrer_temperature(modele: nn.Module | Callable, jeu: J.JeuTuiles, pixels_par_tuile: int = 20_000,
                         graine: int = 0) -> float:
    """Température T > 0 qui minimise la NLL de ``softmax(logits / T)`` sur des pixels valides de la **val**.

    ``modele`` : un ``nn.Module`` (``base``) ou un prédicteur (``Predicteur``, ``PredicteurEnsemble``)."""
    if jeu.split != "val":
        raise FuiteDeSplit(f"température calée sur le split {jeu.split!r} : seule la val est permise")
    predicteur = _en_predicteur(modele)
    rng = np.random.default_rng(graine)
    lots_z, lots_y = [], []
    for i in range(len(jeu)):
        x = jeu[i]
        z = predicteur(x["image"], x["id"])[0].reshape(jeu.n_classes, -1)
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

def sorties_tuiles(modele: nn.Module | Callable, jeu: J.JeuTuiles, temperature: float) -> dict[str, np.ndarray]:
    """Comptes et métriques de chaque tuile du jeu, pour les trois scores, ceux de la méthode et les deux
    calibrations. ``modele`` : un ``nn.Module`` (``base``) ou un prédicteur."""
    predicteur = _en_predicteur(modele)
    noms_scores = SCORES + tuple(predicteur.scores_sup)
    k = jeu.n_classes
    champs: dict[str, list] = {c: [] for c in ("ids", "groupes", "confusion", "calib_brut", "calib_temp",
                                               "hist_proba_brut", "hist_proba_temp", "f1", "mauvaise",
                                               "part_interet", "taux_erreur", "n_valides")}
    for s in noms_scores:
        champs[f"score_{s}"], champs[f"moyen_{s}"] = [], []
    interet = list(jeu.classes_interet)
    for i in range(len(jeu)):
        x = jeu[i]
        z, sup = predicteur(x["image"], x["id"])
        z = z.double()  # softmax en float64 : en float32, les MSP sous ~6e-8 deviendraient des ex æquo à 0
        brut = torch.softmax(z, 0).numpy()
        temp = torch.softmax(z / temperature, 0).numpy()
        cible, masque = x["cible"].numpy(), x["masque"].numpy()
        pred = brut.argmax(0)
        juste = (pred == cible)[masque]
        scores = dict(msp=msp(brut), entropie=entropie(brut), msp_temp=msp(temp)) | sup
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


def charger_sorties(chemin: Path, cles: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Toutes les sorties, ou seulement ``cles`` (celles qui existent) : chaque tableau se décompresse à part."""
    with np.load(chemin, allow_pickle=False) as f:
        return {k: f[k] for k in f.files if cles is None or k in cles}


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

def _charger_experience(nom: str, dossier_checkpoints: Path | None, dossier_experiences: Path | None,
                        appareil: str = "cpu"):
    """(configuration, normalisation, modèle chargé de ``meilleur.pt``) d'une expérience de ``satseg.entrainer``."""
    from satseg import entrainer as E

    ck = Path(dossier_checkpoints or E.RACINE / "checkpoints") / nom
    exp = Path(dossier_experiences or E.RACINE / "experiments") / nom
    r = json.loads((exp / "resultats.json").read_text())
    cfg = E.Config(**r["config"])
    norm = J.Normalisation.depuis_dict(r["normalisation"])
    from satseg import quantif as Q

    modele = Q.construire(cfg.methode, len(cfg.bandes), E.JEUX[cfg.jeu].n_classes, cfg.largeurs, cfg.options,
                          cfg.bits)
    modele.load_state_dict(torch.load(ck / "meilleur.pt", weights_only=True, map_location="cpu"))
    return cfg, norm, modele.to(appareil).eval()


def _passe(predicteur: Callable, jeu_de: Callable[[str], J.JeuTuiles], splits: Sequence[str], exp: Path,
           graine: int, resume: dict) -> dict:
    """Température calée sur la val, puis sorties et résumé de chaque split : une passe par méthode."""
    val = jeu_de("val")
    t = calibrer_temperature(predicteur, val, graine=graine)
    resume |= dict(temperature=t, splits={})
    noms_scores = SCORES + tuple(predicteur.scores_sup)
    for s in splits:
        so = sorties_tuiles(predicteur, val if s == "val" else jeu_de(s), t)
        ecrire_sorties(exp / "sorties" / f"{s}.npz", so)
        resume["splits"][s] = {sc: resumer(so, sc) for sc in noms_scores}
    exp.mkdir(parents=True, exist_ok=True)
    (exp / "incertitude.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False))
    return resume


def produire(nom: str, dossier_checkpoints: Path | None = None, dossier_experiences: Path | None = None,
             threads: int = 4, appareil: str = "cpu") -> dict:
    """Charge ``checkpoints/<nom>/meilleur.pt`` et la configuration de ``experiments/<nom>/resultats.json`` (méthode
    comprise), cale la température sur la val, écrit les sorties de chaque split évalué et ``incertitude.json``."""
    from satseg import entrainer as E

    torch.set_num_threads(threads)
    cfg, norm, modele = _charger_experience(nom, dossier_checkpoints, dossier_experiences, appareil)
    exp = Path(dossier_experiences or E.RACINE / "experiments") / nom
    predicteur = Predicteur(cfg.methode, modele, cfg.options, cfg.graine)
    return _passe(predicteur, lambda s: E.jeu_de(cfg, s, norm), E.SPLITS_EVAL_JEU[cfg.jeu][cfg.schema], exp,
                  cfg.graine, dict(nom=nom, jeu=cfg.jeu, schema=cfg.schema, methode=cfg.methode, bits=cfg.bits,
                                   depuis=cfg.depuis, variante=E.variante(cfg),
                                   scores=list(SCORES + predicteur.scores_sup)))


def nom_ensemble(noms: Sequence[str]) -> str:
    """``unet_s1f11_region_g0`` … ``_g4`` → ``unet_s1f11_region_ensemble5`` ; ``…_g0_int4`` → ``…_ensemble5_int4``."""
    prefixe, fin = noms[0].rsplit("_g", 1)
    bits = fin.split("_", 1)[1] if "_" in fin else ""
    return f"{prefixe}_ensemble{len(noms)}" + (f"_{bits}" if bits else "")


def produire_ensemble(noms: Sequence[str], nom_sortie: str | None = None, dossier_checkpoints: Path | None = None,
                      dossier_experiences: Path | None = None, threads: int = 4, appareil: str = "cpu") -> dict:
    """Ensemble (T24) de modèles ``base`` de même schéma, mêmes bandes et mêmes données, à graines différentes :
    mêmes sorties par tuile que ``produire``, dans ``experiments/<nom_sortie>/``."""
    from satseg import entrainer as E

    torch.set_num_threads(threads)
    charges = [_charger_experience(n, dossier_checkpoints, dossier_experiences, appareil) for n in noms]
    cfgs = [c for c, _, _ in charges]
    if any(c.methode != "base" for c in cfgs):
        raise ValueError("un ensemble réunit des modèles « base »")
    if len({(c.jeu, c.schema, c.bandes, c.bits, bool(c.depuis), json.dumps(c.donnees, sort_keys=True))
            for c in cfgs}) != 1:
        raise ValueError("modèles d'ensemble de jeux, schémas, bandes, précisions ou données différents")
    if len({c.graine for c in cfgs}) != len(cfgs):
        raise ValueError("deux modèles de l'ensemble ont la même graine")
    cfg = cfgs[0]
    nom_sortie = nom_sortie or nom_ensemble(noms)
    exp = Path(dossier_experiences or E.RACINE / "experiments") / nom_sortie
    predicteur = PredicteurEnsemble([(m, n) for _, n, m in charges])
    return _passe(predicteur, lambda s: E.jeu_de(cfg, s, None), E.SPLITS_EVAL_JEU[cfg.jeu][cfg.schema], exp, 0,
                  dict(nom=nom_sortie, jeu=cfg.jeu, schema=cfg.schema, methode="ensemble", bits=cfg.bits,
                       variante=E.variante(cfg), membres=list(noms), scores=list(SCORES + predicteur.scores_sup)))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--nom", help="une expérience de satseg.entrainer (méthode lue dans sa configuration)")
    q.add_argument("--ensemble", nargs="+", metavar="NOM", help="expériences « base » à graines différentes (T24)")
    p.add_argument("--sortie", default=None, help="nom de l'ensemble (défaut : <préfixe>_ensemble<M>)")
    p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    p.add_argument("--appareil", default="cpu", choices=("cpu", "cuda", "auto"), help="auto : cuda si disponible")
    a = p.parse_args(argv)
    from satseg.entrainer import choisir_appareil

    app = choisir_appareil(a.appareil)
    r = (produire(a.nom, threads=a.threads, appareil=app) if a.nom
         else produire_ensemble(a.ensemble, a.sortie, threads=a.threads, appareil=app))
    print(f"température (val) : {r['temperature']:.3f}")
    for s, par_score in r["splits"].items():
        for sc, v in par_score.items():
            print(f"{s:12s} {sc:13s} mIoU {v['miou']:.3f}  ECE {v['ece_brut']:.4f} -> {v['ece_temp']:.4f}  "
                  f"AUROC {v['auroc']:.3f}  E-AURC {v['eaurc']:.4f}  AUROC tuile {v['auroc_tuile']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
