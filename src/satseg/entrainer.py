"""Entraînement FP32 du U-Net compact sur Sen1Floods11 (T20), à graine fixée et reprenable.

    python -m satseg.entrainer --schema officiel --graine 0     # comparaison avec la littérature (test officiel)
    python -m satseg.entrainer --schema region --graine 0       # protocole du projet (test hors région)

Écrit ``checkpoints/<nom>/reprise.pt`` à chaque époque (``satseg.reprise``), ``checkpoints/<nom>/meilleur.pt``
(``state_dict`` seul, le meilleur sur la val selon l'IoU de l'eau) et ``experiments/<nom>/resultats.json``. Ce
fichier contient la configuration, la normalisation, le coût du modèle, l'historique, et les métriques de chaque split
hors train, globales et par événement. Relancée après une interruption, la même commande reprend là où elle s'était
arrêtée.

Chaque époque est une fonction de (graine, époque) seulement : ordre des tuiles, recadrages et retournements sont tirés
de générateurs réensemencés à chaque époque. Avec les états du modèle, de l'optimiseur et du scheduler sauvés par
``satseg.reprise``, une reprise redonne exactement l'entraînement continu.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from satseg import metriques as M
from satseg import reprise
from satseg.data import jeux as J
from satseg.modeles.unet import LARGEURS, UNetCompact, nombre_parametres, operations_par_pixel

RACINE = Path(__file__).resolve().parents[2]
SPLITS_EVAL = {"region": ("val", "test", "test_region"), "officiel": ("val", "test", "bolivia")}


@dataclass
class Config:
    nom: str = ""
    schema: str = "region"
    graine: int = 0
    bandes: tuple[str, ...] = J.BANDES_S2
    largeurs: tuple[int, ...] = LARGEURS
    epochs: int = 30
    lot: int = 8
    recadrage: int = 256
    recadrages_par_tuile: int = 2
    lr: float = 1e-3
    decroissance: float = 1e-4
    poids_eau: float = 2.0
    eval_chaque: int = 3
    threads: int = 4
    donnees: dict = field(default_factory=dict)  # racine, dossier_splits (tests sur données synthétiques)

    def __post_init__(self):
        if self.schema not in SPLITS_EVAL:
            raise ValueError(f"schéma {self.schema!r} inconnu")
        self.bandes, self.largeurs = tuple(self.bandes), tuple(self.largeurs)
        self.donnees = {k: str(v) for k, v in self.donnees.items()}  # chemins en texte : config sérialisable
        self.nom = self.nom or f"unet_s1f11_{self.schema}_g{self.graine}"


def _chemins(cfg: Config) -> dict:
    return {k: Path(v) for k, v in cfg.donnees.items()}


def _graines(g: int) -> None:
    random.seed(g)
    np.random.seed(g)
    torch.manual_seed(g)


def _augmenter(image: torch.Tensor, cible: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Retournements et rotations de 90° tirés par tuile : invariances d'une vue verticale."""
    sorties_i, sorties_c = [], []
    for x, y in zip(image, cible):
        k, h, v = torch.randint(0, 4, (1,), generator=gen).item(), *torch.randint(0, 2, (2,), generator=gen).tolist()
        if h:
            x, y = x.flip(-1), y.flip(-1)
        if v:
            x, y = x.flip(-2), y.flip(-2)
        sorties_i.append(torch.rot90(x, k, (-2, -1)))
        sorties_c.append(torch.rot90(y, k, (-2, -1)))
    return torch.stack(sorties_i), torch.stack(sorties_c)


@torch.no_grad()
def evaluer(modele: nn.Module, jeu: J.JeuTuiles) -> dict:
    """Inférence sur les tuiles entières ; métriques globales et par groupe (événement). Score : MSP."""
    modele.eval()
    par_groupe: dict[str, M.Comptes] = {}
    n_tuiles: dict[str, int] = {}
    for i in range(len(jeu)):
        x = jeu[i]
        proba = torch.softmax(modele(x["image"][None]), 1)[0].numpy()
        c = M.comptes_tuile(proba, x["cible"].numpy(), x["masque"].numpy(), 1.0 - proba.max(0))
        g = x["groupe"]
        par_groupe[g] = par_groupe[g] + c if g in par_groupe else c
        n_tuiles[g] = n_tuiles.get(g, 0) + 1

    def resume(c: M.Comptes) -> dict:
        iou = M.iou_par_classe(c.confusion)
        return c.resume() | dict(iou_sec=float(iou[0]), iou_eau=float(iou[1]))

    total = sum(par_groupe.values(), M.Comptes(jeu.n_classes))
    return dict(n_tuiles=len(jeu), **resume(total),
                par_groupe={g: dict(n_tuiles=n_tuiles[g], **resume(c)) for g, c in sorted(par_groupe.items())})


def entrainer(cfg: Config, dossier_checkpoints: Path = RACINE / "checkpoints",
              dossier_experiences: Path = RACINE / "experiments", arret_apres: int | None = None) -> dict | None:
    """Entraîne (ou reprend) et renvoie les résultats ; ``arret_apres`` = époques au plus dans cette exécution
    (simule une interruption ; renvoie alors ``None``)."""
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    _graines(cfg.graine)
    ck_dir, exp_dir = Path(dossier_checkpoints) / cfg.nom, Path(dossier_experiences) / cfg.nom
    ck, meilleur = ck_dir / "reprise.pt", ck_dir / "meilleur.pt"

    brut = J.Sen1Floods11("train", None, cfg.schema, cfg.bandes, **_chemins(cfg))
    norm = J.normalisation_train(brut, graine=cfg.graine)
    train = J.Sen1Floods11("train", norm, cfg.schema, cfg.bandes, taille_recadrage=cfg.recadrage, **_chemins(cfg))
    val = J.Sen1Floods11("val", norm, cfg.schema, cfg.bandes, **_chemins(cfg))

    modele = UNetCompact(len(cfg.bandes), train.n_classes, cfg.largeurs)
    opt = torch.optim.AdamW(modele.parameters(), lr=cfg.lr, weight_decay=cfg.decroissance)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    perte = nn.CrossEntropyLoss(weight=torch.tensor([1.0, cfg.poids_eau]), ignore_index=J.IGNORE)

    config = json.loads(json.dumps(asdict(cfg)))  # tuples -> listes, comme relu depuis le checkpoint
    epoch0, config_ck = reprise.reprendre(ck, modele, opt, sched)
    if config_ck is not None and config_ck != config:
        raise ValueError(f"le checkpoint {ck} vient d'une autre configuration : effacer ou changer --nom")
    extra = (reprise.charger(ck) or {}).get("extra", {}) if epoch0 else {}
    historique, meilleure_iou = extra.get("historique", []), extra.get("meilleure_iou", -1.0)

    faites = 0
    for epoch in range(epoch0, cfg.epochs):
        if arret_apres is not None and faites >= arret_apres:
            return None
        t0 = time.time()
        train.rng = np.random.default_rng([cfg.graine, epoch])
        gen = torch.Generator().manual_seed(cfg.graine * 100_003 + epoch)
        chargeur = DataLoader(train, batch_size=cfg.lot, num_workers=0,
                              sampler=RandomSampler(train, num_samples=len(train) * cfg.recadrages_par_tuile,
                                                    generator=gen))
        modele.train()
        somme, n = 0.0, 0
        for lot in chargeur:
            x, y = _augmenter(lot["image"], lot["cible"], gen)
            opt.zero_grad(set_to_none=True)
            loss = perte(modele(x), y)
            loss.backward()
            opt.step()
            somme, n = somme + loss.item() * len(x), n + len(x)
        sched.step()
        ligne = dict(epoch=epoch, perte=somme / max(n, 1), lr=opt.param_groups[0]["lr"], duree_s=time.time() - t0)
        if (epoch + 1) % cfg.eval_chaque == 0 or epoch + 1 == cfg.epochs:
            r = evaluer(modele, val)
            ligne |= dict(val_iou_eau=r["iou_eau"], val_miou=r["miou"])
            if r["iou_eau"] > meilleure_iou:
                meilleure_iou = r["iou_eau"]
                ck_dir.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.clone() for k, v in modele.state_dict().items()}, meilleur)
        historique.append(ligne)
        print(json.dumps(ligne), flush=True)
        reprise.sauver(ck, modele, opt, sched, epoch, config, historique=historique, meilleure_iou=meilleure_iou)
        faites += 1

    modele.load_state_dict(torch.load(meilleur, weights_only=True))
    evaluees = [h for h in historique if "val_iou_eau" in h]
    resultats = dict(config=config, normalisation=norm.vers_dict(), parametres=nombre_parametres(modele),
                     mac_par_pixel=operations_par_pixel(modele, len(cfg.bandes)), meilleure_val_iou_eau=meilleure_iou,
                     epoch_retenue=max(evaluees, key=lambda h: h["val_iou_eau"])["epoch"], historique=historique,
                     splits={s: evaluer(modele, J.Sen1Floods11(s, norm, cfg.schema, cfg.bandes, **_chemins(cfg)))
                             for s in SPLITS_EVAL[cfg.schema]})
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "resultats.json").write_text(json.dumps(resultats, indent=1, ensure_ascii=False))
    return resultats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--schema", default="region", choices=sorted(SPLITS_EVAL))
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", Config.threads)))
    p.add_argument("--largeurs", type=int, nargs="+", default=list(LARGEURS))
    p.add_argument("--nom", default="")
    a = p.parse_args(argv)
    r = entrainer(Config(nom=a.nom, schema=a.schema, graine=a.graine, epochs=a.epochs, threads=a.threads,
                         largeurs=tuple(a.largeurs)))
    for s, v in r["splits"].items():
        groupes = ", ".join(f"{g} {100 * x['iou_eau']:.1f}" for g, x in v["par_groupe"].items())
        print(f"{s}: IoU eau {100 * v['iou_eau']:.1f} %, mIoU {100 * v['miou']:.1f} % | {groupes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
