"""Entraînement FP32 du U-Net compact sur Sen1Floods11 ou CloudSEN12+ (T20), à graine fixée et reprenable.

    python -m satseg.entrainer --schema officiel --graine 0     # comparaison avec la littérature (test officiel)
    python -m satseg.entrainer --schema region --graine 0       # protocole du projet (test hors région)
    python -m satseg.entrainer --schema region --graine 0 --methode ssn    # méthodes de T23 (L5)
    python -m satseg.entrainer --jeu cloudsen12 --graine 0      # conclusion de l'axe A (P1), 4 bandes

``--jeu`` : ``sen1floods11`` (défaut ; 13 bandes, eau contre sec, noms ``unet_s1f11_…``) ou ``cloudsen12``
(4 bandes B2, B3, B4, B8 ; clair, nuage épais, nuage fin, ombre ; noms ``unet_cs12_…``). Le meilleur modèle se
choisit sur la val par l'IoU de l'eau pour Sen1Floods11, par la mIoU des 4 classes pour CloudSEN12+ (``CRITERE``).
Poids des classes de la perte : ``(1, poids_eau)`` pour Sen1Floods11, tous à 1 pour CloudSEN12+.

QAT (T30, ``satseg.quantif``) : ``--bits 8`` ou ``--bits 4`` avec ``--depuis <expérience FP32>`` part des poids
``meilleur.pt`` et de la normalisation de cette expérience (même jeu, schéma, méthode, bandes et largeurs), calibre
les échelles d'activation sur ``LOTS_CALIBRATION`` lots du train, puis affine (par défaut 10 époques à lr 1e-4).
Nom : ``<nom FP32>_int8`` ou ``_int4``.

Témoin FP32 affiné (décision du 25/12/2026) : ``--depuis`` sans ``--bits`` (donc 32 bits) refait exactement le même
affinage que la QAT (mêmes poids et normalisation de départ, mêmes époques, même lr, mêmes tirages de données à
chaque époque), sans quantification ni calibration. Il sépare l'effet de l'affinage de celui des bits. Nom :
``<nom FP32>_affine``.

    python -m satseg.entrainer --schema region --graine 0 --bits 4 --depuis unet_s1f11_region_g0
    python -m satseg.entrainer --schema region --graine 0 --depuis unet_s1f11_region_g0       # témoin affiné

``--methode`` (``satseg.modeles.methodes``) : ``base`` (défaut, le U-Net seul : noms et comportement de L3
inchangés), ``evidentielle``, ``ssn`` ou ``multi``. Hors ``base``, le nom d'expérience inclut la méthode
(``unet_s1f11_region_ssn_g0``).

Écrit ``checkpoints/<nom>/reprise.pt`` à chaque époque (``satseg.reprise``), ``checkpoints/<nom>/meilleur.pt``
(``state_dict`` seul, le meilleur sur la val selon l'IoU de l'eau) et ``experiments/<nom>/resultats.json``. Ce
fichier contient la configuration, la normalisation, le coût du modèle, l'historique, et les métriques de chaque split
hors train, globales et par événement. Relancée après une interruption, la même commande reprend là où elle s'était
arrêtée.

Chaque époque est une fonction de (graine, époque) seulement : ordre des tuiles, recadrages et retournements sont tirés
de générateurs réensemencés à chaque époque, comme les tirages du SSN. Avec les états du modèle, de l'optimiseur et du scheduler sauvés par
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
from satseg import quantif as Q
from satseg import reprise
from satseg.data import jeux as J
from satseg.modeles import methodes as MT
from satseg.modeles.unet import LARGEURS, nombre_parametres, operations_par_pixel

RACINE = Path(__file__).resolve().parents[2]
JEUX = {"sen1floods11": J.Sen1Floods11, "cloudsen12": J.CloudSEN12}
PREFIXES = {"sen1floods11": "unet_s1f11", "cloudsen12": "unet_cs12"}
BANDES_DEFAUT = {"sen1floods11": J.BANDES_S2, "cloudsen12": J.BANDES_4}
CRITERE = {"sen1floods11": "iou_eau", "cloudsen12": "miou"}  # choix du meilleur modèle sur la val
SPLITS_EVAL_JEU = {"sen1floods11": {"region": ("val", "test", "test_region"), "officiel": ("val", "test", "bolivia")},
                   "cloudsen12": {"region": ("val", "test", "test_region"), "officiel": ("val", "test")}}
SPLITS_EVAL = SPLITS_EVAL_JEU["sen1floods11"]
# Champs ajoutés à la configuration après L3, avec la valeur qui reproduit L3 : un checkpoint plus ancien, qui ne les
# a pas, reprend sans être pris pour une autre configuration.
AJOUTS_CONFIG = {"methode": "base", "options": {}, "jeu": "sen1floods11", "bits": 32, "depuis": ""}
LOTS_CALIBRATION = 16
QAT_DEFAUT = dict(epochs=10, lr=1e-4)  # affinage court depuis les poids FP32 (CLI, avec --depuis : QAT et témoin)


@dataclass
class Config:
    nom: str = ""
    schema: str = "region"
    graine: int = 0
    bandes: tuple[str, ...] | None = None  # None : BANDES_DEFAUT[jeu]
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
    methode: str = "base"
    options: dict = field(default_factory=dict)  # complétées par MT.OPTIONS_DEFAUT[methode]
    jeu: str = "sen1floods11"
    bits: int = 32  # 32 : FP32 ; 8 ou 4 : QAT Brevitas (satseg.quantif)
    depuis: str = ""  # expérience FP32 dont la QAT (ou le témoin affiné, à 32 bits) part

    def __post_init__(self):
        if self.jeu not in JEUX:
            raise ValueError(f"jeu {self.jeu!r} inconnu : {sorted(JEUX)}")
        if self.bits not in Q.PRECISIONS:
            raise ValueError(f"précision {self.bits} bits inconnue : {Q.PRECISIONS}")
        if self.bits < 32 and not self.depuis:
            raise ValueError("la QAT (--bits 8 ou 4) part d'une expérience FP32 (--depuis)")
        if self.schema not in SPLITS_EVAL_JEU[self.jeu]:
            raise ValueError(f"schéma {self.schema!r} inconnu")
        self.bandes = tuple(BANDES_DEFAUT[self.jeu] if self.bandes is None else self.bandes)
        self.largeurs = tuple(self.largeurs)
        self.donnees = {k: str(v) for k, v in self.donnees.items()}  # chemins en texte : config sérialisable
        self.options = MT.options_completes(self.methode, self.options)
        suffixe = "" if self.methode == "base" else f"_{self.methode}"
        suffixe_bits = f"_int{self.bits}" if self.bits < 32 else ("_affine" if self.depuis else "")
        self.nom = self.nom or f"{PREFIXES[self.jeu]}_{self.schema}{suffixe}_g{self.graine}{suffixe_bits}"


def _chemins(cfg: Config) -> dict:
    return {k: Path(v) for k, v in cfg.donnees.items()}


def jeu_de(cfg: Config, split: str, normalisation: J.Normalisation | None, **kw) -> J.JeuTuiles:
    """Le split ``split`` du jeu de la configuration (schéma, bandes et chemins de ``cfg``)."""
    return JEUX[cfg.jeu](split, normalisation, schema=cfg.schema, bandes=cfg.bandes, **_chemins(cfg), **kw)


def variante(cfg: Config) -> str:
    """``fp32`` (entraîné de zéro), ``affine`` (témoin FP32 affiné), ``int8`` ou ``int4`` (QAT)."""
    return f"int{cfg.bits}" if cfg.bits < 32 else ("affine" if cfg.depuis else "fp32")


def depart_fp32(cfg: Config, dossier_checkpoints: Path, dossier_experiences: Path) -> tuple[dict, J.Normalisation]:
    """Poids ``meilleur.pt`` et normalisation de l'expérience FP32 ``cfg.depuis``, après contrôle qu'elle est
    entraînée sur les mêmes données avec le même réseau."""
    r = json.loads((Path(dossier_experiences) / cfg.depuis / "resultats.json").read_text())
    fp = AJOUTS_CONFIG | r["config"]
    champs = ("jeu", "schema", "methode", "options", "bandes", "largeurs")  # pas les chemins : PC ou Colab
    ecarts = [c for c in champs if json.loads(json.dumps(getattr(cfg, c))) != fp[c]]
    if fp["depuis"]:
        ecarts.append("depuis")  # le départ est un FP32 entraîné de zéro, ni affiné ni quantifié
    if fp["bits"] != 32 or ecarts:
        raise ValueError(f"{cfg.depuis} ne peut pas servir de départ FP32 (écarts : {ecarts or ['bits']})")
    etat = torch.load(Path(dossier_checkpoints) / cfg.depuis / "meilleur.pt", weights_only=True, map_location="cpu")
    return etat, J.Normalisation.depuis_dict(r["normalisation"])


def rattacher_optimiseur(opt: torch.optim.Optimizer, modele: nn.Module) -> int:
    """Fait pointer l'optimiseur sur les paramètres actuels du modèle, avec leur état ; renvoie le nombre de
    paramètres rattachés. Brevitas remplace ses paramètres d'échelle par de nouveaux objets à chaque
    ``load_state_dict`` : sans cela, après une reprise, l'optimiseur mettrait à jour des copies détachées et les
    échelles d'activation de la QAT ne bougeraient plus."""
    nouveaux = list(modele.parameters())
    anciens = [p for g in opt.param_groups for p in g["params"]]
    if len(anciens) != len(nouveaux):
        raise ValueError(f"optimiseur à {len(anciens)} paramètres, modèle à {len(nouveaux)}")
    paires = dict(zip(map(id, anciens), nouveaux))
    n = 0
    for g in opt.param_groups:
        for i, a in enumerate(g["params"]):
            nv = paires[id(a)]
            if nv is not a:
                g["params"][i] = nv
                if a in opt.state:
                    opt.state[nv] = opt.state.pop(a)
                n += 1
    return n


def poids_classes(cfg: Config, n_classes: int) -> torch.Tensor:
    """Poids de la perte par classe : ``(1, poids_eau)`` pour Sen1Floods11, uniformes sinon."""
    if cfg.jeu == "sen1floods11":
        return torch.tensor([1.0, cfg.poids_eau])
    return torch.ones(n_classes)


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


def _graine_methode(graine: int, epoch: int) -> int:
    """Graine des tirages propres à la méthode (SSN) pendant l'époque ``epoch``, distincte de celle des données."""
    return 1_000_000_007 + graine * 100_003 + epoch


@torch.no_grad()
def evaluer(modele: nn.Module, jeu: J.JeuTuiles, methode: str = "base", options: dict | None = None) -> dict:
    """Inférence sur les tuiles entières ; métriques globales et par groupe (événement). Score : MSP de la
    probabilité moyenne de la méthode (tirages du SSN réensemencés par tuile : résultat reproductible)."""
    modele.eval()
    appareil = next(modele.parameters(), torch.empty(0)).device
    par_groupe: dict[str, M.Comptes] = {}
    n_tuiles: dict[str, int] = {}
    for i in range(len(jeu)):
        x = jeu[i]
        image = x["image"][None].to(appareil)
        if methode == "base":
            proba = torch.softmax(modele(image).double(), 1)[0].cpu().numpy()  # float64, comme satseg.incertitude
        else:
            gen = torch.Generator().manual_seed(i)
            proba = MT.predire(methode, modele, image, options, gen)["proba"][0].double().cpu().numpy()
        c = M.comptes_tuile(proba, x["cible"].numpy(), x["masque"].numpy(), 1.0 - proba.max(0))
        g = x["groupe"]
        par_groupe[g] = par_groupe[g] + c if g in par_groupe else c
        n_tuiles[g] = n_tuiles.get(g, 0) + 1

    def resume(c: M.Comptes) -> dict:
        iou = M.iou_par_classe(c.confusion)
        r = c.resume() | dict(iou_par_classe=[float(v) for v in iou])
        return r | (dict(iou_sec=float(iou[0]), iou_eau=float(iou[1])) if isinstance(jeu, J.Sen1Floods11) else {})

    total = sum(par_groupe.values(), M.Comptes(jeu.n_classes))
    return dict(n_tuiles=len(jeu), **resume(total),
                par_groupe={g: dict(n_tuiles=n_tuiles[g], **resume(c)) for g, c in sorted(par_groupe.items())})


def entrainer(cfg: Config, dossier_checkpoints: Path = RACINE / "checkpoints",
              dossier_experiences: Path = RACINE / "experiments", arret_apres: int | None = None,
              appareil: str = "cpu") -> dict | None:
    """Entraîne (ou reprend) et renvoie les résultats ; ``arret_apres`` = époques au plus dans cette exécution
    (simule une interruption ; renvoie alors ``None``).

    ``appareil`` (``cpu`` ou ``cuda``) ne fait pas partie de la configuration : les tirages (ordre des tuiles,
    recadrages, retournements, bruit du SSN) restent faits sur le CPU, seuls le réseau et les lots vont sur le GPU.
    Sur GPU, la reprise redonne le même entraînement aux arrondis près (noyaux CUDA)."""
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    _graines(cfg.graine)
    ck_dir, exp_dir = Path(dossier_checkpoints) / cfg.nom, Path(dossier_experiences) / cfg.nom
    ck, meilleur = ck_dir / "reprise.pt", ck_dir / "meilleur.pt"

    if cfg.depuis:
        etat_fp32, norm = depart_fp32(cfg, dossier_checkpoints, dossier_experiences)
    else:
        norm = J.normalisation_train(jeu_de(cfg, "train", None), graine=cfg.graine)
    train = jeu_de(cfg, "train", norm, taille_recadrage=cfg.recadrage)
    val = jeu_de(cfg, "val", norm)
    critere = CRITERE[cfg.jeu]

    modele = Q.construire(cfg.methode, len(cfg.bandes), train.n_classes, cfg.largeurs, cfg.options, cfg.bits)
    modele = modele.to(appareil)
    if cfg.depuis and cfg.bits == 32:  # témoin affiné : mêmes poids de départ, ni quantification ni calibration
        modele.load_state_dict(etat_fp32)
    if cfg.bits < 32:
        # Toujours fait, même avant une reprise (qui écrase ensuite poids et échelles) : les échelles d'activation
        # existent ainsi avant la création de l'optimiseur. Lots tirés d'un générateur propre, hors des époques.
        Q.charger_fp32(modele, etat_fp32)
        train.rng = np.random.default_rng([cfg.graine, 1_000_003])
        gen_cal = torch.Generator().manual_seed(cfg.graine + 7_777_777)
        cal = DataLoader(train, batch_size=cfg.lot, sampler=RandomSampler(
            train, num_samples=LOTS_CALIBRATION * cfg.lot, generator=gen_cal))
        Q.calibrer(modele, (lot["image"] for lot in cal), appareil)
    opt = torch.optim.AdamW(modele.parameters(), lr=cfg.lr, weight_decay=cfg.decroissance)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    perte = MT.Perte(cfg.methode, train.n_classes, poids_classes(cfg, train.n_classes).to(appareil), cfg.options)

    config = json.loads(json.dumps(asdict(cfg)))  # tuples -> listes, comme relu depuis le checkpoint
    epoch0, config_ck = reprise.reprendre(ck, modele, opt, sched, map_location=appareil)
    rattacher_optimiseur(opt, modele)
    if config_ck is not None and AJOUTS_CONFIG | config_ck != config:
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
        gen_methode = torch.Generator().manual_seed(_graine_methode(cfg.graine, epoch))
        chargeur = DataLoader(train, batch_size=cfg.lot, num_workers=0,
                              sampler=RandomSampler(train, num_samples=len(train) * cfg.recadrages_par_tuile,
                                                    generator=gen))
        modele.train()
        somme, n = 0.0, 0
        for lot in chargeur:
            x, y = _augmenter(lot["image"], lot["cible"], gen)
            x, y = x.to(appareil), y.to(appareil)
            opt.zero_grad(set_to_none=True)
            loss = perte(modele(x), y, epoch, gen_methode)
            loss.backward()
            opt.step()
            somme, n = somme + loss.item() * len(x), n + len(x)
        sched.step()
        ligne = dict(epoch=epoch, perte=somme / max(n, 1), lr=opt.param_groups[0]["lr"], duree_s=time.time() - t0)
        if (epoch + 1) % cfg.eval_chaque == 0 or epoch + 1 == cfg.epochs:
            r = evaluer(modele, val, cfg.methode, cfg.options)
            ligne |= {f"val_{critere}": r[critere], "val_miou": r["miou"]}
            if r[critere] > meilleure_iou:
                meilleure_iou = r[critere]
                ck_dir.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.detach().cpu().clone() for k, v in modele.state_dict().items()}, meilleur)
        historique.append(ligne)
        print(json.dumps(ligne), flush=True)
        reprise.sauver(ck, modele, opt, sched, epoch, config, historique=historique, meilleure_iou=meilleure_iou)
        faites += 1

    modele.load_state_dict(torch.load(meilleur, weights_only=True, map_location=appareil))
    evaluees = [h for h in historique if f"val_{critere}" in h]
    resultats = {"config": config, "normalisation": norm.vers_dict(), "parametres": nombre_parametres(modele),
                 "mac_par_pixel": operations_par_pixel(modele, len(cfg.bandes)),
                 f"meilleure_val_{critere}": meilleure_iou,
                 "epoch_retenue": max(evaluees, key=lambda h: h[f"val_{critere}"])["epoch"], "historique": historique,
                 "splits": {s: evaluer(modele, jeu_de(cfg, s, norm), cfg.methode, cfg.options)
                            for s in SPLITS_EVAL_JEU[cfg.jeu][cfg.schema]}}
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "resultats.json").write_text(json.dumps(resultats, indent=1, ensure_ascii=False))
    return resultats


def choisir_appareil(choix: str = "auto") -> str:
    """``auto`` → ``cuda`` si un GPU est visible, sinon ``cpu`` ; ``cuda`` sans GPU est refusé."""
    if choix == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choix == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--appareil cuda demandé, mais aucun GPU n'est visible")
    return choix


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--jeu", default="sen1floods11", choices=sorted(JEUX))
    p.add_argument("--schema", default="region", choices=sorted({s for d in SPLITS_EVAL_JEU.values() for s in d}))
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None, help=f"défaut : {Config.epochs}, {QAT_DEFAUT['epochs']} en QAT")
    p.add_argument("--lr", type=float, default=None, help=f"défaut : {Config.lr}, {QAT_DEFAUT['lr']} en QAT")
    p.add_argument("--bits", type=int, default=32, choices=Q.PRECISIONS)
    p.add_argument("--depuis", default="", help="expérience FP32 de départ : QAT (--bits 8 ou 4) ou témoin affiné")
    p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", Config.threads)))
    p.add_argument("--largeurs", type=int, nargs="+", default=list(LARGEURS))
    p.add_argument("--nom", default="")
    p.add_argument("--methode", default="base", choices=MT.METHODES)
    p.add_argument("--appareil", default="cpu", choices=("cpu", "cuda", "auto"),
                   help="auto : cuda si disponible ; hors configuration (le nom et la reprise n'en dépendent pas)")
    a = p.parse_args(argv)
    qat = bool(a.depuis)  # QAT ou témoin affiné : même affinage court
    epochs = a.epochs if a.epochs is not None else (QAT_DEFAUT["epochs"] if qat else Config.epochs)
    lr = a.lr if a.lr is not None else (QAT_DEFAUT["lr"] if qat else Config.lr)
    r = entrainer(Config(nom=a.nom, schema=a.schema, graine=a.graine, epochs=epochs, lr=lr, threads=a.threads,
                         largeurs=tuple(a.largeurs), methode=a.methode, jeu=a.jeu, bits=a.bits, depuis=a.depuis),
                  appareil=choisir_appareil(a.appareil))
    for s, v in r["splits"].items():
        if a.jeu == "sen1floods11":
            groupes = ", ".join(f"{g} {100 * x['iou_eau']:.1f}" for g, x in v["par_groupe"].items())
            print(f"{s}: IoU eau {100 * v['iou_eau']:.1f} %, mIoU {100 * v['miou']:.1f} % | {groupes}")
        else:
            classes = ", ".join(f"{c} {100 * x:.1f}" for c, x in zip(J.CloudSEN12.classes, v["iou_par_classe"]))
            print(f"{s}: mIoU {100 * v['miou']:.1f} % | IoU {classes} | {len(v['par_groupe'])} sites")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
