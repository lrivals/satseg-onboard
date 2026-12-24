"""Sauvegarde et reprise d'un entraînement interrompu (session Colab coupée, tâche tuée).

    epoch0, config = reprendre(ck, modele, opt, sched)      # (0, None) si pas de checkpoint
    for epoch in range(epoch0, n_epochs):
        ...
        sched.step()
        sauver(ck, modele, opt, sched, epoch, config)

Le checkpoint garde l'état du modèle, de l'optimiseur et du scheduler, l'epoch terminée, la
configuration et les états des générateurs aléatoires (torch, CUDA, numpy, random) : une reprise
redonne le même entraînement qu'une exécution continue avec la même graine. L'écriture passe
par un fichier ``.tmp`` renommé (``os.replace``) : un checkpoint présent est toujours complet.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _etats_rng() -> dict[str, Any]:
    etats = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
             "random": random.getstate()}
    if torch.cuda.is_available():
        etats["cuda"] = torch.cuda.get_rng_state_all()
    return etats


def _restaurer_rng(etats: dict[str, Any]) -> None:
    torch.set_rng_state(etats["torch"].cpu())
    np.random.set_state(etats["numpy"])
    random.setstate(etats["random"])
    if "cuda" in etats and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([e.cpu() for e in etats["cuda"]])


def sauver(chemin, modele, optimiseur, scheduler, epoch: int, config: dict | None,
           **extra) -> Path:
    """Écrit atomiquement le checkpoint de fin de l'epoch ``epoch`` (comptée depuis 0).

    ``optimiseur`` et ``scheduler`` peuvent valoir None ; ``extra`` (meilleure métrique,
    historique...) est rangé sous la clé ``extra``."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    etat = {
        "epoch": int(epoch),
        "config": dict(config) if config is not None else None,
        "modele": modele.state_dict(),
        "optimiseur": optimiseur.state_dict() if optimiseur is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": _etats_rng(),
        "extra": extra,
    }
    tmp = chemin.with_name(chemin.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(etat, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, chemin)
    return chemin


def charger(chemin, map_location="cpu") -> dict | None:
    """Contenu brut du checkpoint (dict), ou None s'il est absent."""
    chemin = Path(chemin)
    if not chemin.is_file():
        return None
    # weights_only=False : le checkpoint contient des états RNG numpy/random (fichier à nous).
    return torch.load(chemin, map_location=map_location, weights_only=False)


def reprendre(chemin, modele, optimiseur, scheduler, map_location="cpu"):
    """Recharge le checkpoint s'il existe ; renvoie ``(epoch_suivante, config)``.

    Le fichier est toujours lu sur CPU, quel que soit ``map_location`` (l'appareil du modèle, gardé pour les
    appelants) : les états aléatoires de torch doivent rester des ByteTensor CPU, et ``load_state_dict`` copie
    poids et états de l'optimiseur vers l'appareil des paramètres. Lu directement vers ``cuda``, le checkpoint
    faisait échouer ``torch.set_rng_state`` à la reprise sur GPU.

    Sans checkpoint : ``(0, None)`` et rien n'est modifié."""
    del map_location
    etat = charger(chemin, "cpu")
    if etat is None:
        return 0, None
    modele.load_state_dict(etat["modele"])
    if optimiseur is not None and etat["optimiseur"] is not None:
        optimiseur.load_state_dict(etat["optimiseur"])
    if scheduler is not None and etat["scheduler"] is not None:
        scheduler.load_state_dict(etat["scheduler"])
    _restaurer_rng(etat["rng"])
    return etat["epoch"] + 1, etat["config"]
