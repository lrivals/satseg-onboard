"""U-Net compact FP32 (T20), limité aux briques que FINN sait convertir en flot de données.

Briques permises (``OPERATIONS_FINN``, voir ``docs/environnement.md``) : convolution, BatchNorm (absorbée dans les
seuils par FINN), ReLU, MaxPool 2 × 2, suréchantillonnage au plus proche ×2, concaténation des sauts. Ni attention,
ni interpolation bilinéaire, ni convolution transposée, ni addition résiduelle.

``conv`` et ``relu`` sont des fabriques : la QAT (L6) passera ``brevitas.nn.QuantConv2d`` et ``QuantReLU`` sans
changer l'architecture.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn

LARGEURS = (16, 32, 64, 128)

# Types de modules et fonctions autorisés dans le graphe (vérifiés par ``verifier_operations_finn``).
MODULES_FINN = (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d, nn.Upsample)
FONCTIONS_FINN = (torch.cat,)


def _bloc(c_in: int, c_out: int, conv: Callable, relu: Callable) -> nn.Sequential:
    return nn.Sequential(conv(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), relu(),
                         conv(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), relu())


class UNetCompact(nn.Module):
    """U-Net à ``len(largeurs)`` niveaux ; la taille d'entrée doit être divisible par ``2 ** (len(largeurs) - 1)``.

    ``n_classes=None`` : pas de tête, le réseau rend les ``largeurs[0]`` canaux de caractéristiques à pleine
    résolution (tronc partagé des têtes multiples, ``satseg.modeles.methodes``)."""

    def __init__(self, n_bandes: int, n_classes: int | None, largeurs: Sequence[int] = LARGEURS,
                 conv: Callable = nn.Conv2d, relu: Callable = lambda: nn.ReLU(inplace=False)):
        super().__init__()
        if len(largeurs) < 2:
            raise ValueError("au moins deux niveaux")
        self.largeurs = tuple(largeurs)
        self.facteur = 2 ** (len(largeurs) - 1)
        self.descente = nn.ModuleList()
        c = n_bandes
        for w in largeurs:
            self.descente.append(_bloc(c, w, conv, relu))
            c = w
        self.pool = nn.MaxPool2d(2)
        self.montee = nn.ModuleList()
        self.reduction = nn.ModuleList()
        for w in reversed(largeurs[:-1]):
            # suréchantillonnage au plus proche puis convolution 3 × 3 qui ramène les canaux (pas de ConvTranspose)
            self.reduction.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                                conv(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), relu()))
            self.montee.append(_bloc(2 * w, w, conv, relu))
            c = w
        self.canaux_tronc = c
        self.tete = conv(c, n_classes, 1, bias=True) if n_classes else None

    def verifier_taille(self, x: torch.Tensor) -> None:
        if x.shape[-1] % self.facteur or x.shape[-2] % self.facteur:
            raise ValueError(f"taille {tuple(x.shape[-2:])} non divisible par {self.facteur}")

    def caracteristiques(self, x: torch.Tensor) -> torch.Tensor:
        """Sortie du dernier bloc de montée, avant la tête (sans test de forme : traçable par fx)."""
        sauts = []
        for i, bloc in enumerate(self.descente):
            x = bloc(x)
            if i < len(self.descente) - 1:
                sauts.append(x)
                x = self.pool(x)
        for red, bloc, s in zip(self.reduction, self.montee, reversed(sauts)):
            x = bloc(torch.cat([red(x), s], dim=1))
        return x

    def sans_garde(self, x: torch.Tensor) -> torch.Tensor:
        """Même calcul que ``forward``, sans le test de forme (non traçable par fx)."""
        x = self.caracteristiques(x)
        return x if self.tete is None else self.tete(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.verifier_taille(x)
        return self.sans_garde(x)


def nombre_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters())


def operations_par_pixel(modele: nn.Module, n_bandes: int, taille: int = 64) -> float:
    """Multiplications-additions des convolutions par pixel d'entrée (mesurées par des crochets sur une passe)."""
    total = 0

    def crochet(m, _entree, sortie):
        nonlocal total
        k = m.kernel_size[0] * m.kernel_size[1]
        total += sortie.numel() * k * m.in_channels // m.groups

    poignees = [m.register_forward_hook(crochet) for m in modele.modules() if isinstance(m, nn.Conv2d)]
    try:
        with torch.no_grad():
            modele.eval()(torch.zeros(1, n_bandes, taille, taille, device=next(modele.parameters()).device))
    finally:
        for p in poignees:
            p.remove()
    return total / (taille * taille)


def verifier_operations_finn(modele: nn.Module, n_bandes: int, modules_sup: tuple[type, ...] = ()) -> None:
    """Lève ``ValueError`` si le graphe contient une opération hors de la liste blanche FINN.

    Le graphe est tracé par ``torch.fx`` : chaque appel de module doit être d'un type permis (et un ``Upsample`` doit
    être au plus proche), chaque appel de fonction doit être ``torch.cat``, et aucune méthode de tenseur (addition,
    vue…) n'est permise. Les tests de forme du ``forward`` sont des gardes Python et ne font pas partie du graphe :
    un modèle qui définit ``sans_garde`` (U-Net et têtes de ``satseg.modeles.methodes``) est tracé par cette méthode.

    ``modules_sup`` : types admis en plus, les modules Brevitas d'un modèle quantifié
    (``satseg.quantif.modules_finn_quantifies``).
    """
    permis = MODULES_FINN + tuple(modules_sup)
    from torch import fx

    class Traceur(fx.Tracer):
        def is_leaf_module(self, m, nom):
            return isinstance(m, permis) or super().is_leaf_module(m, nom)

    graphe = Traceur().trace(_SansGarde(modele) if hasattr(modele, "sans_garde") else modele)
    modules = dict(modele.named_modules())
    for n in graphe.nodes:
        if n.op == "call_module":
            m = modules[n.target.removeprefix("m.")]
            if not isinstance(m, permis):
                raise ValueError(f"module {type(m).__name__} ({n.target}) hors de la liste blanche FINN")
            if isinstance(m, nn.Upsample) and m.mode != "nearest":
                raise ValueError(f"Upsample en mode {m.mode!r} : seul « nearest » est permis")
            if isinstance(m, nn.MaxPool2d) and m.kernel_size not in (2, (2, 2)):
                raise ValueError("MaxPool autre que 2 × 2")
        elif n.op == "call_function" and n.target not in FONCTIONS_FINN:
            raise ValueError(f"fonction {n.target} hors de la liste blanche FINN")
        elif n.op == "call_method":
            raise ValueError(f"méthode de tenseur {n.target} hors de la liste blanche FINN")


class _SansGarde(nn.Module):
    """Enveloppe traçable : ``forward`` appelle ``m.sans_garde``, le calcul du modèle sans son test de forme."""

    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.sans_garde(x)
