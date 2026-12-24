"""Quantification INT8 et INT4 en émulation, par quantization-aware training avec Brevitas (T30, lot L6).

Recette (choix de ce plan, fixé avant la mesure) :

- poids : entiers signés à ``bits`` bits, une échelle flottante par tenseur (``Int8WeightPerTensorFloat`` à
  ``bits`` bits) ;
- activations : chaque ReLU devient une ``QuantReLU`` non signée à ``bits`` bits, échelle flottante par tenseur,
  apprise (``Uint8ActPerTensorFloat`` à ``bits`` bits) ;
- entrée et bords en 8 bits, comme d'usage : l'image normalisée dans ``[0, 1]`` passe par une ``QuantIdentity``
  non signée à 8 bits, et la première convolution comme la tête (convolution 1 × 1 finale, biais en flottant) ont
  des poids à 8 bits. La sortie de la tête (les logits) n'est pas quantifiée, sauf la ReLU qui produit l'évidence
  de la tête évidentielle, quantifiée à 8 bits comme les autres bords ;
- départ des poids FP32 (``meilleur.pt`` de l'expérience ``depuis``), calibration des échelles d'activation sur
  quelques lots du train (``calibration_mode`` de Brevitas), puis un affinage court (``satseg.entrainer``).

L'architecture ne change pas : ``satseg.modeles.unet`` et ``satseg.modeles.methodes`` reçoivent les fabriques
``conv`` et ``relu`` de ``fabriques``. Les modules Brevitas rendent des tenseurs ordinaires (déquantifiés) : MaxPool,
suréchantillonnage et concaténation opèrent sur des valeurs déjà sur la grille. L'export QONNX se fera dans le
conteneur FINN (``docs/environnement.md``) ; ici on garde le ``state_dict`` et la définition du modèle.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import nn

PRECISIONS = (32, 8, 4)  # 32 : FP32, pas de quantification
BITS_BORDS = 8


def fabriques(bits: int, n_bandes: int) -> dict[str, Callable]:
    """Fabriques ``conv`` et ``relu`` Brevitas pour ``bits`` bits ; la première convolution créée (celle qui lit les
    ``n_bandes`` de l'image) et les convolutions 1 × 1 avec biais (têtes) gardent des poids à ``BITS_BORDS`` bits.
    Une paire de fabriques sert à construire un seul réseau."""
    from brevitas import nn as qnn
    from brevitas.quant import Int8WeightPerTensorFloat, Uint8ActPerTensorFloat

    if bits not in PRECISIONS[1:]:
        raise ValueError(f"précision {bits} bits non prévue : {PRECISIONS[1:]}")

    deja = []

    def conv(c_in, c_out, k, **kw):
        bord = not deja or (k == 1 and kw.get("bias", True))
        if not deja and c_in != n_bandes:
            raise ValueError(f"la première convolution lit {c_in} canaux, l'image en a {n_bandes}")
        deja.append(True)
        return qnn.QuantConv2d(c_in, c_out, k, weight_quant=Int8WeightPerTensorFloat,
                               weight_bit_width=BITS_BORDS if bord else bits, **kw)

    def relu():
        return qnn.QuantReLU(act_quant=Uint8ActPerTensorFloat, bit_width=bits)

    return dict(conv=conv, relu=relu)


class EntreeQuantifiee(nn.Module):
    """Quantifie l'image (8 bits non signés) puis appelle le modèle ; garde ``sans_garde`` pour la vérification
    FINN et délègue les attributs du modèle (``n_classes``, ``rang``…) utilisés par ``satseg.modeles.methodes``."""

    def __init__(self, modele: nn.Module):
        super().__init__()
        from brevitas import nn as qnn
        from brevitas.quant import Uint8ActPerTensorFloat

        self.entree = qnn.QuantIdentity(act_quant=Uint8ActPerTensorFloat, bit_width=BITS_BORDS)
        self.modele = modele

    def __getattr__(self, nom):
        try:
            return super().__getattr__(nom)
        except AttributeError:
            return getattr(super().__getattr__("modele"), nom)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.modele(self.entree(x))

    def sans_garde(self, x: torch.Tensor) -> torch.Tensor:
        m = self.modele
        return m.sans_garde(self.entree(x)) if hasattr(m, "sans_garde") else m(self.entree(x))


def construire(methode: str, n_bandes: int, n_classes: int, largeurs, options: dict | None, bits: int) -> nn.Module:
    """Réseau de ``methode`` à ``bits`` bits (32 : le réseau FP32 de ``satseg.modeles.methodes``)."""
    from satseg.modeles import methodes as MT

    if bits == 32:
        return MT.construire(methode, n_bandes, n_classes, largeurs, options)
    modele = MT.construire(methode, n_bandes, n_classes, largeurs, options, **fabriques(bits, n_bandes))
    if methode == "evidentielle":  # sortie de la tête : 8 bits, comme les autres bords
        from brevitas import nn as qnn
        from brevitas.quant import Uint8ActPerTensorFloat

        modele.evidence = qnn.QuantReLU(act_quant=Uint8ActPerTensorFloat, bit_width=BITS_BORDS)
    return EntreeQuantifiee(modele)


def charger_fp32(modele: nn.Module, etat_fp32: dict) -> None:
    """Copie les poids d'un ``state_dict`` FP32 dans un modèle quantifié ; seules les échelles de quantification
    (absentes du FP32) peuvent manquer, et aucune clé du FP32 ne doit rester sans place."""
    cible = modele.modele if isinstance(modele, EntreeQuantifiee) else modele
    try:
        r = cible.load_state_dict(etat_fp32, strict=False)
    except RuntimeError as e:  # formes différentes
        raise ValueError(f"poids FP32 incompatibles : {str(e).splitlines()[0]}") from e
    autres = [k for k in r.missing_keys if "_quant" not in k]
    if autres or r.unexpected_keys:
        raise ValueError(f"poids FP32 incompatibles : manquent {autres[:3]}, en trop {r.unexpected_keys[:3]}")


@torch.no_grad()
def calibrer(modele: nn.Module, lots: Iterable[torch.Tensor], appareil: str = "cpu") -> int:
    """Calibre les échelles d'activation de Brevitas sur des lots d'images ; renvoie le nombre de lots vus."""
    from brevitas.graph.calibrate import calibration_mode

    modele.eval()
    n = 0
    with calibration_mode(modele):
        for x in lots:
            modele(x.to(appareil))
            n += 1
    return n


def modules_finn_quantifies() -> tuple[type, ...]:
    """Modules Brevitas admis en plus de ``satseg.modeles.unet.MODULES_FINN`` (FINN les convertit en seuils)."""
    from brevitas import nn as qnn

    return (qnn.QuantConv2d, qnn.QuantReLU, qnn.QuantIdentity)
