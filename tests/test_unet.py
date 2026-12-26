"""U-Net compact (L3) : formes de sortie et liste blanche des opérations compatibles FINN."""

import pytest
import torch
from torch import nn

from satseg.modeles import unet as U


@pytest.mark.parametrize("n_bandes,n_classes,taille", [(13, 2, 64), (4, 4, 32), (13, 2, 512)])
def test_formes(n_bandes, n_classes, taille):
    m = U.UNetCompact(n_bandes, n_classes).eval()
    with torch.no_grad():
        y = m(torch.zeros(2, n_bandes, taille, taille))
    assert y.shape == (2, n_classes, taille, taille)


def test_taille_non_divisible_refusee():
    with pytest.raises(ValueError, match="divisible"):
        U.UNetCompact(13, 2)(torch.zeros(1, 13, 60, 64))
    with pytest.raises(ValueError):
        U.UNetCompact(13, 2, largeurs=(16,))


def test_largeurs_et_cout():
    m = U.UNetCompact(13, 2)
    assert m.facteur == 8 and U.nombre_parametres(m) == 538_066
    assert U.nombre_parametres(U.UNetCompact(13, 2, (8, 16, 32))) < U.nombre_parametres(m) / 10
    assert U.operations_par_pixel(m, 13) > 0


def test_cout_sur_l_appareil_du_modele():
    """L'entrée de mesure suit l'appareil du modèle (échec vu sur GPU) ; ``meta`` le vérifie sans GPU."""
    m = U.UNetCompact(13, 2, (8, 16))
    attendu = U.operations_par_pixel(m, 13)
    assert U.operations_par_pixel(m.to("meta"), 13) == attendu


def test_liste_blanche_finn_acceptee():
    for largeurs in [(16, 32, 64, 128), (8, 16)]:
        U.verifier_operations_finn(U.UNetCompact(13, 2, largeurs), 13)


class _Variante(nn.Module):
    def __init__(self, couche: nn.Module, residuel: bool = False):
        super().__init__()
        self.c, self.residuel = couche, residuel

    def forward(self, x):
        return x + self.c(x) if self.residuel else self.c(x)


@pytest.mark.parametrize("variante,motif", [
    (_Variante(nn.Upsample(scale_factor=2, mode="bilinear")), "nearest"),
    (_Variante(nn.ConvTranspose2d(4, 4, 2, stride=2)), "ConvTranspose2d"),
    (_Variante(nn.MultiheadAttention(4, 1)), "MultiheadAttention"),
    (_Variante(nn.Conv2d(4, 4, 3, padding=1), residuel=True), "add"),
    (_Variante(nn.Sigmoid()), "Sigmoid"),
    (_Variante(nn.MaxPool2d(3)), "2 × 2"),
])
def test_liste_blanche_finn_refuse(variante, motif):
    with pytest.raises(ValueError, match=motif):
        U.verifier_operations_finn(variante, 4)


def test_fabriques_de_couches():
    """La QAT remplacera Conv2d et ReLU par leurs versions Brevitas : les fabriques sont bien utilisées."""
    vues = []

    def conv(*a, **k):
        vues.append("conv")
        return nn.Conv2d(*a, **k)

    U.UNetCompact(4, 2, (8, 16), conv=conv, relu=nn.ReLU)
    assert len(vues) == 2 * 2 + 1 + 2 + 1   # deux blocs de descente, une réduction, un bloc de montée, la tête
