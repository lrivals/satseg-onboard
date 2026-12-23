"""Test de fumée de l'environnement : imports clés, Brevitas 4 bits sur CPU, pas de CUDA."""

import importlib

import pytest
import torch


@pytest.mark.parametrize("module", ["torch", "torchvision", "brevitas", "rasterio", "torchgeo", "tacoreader"])
def test_import(module):
    importlib.import_module(module)


def test_pas_de_cuda():
    assert torch.cuda.is_available() is False
    assert torch.version.cuda is None


def test_quantconv2d_4_bits():
    from brevitas.nn import QuantConv2d

    torch.manual_seed(0)
    conv = QuantConv2d(4, 8, kernel_size=3, padding=1, weight_bit_width=4, bias=False)
    x = torch.randn(1, 4, 64, 64)
    y = conv(x)
    assert y.shape == (1, 8, 64, 64)
    assert torch.isfinite(y).all()
    # Poids quantifiés sur 4 bits signés : au plus 16 niveaux distincts.
    poids = conv.quant_weight()
    assert int(poids.bit_width) == 4
    assert torch.unique(poids.int()).numel() <= 16
