"""QAT (L6) : modèles Brevitas de même architecture, bords à 8 bits, liste blanche FINN, poids FP32 repris."""

import pytest
import torch

from satseg import quantif as Q
from satseg.modeles import methodes as MT
from satseg.modeles import unet as U

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
LARG = (8, 16)
X = torch.rand(2, 4, 32, 32, generator=torch.Generator().manual_seed(0))


def _quantifie(methode, bits):
    fp = MT.construire(methode, 4, 3, LARG)
    q = Q.construire(methode, 4, 3, LARG, None, bits)
    Q.charger_fp32(q, fp.state_dict())
    Q.calibrer(q, [X])
    return fp.eval(), q.eval()


@pytest.mark.parametrize("methode", MT.METHODES)
def test_methodes_quantifiees_finn_et_aller_retour(methode):
    _, q = _quantifie(methode, 4)
    U.verifier_operations_finn(q, 4, Q.modules_finn_quantifies())
    q2 = Q.construire(methode, 4, 3, LARG, None, 4)
    q2.load_state_dict(q.state_dict())
    o = MT.options_completes(methode, {})
    a = MT.predire(methode, q, X, o, torch.Generator().manual_seed(1))["proba"]
    b = MT.predire(methode, q2.eval(), X, o, torch.Generator().manual_seed(1))["proba"]
    assert a.shape == (2, 3, 32, 32) and torch.allclose(a, b)


def test_largeurs_de_bits():
    from brevitas import nn as qnn

    q = Q.construire("base", 4, 3, LARG, None, 4)
    convs = [m for m in q.modules() if isinstance(m, qnn.QuantConv2d)]
    bits = [int(m.quant_weight().bit_width) for m in convs]
    assert bits[0] == 8 and bits[-1] == 8 and set(bits[1:-1]) == {4}       # entrée et tête à 8 bits
    relus = [m for m in q.modules() if isinstance(m, qnn.QuantReLU)]
    assert relus and all(int(m.act_quant.bit_width()) == 4 for m in relus)
    with pytest.raises(ValueError):
        Q.fabriques(2, 4)


def test_int8_proche_du_fp32_int4_plus_loin():
    fp, q8 = _quantifie("base", 8)
    _, q4 = _quantifie("base", 4)
    with torch.no_grad():
        ref = fp(X)
        e8, e4 = (q8(X) - ref).abs().mean(), (q4(X) - ref).abs().mean()
    assert e8 < 0.05 * ref.abs().mean() and e8 < e4


def test_poids_incompatibles_refuses():
    q = Q.construire("base", 4, 3, LARG, None, 4)
    with pytest.raises(ValueError, match="incompatibles"):
        Q.charger_fp32(q, MT.construire("base", 4, 3, (8, 32)).state_dict())


def test_optimiseur_rattache_apres_chargement():
    """Brevitas remplace ses paramètres d'échelle au chargement : l'optimiseur doit suivre."""
    from satseg.entrainer import rattacher_optimiseur

    _, q = _quantifie("base", 4)
    opt = torch.optim.AdamW(q.parameters(), lr=1e-2)
    q.train()
    q(X).sum().backward()
    opt.step()
    q.load_state_dict(q.state_dict())
    assert rattacher_optimiseur(opt, q) > 0
    assert all(any(p is r for r in opt.param_groups[0]["params"]) for p in q.parameters())
    assert all(p in opt.state for p in q.parameters())
    assert rattacher_optimiseur(opt, q) == 0


def test_premiere_convolution_reperee_par_son_ordre():
    """Largeur égale au nombre de bandes : seule la première convolution reste à 8 bits."""
    from brevitas import nn as qnn

    q = Q.construire("base", 4, 3, (4, 8), None, 4)
    bits = [int(m.quant_weight().bit_width) for m in q.modules() if isinstance(m, qnn.QuantConv2d)]
    assert bits[0] == 8 and bits[-1] == 8 and set(bits[1:-1]) == {4}


def test_evidence_a_8_bits():
    q = Q.construire("evidentielle", 4, 3, LARG, None, 4)
    assert int(q.modele.evidence.act_quant.bit_width()) == 8
