"""Scores, temperature scaling et sorties par tuile (L4), sur de faux modèles et des données synthétiques."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from torch import nn

from satseg import metriques as M
from satseg import entrainer as E
from satseg import incertitude as I
from satseg.data import jeux as J
from satseg.data import splits as S
from satseg.data.splits import FuiteDeSplit, Tuile
from satseg.modeles.unet import UNetCompact

H = 64
TUILES = ([Tuile(f"Ghana_{i}", "train", "Ghana") for i in range(2)]
          + [Tuile(f"Ghana_{i}", "val", "Ghana") for i in range(10, 14)]
          + [Tuile(f"Spain_{i}", "val", "Spain") for i in range(2)]
          + [Tuile("Spain_9", "test", "Spain"), Tuile("Bolivia_1", "test_region", "Bolivia"),
             Tuile("Paraguay_1", "test_region", "Paraguay")])
NORM = J.Normalisation(J.BANDES_S2, (0.0,) * 13, (1000.0,) * 13)


def _base(u):
    """Écart de logits « vrai » (eau − sec) en fonction de la bande B1 normalisée u ∈ [0, 1]."""
    return 2.0 * (u - 0.5) * 4.0


@pytest.fixture
def donnees(tmp_path: Path):
    """L'eau est tirée selon sigmoid(_base(u)) : un modèle de logits k · _base / 2 est trop confiant d'un facteur k."""
    rng = np.random.default_rng(0)
    for d in ("S2Hand", "LabelHand"):
        (tmp_path / "raw" / d).mkdir(parents=True)
    for t in TUILES:
        u = rng.random((H, H))
        img = rng.integers(0, 1000, (13, H, H)).astype(np.int16)
        img[0] = (u * 1000).astype(np.int16)
        lab = (rng.random((H, H)) < 1 / (1 + np.exp(-_base(img[0] / 1000)))).astype(np.int16)
        lab[0, :5] = -1
        tifffile.imwrite(tmp_path / "raw" / "S2Hand" / f"{t.id}_S2Hand.tif", img)
        tifffile.imwrite(tmp_path / "raw" / "LabelHand" / f"{t.id}_LabelHand.tif", lab)
    S.ecrire(TUILES, tmp_path / "splits" / "sen1floods11_region.csv", S.REGION_SEN1FLOODS11)
    return dict(racine=tmp_path / "raw", dossier_splits=tmp_path / "splits")


class FauxModele(nn.Module):
    """Logits (−k b / 2, k b / 2) avec b = _base(bande 0) : calibré pour k = 1, trop confiant pour k > 1."""

    def __init__(self, k: float):
        super().__init__()
        self.k = k

    def forward(self, x):
        b = _base(x[:, 0]) * self.k / 2
        return torch.stack([-b, b], 1)


# ---------------------------------------------------------------- scores

def test_scores_valeurs_connues():
    uniforme = np.full((4, 3, 3), 0.25)
    certain = np.zeros((4, 3, 3))
    certain[2] = 1.0
    assert np.allclose(I.msp(uniforme), 0.75) and np.allclose(I.entropie(uniforme), 1.0)
    assert np.allclose(I.msp(certain), 0.0) and np.allclose(I.entropie(certain), 0.0, atol=1e-9)
    p = np.random.default_rng(0).dirichlet(np.ones(3), (5, 5)).transpose(2, 0, 1)
    for s in (I.msp(p), I.entropie(p)):
        assert s.min() >= 0 and s.max() <= 1


# ---------------------------------------------------------------- température

def test_temperature_retrouve_la_surconfiance(donnees):
    val = J.Sen1Floods11("val", NORM, **donnees)
    assert I.calibrer_temperature(FauxModele(3.0), val) == pytest.approx(3.0, rel=0.1)
    assert I.calibrer_temperature(FauxModele(1.0), val) == pytest.approx(1.0, rel=0.1)


def test_temperature_reduit_l_ece(donnees):
    val = J.Sen1Floods11("val", NORM, **donnees)
    m = FauxModele(3.0)
    so = I.sorties_tuiles(m, val, I.calibrer_temperature(m, val))
    r = I.resumer(so, "msp_temp")
    assert r["ece_temp"] < r["ece_brut"] / 2


def test_temperature_refusee_hors_val(donnees):
    with pytest.raises(FuiteDeSplit, match="val"):
        I.calibrer_temperature(FauxModele(1.0), J.Sen1Floods11("test", NORM, **donnees))


# ---------------------------------------------------------------- sorties par tuile

def test_sorties_formes_et_accord_avec_l_evaluation(donnees):
    val = J.Sen1Floods11("val", NORM, **donnees)
    m = FauxModele(2.0)
    so = I.sorties_tuiles(m, val, 1.0)
    n = len(val)
    assert so["confusion"].shape == (n, 2, 2) and so["calib_brut"].shape == (n, 3, 15)
    assert so["score_msp"].shape == (n, 2, M.N_CASES_SCORE) and so["hist_proba_brut"].shape == (n, 2, 100)
    assert so["moyen_entropie"].shape == (n,) and list(so["groupes"]) == ["Ghana"] * 4 + ["Spain"] * 2
    # T = 1 : rien ne change après « calibration »
    assert np.array_equal(so["calib_brut"], so["calib_temp"]) and np.array_equal(so["score_msp"], so["score_msp_temp"])
    # mêmes métriques que l'évaluation de l'entraînement (même score MSP)
    ref = E.evaluer(m, val)
    r = I.resumer(so, "msp")
    for k in ("miou", "ece", "auroc", "eaurc"):
        assert r[k] == pytest.approx(ref[k], rel=1e-9)
    # pixels comptés une fois : sans label exclus
    assert so["confusion"].sum() == so["n_valides"].sum() == n * (H * H - 5)


def test_sorties_aller_retour(tmp_path, donnees):
    so = I.sorties_tuiles(FauxModele(2.0), J.Sen1Floods11("val", NORM, **donnees), 1.5)
    lu = I.charger_sorties(I.ecrire_sorties(tmp_path / "s" / "val.npz", so))
    assert set(lu) == set(so) and all(np.array_equal(lu[k], so[k]) for k in so)
    assert float(lu["temperature"]) == 1.5


def test_produire_depuis_un_checkpoint(tmp_path, donnees):
    """Chaîne complète sur un U-Net aux poids aléatoires : ce que fera la commande après db86."""
    cfg = E.Config(nom="faux", largeurs=(4, 8), donnees=donnees)
    exp, ck = tmp_path / "exp" / "faux", tmp_path / "ck" / "faux"
    exp.mkdir(parents=True)
    ck.mkdir(parents=True)
    (exp / "resultats.json").write_text(json.dumps(dict(config=asdict(cfg), normalisation=NORM.vers_dict())))
    torch.manual_seed(0)
    torch.save(UNetCompact(13, 2, (4, 8)).state_dict(), ck / "meilleur.pt")
    r = I.produire("faux", tmp_path / "ck", tmp_path / "exp", threads=1)
    assert set(r["splits"]) == {"val", "test", "test_region"} and r["temperature"] > 0
    assert all((exp / "sorties" / f"{s}.npz").is_file() for s in r["splits"])
    assert set(r["splits"]["val"]) == set(I.SCORES)
    assert (exp / "incertitude.json").is_file()
