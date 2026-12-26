"""Boucle d'entraînement (L3) : graine fixée, reprise identique à l'entraînement continu, sorties complètes.

Données synthétiques de même structure que Sen1Floods11 (l'eau suit la bande B8), réseau minuscule.
"""

from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

from satseg import entrainer as E
from satseg.data import splits as S
from satseg.data.splits import Tuile

H = 32
TUILES = [Tuile(f"Ghana_{i}", "train", "Ghana") for i in range(4)] + [Tuile("Spain_1", "train", "Spain"),
          Tuile("Ghana_9", "val", "Ghana"), Tuile("Spain_2", "test", "Spain"),
          Tuile("Bolivia_1", "test_region", "Bolivia"), Tuile("Paraguay_1", "test_region", "Paraguay")]


@pytest.fixture
def donnees(tmp_path: Path):
    rng = np.random.default_rng(0)
    for d in ("S2Hand", "LabelHand"):
        (tmp_path / "raw" / d).mkdir(parents=True)
    for t in TUILES:
        img = rng.integers(0, 3000, (13, H, H)).astype(np.int16)
        lab = (img[7] < 900).astype(np.int16)
        lab[0, :3] = -1
        tifffile.imwrite(tmp_path / "raw" / "S2Hand" / f"{t.id}_S2Hand.tif", img)
        tifffile.imwrite(tmp_path / "raw" / "LabelHand" / f"{t.id}_LabelHand.tif", lab)
    S.ecrire(TUILES, tmp_path / "splits" / "sen1floods11_region.csv", S.REGION_SEN1FLOODS11)
    return tmp_path


def config(d: Path, **k) -> E.Config:
    k = dict(nom="essai", largeurs=(4, 8), epochs=3) | k
    return E.Config(lot=2, recadrage=16, recadrages_par_tuile=1,
                    eval_chaque=1, threads=1, donnees=dict(racine=d / "raw", dossier_splits=d / "splits"), **k)


def lancer(d: Path, sous: str, **k):
    return E.entrainer(config(d), d / sous / "ck", d / sous / "exp", **k)


def test_sorties_completes(donnees):
    r = lancer(donnees, "a")
    assert set(r["splits"]) == {"val", "test", "test_region"}
    assert set(r["splits"]["test_region"]["par_groupe"]) == {"Bolivia", "Paraguay"}
    assert r["splits"]["test_region"]["n_tuiles"] == 2 and 0 <= r["splits"]["test"]["iou_eau"] <= 1
    assert len(r["historique"]) == 3 and r["parametres"] > 0
    assert (donnees / "a" / "exp" / "essai" / "resultats.json").is_file()
    assert (donnees / "a" / "ck" / "essai" / "meilleur.pt").is_file()


def test_reprise_identique_a_l_entrainement_continu(donnees):
    continu = lancer(donnees, "continu")
    assert lancer(donnees, "coupe", arret_apres=1) is None
    assert not (donnees / "coupe" / "exp" / "essai" / "resultats.json").exists()
    repris = lancer(donnees, "coupe")
    a = torch.load(donnees / "continu" / "ck" / "essai" / "meilleur.pt", weights_only=True)
    b = torch.load(donnees / "coupe" / "ck" / "essai" / "meilleur.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert continu["splits"] == repris["splits"]
    assert [h["perte"] for h in continu["historique"]] == [h["perte"] for h in repris["historique"]]


def test_meme_graine_meme_resultat_autre_graine_autre(donnees):
    a, b = lancer(donnees, "a"), lancer(donnees, "b")
    assert a["historique"][-1]["perte"] == b["historique"][-1]["perte"]
    c = E.entrainer(config(donnees, graine=1), donnees / "c" / "ck", donnees / "c" / "exp")
    assert c["historique"][-1]["perte"] != a["historique"][-1]["perte"]


def test_reprise_refuse_une_autre_configuration(donnees):
    lancer(donnees, "a", arret_apres=1)
    with pytest.raises(ValueError, match="autre configuration"):
        E.entrainer(config(donnees, poids_eau=5.0), donnees / "a" / "ck", donnees / "a" / "exp")


def test_augmentation_garde_image_et_cible_alignees():
    cible = torch.arange(2 * 8 * 8).reshape(2, 8, 8)
    image = cible[:, None].float().repeat(1, 3, 1, 1)
    x, y = E._augmenter(image, cible, torch.Generator().manual_seed(0))
    assert torch.equal(x[:, 0].long(), y) and torch.equal(x[:, 2].long(), y)
    assert not torch.equal(y, cible)                    # au moins une transformation appliquée avec cette graine


def test_schema_inconnu_refuse():
    with pytest.raises(ValueError):
        E.Config(schema="aleatoire")


# ---------------------------------------------------------------- CloudSEN12+ (synthétique, 4 bandes, 4 classes)

CS = [Tuile(f"ROI_0000{i}__2019010{j}T1", "train", "SA") for i in range(1, 3) for j in range(1, 3)] + [
    Tuile("ROI_00005__20190101T1", "val", "EU"), Tuile("ROI_00006__20190101T1", "test", "AF"),
    Tuile("ROI_00007__20190101T1", "test_region", "OC"), Tuile("ROI_00008__20190101T1", "test_region", "OC")]


@pytest.fixture
def donnees_cs(tmp_path: Path):
    import warnings

    import rasterio

    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
    rng = np.random.default_rng(0)
    dossier = {"train": "train", "val": "validation", "test": "test", "test_region": "test"}
    noms = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
    for t in CS:
        d = tmp_path / "raw" / "509" / dossier[t.split] / t.id
        d.mkdir(parents=True)
        img = rng.integers(1, 3000, (13, H, H)).astype(np.uint16)
        cible = np.digitize(img[7], [750, 1500, 2250]).astype(np.uint8)   # la classe suit la bande B8
        with rasterio.open(d / "s2l1c.tif", "w", driver="GTiff", width=H, height=H, count=13, dtype="uint16") as r:
            r.write(img)
            for i, n in enumerate(noms, 1):
                r.set_band_description(i, n)
        with rasterio.open(d / "target.tif", "w", driver="GTiff", width=H, height=H, count=1, dtype="uint8") as r:
            r.write(cible, 1)
    S.ecrire(CS, tmp_path / "splits" / "cloudsen12_region.csv", S.REGION_CLOUDSEN12)
    return tmp_path


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cloudsen12_entrainement_et_incertitude(donnees_cs):
    from satseg import incertitude as I

    cfg = config(donnees_cs, jeu="cloudsen12")
    assert cfg.bandes == ("B2", "B3", "B4", "B8") and E.Config(jeu="cloudsen12").nom == "unet_cs12_region_g0"
    r = E.entrainer(cfg, donnees_cs / "ck", donnees_cs / "exp")
    assert set(r["splits"]) == {"val", "test", "test_region"} and "meilleure_val_miou" in r
    region = r["splits"]["test_region"]
    assert region["n_tuiles"] == 2 and set(region["par_groupe"]) == {"ROI_00007", "ROI_00008"}
    assert len(region["iou_par_classe"]) == 4 and "iou_eau" not in region
    assert all("val_miou" in h for h in r["historique"])
    u = I.produire("essai", donnees_cs / "ck", donnees_cs / "exp", threads=1)
    assert u["jeu"] == "cloudsen12" and set(u["splits"]) == {"val", "test", "test_region"}
    so = I.charger_sorties(donnees_cs / "exp" / "essai" / "sorties" / "test_region.npz")
    assert so["confusion"].shape == (2, 4, 4)


def test_jeu_inconnu_refuse():
    with pytest.raises(ValueError, match="jeu"):
        E.Config(jeu="landsat")


def test_checkpoint_sans_champ_jeu_reprend(donnees):
    """Un checkpoint d'avant ``--jeu`` (config sans le champ) reprend comme Sen1Floods11."""
    from satseg import reprise

    assert lancer(donnees, "ancien", arret_apres=1) is None
    ck = donnees / "ancien" / "ck" / "essai" / "reprise.pt"
    etat = reprise.charger(ck)
    del etat["config"]["jeu"]
    torch.save(etat, ck)
    r = lancer(donnees, "ancien")
    assert r is not None and len(r["historique"]) == 3 and "iou_eau" in r["splits"]["test"]


# ---------------------------------------------------------------- QAT (L6)

@pytest.mark.filterwarnings("ignore::UserWarning")
def test_qat_depuis_fp32_reprise_et_incertitude(donnees):
    from satseg import incertitude as I

    fp = lancer(donnees, "q")
    assert E.Config(bits=4, depuis="x").nom == "unet_s1f11_region_g0_int4"
    cfg = config(donnees, bits=4, depuis="essai", nom="essai_int4")
    continu = E.entrainer(cfg, donnees / "q" / "ck", donnees / "q" / "exp")
    assert continu["normalisation"] == fp["normalisation"] and continu["config"]["bits"] == 4
    assert continu["mac_par_pixel"] == fp["mac_par_pixel"] and continu["parametres"] >= fp["parametres"]
    assert 0 <= continu["splits"]["test"]["iou_eau"] <= 1
    # reprise : même résultat que l'entraînement continu
    cfg2 = config(donnees, bits=4, depuis="essai", nom="essai_int4_bis")
    assert E.entrainer(cfg2, donnees / "q" / "ck", donnees / "q" / "exp", arret_apres=1) is None
    repris = E.entrainer(cfg2, donnees / "q" / "ck", donnees / "q" / "exp")
    assert [h["perte"] for h in repris["historique"]] == pytest.approx([h["perte"] for h in continu["historique"]])
    u = I.produire("essai_int4", donnees / "q" / "ck", donnees / "q" / "exp", threads=1)
    assert u["bits"] == 4 and set(u["splits"]) == {"val", "test", "test_region"}


def test_qat_mal_configuree_refusee(donnees):
    with pytest.raises(ValueError, match="FP32"):
        E.Config(bits=4)
    with pytest.raises(ValueError, match="bits"):
        E.Config(bits=6, depuis="essai")
    lancer(donnees, "m")
    autre = config(donnees, bits=8, depuis="essai", nom="q8", largeurs=(4, 16))
    with pytest.raises(ValueError, match="départ FP32"):
        E.entrainer(autre, donnees / "m" / "ck", donnees / "m" / "exp")


def test_nom_ensemble_garde_la_precision():
    from satseg import incertitude as I

    assert I.nom_ensemble(["unet_s1f11_region_g0", "unet_s1f11_region_g1"]) == "unet_s1f11_region_ensemble2"
    assert I.nom_ensemble(["unet_cs12_region_g0_int4", "unet_cs12_region_g1_int4"]) == "unet_cs12_region_ensemble2_int4"


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("methode", ["evidentielle", "ssn", "multi"])
def test_qat_des_tetes_d_incertitude(donnees, methode):
    from satseg import incertitude as I

    lancer_m = E.entrainer(config(donnees, methode=methode), donnees / "ck", donnees / "exp")
    q = E.entrainer(config(donnees, methode=methode, bits=4, depuis="essai", nom="essai_q", epochs=2),
                    donnees / "ck", donnees / "exp")
    assert q["config"]["methode"] == methode and q["normalisation"] == lancer_m["normalisation"]
    u = I.produire("essai_q", donnees / "ck", donnees / "exp", threads=1)
    assert set(I.SCORES_METHODE[methode]) <= set(u["scores"])


# ---------------------------------------------------------------- témoin FP32 affiné (décision du 25/12)

@pytest.mark.filterwarnings("ignore::UserWarning")
def test_temoin_affine_meme_depart_sans_quantification(donnees):
    from satseg import incertitude as I

    fp = lancer(donnees, "t")
    assert E.Config(depuis="x").nom == "unet_s1f11_region_g0_affine"
    assert E.variante(E.Config(depuis="x")) == "affine" and E.variante(E.Config()) == "fp32"
    cfg = config(donnees, depuis="essai", nom="essai_affine", epochs=2)
    # avant tout affinage (0 époque faite), le modèle du témoin est exactement le FP32 de départ
    etat, norm = E.depart_fp32(cfg, donnees / "t" / "ck", donnees / "t" / "exp")
    assert norm.vers_dict() == fp["normalisation"]
    continu = E.entrainer(cfg, donnees / "t" / "ck", donnees / "t" / "exp")
    assert continu["normalisation"] == fp["normalisation"] and continu["config"]["bits"] == 32
    assert continu["parametres"] == fp["parametres"]       # pas de paramètres d'échelle Brevitas
    avec_qat = E.entrainer(config(donnees, depuis="essai", nom="essai_q4", epochs=2, bits=4),
                           donnees / "t" / "ck", donnees / "t" / "exp")
    assert avec_qat["parametres"] > continu["parametres"]
    # reprise après coupure : même entraînement que d'une traite
    cfg2 = config(donnees, depuis="essai", nom="essai_affine_bis", epochs=2)
    assert E.entrainer(cfg2, donnees / "t" / "ck", donnees / "t" / "exp", arret_apres=1) is None
    repris = E.entrainer(cfg2, donnees / "t" / "ck", donnees / "t" / "exp")
    assert [h["perte"] for h in repris["historique"]] == pytest.approx([h["perte"] for h in continu["historique"]])
    u = I.produire("essai_affine", donnees / "t" / "ck", donnees / "t" / "exp", threads=1)
    assert u["variante"] == "affine" and u["bits"] == 32 and u["depuis"] == "essai"
    # un témoin ne sert pas de départ (ni à une QAT, ni à un autre témoin)
    with pytest.raises(ValueError, match="départ FP32"):
        E.entrainer(config(donnees, depuis="essai_affine", nom="x", bits=4), donnees / "t" / "ck", donnees / "t" / "exp")


def test_temoin_part_bien_des_poids_fp32(donnees, monkeypatch):
    """Le premier chargement de poids du témoin est le ``meilleur.pt`` FP32 de départ, poids pour poids."""
    import torch as T

    lancer(donnees, "p")
    depart = T.load(donnees / "p" / "ck" / "essai" / "meilleur.pt", weights_only=True)
    charges = {}
    origine_charger = T.nn.Module.load_state_dict

    def charger(self, etat, *a, **k):
        charges.setdefault("premier", {k2: v.clone() for k2, v in etat.items()})
        return origine_charger(self, etat, *a, **k)

    monkeypatch.setattr(T.nn.Module, "load_state_dict", charger)
    E.entrainer(config(donnees, depuis="essai", nom="essai_aff", epochs=1), donnees / "p" / "ck", donnees / "p" / "exp")
    assert set(charges["premier"]) == set(depart) and all(T.equal(charges["premier"][k], depart[k]) for k in depart)


def test_nom_ensemble_du_temoin():
    from satseg import incertitude as I

    assert I.nom_ensemble(["unet_cs12_region_g0_affine", "unet_cs12_region_g1_affine"]) == \
        "unet_cs12_region_ensemble2_affine"
