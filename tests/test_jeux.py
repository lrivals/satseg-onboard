"""Chargeurs (L1) : tuiles hors split refusées, masques, normalisation tirée du train seul.

Fichiers synthétiques de même structure que les vrais ; un test de fumée lit Sen1Floods11 s'il est présent.
"""

from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from torch.utils.data import DataLoader

from satseg.data import jeux as J
from satseg.data import splits as S
from satseg.data.splits import FuiteDeSplit, Tuile

H = 16
SEN = [Tuile("Ghana_1", "train", "Ghana"), Tuile("Ghana_2", "train", "Ghana"), Tuile("Spain_1", "train", "Spain"),
       Tuile("Ghana_3", "val", "Ghana"), Tuile("Spain_2", "test", "Spain"),
       Tuile("Bolivia_1", "test_region", "Bolivia"), Tuile("Paraguay_1", "test_region", "Paraguay")]


def image_bandes(rng, decalage=0):
    """Bande b vaut 1000 b + bruit : on reconnaît la bande lue à sa valeur."""
    return (np.arange(13)[:, None, None] * 1000 + rng.integers(0, 500, (13, H, H)) + decalage).astype(np.int16)


@pytest.fixture
def sen(tmp_path: Path):
    rng = np.random.default_rng(0)
    for d in ("S2Hand", "LabelHand"):
        (tmp_path / "raw" / d).mkdir(parents=True)
    for t in SEN:
        lab = rng.integers(0, 2, (H, H)).astype(np.int16)
        lab[0, :4] = -1
        img = image_bandes(rng)
        img[:, 0, :4] = 30000                           # valeurs aberrantes sous les pixels sans label
        tifffile.imwrite(tmp_path / "raw" / "S2Hand" / f"{t.id}_S2Hand.tif", img)
        tifffile.imwrite(tmp_path / "raw" / "LabelHand" / f"{t.id}_LabelHand.tif", lab)
    S.ecrire(SEN, tmp_path / "splits" / "sen1floods11_region.csv", S.REGION_SEN1FLOODS11)
    return dict(racine=tmp_path / "raw", dossier_splits=tmp_path / "splits")


def test_split_et_groupes(sen):
    train = J.Sen1Floods11("train", None, **sen)
    assert [t.id for t in train.tuiles] == ["Ghana_1", "Ghana_2", "Spain_1"]
    assert {train[i]["groupe"] for i in range(len(train))} == {"Ghana", "Spain"}
    assert len(J.Sen1Floods11("test_region", None, **sen)) == 2


def test_tuile_hors_split_refusee(sen):
    with pytest.raises(FuiteDeSplit, match="hors du split"):
        J.Sen1Floods11("train", None, ids=["Ghana_1", "Bolivia_1"], **sen)
    assert len(J.Sen1Floods11("train", None, ids=["Ghana_1"], **sen)) == 1
    with pytest.raises(ValueError, match="inconnu"):
        J.Sen1Floods11("bolivia", None, **sen)


def test_fichier_de_split_qui_fuit_refuse(sen):
    f = sen["dossier_splits"] / "sen1floods11_region.csv"
    f.write_text(f.read_text() + "Ghana_1,test,Ghana\n")
    with pytest.raises(FuiteDeSplit, match="deux splits"):
        J.Sen1Floods11("val", None, **sen)
    f.write_text("id,split,region\nBolivia_1,train,Bolivia\n")
    with pytest.raises(FuiteDeSplit):
        J.Sen1Floods11("train", None, **sen)


def test_masque_et_cible_ignoree(sen):
    x = J.Sen1Floods11("val", None, **sen)[0]
    assert x["image"].shape == (13, H, H) and x["cible"].shape == (H, H)
    assert not x["masque"][0, :4].any() and x["masque"][1:].all()
    assert (x["cible"][~x["masque"]] == J.IGNORE).all() and set(x["cible"][x["masque"]].tolist()) <= {0, 1}


def test_choix_des_bandes(sen):
    x = J.Sen1Floods11("val", None, bandes=J.BANDES_4, **sen)[0]["image"].numpy()
    # B2, B3, B4, B8 sont les bandes d'indice 1, 2, 3, 7
    assert [int(v) // 1000 for v in x[:, 5, 5]] == [1, 2, 3, 7]
    with pytest.raises(ValueError, match="inconnues"):
        J.Sen1Floods11("val", None, bandes=("B13",), **sen)


def test_normalisation_du_train_seul(sen):
    with pytest.raises(FuiteDeSplit, match="train"):
        J.normalisation_train(J.Sen1Floods11("val", None, **sen))
    n1 = J.normalisation_train(J.Sen1Floods11("train", None, **sen))
    # changer la val et le test ne change rien
    rng = np.random.default_rng(9)
    for i in ("Ghana_3", "Spain_2", "Bolivia_1"):
        tifffile.imwrite(sen["racine"] / "S2Hand" / f"{i}_S2Hand.tif", image_bandes(rng, 7000))
    n2 = J.normalisation_train(J.Sen1Floods11("train", None, **sen))
    assert n1 == n2
    # les pixels sans label (30000) n'entrent pas dans les percentiles
    assert max(n1.haut) < 13_000
    x = J.Sen1Floods11("test", n1, **sen)[0]["image"]
    assert x.dtype.is_floating_point and float(x.min()) >= 0 and float(x.max()) <= 1


def test_normalisation_bandes_incoherentes(sen):
    n = J.Normalisation(J.BANDES_4, (0.0,) * 4, (1.0,) * 4)
    with pytest.raises(ValueError, match="normalisation pour"):
        J.Sen1Floods11("val", n, **sen)
    with pytest.raises(ValueError):
        J.Normalisation(("B2",), (5.0,), (5.0,))
    assert J.Normalisation.depuis_dict(n.vers_dict()) == n


def test_normalisation_depuis_stats(tmp_path):
    f = tmp_path / "stats.json"
    f.write_text('{"stats": {"schema": "region", "s2": {"train": {"B2": {"p1": 10, "p99": 110}}}}}')
    assert J.Normalisation.depuis_stats(f, ["B2"]).haut == (110.0,)
    with pytest.raises(ValueError, match="schéma"):
        J.Normalisation.depuis_stats(f, ["B2"], schema="officiel")


def test_recadrage_et_lot(sen):
    jeu = J.Sen1Floods11("train", None, taille_recadrage=8, graine=1, **sen)
    x = jeu[0]
    assert x["image"].shape == (13, 8, 8) and x["masque"].shape == (8, 8)
    assert ((x["cible"] == J.IGNORE) == ~x["masque"]).all()
    lot = next(iter(DataLoader(jeu, batch_size=2)))
    assert lot["image"].shape == (2, 13, 8, 8) and lot["id"] == ["Ghana_1", "Ghana_2"]
    with pytest.raises(ValueError, match="recadrage"):
        J.Sen1Floods11("train", None, taille_recadrage=32, **sen)[0]


# ---------------------------------------------------------------- CloudSEN12+ (synthétique seulement)

CS = [Tuile("ROI_00001__20190212T1", "train", "SA"), Tuile("ROI_00001__20190304T1", "train", "SA"),
      Tuile("ROI_00002__20190101T1", "val", "EU"), Tuile("ROI_00003__20200101T1", "test_region", "OC")]


@pytest.fixture
def cs(tmp_path: Path):
    import warnings

    import rasterio

    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
    rng = np.random.default_rng(0)
    dossier = {"train": "train", "val": "validation", "test_region": "test"}
    noms = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
    for t in CS:
        d = tmp_path / "raw" / "509" / dossier[t.split] / t.id
        d.mkdir(parents=True)
        img = (np.arange(13)[:, None, None] * 1000 + rng.integers(0, 500, (13, H, H))).astype(np.uint16)
        img[:, 13:, :] = 0
        img[:, :, 13:] = 0                              # bordure de remplissage
        with rasterio.open(d / "s2l1c.tif", "w", driver="GTiff", width=H, height=H, count=13, dtype="uint16") as r:
            r.write(img)
            for i, n in enumerate(noms, 1):
                r.set_band_description(i, n)
        cible = rng.integers(0, 4, (H, H)).astype(np.uint8)
        cible[13:, :] = 0
        cible[:, 13:] = 0                               # « clair » dans la bordure, comme les vrais fichiers
        cible[2, 2] = 255
        with rasterio.open(d / "target.tif", "w", driver="GTiff", width=H, height=H, count=1, dtype="uint8") as r:
            r.write(cible, 1)
    S.ecrire(CS, tmp_path / "splits" / "cloudsen12_region.csv", S.REGION_CLOUDSEN12)
    return dict(racine=tmp_path / "raw", dossier_splits=tmp_path / "splits", taille_utile=13)


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cloudsen12_quatre_bandes_et_bordure(cs):
    jeu = J.CloudSEN12("train", None, **cs)
    x = jeu[0]
    assert x["image"].shape == (4, H, H)
    assert [int(v) // 1000 for v in x["image"][:, 5, 5].tolist()] == [1, 2, 3, 7]
    assert not x["masque"][13:, :].any() and not x["masque"][:, 13:].any() and not x["masque"][2, 2]
    assert int(x["masque"].sum()) == 13 * 13 - 1
    assert {jeu[i]["groupe"] for i in range(len(jeu))} == {"ROI_00001"}
    assert jeu.classes_interet == (1, 2) and jeu.n_classes == 4


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cloudsen12_patch_manquant_signale(cs):
    import shutil

    shutil.rmtree(cs["racine"] / "509" / "test" / "ROI_00003__20200101T1")
    with pytest.raises(FileNotFoundError, match="incomplet"):
        J.CloudSEN12("test_region", None, **cs)


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cloudsen12_patchs_2000_ecartes(cs):
    """Un patch du split marqué 2000 × 2000 dans les métadonnées n'est pas cherché sous 509/."""
    import pandas as pd

    grand = "ROI_00009__20210101T1"
    S.ecrire(CS + [Tuile(grand, "train", "SA")], cs["dossier_splits"] / "cloudsen12_region.csv", S.REGION_CLOUDSEN12)
    pd.DataFrame({"tortilla:id": [t.id for t in CS] + [grand], "real_proj_shape": ["509"] * len(CS) + ["2000"]}
                 ).to_parquet(cs["racine"] / "cloudsen12_l1c_meta.parquet")
    jeu = J.CloudSEN12("train", None, **cs)
    assert len(jeu) == 2 and jeu.ecartes_2000 == 1 and grand not in {t.id for t in jeu.tuiles}


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cloudsen12_normalisation_train(cs):
    n = J.normalisation_train(J.CloudSEN12("train", None, **cs))
    assert n.bandes == J.BANDES_4 and all(b >= 1000 for b in n.bas)   # la bordure à 0 est exclue


# ---------------------------------------------------------------- données réelles (si présentes)

REEL = S.BRUT / "sen1floods11" / "S2Hand"


@pytest.mark.skipif(not REEL.is_dir() or not (S.SORTIE / "sen1floods11_region.csv").is_file(),
                    reason="Sen1Floods11 absent")
def test_sen1floods11_reel():
    train = J.Sen1Floods11("train", None)
    region = J.Sen1Floods11("test_region", None)
    assert (len(train), len(region)) == (213, 82)
    assert not {t.region for t in train.tuiles} & set(S.REGION_SEN1FLOODS11)
    x = region[0]
    assert x["image"].shape == (13, 512, 512) and x["cible"].shape == (512, 512)
    assert ((x["cible"] == J.IGNORE) == ~x["masque"]).all()


CS_REEL = S.BRUT / "cloudsen12"


@pytest.mark.skipif(not (CS_REEL / ".complet").is_file() or not (S.SORTIE / "cloudsen12_region.csv").is_file(),
                    reason="CloudSEN12+ absent")
@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cloudsen12_reel():
    tailles = {sp: len(J.CloudSEN12(sp, None)) for sp in ("train", "val", "test")}
    region = J.CloudSEN12("test_region", None)
    assert tailles == {"train": 8095, "val": 485, "test": 925} and len(region) == 495
    assert {t.region for t in region.tuiles} == set(S.REGION_CLOUDSEN12)
    x = region[0]
    assert x["image"].shape == (4, 512, 512) and x["cible"].shape == (512, 512)
    assert not x["masque"][509:, :].any() and not x["masque"][:, 509:].any()
    assert set(x["cible"][x["masque"]].unique().tolist()) <= {0, 1, 2, 3}
    assert ((x["cible"] == J.IGNORE) == ~x["masque"]).all()


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cloudsen12_cache_identique_aux_geotiff(cs):
    sans = J.CloudSEN12("train", None, **cs)
    avant = [sans[i] for i in range(len(sans))]
    racine = cs["racine"]
    assert J.construire_cache_cloudsen12(racine, J.BANDES_4, dossier_splits=cs["dossier_splits"]) == (len(CS), 0)
    assert J.construire_cache_cloudsen12(racine, J.BANDES_4, dossier_splits=cs["dossier_splits"]) == (0, len(CS))
    avec = J.CloudSEN12("train", None, **cs)
    assert avec.cache == racine / "cache_B2-B3-B4-B8" and (avec.cache / f"{CS[0].id}.npy").is_file()
    for a, b in zip(avant, (avec[i] for i in range(len(avec)))):
        assert all(torch.equal(a[k], b[k]) for k in ("image", "cible", "masque"))
    # un patch sans image en cache (coupure pendant la construction) est relu dans les GeoTIFF
    (avec.cache / f"{CS[0].id}.npy").unlink()
    assert torch.equal(J.CloudSEN12("train", None, **cs)[0]["image"], avant[0]["image"])
