"""Découpages : une tuile dans un seul split, région tenue à l'écart absente de l'entraînement."""

from pathlib import Path

import pytest

from satseg.data import splits as S
from satseg.data.splits import FuiteDeSplit, Tuile, verifier_disjoint

DOSSIER = S.SORTIE
TENUES = {"sen1floods11_region.csv": S.REGION_SEN1FLOODS11, "cloudsen12_region.csv": S.REGION_CLOUDSEN12}


def test_refuse_tuile_dans_deux_splits():
    with pytest.raises(FuiteDeSplit, match="deux splits"):
        verifier_disjoint([Tuile("Ghana_1", "train", "Ghana"), Tuile("Ghana_1", "test", "Ghana")])


def test_refuse_region_tenue_dans_train():
    with pytest.raises(FuiteDeSplit, match="Bolivia"):
        verifier_disjoint([Tuile("Bolivia_1", "train", "Bolivia")], regions_tenues=["Bolivia"])


def test_refuse_autre_region_dans_test_region():
    with pytest.raises(FuiteDeSplit):
        verifier_disjoint([Tuile("Ghana_1", "test_region", "Ghana")], regions_tenues=["Bolivia"])


def test_par_region_deplace_toute_la_region():
    off = [Tuile("A_1", "train", "A"), Tuile("A_2", "val", "A"), Tuile("B_1", "train", "B"), Tuile("B_2", "test", "B")]
    reg = S.par_region(off, ["A"])
    verifier_disjoint(reg, ["A"])
    assert {t.id: t.split for t in reg} == {"A_1": "test_region", "A_2": "test_region", "B_1": "train", "B_2": "test"}


def test_ecriture_relecture(tmp_path: Path):
    tuiles = [Tuile("B_1", "train", "B"), Tuile("A_1", "test_region", "A")]
    S.ecrire(tuiles, tmp_path / "x.csv", ["A"])
    assert sorted(S.lire(tmp_path / "x.csv"), key=lambda t: t.id) == sorted(tuiles, key=lambda t: t.id)
    with pytest.raises(FuiteDeSplit):
        S.ecrire(tuiles + [Tuile("B_1", "val", "B")], tmp_path / "y.csv")


def test_sen1floods11_depuis_csv_officiels(tmp_path: Path):
    d = tmp_path / "sen1floods11" / "splits"
    d.mkdir(parents=True)
    for nom, puces in {"flood_train_data": ["Ghana_1", "Paraguay_1"], "flood_valid_data": ["Ghana_2"],
                       "flood_test_data": ["India_1"], "flood_bolivia_data": ["Bolivia_1"]}.items():
        (d / f"{nom}.csv").write_text("".join(f"{p}_S1Hand.tif,{p}_LabelHand.tif\n" for p in puces))
    off = S.sen1floods11_officiel(tmp_path / "sen1floods11")
    assert S.compter(off) == {"train": 2, "val": 1, "test": 1, "bolivia": 1}
    reg = S.sen1floods11_region(off)
    verifier_disjoint(reg, S.REGION_SEN1FLOODS11)
    assert S.compter(reg) == {"train": 1, "val": 1, "test": 1, "test_region": 2}


# ---------------------------------------------------------------- fichiers réels de data/splits (si produits)

FICHIERS = sorted(DOSSIER.glob("*.csv")) if DOSSIER.is_dir() else []


@pytest.mark.skipif(not FICHIERS, reason="data/splits absent : lancer python -m satseg.data.splits")
@pytest.mark.parametrize("chemin", FICHIERS, ids=lambda p: p.name)
def test_fichiers_de_split_sans_fuite(chemin: Path):
    tuiles = S.lire(chemin)
    assert tuiles, chemin
    verifier_disjoint(tuiles, TENUES.get(chemin.name, ()))
    if chemin.name in TENUES:
        n = S.compter(tuiles)
        assert set(n) == set(S.SPLITS_REGION) and min(n.values()) > 0, n
