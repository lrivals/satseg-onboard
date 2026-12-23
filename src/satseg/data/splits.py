"""Découpages train / val / test de Sen1Floods11 et CloudSEN12+, dont un découpage par région.

    python -m satseg.data.splits            # écrit data/splits/*.csv

Deux schémas par jeu, chacun dans un CSV ``data/splits/<jeu>_<schéma>.csv`` (colonnes ``id, split, region``) :

- ``officiel`` : les découpages publiés par les auteurs, sans changement.
- ``region`` : une région entière est tenue à l'écart (split ``test_region``) ; ses tuiles sont retirées de tous les
  autres splits, qui gardent sinon leur affectation officielle (train, val, test « dans la distribution »).

Régions tenues à l'écart (constantes ``REGION_SEN1FLOODS11`` et ``REGION_CLOUDSEN12``) :

- Sen1Floods11 : Amérique du Sud, soit Bolivie (déjà tenue à l'écart par les auteurs, 15 puces seulement) et Paraguay
  (67 puces), pour un test hors distribution assez grand pour mesurer la détection d'erreurs.
- CloudSEN12+ : zone Equi7Grid ``OC`` (Océanie : 521 patchs annotés « high », 5 % du jeu).

Une tuile n'appartient qu'à un split : ``verifier_disjoint`` le contrôle à l'écriture, et les tests le revérifient
sur les fichiers produits.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
BRUT = RACINE / "data" / "raw"
SORTIE = RACINE / "data" / "splits"

REGION_SEN1FLOODS11 = ("Bolivia", "Paraguay")
REGION_CLOUDSEN12 = ("OC",)
SPLITS_REGION = ("train", "val", "test", "test_region")


@dataclass(frozen=True)
class Tuile:
    id: str
    split: str
    region: str


class FuiteDeSplit(ValueError):
    """Une tuile apparaît dans deux splits, ou une région tenue à l'écart fuit dans l'entraînement."""


def verifier_disjoint(tuiles: Iterable[Tuile], regions_tenues: Iterable[str] = ()) -> None:
    """Lève ``FuiteDeSplit`` si un id apparaît deux fois ou si une région tenue à l'écart sort de ``test_region``."""
    vu: dict[str, str] = {}
    tenues = set(regions_tenues)
    for t in tuiles:
        if t.id in vu:
            raise FuiteDeSplit(f"tuile {t.id} dans deux splits : {vu[t.id]} et {t.split}")
        vu[t.id] = t.split
        if tenues and (t.region in tenues) != (t.split == "test_region"):
            raise FuiteDeSplit(f"tuile {t.id} (région {t.region}) dans le split {t.split}")


def par_region(officiel: Iterable[Tuile], regions_tenues: Iterable[str]) -> list[Tuile]:
    """Schéma ``region`` : la région tenue à l'écart passe entière en ``test_region``, le reste ne bouge pas."""
    tenues = set(regions_tenues)
    return [Tuile(t.id, "test_region" if t.region in tenues else t.split, t.region) for t in officiel]


# ---------------------------------------------------------------- Sen1Floods11

SEN1FLOODS11_CSV = {"flood_train_data": "train", "flood_valid_data": "val", "flood_test_data": "test",
                    "flood_bolivia_data": "bolivia"}


def sen1floods11_officiel(racine: Path = BRUT / "sen1floods11") -> list[Tuile]:
    """Splits officiels du sous-ensemble annoté à la main (CSV ``splits/flood_*_data.csv``).

    L'id d'une puce est ``<Région>_<numéro>`` (ex. ``Ghana_103272``). Le split ``bolivia`` est le test hors
    distribution publié par les auteurs.
    """
    tuiles = []
    for fichier, split in SEN1FLOODS11_CSV.items():
        for ligne in (racine / "splits" / f"{fichier}.csv").read_text().split():
            puce = ligne.split(",")[0].replace("_S1Hand.tif", "")
            tuiles.append(Tuile(puce, split, puce.rsplit("_", 1)[0]))
    return tuiles


def sen1floods11_region(officiel: list[Tuile], regions=REGION_SEN1FLOODS11) -> list[Tuile]:
    return par_region(officiel, regions)


# ---------------------------------------------------------------- CloudSEN12+

def cloudsen12_officiel(meta_parquet: Path = BRUT / "cloudsen12" / "cloudsen12_l1c_meta.parquet",
                        label_types: tuple[str, ...] = ("high",)) -> list[Tuile]:
    """Splits officiels de CloudSEN12+ (mode L1C), patchs annotés à la main (``label_type == "high"``).

    L'id est ``tortilla:id`` ; la région est la zone Equi7Grid (``equi_zone``, un continent). Les patchs d'un même
    ``roi_id`` sont déjà tous dans le même split officiel ; le schéma ``region`` garde cette propriété car il déplace
    des continents entiers.
    """
    import pandas as pd

    df = pd.read_parquet(meta_parquet, columns=["tortilla:id", "tortilla:data_split", "equi_zone", "label_type"])
    df = df[df["label_type"].isin(label_types)]
    split = df["tortilla:data_split"].replace({"validation": "val"})
    return [Tuile(i, s, z) for i, s, z in zip(df["tortilla:id"], split, df["equi_zone"])]


def cloudsen12_region(officiel: list[Tuile], regions=REGION_CLOUDSEN12) -> list[Tuile]:
    return par_region(officiel, regions)


# ---------------------------------------------------------------- fichiers

def ecrire(tuiles: list[Tuile], chemin: Path, regions_tenues: Iterable[str] = ()) -> None:
    verifier_disjoint(tuiles, regions_tenues)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "region"])
        w.writerows((t.id, t.split, t.region) for t in sorted(tuiles, key=lambda t: (t.split, t.id)))


def lire(chemin: Path) -> list[Tuile]:
    with chemin.open(newline="") as f:
        return [Tuile(r["id"], r["split"], r["region"]) for r in csv.DictReader(f)]


def compter(tuiles: Iterable[Tuile]) -> Mapping[str, int]:
    n: dict[str, int] = {}
    for t in tuiles:
        n[t.split] = n.get(t.split, 0) + 1
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--brut", type=Path, default=BRUT)
    p.add_argument("--sortie", type=Path, default=SORTIE)
    a = p.parse_args(argv)
    faits = []
    if (a.brut / "sen1floods11" / "splits").is_dir():
        off = sen1floods11_officiel(a.brut / "sen1floods11")
        ecrire(off, a.sortie / "sen1floods11_officiel.csv")
        ecrire(sen1floods11_region(off), a.sortie / "sen1floods11_region.csv", REGION_SEN1FLOODS11)
        faits.append("sen1floods11")
    meta = a.brut / "cloudsen12" / "cloudsen12_l1c_meta.parquet"
    if meta.is_file():
        off = cloudsen12_officiel(meta)
        ecrire(off, a.sortie / "cloudsen12_officiel.csv")
        ecrire(cloudsen12_region(off), a.sortie / "cloudsen12_region.csv", REGION_CLOUDSEN12)
        faits.append("cloudsen12")
    for f in sorted(a.sortie.glob("*.csv")):
        print(f.name, dict(sorted(compter(lire(f)).items())))
    return 0 if faits else 1


if __name__ == "__main__":
    raise SystemExit(main())
