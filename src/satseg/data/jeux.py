"""Chargeurs PyTorch de Sen1Floods11 (S2, annoté à la main) et de CloudSEN12+ (4 bandes), lot L1.

    from satseg.data.jeux import Sen1Floods11, normalisation_train
    train = Sen1Floods11("train", normalisation=None)          # lecture brute, pour calculer la normalisation
    norm = normalisation_train(train)                          # percentiles du train seul
    val = Sen1Floods11("val", normalisation=norm)

Chaque élément est un dictionnaire :

- ``image`` : ``float32 (C, H, W)``, normalisée dans ``[0, 1]`` par bande, ``(x − p_bas) / (p_haut − p_bas)``
  écrêtée. Les percentiles viennent du **train seul**, pris sur ses pixels valides. L'entrée bornée se quantifie
  simplement pour FINN.
- ``cible`` : ``int64 (H, W)``, ``IGNORE`` (−1) là où ``masque`` est faux ;
- ``masque`` : ``bool (H, W)``, pixels valides : ni sans label, ni dans la bordure de remplissage ;
- ``id``, ``groupe`` : identifiant de la tuile et groupe indépendant (événement pour Sen1Floods11, site ROI pour
  CloudSEN12+, comme ``groupes_splits`` de ``tools/stats_donnees.py``), pour le bootstrap par groupe.

Les tuiles d'un split viennent des CSV de ``satseg.data.splits`` (schéma ``region`` par défaut), revérifiés par
``verifier_disjoint`` à chaque chargement. Une liste d'ids qui sort du split demandé est refusée (``FuiteDeSplit``).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from satseg.data import splits as S
from satseg.data.splits import FuiteDeSplit, Tuile, verifier_disjoint

IGNORE = -1
BANDES_S2 = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
BANDES_4 = ("B2", "B3", "B4", "B8")  # bleu, vert, rouge, PIR : communes avec Landsat 8 (décision 3 du 23/12)
REGIONS_TENUES = {"sen1floods11": S.REGION_SEN1FLOODS11, "cloudsen12": S.REGION_CLOUDSEN12}


# ---------------------------------------------------------------- normalisation

@dataclass(frozen=True)
class Normalisation:
    """Percentiles bas et haut par bande ; ``appliquer`` ramène chaque bande dans ``[0, 1]``."""

    bandes: tuple[str, ...]
    bas: tuple[float, ...]
    haut: tuple[float, ...]

    def __post_init__(self):
        if not len(self.bandes) == len(self.bas) == len(self.haut):
            raise ValueError("bandes, bas et haut de longueurs différentes")
        if any(h <= b for b, h in zip(self.bas, self.haut)):
            raise ValueError("percentile haut ≤ percentile bas pour une bande")

    def appliquer(self, x: np.ndarray) -> np.ndarray:
        b = np.asarray(self.bas, np.float32)[:, None, None]
        h = np.asarray(self.haut, np.float32)[:, None, None]
        return np.clip((x.astype(np.float32) - b) / (h - b), 0.0, 1.0)

    def vers_dict(self) -> dict:
        return dict(bandes=list(self.bandes), bas=list(self.bas), haut=list(self.haut))

    @classmethod
    def depuis_dict(cls, d: dict) -> "Normalisation":
        return cls(tuple(d["bandes"]), tuple(map(float, d["bas"])), tuple(map(float, d["haut"])))

    @classmethod
    def depuis_stats(cls, chemin: Path, bandes: Sequence[str], schema: str = "region") -> "Normalisation":
        """p1 et p99 du train lus dans ``data/cache/stats_<jeu>.json`` (``tools/stats_donnees.py``).

        Attention : ces percentiles portent sur tous les pixels, sans label compris ; ``normalisation_train``, qui ne
        prend que les pixels valides, est préférable. Sert de contrôle.
        """
        import json

        st = json.loads(Path(chemin).read_text())["stats"]
        if st.get("schema") != schema:
            raise ValueError(f"statistiques calculées pour le schéma {st.get('schema')!r}, pas {schema!r}")
        train = st["s2"]["train"]
        return cls(tuple(bandes), tuple(float(train[b]["p1"]) for b in bandes),
                   tuple(float(train[b]["p99"]) for b in bandes))


def normalisation_train(jeu: "JeuTuiles", percentiles: tuple[float, float] = (1.0, 99.0),
                        pixels_par_tuile: int = 20_000, graine: int = 0) -> Normalisation:
    """Percentiles par bande sur un échantillon des pixels valides des tuiles du **train**, et d'elles seules."""
    if jeu.split != "train":
        raise FuiteDeSplit(f"normalisation calculée sur le split {jeu.split!r} : seul le train est permis")
    rng = np.random.default_rng(graine)
    echantillons = []
    for t in jeu.tuiles:
        image, _, masque = jeu.lire(t)
        valides = np.flatnonzero(masque.ravel())
        if valides.size == 0:
            continue
        choix = rng.choice(valides, min(pixels_par_tuile, valides.size), replace=False)
        echantillons.append(image.reshape(image.shape[0], -1)[:, choix])
    x = np.concatenate(echantillons, axis=1).astype(np.float64)
    bas, haut = np.percentile(x, percentiles, axis=1)
    return Normalisation(tuple(jeu.bandes), tuple(map(float, bas)), tuple(map(float, haut)))


# ---------------------------------------------------------------- tuiles d'un split

def tuiles_du_split(jeu: str, split: str, schema: str = "region", dossier_splits: Path = S.SORTIE,
                    ids: Sequence[str] | None = None) -> list[Tuile]:
    """Tuiles de ``split`` lues dans ``<dossier_splits>/<jeu>_<schema>.csv``, après contrôle des fuites."""
    tuiles = S.lire(Path(dossier_splits) / f"{jeu}_{schema}.csv")
    verifier_disjoint(tuiles, REGIONS_TENUES[jeu] if schema == "region" else ())
    connus = {t.split for t in tuiles}
    if split not in connus:
        raise ValueError(f"split {split!r} inconnu pour {jeu}_{schema} : {sorted(connus)}")
    choisies = [t for t in tuiles if t.split == split]
    if ids is not None:
        voulus = set(ids)
        hors = voulus - {t.id for t in choisies}
        if hors:
            raise FuiteDeSplit(f"{len(hors)} tuile(s) hors du split {split!r}, par exemple {sorted(hors)[0]}")
        choisies = [t for t in choisies if t.id in voulus]
    return choisies


class JeuTuiles(Dataset):
    """Base commune : tuiles d'un split, normalisation, recadrage aléatoire optionnel (entraînement)."""

    n_classes: int
    classes: tuple[str, ...]
    classes_interet: tuple[int, ...]

    def __init__(self, tuiles: list[Tuile], split: str, bandes: Sequence[str], normalisation: Normalisation | None,
                 taille_recadrage: int | None = None, graine: int = 0):
        if normalisation is not None and tuple(normalisation.bandes) != tuple(bandes):
            raise ValueError(f"normalisation pour {normalisation.bandes}, jeu en {tuple(bandes)}")
        self.tuiles, self.split, self.bandes = tuiles, split, tuple(bandes)
        self.normalisation = normalisation
        self.taille_recadrage = taille_recadrage
        # Avec plusieurs workers de DataLoader, réensemencer chaque copie (worker_init_fn) pour des recadrages distincts.
        self.rng = np.random.default_rng(graine)

    def __len__(self) -> int:
        return len(self.tuiles)

    def groupe(self, t: Tuile) -> str:
        raise NotImplementedError

    def lire(self, t: Tuile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Image brute ``(C, H, W)``, cible ``(H, W)`` et masque des pixels valides ``(H, W)``."""
        raise NotImplementedError

    def __getitem__(self, i: int) -> dict:
        t = self.tuiles[i]
        image, cible, masque = self.lire(t)
        if self.taille_recadrage is not None:
            c = self.taille_recadrage
            h, w = cible.shape
            if c > min(h, w):
                raise ValueError(f"recadrage {c} plus grand que la tuile {h}×{w}")
            y, x = self.rng.integers(0, h - c + 1), self.rng.integers(0, w - c + 1)
            image, cible, masque = image[:, y:y + c, x:x + c], cible[y:y + c, x:x + c], masque[y:y + c, x:x + c]
        image = self.normalisation.appliquer(image) if self.normalisation else image.astype(np.float32)
        cible = np.where(masque, cible, IGNORE).astype(np.int64)
        return dict(image=torch.from_numpy(np.ascontiguousarray(image)), cible=torch.from_numpy(cible),
                    masque=torch.from_numpy(np.ascontiguousarray(masque)), id=t.id, groupe=self.groupe(t))


# ---------------------------------------------------------------- Sen1Floods11

class Sen1Floods11(JeuTuiles):
    """Sous-ensemble annoté à la main, Sentinel-2 (``S2Hand``, 13 bandes int16) et ``LabelHand`` (−1, 0 sec, 1 eau)."""

    n_classes = 2
    classes = ("sec", "eau")
    classes_interet = (1,)

    def __init__(self, split: str, normalisation: Normalisation | None, schema: str = "region",
                 bandes: Sequence[str] = BANDES_S2, racine: Path = S.BRUT / "sen1floods11",
                 dossier_splits: Path = S.SORTIE, ids: Sequence[str] | None = None,
                 taille_recadrage: int | None = None, graine: int = 0):
        inconnues = set(bandes) - set(BANDES_S2)
        if inconnues:
            raise ValueError(f"bandes inconnues : {sorted(inconnues)}")
        self.racine = Path(racine)
        self._indices = [BANDES_S2.index(b) for b in bandes]
        super().__init__(tuiles_du_split("sen1floods11", split, schema, dossier_splits, ids), split, bandes,
                         normalisation, taille_recadrage, graine)

    def groupe(self, t: Tuile) -> str:
        return t.region

    def lire(self, t: Tuile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import tifffile

        image = tifffile.imread(self.racine / "S2Hand" / f"{t.id}_S2Hand.tif")
        if image.ndim != 3 or image.shape[0] != len(BANDES_S2):
            raise ValueError(f"{t.id} : image de forme {image.shape}, 13 bandes attendues en tête")
        label = tifffile.imread(self.racine / "LabelHand" / f"{t.id}_LabelHand.tif")
        return image[self._indices], label, label >= 0


# ---------------------------------------------------------------- CloudSEN12+

class CloudSEN12(JeuTuiles):
    """Patchs ``high`` 509 × 509 complétés à 512 : ``509/<split officiel>/<id>/s2l1c.tif`` (13 bandes uint16,
    compression zstd, lue par rasterio) et ``target.tif`` (0 clair, 1 nuage épais, 2 nuage fin, 3 ombre, 255 sans
    donnée). La bordure de remplissage (lignes et colonnes ≥ ``taille_utile``) vaut 0, c'est-à-dire « clair » dans
    la cible : elle est masquée.

    Les CSV de split comptent aussi les 847 patchs ``high`` 2000 × 2000, rangés sous ``2000/`` et non téléchargés
    par défaut : ils sont écartés d'après ``real_proj_shape`` de ``cloudsen12_l1c_meta.parquet`` (racine du jeu),
    leur nombre est dans ``ecartes_2000``. Un patch 509 absent reste une erreur.

    **Cache.** ``python -m satseg.data.jeux cache`` écrit, pour les bandes choisies, ``<racine>/cache_<bandes>/
    <id>.npy`` (image ``uint16 (C, 512, 512)``) et ``<id>_cible.npy`` (``uint8``), lus environ 40 fois plus vite
    que les GeoTIFF compressés (0,5 ms contre 20 ms par patch). Le chargeur les prend quand ils existent, sinon il
    lit les GeoTIFF : le contenu est le même, le cache ne change aucun résultat.

    Vérifié le 24/12/2026 sur les 10 000 patchs réels : noms de bandes ``B01``…``B12`` et ``B8A``, bordure nulle sur
    les lignes et colonnes 509 à 511 (en bas et à droite), cible dans {0, 1, 2, 3}.
    """

    n_classes = 4
    classes = ("clair", "nuage épais", "nuage fin", "ombre")
    classes_interet = (1, 2)
    NODATA_CIBLE = 255
    DOSSIERS = ("train", "validation", "test")

    def __init__(self, split: str, normalisation: Normalisation | None, schema: str = "region",
                 bandes: Sequence[str] = BANDES_4, racine: Path = S.BRUT / "cloudsen12",
                 dossier_splits: Path = S.SORTIE, ids: Sequence[str] | None = None, taille_utile: int = 509,
                 taille_recadrage: int | None = None, graine: int = 0):
        inconnues = set(bandes) - set(BANDES_S2)
        if inconnues:
            raise ValueError(f"bandes inconnues : {sorted(inconnues)}")
        self.racine = Path(racine) / "509"
        self.cache = self.dossier_cache(Path(racine), bandes)
        self.taille_utile = taille_utile
        # rasterio lit les bandes numérotées à partir de 1 ; le fichier les nomme B01, B02… B8A…
        self._noms_fichier = tuple(b if b == "B8A" else f"B{int(b[1:]):02d}" for b in bandes)
        tuiles = tuiles_du_split("cloudsen12", split, schema, dossier_splits, ids)
        grands = self.ids_hors_509(Path(racine))
        self.ecartes_2000 = sum(t.id in grands for t in tuiles)
        tuiles = [t for t in tuiles if t.id not in grands]
        self._dossier = {}
        for d in self.DOSSIERS:
            if (self.racine / d).is_dir():
                self._dossier.update({nom: self.racine / d / nom for nom in os.listdir(self.racine / d)})
        manquantes = [t.id for t in tuiles if t.id not in self._dossier]
        if manquantes:
            raise FileNotFoundError(f"{len(manquantes)} patch(s) du split {split!r} absents de {self.racine}, "
                                    f"par exemple {manquantes[0]} (téléchargement incomplet ?)")
        super().__init__(tuiles, split, bandes, normalisation, taille_recadrage, graine)

    @staticmethod
    def ids_hors_509(racine: Path) -> set[str]:
        """Ids des patchs dont l'image d'origine n'est pas en 509 × 509 (vide sans fichier de métadonnées)."""
        meta = racine / "cloudsen12_l1c_meta.parquet"
        if not meta.is_file():
            return set()
        import pandas as pd

        m = pd.read_parquet(meta, columns=["tortilla:id", "real_proj_shape"])
        return set(m.loc[m["real_proj_shape"].astype(str) != "509", "tortilla:id"])

    def groupe(self, t: Tuile) -> str:
        return t.id.split("__")[0]

    @staticmethod
    def dossier_cache(racine: Path, bandes: Sequence[str]) -> Path:
        return Path(racine) / f"cache_{'-'.join(bandes)}"

    def lire(self, t: Tuile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = self.cache / f"{t.id}.npy"
        if f.is_file():
            image, cible = np.load(f), np.load(self.cache / f"{t.id}_cible.npy")
        else:
            image, cible = self.lire_geotiff(t)
        masque = cible != self.NODATA_CIBLE
        masque[self.taille_utile:, :] = False
        masque[:, self.taille_utile:] = False
        return image, cible.astype(np.int64), masque

    def lire_geotiff(self, t: Tuile) -> tuple[np.ndarray, np.ndarray]:
        """Image ``uint16 (C, H, W)`` des bandes choisies et cible brute ``uint8 (H, W)`` lues dans les GeoTIFF."""
        import rasterio

        d = self._dossier[t.id]
        with rasterio.open(d / "s2l1c.tif") as r:
            noms = list(r.descriptions)
            try:
                idx = [noms.index(n) + 1 for n in self._noms_fichier]
            except ValueError as e:
                raise ValueError(f"{t.id} : bandes {noms}, attendu {self._noms_fichier}") from e
            image = r.read(idx)
        with rasterio.open(d / "target.tif") as r:
            cible = r.read(1)
        return image, cible


def construire_cache_cloudsen12(racine: Path = S.BRUT / "cloudsen12", bandes: Sequence[str] = BANDES_4,
                                schema: str = "region", dossier_splits: Path = S.SORTIE) -> tuple[int, int]:
    """Écrit le cache de lecture rapide de tous les patchs des découpages ; renvoie (écrits, déjà là).
    Chaque fichier s'écrit sous un nom temporaire puis est renommé : une coupure ne laisse pas de fichier tronqué."""
    ecrits = deja = 0
    presents = {t.split for t in S.lire(Path(dossier_splits) / f"cloudsen12_{schema}.csv")}
    for split in sorted(presents):
        jeu = CloudSEN12(split, None, schema, bandes, racine, dossier_splits)
        jeu.cache.mkdir(parents=True, exist_ok=True)
        for t in jeu.tuiles:
            f, fc = jeu.cache / f"{t.id}.npy", jeu.cache / f"{t.id}_cible.npy"
            if f.is_file() and fc.is_file():
                deja += 1
                continue
            image, cible = jeu.lire_geotiff(t)
            for chemin, a in ((fc, cible), (f, image)):  # l'image en dernier : sa présence vaut cache complet
                tmp = chemin.with_name(chemin.name + ".part")
                with tmp.open("wb") as h:
                    np.save(h, a)
                tmp.rename(chemin)
            ecrits += 1
    return ecrits, deja


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Cache de lecture rapide de CloudSEN12+ (voir CloudSEN12)")
    p.add_argument("action", choices=["cache"])
    p.add_argument("--racine", type=Path, default=S.BRUT / "cloudsen12")
    p.add_argument("--bandes", nargs="+", default=list(BANDES_4))
    a = p.parse_args(argv)
    ecrits, deja = construire_cache_cloudsen12(a.racine, a.bandes)
    print(f"cache {CloudSEN12.dossier_cache(a.racine, a.bandes)} : {ecrits} écrits, {deja} déjà là")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
