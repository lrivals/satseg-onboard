"""Essai local du notebook ``notebooks/colab_cs12.ipynb`` : toutes ses cellules, hors Colab, sur CPU.

Le dépôt (``src/``, ``tools/``) est copié dans un dossier temporaire avec un petit CloudSEN12+ synthétique de même
structure (patchs 512 × 512, 13 bandes, métadonnées) ; le « Drive » est un autre dossier temporaire. Le notebook y
recrée les découpages, écrit le cache, entraîne en FP32, puis le témoin affiné et l'INT4, écrit les sorties d'incertitude et les copie
sur le « Drive ». Une seconde exécution doit tout sauter. Rien n'est écrit dans le dépôt.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

DEPOT = Path(__file__).resolve().parents[1]
NOTEBOOK = DEPOT / "notebooks" / "colab_cs12.ipynb"
H = 512
PATCHS = ([(f"ROI_0000{i}__2019010{j}T1", "train", "SA") for i in (1, 2) for j in (1, 2)]
          + [("ROI_00005__20190101T1", "validation", "EU"), ("ROI_00006__20190101T1", "test", "AF"),
             ("ROI_00007__20190101T1", "test", "OC"), ("ROI_00008__20190101T1", "train", "OC")])
PARAMS = """
THREADS = 1
EPOCHS = 1
EPOCHS_QAT = 1
GRAINES_BASE = (0, 1)
GRAINES = (0,)
METHODES = ("evidentielle",)
VARIANTES = ("fp32", "affine", "int4")
LARGEURS = (4, 8)
EMPREINTES = None
TAILLES = {"train": 4, "val": 1, "test": 1, "test_region": 2}
"""


def _jeu_synthetique(racine: Path) -> None:
    import pandas as pd
    import rasterio

    rng = np.random.default_rng(0)
    noms = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
    for pid, split, _ in PATCHS:
        d = racine / "509" / split / pid
        d.mkdir(parents=True)
        img = rng.integers(1, 3000, (13, H, H)).astype(np.uint16)
        cible = np.digitize(img[7], [750, 1500, 2250]).astype(np.uint8)
        img[:, 509:, :] = 0
        img[:, :, 509:] = 0
        cible[509:, :] = 0
        cible[:, 509:] = 0
        with rasterio.open(d / "s2l1c.tif", "w", driver="GTiff", width=H, height=H, count=13, dtype="uint16") as r:
            r.write(img)
            for i, n in enumerate(noms, 1):
                r.set_band_description(i, n)
        with rasterio.open(d / "target.tif", "w", driver="GTiff", width=H, height=H, count=1, dtype="uint8") as r:
            r.write(cible, 1)
    pd.DataFrame({"tortilla:id": [p for p, _, _ in PATCHS], "tortilla:data_split": [s for _, s, _ in PATCHS],
                  "equi_zone": [z for _, _, z in PATCHS], "label_type": "high", "real_proj_shape": "509"}
                 ).to_parquet(racine / "cloudsen12_l1c_meta.parquet")
    (racine / ".complet").write_text("essai\n")


def _etat_depot() -> dict:
    """Fichiers (chemin, taille, date) que le notebook écrirait s'il visait le dépôt : expériences ``unet_cs12_*``
    (pas celles de Sen1Floods11, qu'une tâche de calcul peut écrire pendant le test), données, code."""
    etat = {}
    for d in ("checkpoints", "experiments", "data/splits", "data/raw/cloudsen12/509", "src", "tools"):
        racine = DEPOT / d
        if racine.is_dir():
            for f in racine.rglob("*"):
                if d in ("checkpoints", "experiments") and not f.relative_to(racine).parts[0].startswith("unet_cs12"):
                    continue
                if "__pycache__" not in f.parts:
                    st = f.stat()
                    etat[str(f.relative_to(DEPOT))] = (st.st_size, st.st_mtime_ns)
    etat.update({p.name: p.stat().st_mtime_ns for p in (DEPOT / "data" / "raw" / "cloudsen12").glob("*")})
    return etat


def _executer(script: Path, racine: Path, drive: Path) -> str:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {
        "SATSEG_NB_ROOT": str(racine), "SATSEG_NB_DRIVE": str(drive), "OMP_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, str(script)], cwd=racine, env=env, capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-6000:]
    return r.stdout


@pytest.mark.lent
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_notebook_cloudsen12_en_local(tmp_path):
    pytest.importorskip("rasterio")
    racine, drive = tmp_path / "depot", tmp_path / "drive"
    for d in ("src", "tools"):
        shutil.copytree(DEPOT / d, racine / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    drive.mkdir()
    _jeu_synthetique(racine / "data" / "raw" / "cloudsen12")
    cellules = [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    for c in cellules:
        c["source"] = "".join(c["source"])  # chaîne ou liste de lignes, selon l'éditeur qui a enregistré
    assert cellules[0]["source"].startswith("# Paramètres")
    code = "\n\n".join(c["source"] for c in cellules)
    code = code.replace(cellules[0]["source"], cellules[0]["source"] + "\n" + PARAMS, 1)
    script = tmp_path / "notebook.py"
    script.write_text(code)
    avant = _etat_depot()

    sortie = _executer(script, racine, drive)
    attendus = ["unet_cs12_region_g0", "unet_cs12_region_g1", "unet_cs12_region_evidentielle_g0",
                "unet_cs12_region_ensemble2", "unet_cs12_region_g0_int4", "unet_cs12_region_g1_int4",
                "unet_cs12_region_evidentielle_g0_int4", "unet_cs12_region_ensemble2_int4",
                "unet_cs12_region_g0_affine", "unet_cs12_region_g1_affine", "unet_cs12_region_evidentielle_g0_affine",
                "unet_cs12_region_ensemble2_affine"]
    for nom in attendus:
        u = json.loads((racine / "experiments" / nom / "incertitude.json").read_text())
        assert set(u["splits"]) == {"val", "test", "test_region"} and u["jeu"] == "cloudsen12"
        assert (drive / "runs" / "experiments" / nom / "incertitude.json").is_file()
    assert json.loads((racine / "experiments" / "unet_cs12_region_g0_int4" / "incertitude.json").read_text())["bits"] == 4
    assert (drive / "runs" / "checkpoints" / "unet_cs12_region_g0_int4" / "meilleur.pt").is_file()
    assert len(list((racine / "data" / "raw" / "cloudsen12" / "cache_B2-B3-B4-B8").glob("*_cible.npy"))) == 8
    assert "12 expériences" in sortie
    aff = json.loads((racine / "experiments" / "unet_cs12_region_g0_affine" / "incertitude.json").read_text())
    assert aff["variante"] == "affine" and aff["bits"] == 32 and aff["depuis"] == "unet_cs12_region_g0"

    # seconde session : une racine neuve qui ne garde que le jeu ; tout revient du « Drive » et est sauté
    for d in ("checkpoints", "experiments"):
        shutil.rmtree(racine / d)
    sortie = _executer(script, racine, drive)
    assert sortie.count("fini, sauté") == len(attendus) and '"epoch"' not in sortie
    assert _etat_depot() == avant
