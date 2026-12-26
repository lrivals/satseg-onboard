"""Essai local du notebook ``notebooks/colab_l5.ipynb`` : toutes ses cellules, hors Colab, sur CPU.

Le dépôt (``src/``, ``tools/``) est copié dans un dossier temporaire avec un petit Sen1Floods11 synthétique de même
structure (puces 512 × 512, 13 bandes, CSV des splits officiels) ; le « Drive » est un autre dossier temporaire. Le
notebook y entraîne, sur les deux découpages, les modèles FP32 puis leurs témoins affinés, écrit les sorties
d'incertitude et les copie sur le « Drive ». Une seconde session, partie des seules données, doit tout sauter.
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
NOTEBOOK = DEPOT / "notebooks" / "colab_l5.ipynb"
H = 512
PUCES = {"flood_train_data": ["Ghana_1", "Ghana_2", "Spain_1", "Spain_3", "Paraguay_1"],
         "flood_valid_data": ["India_1"], "flood_test_data": ["Spain_2"], "flood_bolivia_data": ["Bolivia_1"]}
PARAMS = """
THREADS = 1
EPOCHS = 1
EPOCHS_QAT = 1
GRAINES_BASE = (0, 1)
GRAINES = (0,)
METHODES = ("multi",)
LARGEURS = (4, 8)
EMPREINTES = None
"""
ATTENDUS = [f"unet_s1f11_{s}_{n}" for s in ("region", "officiel")
            for n in ("g0", "g1", "multi_g0", "ensemble2", "g0_affine", "g1_affine", "multi_g0_affine",
                      "ensemble2_affine")]


def _jeu_synthetique(racine: Path) -> None:
    import tifffile

    rng = np.random.default_rng(0)
    for d in ("S2Hand", "LabelHand", "splits"):
        (racine / d).mkdir(parents=True)
    for fichier, puces in PUCES.items():
        (racine / "splits" / f"{fichier}.csv").write_text(
            "".join(f"{p}_S1Hand.tif,{p}_LabelHand.tif\n" for p in puces))
        for p in puces:
            img = rng.integers(0, 3000, (13, H, H)).astype(np.int16)
            lab = (img[7] < 900).astype(np.int16)
            lab[:4, :] = -1
            tifffile.imwrite(racine / "S2Hand" / f"{p}_S2Hand.tif", img)
            tifffile.imwrite(racine / "LabelHand" / f"{p}_LabelHand.tif", lab)
    (racine / ".complet").write_text("essai\n")


def _etat_depot() -> dict:
    """Fichiers que le notebook écrirait s'il visait le dépôt (données et code ; les expériences ``unet_s1f11_*``
    du dépôt peuvent changer pendant le test à cause d'une tâche de calcul : on vérifie seulement qu'aucune
    expérience nommée comme celles du test n'y apparaît)."""
    etat = {}
    for d in ("data/splits", "data/raw/sen1floods11", "src", "tools"):
        racine = DEPOT / d
        if racine.is_dir():
            for f in racine.rglob("*"):
                if "__pycache__" not in f.parts:
                    st = f.stat()
                    etat[str(f.relative_to(DEPOT))] = (st.st_size, st.st_mtime_ns)
    return etat


def _executer(script: Path, racine: Path, drive: Path) -> str:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {
        "SATSEG_NB_ROOT": str(racine), "SATSEG_NB_DRIVE": str(drive), "OMP_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, str(script)], cwd=racine, env=env, capture_output=True, text=True,
                       timeout=1200)
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-6000:]
    return r.stdout


@pytest.mark.lent
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_notebook_l5_en_local(tmp_path):
    pytest.importorskip("tifffile")
    racine, drive = tmp_path / "depot", tmp_path / "drive"
    for d in ("src", "tools"):
        shutil.copytree(DEPOT / d, racine / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    drive.mkdir()
    _jeu_synthetique(racine / "data" / "raw" / "sen1floods11")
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
    for nom in ATTENDUS:
        u = json.loads((racine / "experiments" / nom / "incertitude.json").read_text())
        assert u["jeu"] == "sen1floods11" and (drive / "runs" / "experiments" / nom / "incertitude.json").is_file()
        assert u["variante"] == ("affine" if nom.endswith("_affine") else "fp32")
    r = json.loads((racine / "experiments" / "unet_s1f11_officiel_multi_g0_affine" / "resultats.json").read_text())
    assert r["config"]["depuis"] == "unet_s1f11_officiel_multi_g0" and r["config"]["epochs"] == 1
    assert r["config"]["lr"] == pytest.approx(1e-4) and set(r["splits"]) == {"val", "test", "bolivia"}
    assert f"{len(ATTENDUS)} expériences" in sortie

    # seconde session : une racine qui ne garde que le jeu ; tout revient du « Drive » et est sauté
    for d in ("checkpoints", "experiments"):
        shutil.rmtree(racine / d)
    sortie = _executer(script, racine, drive)
    assert sortie.count("fini, sauté") == len(ATTENDUS) and '"epoch"' not in sortie
    assert _etat_depot() == avant
    assert not any((DEPOT / "experiments" / n).exists() for n in ATTENDUS if "ensemble2" in n or "multi" in n)
