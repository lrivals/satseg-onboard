"""Jeux de données et sorties de notebooks sur Google Drive (docs/data-drive.md).

Les jeux ne sont pas versionnés. `prepare_data` en place un dans data/ (sur Colab, le disque
local de la session) en essayant, dans l'ordre :

1. le marqueur de `tools/get_datasets.sh` (déjà prêt : utilisé tel quel) ;
2. l'archive `<drive_dir>/data/<jeu>.tar` sur le Drive monté (Colab), envoyée depuis le PC
   par `tools/get_datasets.sh push <jeu>` ;
3. la même archive par rclone (`get_datasets.sh pull <jeu>`) : un PC sans le jeu ;
4. le téléchargement direct (`get_datasets.sh download <jeu>`, tools/telecharger.py).

Les fichiers ne sont jamais lus à travers le montage du Drive (lent pour des milliers de
petits fichiers) : seul le tar y est lu, d'un bloc. Les sorties (checkpoints compris) vont
dans `<drive_dir>/runs/`, sous le même chemin relatif que dans le dépôt.

Aucune dépendance hors bibliothèque standard : ce module est importé par les notebooks.
"""

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GET_DATASETS = ROOT / "tools" / "get_datasets.sh"
PROJECT = "SatSegOnboard"
DRIVE_MOUNT = "/content/drive"
DRIVE_DIR = f"{DRIVE_MOUNT}/MyDrive/{PROJECT}"  # data/*.tar, runs/
DRIVE_REMOTE = f"gdrive:{PROJECT}/data"         # le même dossier data/, vu par rclone
OUTPUTS = "experiments"                          # sorties des notebooks, relatives à ROOT


def in_colab():
    return "google.colab" in sys.modules


def mount_drive():
    """Monte Google Drive sur /content/drive (l'autorisation est demandée dans le notebook)."""
    if not Path(DRIVE_MOUNT, "MyDrive").exists():
        from google.colab import drive
        drive.mount(DRIVE_MOUNT)


def _env(data_dir=None, **extra):
    # PYTHON : tools/telecharger.py tourne avec l'interpréteur du notebook.
    return dict(os.environ, PYTHON=sys.executable,
                **({"DATA_DIR": str(data_dir)} if data_dir else {}), **extra)


def _sh(cmd, data_dir=None, **extra):
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(["bash", *cmd], cwd=ROOT, env=_env(data_dir, **extra)).returncode


def ready(dataset, data_dir=None):
    """Marqueur du jeu présent (`get_datasets.sh ready`) ?"""
    return subprocess.run(["bash", str(GET_DATASETS), "ready", dataset], cwd=ROOT,
                          env=_env(data_dir), capture_output=True).returncode == 0


def prepare_data(dataset, drive_dir=DRIVE_DIR, data_dir=None, download=True,
                 remote=DRIVE_REMOTE):
    """Place `dataset` dans data/ (ou `data_dir`) ; renvoie la voie prise : ready, drive,
    rclone, download. `drive_dir` (Drive monté) ou `remote` (rclone) à None : voie désactivée.

    Lève RuntimeError avec la marche à suivre si aucune voie n'aboutit."""
    if ready(dataset, data_dir):
        print(f"{dataset}: prêt")
        return "ready"
    archives = Path(drive_dir) / "data" if drive_dir else None
    if archives and (archives / f"{dataset}.tar").is_file():
        if _sh([str(GET_DATASETS), "unpack", str(archives), dataset], data_dir) == 0:
            return "drive"
    if remote and shutil.which("rclone"):
        if _sh([str(GET_DATASETS), "pull", dataset], data_dir, DRIVE_REMOTE=remote) == 0:
            return "rclone"
    if download:
        if _sh([str(GET_DATASETS), "download", dataset], data_dir) == 0 and ready(dataset, data_dir):
            return "download"
    raise RuntimeError(
        f"{dataset} introuvable. Sur le PC qui l'a : tools/get_datasets.sh push {dataset} "
        f"(pack, puis rclone vers {remote or DRIVE_REMOTE}) ; ou bien "
        f"tools/get_datasets.sh download {dataset}. Voir docs/data-drive.md.")


def sync_outputs(src=OUTPUTS, drive_dir=DRIVE_DIR):
    """Copie les sorties (checkpoints compris) dans `<drive_dir>/runs/<src>`, pour survivre à
    la fin de la session ; renvoie le dossier de destination."""
    dst = Path(drive_dir) / "runs" / src
    shutil.copytree(ROOT / src, dst, dirs_exist_ok=True)
    print(f"{src} → {dst}")
    return dst


def restore_outputs(src=OUTPUTS, drive_dir=DRIVE_DIR):
    """Inverse de `sync_outputs` en début de session : reprise au dernier checkpoint."""
    saved = Path(drive_dir) / "runs" / src
    if saved.is_dir():
        shutil.copytree(saved, ROOT / src, dirs_exist_ok=True)
        print(f"{saved} → {src}")
    return saved.is_dir()


class PeriodicSync:
    """`with PeriodicSync("experiments/run1"):` copie le dossier sur le Drive toutes les
    `period` s et une dernière fois à la sortie du bloc (même sur erreur ou interruption).
    Rien hors de Colab ou sans Drive monté. Une copie ratée est affichée, jamais levée."""

    def __init__(self, src=OUTPUTS, drive_dir=DRIVE_DIR, period=600):
        self.src, self.drive_dir, self.period = src, drive_dir, period
        self.active = in_colab() and bool(drive_dir) and Path(drive_dir).is_dir()
        self._stop = threading.Event()

    def _copy(self):
        try:
            if (ROOT / self.src).is_dir():
                sync_outputs(self.src, self.drive_dir)
        except Exception as e:  # noqa: BLE001  (copie au mieux)
            print(f"sync {self.src}: {e.__class__.__name__}: {e}")

    def _loop(self):
        while not self._stop.wait(self.period):
            self._copy()

    def __enter__(self):
        if self.active:
            threading.Thread(target=self._loop, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.active:
            self._copy()
        return False
