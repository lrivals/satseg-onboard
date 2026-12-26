"""Jeux archivés sur Google Drive : get_datasets.sh pack/unpack/download et drive_data.

Aucun accès réseau ni Drive réel : tout passe par tmp_path et les variables DATA_DIR,
ARCHIVE_DIR, PYTHON.
"""

import os
import shutil
import subprocess

import pytest

from satseg import drive_data

SCRIPT = drive_data.GET_DATASETS

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("tar") is None,
                                reason="bash et tar requis")


def _sh(*args, data_dir, archive_dir=None, **env_extra):
    env = dict(os.environ, DATA_DIR=str(data_dir), **env_extra)
    env.pop("DRIVE_REMOTE", None)
    if archive_dir:
        env["ARCHIVE_DIR"] = str(archive_dir)
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True)


def _tar_names(tar):
    return subprocess.run(["tar", "-tf", str(tar)], capture_output=True, text=True).stdout.split()


def _sen1floods11(data):
    """Jeu sen1floods11 avec son marqueur, un dossier lié et des fichiers à laisser dehors."""
    (data / "autre").mkdir(parents=True)
    (data / "autre" / "img.tif").write_bytes(b"tif")
    root = data / "raw" / "sen1floods11"
    (root / "LabelHand").mkdir(parents=True)
    (root / "LabelHand" / "a_LabelHand.tif").write_bytes(b"lbl")
    (root / ".complet").write_text("ok\n")
    (root / "S2Hand").symlink_to("../../autre")
    (root / "dl.zip").write_bytes(b"zip")
    (root / "x.tif.part").write_bytes(b"partial")


def _cloudsen12(data):
    root = data / "raw" / "cloudsen12"
    for taille in ("509", "2000"):
        patch = root / taille / "train" / "p1"
        patch.mkdir(parents=True)
        (patch / "s2l1c.tif").write_bytes(b"img")
    (root / "cloudsen12_l1c_meta.parquet").write_bytes(b"meta")
    (root / "cache_B2-B3-B4-B8").mkdir()
    (root / "cache_B2-B3-B4-B8" / "p1.npy").write_bytes(b"cache")
    (root / ".complet").write_text("ok\n")


def test_pack_unpack_roundtrip(tmp_path):
    src, arch, dst = tmp_path / "src", tmp_path / "arch", tmp_path / "dst"
    _sen1floods11(src)
    assert _sh("pack", "sen1floods11", data_dir=src, archive_dir=arch).returncode == 0
    assert (arch / "sen1floods11.tar").is_file()
    assert not (arch / "sen1floods11.tar.part").exists()
    names = _tar_names(arch / "sen1floods11.tar")
    assert "raw/sen1floods11/.complet" in names
    assert not any(n.endswith((".zip", ".part")) for n in names)

    assert _sh("ready", "sen1floods11", data_dir=dst).returncode == 1
    assert _sh("unpack", str(arch), "sen1floods11", data_dir=dst).returncode == 0
    assert _sh("ready", "sen1floods11", data_dir=dst).returncode == 0
    # Liens suivis à l'archivage : de vrais fichiers, plus de lien vers data/autre.
    img = dst / "raw" / "sen1floods11" / "S2Hand" / "img.tif"
    assert img.is_file() and not img.parent.is_symlink()
    assert not (dst / "autre").exists()


def test_pack_cloudsen12_sans_2000(tmp_path):
    src, arch = tmp_path / "src", tmp_path / "arch"
    _cloudsen12(src)
    assert _sh("pack", "cloudsen12", data_dir=src, archive_dir=arch).returncode == 0
    names = _tar_names(arch / "cloudsen12.tar")
    assert "raw/cloudsen12/509/train/p1/s2l1c.tif" in names
    assert "raw/cloudsen12/cloudsen12_l1c_meta.parquet" in names
    assert "raw/cloudsen12/.complet" in names
    assert not any("/2000" in n or "cache_" in n for n in names)


def test_pack_absent_et_inconnu(tmp_path):
    assert _sh("pack", "sen1floods11", data_dir=tmp_path).returncode != 0
    assert _sh("ready", "nope", data_dir=tmp_path).returncode != 0
    out = _sh("check", data_dir=tmp_path).stdout
    assert "sen1floods11: absent" in out and "cloudsen12: absent" in out


def test_download_appelle_telecharger(tmp_path):
    """Le cas download appelle tools/telecharger.py <jeu> --dest <DATA_DIR>/raw/<jeu>."""
    faux = tmp_path / "faux_python"
    faux.write_text('#!/usr/bin/env bash\n'
                    'echo "$@" > "$(dirname "$0")/appel.txt"\n'
                    'mkdir -p "$4" && touch "$4/.complet"\n')
    faux.chmod(0o755)
    data = tmp_path / "data"
    r = _sh("download", "sen1floods11", data_dir=data, PYTHON=str(faux))
    assert r.returncode == 0, r.stderr
    appel = (tmp_path / "appel.txt").read_text().split()
    assert appel[0].endswith("tools/telecharger.py")
    assert appel[1:] == ["sen1floods11", "--dest", str(data / "raw" / "sen1floods11")]
    # Idempotent : marqueur présent, le script n'est plus appelé.
    (tmp_path / "appel.txt").unlink()
    assert _sh("download", "sen1floods11", data_dir=data, PYTHON=str(faux)).returncode == 0
    assert not (tmp_path / "appel.txt").exists()


def test_prepare_data_voies(tmp_path):
    src, drive, dst = tmp_path / "src", tmp_path / "drive", tmp_path / "dst"
    _sen1floods11(src)
    assert _sh("pack", "sen1floods11", data_dir=src, archive_dir=drive / "data").returncode == 0
    # Drive monté (Colab) : archive extraite, puis le jeu est prêt.
    assert drive_data.prepare_data("sen1floods11", drive_dir=drive, data_dir=dst,
                                   download=False, remote=None) == "drive"
    assert drive_data.prepare_data("sen1floods11", drive_dir=drive, data_dir=dst) == "ready"


def test_prepare_data_rien(tmp_path):
    with pytest.raises(RuntimeError, match="push sen1floods11"):
        drive_data.prepare_data("sen1floods11", drive_dir=None, data_dir=tmp_path,
                                download=False, remote=None)


def test_sync_restore_outputs(tmp_path, monkeypatch):
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    monkeypatch.setattr(drive_data, "ROOT", repo)
    run = repo / "experiments" / "run1"
    run.mkdir(parents=True)
    (run / "checkpoint.pt").write_bytes(b"ck")
    dst = drive_data.sync_outputs("experiments/run1", drive_dir=drive)
    assert dst == drive / "runs" / "experiments" / "run1"
    assert (dst / "checkpoint.pt").read_bytes() == b"ck"

    shutil.rmtree(repo)
    assert drive_data.restore_outputs("experiments/run1", drive_dir=drive)
    assert (run / "checkpoint.pt").read_bytes() == b"ck"
    assert not drive_data.restore_outputs("experiments/absent", drive_dir=drive)


def test_periodic_sync_inactif_hors_colab(tmp_path):
    with drive_data.PeriodicSync("experiments/run1", drive_dir=tmp_path) as s:
        assert not s.active
    assert not (tmp_path / "runs").exists()
