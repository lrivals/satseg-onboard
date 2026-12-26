"""Téléchargement des jeux bruts dans data/raw/ (licences : docs/donnees.md).

    python tools/telecharger.py sen1floods11            # sous-ensemble annoté à la main, ~1,8 Go
    python tools/telecharger.py cloudsen12 [--tailles 509 2000]   # patchs « high » de CloudSEN12+ L1C

Reprise possible : un fichier déjà présent et complet (taille et somme MD5 quand la source la donne) n'est pas
retéléchargé ; chaque fichier s'écrit en ``.part`` puis est renommé. Au plus 4 connexions en parallèle.
Un fichier ``.complet`` est posé à la racine du jeu quand tout est là (marqueur lu par tools/get_datasets.sh).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
BRUT = RACINE / "data" / "raw"
AGENT = {"User-Agent": "satseg-data-fetch/0.1"}

# ---------------------------------------------------------------- utilitaires


def ouvrir(url: str, debut: int | None = None, fin: int | None = None, essais: int = 5):
    for k in range(essais):
        try:
            h = dict(AGENT)
            if debut is not None:
                h["Range"] = f"bytes={debut}-{fin}"
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)
        except Exception:  # noqa: BLE001 - réseau : on réessaie puis on relance l'erreur
            if k == essais - 1:
                raise
            time.sleep(2 ** k)


def telecharger(url: str, dest: Path, taille: int | None = None, md5_b64: str | None = None) -> str:
    if dest.is_file() and (taille is None or dest.stat().st_size == taille):
        if md5_b64 is None or base64.b64encode(hashlib.md5(dest.read_bytes()).digest()).decode() == md5_b64:
            return "présent"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    m = hashlib.md5()
    with ouvrir(url) as r, part.open("wb") as f:
        while bloc := r.read(1 << 20):
            f.write(bloc)
            m.update(bloc)
    if taille is not None and part.stat().st_size != taille:
        raise OSError(f"{dest.name} : {part.stat().st_size} octets au lieu de {taille}")
    if md5_b64 is not None and base64.b64encode(m.digest()).decode() != md5_b64:
        raise OSError(f"{dest.name} : MD5 différent")
    part.rename(dest)
    return "téléchargé"


def en_parallele(taches, n: int = 4) -> int:
    """taches : liste de (fonction, args). Renvoie le nombre d'échecs."""
    echecs, faits, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(n) as ex:
        futs = {ex.submit(fn, *a): a for fn, a in taches}
        for fu in as_completed(futs):
            faits += 1
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001
                echecs += 1
                print("ÉCHEC", futs[fu][0] if futs[fu] else "", e, file=sys.stderr, flush=True)
            if faits % 100 == 0 or faits == len(futs):
                print(f"{faits}/{len(futs)} ({time.time() - t0:.0f} s, {echecs} échecs)", flush=True)
    return echecs


# ---------------------------------------------------------------- Sen1Floods11

GCS = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
PREFIXE = "v1.1/data/flood_events/HandLabeled/"
DOSSIERS_S1F11 = ("S1Hand", "S2Hand", "LabelHand", "JRCWaterHand", "S1OtsuLabelHand")
SPLITS_S1F11 = "v1.1/splits/flood_handlabeled/"


def lister_gcs(prefixe: str) -> list[dict]:
    items, jeton = [], None
    while True:
        q = {"prefix": prefixe, "fields": "nextPageToken,items(name,size,md5Hash)", "maxResults": 1000}
        if jeton:
            q["pageToken"] = jeton
        with ouvrir(GCS + "?" + urllib.parse.urlencode(q)) as r:
            d = json.load(r)
        items += d.get("items", [])
        jeton = d.get("nextPageToken")
        if not jeton:
            return items


def sen1floods11(dest: Path) -> int:
    taches = []
    for it in lister_gcs(PREFIXE) + lister_gcs(SPLITS_S1F11):
        nom = it["name"]
        if nom.endswith("/"):
            continue
        if nom.startswith(SPLITS_S1F11):
            cible = dest / "splits" / Path(nom).name
        else:
            sous = nom[len(PREFIXE):].split("/")[0]
            if sous not in DOSSIERS_S1F11:
                continue
            cible = dest / sous / Path(nom).name
        url = f"https://storage.googleapis.com/sen1floods11/{urllib.parse.quote(nom)}"
        taches.append((telecharger, (url, cible, int(it["size"]), it.get("md5Hash"))))
    print(f"sen1floods11 : {len(taches)} fichiers", flush=True)
    return en_parallele(taches)


# ---------------------------------------------------------------- CloudSEN12+ (format TACO, Hugging Face)

TACO = "tacofoundation:cloudsen12-l1c"


def cloudsen12(dest: Path, tailles: list[str], label_types: list[str], limite: int | None = None) -> int:
    """Patchs CloudSEN12+ L1C choisis, écrits en GeoTIFF : ``<taille>/<split>/<id>/{s2l1c,target}.tif``.

    Le jeu complet en L1C pèse ~95 Go (5 fichiers .taco sur Hugging Face). On ne lit que les octets des patchs
    voulus : chaque patch est un sous-fichier (offset, longueur) d'un .taco, lui-même un petit conteneur TORTILLA
    de deux GeoTIFF (image S2 L1C 13 bandes, masque annoté).
    """
    import tacoreader

    ds = tacoreader.load(TACO)
    meta_complet = dest / "cloudsen12_l1c_meta.parquet"
    if not meta_complet.is_file():
        # Métadonnées de tous les patchs (sert aux découpages, satseg.data.splits) ; vérifié le 25/12/2026 :
        # redonne les CSV de découpage du PC à l'octet près. Jamais réécrites si elles existent.
        import pandas as pd

        dest.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(ds.drop(columns=[c for c in ds.columns if c.startswith("internal:") or c == "geometry"],
                             errors="ignore")).to_parquet(meta_complet.with_suffix(".part"))
        meta_complet.with_suffix(".part").rename(meta_complet)
    ds = ds[ds["label_type"].isin(label_types) & ds["real_proj_shape"].astype(str).isin(tailles)]
    if limite:
        ds = ds.iloc[:limite]
    print(f"cloudsen12 : {len(ds)} patchs ({', '.join(label_types)} ; tailles {', '.join(tailles)})", flush=True)

    def un_patch(i: int) -> None:
        ligne = ds.iloc[i]
        rep = dest / str(ligne["real_proj_shape"]) / ligne["tortilla:data_split"] / ligne["tortilla:id"]
        if (rep / "target.tif").is_file() and (rep / "s2l1c.tif").is_file():
            return
        sous = ds.read(i)  # métadonnées du TORTILLA du patch (une petite requête)
        rep.mkdir(parents=True, exist_ok=True)
        for _, el in sous.iterrows():
            off, lon, url = analyser_vsisubfile(el["internal:subfile"])
            cible = rep / f"{el['tortilla:id']}.tif"
            part = cible.with_name(cible.name + ".part")
            with ouvrir(url, off, off + lon - 1) as r, part.open("wb") as f:
                while bloc := r.read(1 << 20):
                    f.write(bloc)
            if part.stat().st_size != lon:
                raise OSError(f"{cible} : {part.stat().st_size} octets au lieu de {lon}")
            part.rename(cible)

    echecs = en_parallele([(un_patch, (i,)) for i in range(len(ds))])
    meta = dest / "cloudsen12_l1c_meta_telecharges.csv"
    ds.drop(columns=[c for c in ds.columns if c.startswith("internal:") or c == "geometry"], errors="ignore").to_csv(
        meta, index=False)
    return echecs


def analyser_vsisubfile(s: str) -> tuple[int, int, str]:
    """``/vsisubfile/<offset>_<longueur>,/vsicurl/<url>`` -> (offset, longueur, url)."""
    tete, chemin = s.split(",", 1)
    off, lon = tete.removeprefix("/vsisubfile/").split("_")
    return int(off), int(lon), chemin.removeprefix("/vsicurl/")


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("jeu", choices=["sen1floods11", "cloudsen12"])
    p.add_argument("--dest", type=Path, help="dossier cible (défaut : data/raw/<jeu>)")
    p.add_argument("--tailles", nargs="+", default=["509"], help="CloudSEN12+ : 509 et/ou 2000")
    p.add_argument("--labels", nargs="+", default=["high"], help="CloudSEN12+ : high, scribble, nolabel")
    p.add_argument("--limite", type=int, help="CloudSEN12+ : n premiers patchs seulement (essai)")
    a = p.parse_args(argv)
    dest = a.dest or BRUT / a.jeu
    if a.jeu == "sen1floods11":
        echecs = sen1floods11(dest)
    else:
        echecs = cloudsen12(dest, a.tailles, a.labels, a.limite)
    if echecs:
        print(f"{echecs} échecs : relancer la même commande (reprise)", file=sys.stderr)
        return 1
    if a.limite:
        return 0
    (dest / ".complet").write_text(time.strftime("%Y-%m-%d %H:%M\n"))
    print("complet :", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
