"""Statistiques des jeux candidats de l'axe A, sans télécharger les images.

    .venv/bin/python tools/stats_donnees.py

- Sen1Floods11 (sous-ensemble annoté à la main) : masques LabelHand (446 puces 512x512, -1 pas de donnée, 0 sec,
  1 eau), découpages officiels et catalogue STAC (date, emprise), dans data/raw/sen1floods11/.
- CloudSEN12+ (mode l1c) : table de métadonnées du format TACO (découpage, type de label, part de chaque classe,
  pays, date, taille du patch), dans data/raw/cloudsen12/cloudsen12_l1c_meta.parquet.
- 38-Cloud et 95-Cloud (Landsat 8) : patchs et scènes comptés par dossier, patchs non vides d'après les CSV.
- Groupes indépendants par split (sites de CloudSEN12+, régions de Sen1Floods11), lus dans data/splits/.
- Formats (bandes, type, taille) lus dans l'en-tête d'un fichier de chaque sorte : forme d'un échantillon.
Écrit docs/rapport-donnees/chiffres.json et docs/rapport-donnees/figures/*.pdf (agrégats seulement).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
BRUT = RACINE / "data" / "raw"
OUT = RACINE / "docs" / "rapport-donnees"
FIG = OUT / "figures"
SPLITS = ("train", "val", "test")
# Palette de référence (mode clair) : trois premiers emplacements validés ensemble ; un découpage = une couleur.
COUL = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
GRIS = "#9c9c9c"
TEXTE, TEXTE2, GRILLE = "#191919", "#666666", "#e0e0e0"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": TEXTE2, "axes.labelcolor": TEXTE, "xtick.color": TEXTE2,
    "ytick.color": TEXTE2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRILLE, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def q(s) -> dict:
    s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    if s.empty:
        return {}
    p = np.percentile(s, [0, 25, 50, 75, 100])
    return dict(n=int(len(s)), min=float(p[0]), q1=float(p[1]), mediane=float(p[2]), q3=float(p[3]), max=float(p[4]),
                moyenne=float(s.mean()))


# ---------------------------------------------------------------- Sen1Floods11

def sen1floods11() -> dict:
    d = BRUT / "sen1floods11"
    split = {}
    for nom, s in (("flood_train_data", "train"), ("flood_valid_data", "val"), ("flood_test_data", "test"),
                   ("flood_bolivia_data", "bolivie")):
        for ligne in (d / "splits" / f"{nom}.csv").read_text().split():
            split[ligne.split(",")[1].replace("_LabelHand.tif", "")] = s
    lignes = []
    for f in sorted((d / "LabelHand").glob("*_LabelHand.tif")):
        a = tifffile.imread(f)
        puce = f.name.replace("_LabelHand.tif", "")
        meta = json.loads((d / "catalog" / f"{puce}_label.json").read_text())
        lon, lat = np.array(meta["geometry"]["coordinates"][0]).mean(0)
        n = a.size
        lignes.append(dict(puce=puce, region=puce.rsplit("_", 1)[0], split=split.get(puce, "?"),
                           date=meta["properties"]["datetime"][:10], lon=lon, lat=lat,
                           nodata=float((a == -1).sum() / n), sec=float((a == 0).sum() / n), eau=float((a == 1).sum() / n)))
    df = pd.DataFrame(lignes)
    valide = df["sec"] + df["eau"]
    df["eau_valide"] = df["eau"] / valide.where(valide > 0)
    r = dict(puces=int(len(df)), regions=int(df["region"].nunique()),
             par_split={s: int(v) for s, v in df["split"].value_counts().items()},
             region_split={reg: {s: int(v) for s, v in g["split"].value_counts().items()} for reg, g in df.groupby("region")},
             pixels={s: dict(nodata=float(g["nodata"].mean()), sec=float(g["sec"].mean()), eau=float(g["eau"].mean()),
                             eau_parmi_valides=float(g["eau"].sum() / (g["eau"] + g["sec"]).sum()))
                     for s, g in df.groupby("split")},
             eau_par_region={reg: float(g["eau"].sum() / (g["eau"] + g["sec"]).sum()) for reg, g in df.groupby("region")},
             date_par_region={reg: sorted(g["date"].unique().tolist()) for reg, g in df.groupby("region")},
             puces_sans_eau=int((df["eau"] == 0).sum()), puces_nodata_sup_50=int((df["nodata"] > 0.5).sum()),
             eau_valide=q(df["eau_valide"]), nodata=q(df["nodata"]))
    tot = df[["nodata", "sec", "eau"]].mean()
    r["pixels"]["tous"] = dict(nodata=float(tot["nodata"]), sec=float(tot["sec"]), eau=float(tot["eau"]),
                               eau_parmi_valides=float(df["eau"].sum() / (df["eau"] + df["sec"]).sum()))

    # Figure : puces par région et par découpage (Bolivie = région tenue à l'écart, en gris)
    regs = df.groupby("region").size().sort_values(ascending=False).index.tolist()
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3), gridspec_kw=dict(width_ratios=[1.5, 1]))
    bas = np.zeros(len(regs))
    for s, c in (("train", COUL["train"]), ("val", COUL["val"]), ("test", COUL["test"]), ("bolivie", GRIS)):
        v = np.array([int(((df["region"] == g) & (df["split"] == s)).sum()) for g in regs])
        axs[0].bar(range(len(regs)), v, bottom=bas, color=c, width=0.7, label=s, edgecolor="white", linewidth=0.6)
        bas += v
    axs[0].set_xticks(range(len(regs)), regs, rotation=40, ha="right")
    axs[0].set_ylabel("puces")
    axs[0].legend(fontsize=6.5, ncols=2)
    axs[1].barh(range(len(regs)), [100 * r["eau_par_region"][g] for g in regs], color=COUL["train"], height=0.6)
    axs[1].set_yticks(range(len(regs)), regs)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("eau parmi les pixels valides (%)")
    fig.savefig(FIG / "sen1floods11_regions.pdf")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.0))
    for s, c in (("train", COUL["train"]), ("val", COUL["val"]), ("test", COUL["test"]), ("bolivie", GRIS)):
        v = 100 * df.loc[df["split"] == s, "eau_valide"].dropna()
        axs[0].hist(v, bins=np.arange(0, 101, 5), density=True, histtype="step", lw=1.5, color=c, label=f"{s} (n={len(v)})")
    axs[0].set_xlabel("eau dans la puce (% des pixels valides)")
    axs[0].set_ylabel("densité")
    axs[0].legend(fontsize=6.5)
    axs[1].hist(100 * df["nodata"], bins=np.arange(0, 101, 5), color=COUL["train"], edgecolor="white", linewidth=0.6)
    axs[1].set_xlabel("pixels sans étiquette (-1) dans la puce (%)")
    axs[1].set_ylabel("puces")
    fig.savefig(FIG / "sen1floods11_eau.pdf")
    plt.close(fig)
    return r


# ---------------------------------------------------------------- CloudSEN12+

def cloudsen12() -> dict:
    df = pd.read_parquet(BRUT / "cloudsen12" / "cloudsen12_l1c_meta.parquet")
    df["split"] = df["tortilla:data_split"].replace({"validation": "val"})
    df["taille"] = np.where(df["real_proj_shape"].astype(str) == "509", "509", "2000")
    df["date"] = pd.to_datetime(df["stac:time_start"], unit="s")
    classes = ["clear_percentage", "thick_percentage", "thin_percentage", "cloud_shadow_percentage"]
    noms = {"clear_percentage": "clair", "thick_percentage": "nuage épais", "thin_percentage": "nuage fin",
            "cloud_shadow_percentage": "ombre"}
    lab = df[df["label_type"] != "nolabel"]
    hi = lab[lab["label_type"] == "high"]
    r = dict(patchs=int(len(df)),
             croise={t: {s: int(v) for s, v in g["split"].value_counts().items()} for t, g in df.groupby("label_type")},
             tailles={t: {s: int(v) for s, v in g["label_type"].value_counts().items()} for t, g in df.groupby("taille")},
             pays=int(df["rai:admin0"].nunique()), zones={z: int(v) for z, v in df["equi_zone"].value_counts().items()},
             annees={int(a): int(v) for a, v in df["date"].dt.year.value_counts().sort_index().items()},
             composition={f"{t}/{s}": {noms[c]: float(g[c].mean()) for c in classes}
                          for (t, s), g in lab.groupby(["label_type", "split"])},
             high_sans_nuage=float((hi["clear_percentage"] >= 99).mean()),
             high_couvert=float((hi["clear_percentage"] <= 1).mean()),
             zenith=q(df["s2_mean_solar_zenith_angle"]))
    # Composition moyenne des patchs « high » (tous splits) et sites : un roi_id = un lieu, plusieurs dates
    r["composition_high"] = {noms[c]: float(hi[c].mean()) for c in classes}
    sites = hi.groupby("roi_id")["split"].nunique()
    r["sites_high"] = dict(sites=int(len(sites)), multi_split=int((sites > 1).sum()),
                           patchs_max=int(hi.groupby("roi_id").size().max()))
    r["taille_utile"] = int(df.loc[df["taille"] == "509", "real_proj_shape"].astype(int).iloc[0])
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.1))
    coul = ["#00b894", "#257de0", "#ee7fac", "#6a4ce2"]  # clair, épais, fin, ombre
    for i, s in enumerate(SPLITS):
        g = hi[hi["split"] == s]
        gauche = 0.0
        for c, k in zip(classes, coul):
            v = g[c].mean()
            axs[0].barh(i, v, left=gauche, color=k, height=0.6, edgecolor="white", linewidth=0.6,
                        label=noms[c] if i == 0 else None)
            gauche += v
    axs[0].set_yticks(range(3), [f"{s} (n={int((hi['split'] == s).sum())})" for s in SPLITS])
    axs[0].invert_yaxis()
    axs[0].set_xlabel("part moyenne des pixels (%), labels « high »")
    axs[0].legend(fontsize=6.5, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    for s in SPLITS:
        axs[1].hist(hi.loc[hi["split"] == s, "clear_percentage"], bins=np.arange(0, 101, 5), density=True,
                    histtype="step", lw=1.5, color=COUL[s], label=s)
    axs[1].set_xlabel("ciel clair dans le patch (%)")
    axs[1].set_ylabel("densité")
    axs[1].legend(fontsize=6.5)
    fig.savefig(FIG / "cloudsen12_classes.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    z = df["equi_zone"].value_counts()
    ax.bar(range(len(z)), z.values, color=COUL["train"], width=0.6)
    ax.set_xticks(range(len(z)), z.index)
    ax.set_ylabel("patchs")
    ax.set_xlabel("zone Equi7Grid (continent)")
    fig.savefig(FIG / "cloudsen12_zones.pdf")
    plt.close(fig)
    return r


# ---------------------------------------------------------------- images téléchargées (T14)
#
# Par split du découpage par région (data/splits/<jeu>_region.csv, sinon officiel) : valeurs de chaque bande
# (moyenne, écart type, centiles 1/50/99, part de pixels invalides), pixels de chaque classe, tuiles sans label.
# Les valeurs viennent d'un pixel sur 16 (pas de 4 en ligne et en colonne) ; pour CloudSEN12+ au plus
# MAX_PATCHS_BANDES patchs tirés par split pour les bandes, tous les masques pour les classes. Le résultat est mis en
# cache dans data/cache/ (hors git) tant que les fichiers ne changent pas : le cron ne relit pas tout à chaque passage.

CACHE = RACINE / "data" / "cache"
SPLITS_DIR = RACINE / "data" / "splits"
S2_BANDES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
PAS = 4
MAX_PATCHS_BANDES = 300
CLASSES_CS = {0: "clair", 1: "nuage épais", 2: "nuage fin", 3: "ombre", 99: "sans label"}


def lire_splits(jeu: str) -> tuple[str, dict[str, str]]:
    for schema in ("region", "officiel"):
        f = SPLITS_DIR / f"{jeu}_{schema}.csv"
        if f.is_file():
            d = pd.read_csv(f)
            return schema, dict(zip(d["id"], d["split"]))
    return "", {}


def signature(fichiers: list[Path]) -> str:
    st = [f.stat() for f in fichiers]
    return f"{len(st)}-{sum(s.st_size for s in st)}-{max((s.st_mtime_ns for s in st), default=0)}"


def avec_cache(nom: str, fichiers: list[Path], calcul) -> dict:
    sig = signature(fichiers) + "-" + signature(sorted(SPLITS_DIR.glob("*.csv")) if SPLITS_DIR.is_dir() else [])
    f = CACHE / f"stats_{nom}.json"
    if f.is_file():
        c = json.loads(f.read_text())
        if c.get("signature") == sig:
            return c["stats"]
    r = calcul()
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"signature": sig, "stats": r}, ensure_ascii=False))
    return r


class Bandes:
    """Accumule un échantillon de pixels par (split, bande) puis résume."""

    def __init__(self, noms: list[str]):
        self.noms, self.ech, self.inval, self.total = noms, {}, {}, {}

    def ajouter(self, split: str, a: np.ndarray, invalide: np.ndarray | None = None) -> None:
        a = a[:, ::PAS, ::PAS].astype(np.float64)
        inv = ~np.isfinite(a)
        if invalide is not None:
            inv |= invalide[::PAS, ::PAS][None]
        for i, b in enumerate(self.noms):
            self.ech.setdefault((split, b), []).append(a[i][~inv[i]].astype(np.float32))
            self.inval[(split, b)] = self.inval.get((split, b), 0) + int(inv[i].sum())
            self.total[(split, b)] = self.total.get((split, b), 0) + inv[i].size

    def resume(self) -> dict:
        out: dict = {}
        for (s, b), morceaux in self.ech.items():
            v = np.concatenate(morceaux)
            p = np.percentile(v, [1, 50, 99]) if v.size else [float("nan")] * 3
            out.setdefault(s, {})[b] = dict(moyenne=float(v.mean()) if v.size else None,
                                            ecart_type=float(v.std()) if v.size else None,
                                            p1=float(p[0]), p50=float(p[1]), p99=float(p[2]),
                                            invalides=self.inval[(s, b)] / max(self.total[(s, b)], 1))
        return out


def sen1floods11_images() -> dict | None:
    import rasterio

    d = BRUT / "sen1floods11"
    s1 = sorted((d / "S1Hand").glob("*_S1Hand.tif"))
    s2 = sorted((d / "S2Hand").glob("*_S2Hand.tif"))
    if not s1 or not s2:
        return None
    schema, splits = lire_splits("sen1floods11")

    def calcul() -> dict:
        b1, b2 = Bandes(["VV", "VH"]), Bandes(S2_BANDES)
        classes: dict = {}
        sans_label: dict = {}
        puces: dict = {}
        formats = {}
        for f in s1:
            puce = f.name.replace("_S1Hand.tif", "")
            sp = splits.get(puce, "?")
            puces[sp] = puces.get(sp, 0) + 1
            with rasterio.open(f) as r:
                b1.ajouter(sp, r.read())
                formats["S1"] = [r.count, r.dtypes[0], r.width, r.height]
            g = d / "S2Hand" / f"{puce}_S2Hand.tif"
            if g.is_file():
                with rasterio.open(g) as r:
                    b2.ajouter(sp, r.read())
                    formats["S2"] = [r.count, r.dtypes[0], r.width, r.height]
            lab = d / "LabelHand" / f"{puce}_LabelHand.tif"
            if lab.is_file():
                with rasterio.open(lab) as r:
                    m = r.read(1)
                c = classes.setdefault(sp, {"sans label": 0, "sec": 0, "eau": 0})
                c["sans label"] += int((m == -1).sum())
                c["sec"] += int((m == 0).sum())
                c["eau"] += int((m == 1).sum())
                sans_label[sp] = sans_label.get(sp, 0) + int((m == -1).all())
        return dict(schema=schema, puces_s1=len(s1), puces_s2=len(s2), puces=puces, formats=formats,
                    s1=b1.resume(), s2=b2.resume(), classes_pixels=classes, puces_sans_label=sans_label)

    return avec_cache("sen1floods11", s1 + s2, calcul)


def cloudsen12_images() -> dict | None:
    import rasterio

    d = BRUT / "cloudsen12"
    cibles = sorted(d.glob("*/*/*/target.tif"))
    if not cibles:
        return None
    schema, splits = lire_splits("cloudsen12")

    def calcul() -> dict:
        b = Bandes(S2_BANDES)
        classes: dict = {}
        sans_label: dict = {}
        par_taille: dict = {}
        rng = np.random.default_rng(0)
        par_split: dict = {}
        for c in cibles:
            par_split.setdefault(splits.get(c.parent.name, "?"), []).append(c)
        for sp, liste in sorted(par_split.items()):
            tire = set(rng.choice(len(liste), min(MAX_PATCHS_BANDES, len(liste)), replace=False).tolist())
            for k, c in enumerate(liste):
                taille = c.parent.parent.parent.name
                par_taille.setdefault(taille, {}).setdefault(sp, 0)
                par_taille[taille][sp] += 1
                with rasterio.open(c) as r:
                    m = r.read(1)
                cl = classes.setdefault(sp, {v: 0 for v in CLASSES_CS.values()} | {"autre": 0})
                u, n = np.unique(m, return_counts=True)
                for v, k2 in zip(u.tolist(), n.tolist()):
                    cl[CLASSES_CS.get(v, "autre")] += int(k2)
                sans_label[sp] = sans_label.get(sp, 0) + int((m == 99).all())
                if k in tire and (c.parent / "s2l1c.tif").is_file():
                    with rasterio.open(c.parent / "s2l1c.tif") as r:
                        a = r.read()
                    b.ajouter(sp, a, invalide=(a == 0).all(0))  # remplissage à zéro (509 -> 512) exclu
        return dict(schema=schema, patchs=len(cibles), par_taille=par_taille, s2=b.resume(), classes_pixels=classes,
                    patchs_sans_label=sans_label, max_patchs_bandes=MAX_PATCHS_BANDES)

    return avec_cache("cloudsen12", cibles, calcul)


ORDRE_SPLITS = ("train", "val", "test", "test_region", "bolivia")


def figure_bandes(stats: dict, bandes: list[str], nom: str, unite: str) -> None:
    ordre = [s for s in ORDRE_SPLITS if s in stats]
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    largeur = 0.8 / max(len(ordre), 1)
    for j, s in enumerate(ordre):
        x = np.arange(len(bandes)) + (j - (len(ordre) - 1) / 2) * largeur
        med = np.array([stats[s][b]["p50"] for b in bandes])
        bas = med - np.array([stats[s][b]["p1"] for b in bandes])
        haut = np.array([stats[s][b]["p99"] for b in bandes]) - med
        ax.errorbar(x, med, yerr=[bas, haut], fmt="o", ms=2.5, lw=0.8, color=COUL.get(s, GRIS), label=s)
    ax.set_xticks(range(len(bandes)), bandes)
    ax.set_ylabel(unite)
    ax.legend(fontsize=6.5, ncols=len(ordre), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIG / nom)
    plt.close(fig)


# ---------------------------------------------------------------- formats des fichiers, 38-Cloud et 95-Cloud

def formats() -> dict:
    """Bandes, type et taille d'un fichier de chaque sorte (en-tête seulement) : la forme d'un échantillon."""
    try:
        import rasterio
    except ImportError:
        return {}
    import warnings

    motifs = {"sen_s1": "sen1floods11/S1Hand/*.tif", "sen_s2": "sen1floods11/S2Hand/*.tif",
              "sen_lab": "sen1floods11/LabelHand/*.tif", "cs_s2": "cloudsen12/509/*/*/s2l1c.tif",
              "cs_lab": "cloudsen12/509/*/*/target.tif", "lc_bande": "38-cloud/38-Cloud_training/train_red/*.TIF",
              "lc_gt": "38-cloud/38-Cloud_training/train_gt/*.TIF"}
    out = {}
    for k, m in motifs.items():
        f = next(iter(sorted(BRUT.glob(m))), None)
        if f is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 38-Cloud : patchs sans géoréférence
            with rasterio.open(f) as r:
                out[k] = dict(bandes=r.count, type=r.dtypes[0], largeur=r.width, hauteur=r.height)
    return out


def lignes_csv(f: Path) -> int:
    """Lignes de données d'un CSV à une ligne d'en-tête (0 s'il manque)."""
    return max(len(f.read_text().splitlines()) - 1, 0) if f.is_file() else 0


def nb_fichiers(d: Path) -> int:
    return sum(1 for x in d.iterdir() if x.is_file()) if d.is_dir() else 0


def landsat_cloud() -> dict | None:
    """38-Cloud et complément 95-Cloud (Landsat 8) : patchs et scènes par split, patchs non vides."""
    a, b = BRUT / "38-cloud", BRUT / "95-cloud"
    if not a.is_dir():
        return None
    tr, te = a / "38-Cloud_training", a / "38-Cloud_test"
    r = dict(train_patchs=nb_fichiers(tr / "train_red"), train_scenes=nb_fichiers(tr / "Entire_scene_gts"),
             test_patchs=nb_fichiers(te / "test_red"), test_scenes=nb_fichiers(te / "Entire_scene_gts"),
             test_gt_patchs=nb_fichiers(te / "test_gt"),
             train_non_vides=lignes_csv(a / "training_patches_38-cloud_nonempty.csv"))
    c = b / "95-cloud_training_only_additional_to38-cloud"
    if c.is_dir():
        r |= dict(ajout_patchs=nb_fichiers(c / "train_red_additional_to38cloud"),
                  scenes_train=nb_fichiers(c / "Entire_Scene_gts"),  # 38-Cloud compris
                  total_patchs=lignes_csv(c / "training_patches_95-cloud.csv"),
                  total_non_vides=lignes_csv(c / "training_patches_95-cloud_nonempty.csv"))
    return r


# ---------------------------------------------------------------- tableaux LaTeX (docs/rapport-donnees/genere.tex)

def f(v, d: int = 0) -> str:
    """Nombre au format français pour LaTeX (espace fine des milliers, virgule décimale)."""
    return f"{v:,.{d}f}".replace(",", "\\,").replace(".", "{,}")


def tabular(cols: str, head: str, rows: list[str]) -> list[str]:
    return [f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}", "\\toprule", head + " \\\\", "\\midrule", *rows, "\\bottomrule",
            "\\end{tabular}"]


def inventaire() -> list[tuple[str, int, int]]:
    """Dossiers de data/raw : nombre de fichiers et taille (un jeu arrivé sans analyse dédiée y apparaît)."""
    out = []
    for d in sorted(BRUT.iterdir()) if BRUT.is_dir() else []:
        if d.is_dir():
            fichiers = [x for x in d.rglob("*") if x.is_file()]
            out.append((d.name, len(fichiers), sum(x.stat().st_size for x in fichiers)))
    return out


def write_tex(ch: dict) -> None:
    out = ["% Généré par tools/stats_donnees.py : ne pas modifier à la main.", ""]
    for cle, flag in (("sen1floods11", "senfl"), ("cloudsen12", "cloudsen")):
        out += [f"\\newif\\if{flag}", f"\\{flag}{'true' if cle in ch else 'false'}"]
    if "sen1floods11" in ch:
        s = ch["sen1floods11"]
        p = s["pixels"]
        m = dict(senPuces=f(s["puces"]), senRegions=f(s["regions"]), senSansEau=f(s["puces_sans_eau"]),
                 senNodataSup=f(s["puces_nodata_sup_50"]), senEauTous=f(100 * p["tous"]["eau_parmi_valides"], 1),
                 senNodataTous=f(100 * p["tous"]["nodata"], 1), senEauMed=f(100 * s["eau_valide"]["mediane"], 1),
                 senEauTrain=f(100 * p["train"]["eau_parmi_valides"], 1), senEauTest=f(100 * p["test"]["eau_parmi_valides"], 1),
                 senEauBol=f(100 * p.get("bolivie", {}).get("eau_parmi_valides", 0), 1),
                 senBolivie=f(s["par_split"].get("bolivie", 0)))
        out += ["", *[f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]]
        noms = {"train": "train", "val": "val", "test": "test", "bolivie": "Bolivie"}
        rows = []
        for reg, sp in sorted(s["region_split"].items(), key=lambda kv: -sum(kv[1].values())):
            rows.append(f"{reg} & {s['date_par_region'][reg][0]} & " + " & ".join(str(sp.get(k, 0)) for k in noms) +
                        f" & {f(100 * s['eau_par_region'][reg], 1)} \\\\")
        out += ["\\newcommand{\\tableSenRegions}{%", *tabular("llrrrrr", "Région & Date & Train & Val & Test & Bolivie & Eau (\\%)", rows), "}"]
        rows = [f"{noms.get(k, k)} & {s['par_split'].get(k, 0)} & {f(100 * v['nodata'], 1)} & {f(100 * v['sec'], 1)} & "
                f"{f(100 * v['eau'], 1)} & {f(100 * v['eau_parmi_valides'], 1)} \\\\" for k, v in p.items() if k in noms]
        out += ["\\newcommand{\\tableSenPixels}{%", *tabular("lrrrrr", "Ensemble & Puces & Sans étiquette & Sec & Eau & Eau / valides", rows), "}"]
    if "cloudsen12" in ch:
        c = ch["cloudsen12"]
        cr = c["croise"]
        m = dict(csPatchs=f(c["patchs"]), csPays=f(c["pays"]), csHigh=f(sum(cr.get("high", {}).values())),
                 csHighTest=f(cr.get("high", {}).get("test", 0)), csScribble=f(sum(cr.get("scribble", {}).values())),
                 csNolabel=f(sum(cr.get("nolabel", {}).values())), csGrand=f(c["tailles"].get("2000", {}).get("high", 0)),
                 csSansNuage=f(100 * c["high_sans_nuage"]), csCouvert=f(100 * c["high_couvert"]),
                 csNolabelPart=f(100 * sum(cr.get("nolabel", {}).values()) / c["patchs"]))
        out += ["", *[f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]]
        rows = [f"{t} & " + " & ".join(f(cr[t].get(s, 0)) for s in ("train", "val", "test")) + f" & {f(sum(cr[t].values()))} \\\\"
                for t in ("high", "scribble", "nolabel") if t in cr]
        out += ["\\newcommand{\\tableCsSplits}{%", *tabular("lrrrr", "Label & Train & Val & Test & Total", rows), "}"]
        rows = [f"{k.replace('/', ' / ')} & " + " & ".join(f(v, 1) for v in comp.values()) + " \\\\" for k, comp in c["composition"].items()]
        out += ["\\newcommand{\\tableCsComposition}{%",
                *tabular("lrrrr", "Label / ensemble & Clair & Nuage épais & Nuage fin & Ombre", rows), "}"]
    out += write_tex_images(ch)
    out += write_tex_complements(ch)
    rows = [f"\\texttt{{{n.replace('_', chr(92) + '_')}}} & {f(k)} & {f(t / 1e6, 1)} \\\\" for n, k, t in inventaire()]
    out += ["", "\\newcommand{\\tableInventaire}{%", *tabular("lrr", "Dossier de data/raw & Fichiers & Taille (Mo)", rows), "}"]
    (OUT / "genere.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def esc(s: str) -> str:
    return s.replace("_", "\\_")


def splits_disponibles() -> dict:
    """Effectifs des fichiers data/splits/<jeu>_<schéma>.csv (produits par python -m satseg.data.splits)."""
    out = {}
    for fch in sorted(SPLITS_DIR.glob("*.csv")) if SPLITS_DIR.is_dir() else []:
        d = pd.read_csv(fch)
        out[fch.stem] = {s: int(v) for s, v in d["split"].value_counts().items()}
    return out


def groupes_splits() -> dict:
    """Groupes indépendants par split : sites (ROI) pour CloudSEN12+, régions (événements) pour Sen1Floods11.

    Plusieurs tuiles d'un même site ou d'un même événement ne sont pas des tirages indépendants : ce nombre borne
    la taille utile d'un intervalle de confiance (bootstrap par groupe) et d'un jeu de calibration.
    """
    out = {}
    for fch in sorted(SPLITS_DIR.glob("*.csv")) if SPLITS_DIR.is_dir() else []:
        d = pd.read_csv(fch)
        d["groupe"] = d["id"].str.split("__").str[0] if fch.stem.startswith("cloudsen12") else d["region"]
        taille = d.groupby(["split", "groupe"]).size()
        out[fch.stem] = dict(groupes={s: int(v) for s, v in d.groupby("split")["groupe"].nunique().items()},
                             tuiles_par_groupe_max={s: int(v) for s, v in taille.groupby("split").max().items()},
                             groupes_multi_split=int(d.groupby("groupe")["split"].nunique().gt(1).sum()))
    return out


def table_bandes(st: dict, bandes: list[str], d: int) -> list[str]:
    ordre = [s for s in ORDRE_SPLITS if s in st]
    rows = []
    for b in bandes:
        cell = []
        for s in ordre:
            v = st[s][b]
            cell.append("--" if v["moyenne"] is None else f"{f(v['moyenne'], d)} ({f(v['ecart_type'], d)})")
        inval = max(st[s][b]["invalides"] for s in ordre)
        rows.append(f"{b} & " + " & ".join(cell) + f" & {f(100 * inval, 1)} \\\\")
    return tabular("l" + "r" * (len(ordre) + 1), "Bande & " + " & ".join(esc(s) for s in ordre) + " & Invalides max (\\%)",
                   rows)


def table_classes(cp: dict, n_tuiles: dict, sans_label: dict, classes: list[str]) -> list[str]:
    rows = []
    for s in [s for s in ORDRE_SPLITS if s in cp]:
        tot = sum(cp[s].values()) or 1
        lab = {c: cp[s].get(c, 0) for c in classes}
        presents = [v for v in lab.values() if v > 0]
        ratio = max(presents) / min(presents) if presents else 0
        rows.append(f"{esc(s)} & {f(n_tuiles.get(s, 0))} & " + " & ".join(f(100 * lab[c] / tot, 1) for c in classes) +
                    f" & {f(100 * cp[s].get('sans label', 0) / tot, 1)} & {f(ratio, 1)} & {sans_label.get(s, 0)} \\\\")
    return tabular("l" + "r" * (len(classes) + 4),
                   "Split & Tuiles & " + " & ".join(classes) + " & Sans label & Majo./mino. & Tuiles vides", rows)


def write_tex_images(ch: dict) -> list[str]:
    out = []
    sp = ch.get("splits", {})
    out += ["\\newif\\ifsplits", f"\\splits{'true' if sp else 'false'}"]
    if sp:
        cols = ["train", "val", "test", "bolivia", "test_region"]
        rows = [f"{esc(k.replace('_officiel', ' / officiel').replace('_region', ' / région'))} & " +
                " & ".join(f(v.get(c, 0)) if v.get(c) else "--" for c in cols) + f" & {f(sum(v.values()))} \\\\"
                for k, v in sp.items()]
        out += ["\\newcommand{\\tableSplits}{%", *tabular("lrrrrrr", "Jeu / schéma & Train & Val & Test & Bolivie & "
                                                          "Test région & Total", rows), "}"]
    for cle, flag in (("sen1floods11_images", "senimg"), ("cloudsen12_images", "csimg")):
        out += [f"\\newif\\if{flag}", f"\\{flag}{'true' if ch.get(cle) else 'false'}"]
    s = ch.get("sen1floods11_images")
    if s:
        out += [f"\\newcommand{{\\senImgPuces}}{{{f(s['puces_s1'])}}}", f"\\newcommand{{\\senImgSchema}}{{{s['schema']}}}"]
        out += ["\\newcommand{\\tableSenBandesSun}{%", *table_bandes(s["s1"], ["VV", "VH"], 1), "}"]
        out += ["\\newcommand{\\tableSenBandesSdeux}{%", *table_bandes(s["s2"], S2_BANDES, 0), "}"]
        out += ["\\newcommand{\\tableSenClassesPix}{%",
                *table_classes(s["classes_pixels"], s["puces"], s["puces_sans_label"], ["sec", "eau"]), "}"]
    c = ch.get("cloudsen12_images")
    if c:
        n = {}
        for v in c["par_taille"].values():
            for k, x in v.items():
                n[k] = n.get(k, 0) + x
        out += [f"\\newcommand{{\\csImgPatchs}}{{{f(c['patchs'])}}}", f"\\newcommand{{\\csImgSchema}}{{{c['schema']}}}",
                f"\\newcommand{{\\csImgMax}}{{{f(c['max_patchs_bandes'])}}}"]
        out += ["\\newcommand{\\tableCsBandes}{%", *table_bandes(c["s2"], S2_BANDES, 0), "}"]
        out += ["\\newcommand{\\tableCsClassesPix}{%",
                *table_classes(c["classes_pixels"], n, c["patchs_sans_label"], ["clair", "nuage épais", "nuage fin", "ombre"]),
                "}"]
    return out


def write_tex_complements(ch: dict) -> list[str]:
    """Macros des encadrés du rapport : extrêmes par région, sites, effectifs du découpage, formats, Landsat."""
    m: dict = {}
    s = ch.get("sen1floods11")
    if s:
        eau = s["eau_par_region"]
        bas, haut = min(eau, key=eau.get), max(eau, key=eau.get)
        m |= dict(senEauMinNom=bas, senEauMin=f(100 * eau[bas], 1), senEauMaxNom=haut, senEauMax=f(100 * eau[haut], 1),
                  senRegionsPartagees=f(sum(all(sp.get(k, 0) > 0 for k in ("train", "val", "test"))
                                            for sp in s["region_split"].values())))
    c = ch.get("cloudsen12")
    if c:
        comp = c.get("composition_high", {})
        m |= dict(csClair=f(comp.get("clair", 0)), csEpais=f(comp.get("nuage épais", 0)),
                  csFin=f(comp.get("nuage fin", 0)), csOmbre=f(comp.get("ombre", 0)),
                  csHighPetit=f(c["tailles"].get("509", {}).get("high", 0)))
        if "sites_high" in c:
            m |= dict(csSites=f(c["sites_high"]["sites"]), csSitesMulti=f(c["sites_high"]["multi_split"]),
                      csSitePatchsMax=f(c["sites_high"]["patchs_max"]))
        if c.get("taille_utile"):
            m |= dict(csTailleUtile=f(c["taille_utile"]))
    for jeu, pre in (("sen1floods11_region", "sen"), ("cloudsen12_region", "cs")):
        sp = ch.get("splits", {}).get(jeu)
        if sp:
            tot = sum(sp.values())
            m |= {f"{pre}TrainRegion": f(sp.get("train", 0)), f"{pre}ValRegion": f(sp.get("val", 0)),
                  f"{pre}TestIdRegion": f(sp.get("test", 0)), f"{pre}TestRegion": f(sp.get("test_region", 0)),
                  f"{pre}TestRegionPart": f(100 * sp.get("test_region", 0) / tot)}
    fm = ch.get("formats", {})
    noms = {"sen_s1": "senSun", "sen_s2": "senSdeux", "sen_lab": "senLab", "cs_s2": "csSdeux", "cs_lab": "csLab",
            "lc_bande": "lcBande", "lc_gt": "lcGt"}
    for k, pre in noms.items():
        if k in fm:
            m |= {f"{pre}Bandes": f(fm[k]["bandes"]), f"{pre}Type": fm[k]["type"], f"{pre}Taille": f(fm[k]["largeur"])}
    if "cs_s2" in fm and c and c.get("taille_utile"):
        t, u = fm["cs_s2"]["largeur"], c["taille_utile"]
        m |= dict(csRemplissage=f(100 * (1 - u * u / (t * t)), 1))
    out = ["", "% Macros des encadrés (write_tex_complements)", "\\newif\\iflandsat",
           f"\\landsat{'true' if ch.get('landsat_cloud') else 'false'}"]
    lc = ch.get("landsat_cloud")
    if lc:
        m |= dict(lcTrainPatchs=f(lc["train_patchs"]), lcTrainScenes=f(lc["train_scenes"]),
                  lcTestPatchs=f(lc["test_patchs"]), lcTestScenes=f(lc["test_scenes"]),
                  lcTestGtPatchs=f(lc["test_gt_patchs"]), lcNonVides=f(lc["train_non_vides"]),
                  lcVidesPart=f(100 * (1 - lc["train_non_vides"] / max(lc["train_patchs"], 1))),
                  ncAjoutPatchs=f(lc.get("ajout_patchs", 0)), ncScenesTrain=f(lc.get("scenes_train", 0)),
                  ncTotalPatchs=f(lc.get("total_patchs", 0)), ncNonVides=f(lc.get("total_non_vides", 0)),
                  ncVidesPart=f(100 * (1 - lc.get("total_non_vides", 0) / max(lc.get("total_patchs", 0), 1))))
    return out + [f"\\newcommand{{\\{k}}}{{{esc(str(v))}}}" for k, v in m.items()]


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    ch = {}
    if (BRUT / "sen1floods11" / "LabelHand").is_dir():
        ch["sen1floods11"] = sen1floods11()
    if (BRUT / "cloudsen12" / "cloudsen12_l1c_meta.parquet").is_file():
        ch["cloudsen12"] = cloudsen12()
    ch["splits"] = splits_disponibles()
    ch["groupes_splits"] = groupes_splits()
    ch["formats"] = formats()
    lc = landsat_cloud()
    if lc:
        ch["landsat_cloud"] = lc
    try:  # images (T14) : seulement si rasterio est là et les images téléchargées
        s = sen1floods11_images()
        if s:
            ch["sen1floods11_images"] = s
            figure_bandes(s["s2"], S2_BANDES, "sen1floods11_s2_bandes.pdf", "valeur numérique (×1e-4)")
        c = cloudsen12_images()
        if c:
            ch["cloudsen12_images"] = c
            figure_bandes(c["s2"], S2_BANDES, "cloudsen12_s2_bandes.pdf", "valeur numérique (×1e-4)")
    except ImportError as e:
        print("images ignorées :", e)
    (OUT / "chiffres.json").write_text(json.dumps(ch, indent=1, ensure_ascii=False), encoding="utf-8")
    write_tex(json.loads(json.dumps(ch)))
    print("jeux :", ", ".join(ch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
