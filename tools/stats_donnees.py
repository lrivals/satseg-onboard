"""Statistiques des jeux candidats de l'axe A, sans télécharger les images.

    .venv/bin/python tools/stats_donnees.py

- Sen1Floods11 (sous-ensemble annoté à la main) : masques LabelHand (446 puces 512x512, -1 pas de donnée, 0 sec,
  1 eau), découpages officiels et catalogue STAC (date, emprise), dans data/raw/sen1floods11/.
- CloudSEN12+ (mode l1c) : table de métadonnées du format TACO (découpage, type de label, part de chaque classe,
  pays, date, taille du patch), dans data/raw/cloudsen12/cloudsen12_l1c_meta.parquet.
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
    rows = [f"\\texttt{{{n.replace('_', chr(92) + '_')}}} & {f(k)} & {f(t / 1e6, 1)} \\\\" for n, k, t in inventaire()]
    out += ["", "\\newcommand{\\tableInventaire}{%", *tabular("lrr", "Dossier de data/raw & Fichiers & Taille (Mo)", rows), "}"]
    (OUT / "genere.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    ch = {}
    if (BRUT / "sen1floods11" / "LabelHand").is_dir():
        ch["sen1floods11"] = sen1floods11()
    if (BRUT / "cloudsen12" / "cloudsen12_l1c_meta.parquet").is_file():
        ch["cloudsen12"] = cloudsen12()
    (OUT / "chiffres.json").write_text(json.dumps(ch, indent=1, ensure_ascii=False), encoding="utf-8")
    write_tex(json.loads(json.dumps(ch)))
    print("jeux :", ", ".join(ch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
