"""Critère T32/T33 de P1 (lot L8) : le classement des détecteurs d'erreurs change-t-il sous la quantification ?

    .venv/bin/python tools/p1_critere.py --prefixe unet_cs12 --schema region            # CloudSEN12+, conclusion
    .venv/bin/python tools/p1_critere.py --prefixe unet_s1f11 --schema region --partiel # Sen1Floods11, mise au point

Règle de ``docs/protocoles-experimentaux.md`` (P1), fixée avant la mesure :

- les 7 méthodes (``METHODES_P1``) sont classées par E-AURC au pixel sur le split hors région, en moyenne sur les
  graines ;
- la **référence** est le témoin FP32 affiné (décision du 25/12) ; l'écart au FP32 entraîné de zéro est rapporté
  à côté (``--annexe``) ;
- « le classement change » entre la référence et l'INT4 si (a) au moins 4 paires sur 21 sont inversées (τ de
  Kendall < 0,7) et (b) au moins une paire inversée est **nette** : l'intervalle à 95 % de son écart d'E-AURC
  (bootstrap par site) exclut 0 dans la référence comme dans l'INT4 ;
- seconde question, méthode par méthode : Δdét = hausse relative de l'E-AURC, Δseg = baisse relative de la mIoU ;
  « la détection se dégrade plus vite » si l'intervalle à 95 % de Δdét − Δseg est au-dessus de 0.

Les intervalles viennent d'un bootstrap **sur les groupes** (sites de CloudSEN12+, événements de Sen1Floods11) : les
mêmes tirages servent à toutes les méthodes et variantes, ce qui rend les écarts appariés. Seuls les comptes par tuile
de ``experiments/<nom>/sorties/<split>.npz`` sont lus (``satseg.incertitude``) ; rien n'est recalculé sur les images.

Score de chaque méthode entraînée : par défaut son score propre (vacuité pour la tête évidentielle, information
mutuelle pour le SSN, les têtes multiples et l'ensemble) ; ``--score-entraine msp`` prend la MSP de leur probabilité
moyenne. Ce choix n'est pas fixé par le protocole : il est écrit dans la sortie.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from satseg import metriques as M
from satseg.incertitude import charger_sorties

RACINE = Path(__file__).resolve().parents[1]
# nom de la méthode de P1 -> (méthode d'entraînement, score propre)
METHODES_P1 = {"msp": ("base", "msp"), "entropie": ("base", "entropie"), "msp_temp": ("base", "msp_temp"),
               "evidentielle": ("evidentielle", "vacuite"), "ssn": ("ssn", "info_mutuelle"),
               "multi": ("multi", "info_mutuelle"), "ensemble": ("ensemble", "info_mutuelle")}
SUFFIXES = {"fp32": "", "affine": "_affine", "int8": "_int8", "int4": "_int4"}
PAIRES_MIN = 4  # sur 21 : τ de Kendall < 0,7


@dataclass
class Serie:
    """Une méthode dans une variante : E-AURC et mIoU, moyennes sur les graines, sur l'échantillon et par tirage."""
    noms: list[str]
    eaurc: float
    miou: float
    eaurc_tirages: np.ndarray
    miou_tirages: np.ndarray


def noms_experiences(experiences: Path, prefixe: str, schema: str, methode: str, variante: str,
                     split: str) -> list[str]:
    """Expériences (une par graine, ou l'ensemble) qui ont des sorties pour ``split``, triées par nom."""
    suf = SUFFIXES[variante]
    tete = f"{prefixe}_{schema}"
    noms = []
    for d in sorted(experiences.glob(f"{tete}_*")):
        reste = d.name[len(tete):]
        if suf:
            if not reste.endswith(suf):
                continue
            reste = reste[: -len(suf)]
        elif any(reste.endswith(s) for s in SUFFIXES.values() if s):
            continue
        if methode == "ensemble":
            ok = reste.startswith("_ensemble") and reste.removeprefix("_ensemble").isdigit()
        elif methode == "base":
            ok = reste.startswith("_g") and reste[2:].isdigit()
        else:
            ok = reste.startswith(f"_{methode}_g") and reste[len(methode) + 3:].isdigit()
        if ok and (d / "sorties" / f"{split}.npz").is_file():
            noms.append(d.name)
    return noms


def tirages_groupes(groupes: np.ndarray, n_tirages: int, graine: int) -> tuple[np.ndarray, np.ndarray]:
    """(noms des groupes, poids ``(n_tirages, G)``) : chaque tirage prend G groupes avec remise, comme
    ``satseg.metriques.bootstrap_groupes`` ; le poids d'un groupe est le nombre de fois où il est tiré."""
    noms = np.unique(groupes)
    rng = np.random.default_rng(graine)
    tirages = rng.integers(0, len(noms), (n_tirages, len(noms)))
    poids = np.stack([np.bincount(t, minlength=len(noms)) for t in tirages]).astype(np.float64)
    return noms, poids


def _par_groupe(sorties: dict, ordre: np.ndarray, noms_groupes: np.ndarray, cle: str) -> np.ndarray:
    """Somme par groupe de ``sorties[cle]`` (tuiles réordonnées selon ``ordre``) : ``(G, …)``."""
    v = sorties[cle][ordre]
    groupes = sorties["groupes"][ordre]
    g = np.clip(np.searchsorted(noms_groupes, groupes), 0, len(noms_groupes) - 1)
    if not np.array_equal(noms_groupes[g], groupes):
        raise ValueError("groupes des tuiles différents de ceux de la première expérience")
    out = np.zeros((len(noms_groupes),) + v.shape[1:], np.float64)
    for i, tuile in zip(g, v):  # tuile par tuile, dans l'ordre : mêmes additions, au bit près, que np.add.at
        out[i] += tuile
    return out


def _eaurc(h: np.ndarray) -> float:
    return M.eaurc_depuis_comptes(h[0], h[1])


def _miou_tirages(c: np.ndarray) -> np.ndarray:
    """``satseg.metriques.miou`` de chaque matrice de ``c`` ``(n_tirages, K, K)``, au bit près, sans boucle."""
    vp = np.diagonal(c, axis1=1, axis2=2)
    union = c.sum(1) + c.sum(2) - vp
    presente = union > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(presente, vp / union, 0.0).sum(1) / presente.sum(1)  # aucune classe : 0 / 0 = nan


def serie(experiences: Path, noms: list[str], score: str, split: str, ids_ref: np.ndarray | None,
          noms_groupes: np.ndarray, poids: np.ndarray) -> tuple[Serie, np.ndarray]:
    """Charge les sorties de ``noms`` et calcule la série ; renvoie aussi les ids (triés) pour l'alignement."""
    e_full, m_full, e_t, m_t = [], [], [], []
    for nom in noms:
        s = charger_sorties(experiences / nom / "sorties" / f"{split}.npz",
                            ("ids", "groupes", "confusion", f"score_{score}"))
        ordre = np.argsort(s["ids"])
        ids = s["ids"][ordre]
        if ids_ref is not None and not np.array_equal(ids, ids_ref):
            raise ValueError(f"{nom} : autres tuiles que la première expérience sur {split}")
        ids_ref = ids
        if f"score_{score}" not in s:
            raise KeyError(f"{nom} n'a pas le score {score!r}")
        h = _par_groupe(s, ordre, noms_groupes, f"score_{score}")       # (G, 2, B)
        c = _par_groupe(s, ordre, noms_groupes, "confusion")            # (G, K, K)
        e_full.append(_eaurc(h.sum(0)))
        m_full.append(M.miou(c.sum(0)))
        e_t.append([_eaurc(x) for x in np.tensordot(poids, h, axes=1)])
        m_t.append(_miou_tirages(np.tensordot(poids, c, axes=1)))
    return Serie(noms, float(np.mean(e_full)), float(np.mean(m_full)), np.mean(e_t, axis=0),
                 np.mean(m_t, axis=0)), ids_ref


def intervalle(v: np.ndarray, niveau: float = 0.95) -> tuple[float, float]:
    v = np.asarray(v)[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    a = (1 - niveau) / 2
    bas, haut = np.quantile(v, [a, 1 - a])
    return float(bas), float(haut)


def comparer(ref: dict[str, Serie], cmp: dict[str, Serie], niveau: float = 0.95) -> dict:
    """Règle de P1 entre deux variantes (mêmes méthodes) : paires inversées, nettes, τ, verdict, Δdét − Δseg."""
    meth = [m for m in ref if m in cmp]
    e_ref, e_cmp = np.array([ref[m].eaurc for m in meth]), np.array([cmp[m].eaurc for m in meth])
    paires = []
    for i, j in itertools.combinations(range(len(meth)), 2):
        if np.sign(e_ref[i] - e_ref[j]) * np.sign(e_cmp[i] - e_cmp[j]) < 0:
            ic_ref = intervalle(ref[meth[i]].eaurc_tirages - ref[meth[j]].eaurc_tirages, niveau)
            ic_cmp = intervalle(cmp[meth[i]].eaurc_tirages - cmp[meth[j]].eaurc_tirages, niveau)
            nette = all(b > 0 or h < 0 for b, h in (ic_ref, ic_cmp))
            paires.append(dict(paire=[meth[i], meth[j]], ic_reference=ic_ref, ic_compare=ic_cmp, nette=nette))
    tau = float(kendalltau(e_ref, e_cmp).statistic) if len(meth) > 1 else float("nan")
    complet = set(meth) == set(METHODES_P1)
    change = (len(paires) >= PAIRES_MIN and any(p["nette"] for p in paires)) if complet else None
    vitesse = {}
    for m in meth:
        r, c = ref[m], cmp[m]
        dt = ((c.eaurc_tirages - r.eaurc_tirages) / r.eaurc_tirages
              - (r.miou_tirages - c.miou_tirages) / r.miou_tirages)
        bas, haut = intervalle(dt, niveau)
        d_det, d_seg = (c.eaurc - r.eaurc) / r.eaurc, (r.miou - c.miou) / r.miou
        vitesse[m] = dict(delta_det=d_det, delta_seg=d_seg, ecart=d_det - d_seg, ic=[bas, haut],
                          plus_vite=bool(bas > 0))
    return dict(methodes=meth, classement_reference=[meth[k] for k in np.argsort(e_ref, kind="stable")],
                classement_compare=[meth[k] for k in np.argsort(e_cmp, kind="stable")], tau=tau,
                paires_inversees=paires, n_inversees=len(paires), complet=complet, classement_change=change,
                vitesse=vitesse)


def analyser(experiences: Path, prefixe: str, schema: str, split: str = "test_region", reference: str = "affine",
             comparees: tuple[str, ...] = ("int4", "int8"), annexe: str = "fp32", score_entraine: str = "propre",
             n_tirages: int = 1000, graine: int = 0, partiel: bool = False) -> dict:
    experiences = Path(experiences)
    variantes = tuple(dict.fromkeys((reference, *comparees, annexe)))
    trouves = {(m, v): noms_experiences(experiences, prefixe, schema, entr, v, split)
               for m, (entr, _) in METHODES_P1.items() for v in variantes}
    # mêmes graines dans toutes les variantes d'une méthode : on garde l'intersection et on signale le reste
    graines_ecartees = []
    for m in METHODES_P1:
        if not all(trouves[m, v] for v in variantes):
            continue  # méthode absente d'une variante entière : comptée dans les manquants ci-dessous
        cles = {v: {n.removesuffix(SUFFIXES[v]) for n in trouves[m, v]} for v in variantes}
        communes = set.intersection(*cles.values())
        for v in variantes:
            hors = sorted(n for n in trouves[m, v] if n.removesuffix(SUFFIXES[v]) not in communes)
            graines_ecartees += hors
            trouves[m, v] = [n for n in trouves[m, v] if n not in hors]
    if graines_ecartees and not partiel:
        raise SystemExit(f"graines absentes d'une partie des variantes : {', '.join(graines_ecartees)} ; "
                         "--partiel pour ne garder que les graines communes")
    manquants = sorted(f"{m}/{v}" for (m, v), n in trouves.items() if not n)
    presents = [m for m in METHODES_P1 if all(trouves[m, v] for v in variantes)]
    if manquants and not partiel:
        raise SystemExit(f"sorties manquantes ({len(manquants)}) : {', '.join(manquants)} ; --partiel pour "
                         "analyser les méthodes présentes")
    if not presents:
        raise SystemExit("aucune méthode n'a toutes ses variantes")
    premier = charger_sorties(experiences / trouves[presents[0], reference][0] / "sorties" / f"{split}.npz",
                              ("groupes",))
    noms_groupes, poids = tirages_groupes(premier["groupes"], n_tirages, graine)
    ids = None
    series: dict[str, dict[str, Serie]] = {v: {} for v in variantes}
    for m in presents:
        entr, propre = METHODES_P1[m]
        score = propre if entr == "base" or score_entraine == "propre" else "msp"
        for v in variantes:
            series[v][m], ids = serie(experiences, trouves[m, v], score, split, ids, noms_groupes, poids)
    r = dict(prefixe=prefixe, schema=schema, split=split, reference=reference, annexe=annexe,
             score_entraine=score_entraine, n_tirages=n_tirages, graine=graine, n_groupes=len(noms_groupes),
             n_tuiles=int(len(ids)), manquants=manquants, graines_ecartees=graines_ecartees,
             series={v: {m: dict(experiences=s.noms, eaurc=s.eaurc, miou=s.miou) for m, s in d.items()}
                     for v, d in series.items()},
             comparaisons={})
    for base in dict.fromkeys((reference, annexe)):
        r["comparaisons"] |= {f"{base}->{c}": comparer(series[base], series[c]) for c in comparees if c != base}
    return r


def resume_markdown(r: dict) -> str:
    lignes = [f"# Critère P1 : {r['prefixe']}, {r['schema']}, {r['split']} ({r['n_tuiles']} tuiles, "
              f"{r['n_groupes']} groupes, {r['n_tirages']} tirages)", "",
              f"Référence : {r['reference']} ; annexe : {r['annexe']} ; score des méthodes entraînées : "
              f"{r['score_entraine']}.", ""]
    if r["manquants"]:
        lignes += [f"**Analyse partielle** : manquent {', '.join(r['manquants'])}.", ""]
    if r["graines_ecartees"]:
        lignes += [f"**Graines écartées** (absentes d'une autre variante) : {', '.join(r['graines_ecartees'])}.", ""]
    if r["n_groupes"] < 10:
        lignes += [f"**{r['n_groupes']} groupes seulement** : les intervalles par bootstrap ne valent rien.", ""]
    var = list(r["series"])
    lignes += ["| Méthode | " + " | ".join(f"E-AURC {v}" for v in var) + " | "
               + " | ".join(f"mIoU {v}" for v in var) + " |", "|---" * (1 + 2 * len(var)) + "|"]
    for m in r["series"][var[0]]:
        lignes.append(f"| {m} | " + " | ".join(f"{r['series'][v][m]['eaurc']:.5f}" for v in var) + " | "
                      + " | ".join(f"{100 * r['series'][v][m]['miou']:.1f} %" for v in var) + " |")
    for cle, c in r["comparaisons"].items():
        verdict = {True: "**le classement change**", False: "le classement ne change pas",
                   None: "pas de verdict (méthodes manquantes)"}[c["classement_change"]]
        nettes = sum(p["nette"] for p in c["paires_inversees"])
        a, b = cle.split("->")
        lignes += ["", f"## {a} → {b} : {verdict}", "",
                   f"- τ de Kendall {c['tau']:.3f} ; {c['n_inversees']} paire(s) inversée(s), dont {nettes} nette(s).",
                   f"- Classement {a} : {', '.join(c['classement_reference'])}.",
                   f"- Classement {b} : {', '.join(c['classement_compare'])}."]
        for m, v in c["vitesse"].items():
            lignes.append(f"- {m} : Δdét {100 * v['delta_det']:+.1f} %, Δseg {100 * v['delta_seg']:+.1f} %, "
                          f"écart {100 * v['ecart']:+.1f} % [{100 * v['ic'][0]:+.1f}, {100 * v['ic'][1]:+.1f}]"
                          + (" : la détection se dégrade plus vite" if v["plus_vite"] else ""))
    return "\n".join(lignes) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prefixe", default="unet_cs12", help="unet_cs12 (CloudSEN12+) ou unet_s1f11 (Sen1Floods11)")
    p.add_argument("--schema", default="region")
    p.add_argument("--split", default="test_region")
    p.add_argument("--reference", default="affine", choices=sorted(SUFFIXES))
    p.add_argument("--comparees", nargs="+", default=["int4", "int8"], choices=sorted(SUFFIXES))
    p.add_argument("--annexe", default="fp32", choices=sorted(SUFFIXES))
    p.add_argument("--score-entraine", default="propre", choices=["propre", "msp"])
    p.add_argument("--tirages", type=int, default=1000)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--partiel", action="store_true", help="analyser les méthodes dont toutes les variantes existent")
    p.add_argument("--experiences", type=Path, default=RACINE / "experiments")
    p.add_argument("--sortie", type=Path, default=None, help="défaut : <experiences>/p1_<prefixe>_<schema>.json")
    a = p.parse_args(argv)
    r = analyser(a.experiences, a.prefixe, a.schema, a.split, a.reference, tuple(a.comparees), a.annexe,
                 a.score_entraine, a.tirages, a.graine, a.partiel)
    sortie = a.sortie or a.experiences / f"p1_{a.prefixe}_{a.schema}.json"
    sortie.write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = resume_markdown(r)
    sortie.with_suffix(".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
