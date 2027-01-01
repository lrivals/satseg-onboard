"""Tableaux, figures et chiffres du rapport de recherche, relus dans les fichiers de résultats.

    python3 tableaux.py --donnees DOSSIER    # DOSSIER contient experiments/, checkpoints/, docs/rapport-donnees/

Écrit ``genere/*.tex``. Aucun calcul sur les images : lecture de ``resultats.json`` (entraînement) et de
``incertitude.json`` (mesures), et des valeurs par tuile déjà sauvegardées (``sorties/*.npz``).
Une valeur ou un fichier absent arrête le script.
"""

from __future__ import annotations

import argparse
import ast
import re
import struct
import zipfile
from pathlib import Path
from statistics import median

import commun as C
from commun import macro, nombre, pourcent, tableau, tex

DEPOT = C.ICI.parents[1]
METHODES = {"base": "Base", "evidentielle": "Évidentielle", "ssn": "SSN", "multi": "Sorties multiples"}
PREVUES = {"base": 5, "evidentielle": 3, "ssn": 3, "multi": 3}
PROPRE = {"evidentielle": "vacuite", "ssn": "info_mutuelle", "multi": "info_mutuelle"}
SCORES = {"msp": "MSP", "entropie": "entropie", "msp_temp": "MSP, température", "vacuite": "vacuité",
          "info_mutuelle": "information mutuelle"}
VARIANTES = {"fp32": "FP32", "affine": "témoin affiné", "int8": "INT8", "int4": "INT4"}
HORS = {"region": "test_region", "officiel": "bolivia"}
NOMS_TEST = {("region", "test"): "par région, test", ("region", "test_region"): "par région, hors région",
             ("officiel", "test"): "officiel, test", ("officiel", "bolivia"): "officiel, Bolivie"}
SERRE = r"\footnotesize\setlength{\tabcolsep}{3.5pt}"  # tableaux à nombreuses colonnes
NOM = re.compile(r"unet_s1f11_(region|officiel)(?:_(evidentielle|ssn|multi))?_g(\d+)(?:_(affine|int8|int4))?")


def nom_experience(schema: str, methode: str, graine: int, variante: str) -> str:
    milieu = "" if methode == "base" else f"_{methode}"
    return f"unet_s1f11_{schema}{milieu}_g{graine}" + ("" if variante == "fp32" else f"_{variante}")


def charger(donnees: Path) -> dict[tuple[str, str, int, str], dict]:
    """(schéma, méthode, graine, variante) -> configuration, résultats d'entraînement, mesures."""
    exps = {}
    for d in sorted((donnees / "experiments").glob("unet_s1f11_*")):
        m = NOM.fullmatch(d.name)
        if not m:
            raise ValueError(f"expérience {d.name} non prévue par ce rapport : compléter tableaux.py et le texte")
        schema, methode, graine, variante = m[1], m[2] or "base", int(m[3]), m[4] or "fp32"
        r, i = C.lire_json(d / "resultats.json"), C.lire_json(d / "incertitude.json")
        if i["nom"] != d.name or r["config"]["graine"] != graine:
            raise ValueError(f"{d.name} : le contenu ne correspond pas au nom du dossier")
        exps[schema, methode, graine, variante] = {"nom": d.name, "r": r, "i": i,
                                               "sorties": d / "sorties"}
    if not exps:
        raise FileNotFoundError(f"aucune expérience unet_s1f11_* dans {donnees / 'experiments'}")
    return exps


def fourchette(v: list[float], d: int) -> str:
    """Moyenne, puis (min – max) à partir de deux graines."""
    moyenne = nombre(sum(v) / len(v), d)
    return moyenne if len(v) < 2 else rf"{moyenne} \mbox{{({nombre(min(v), d)} – {nombre(max(v), d)})}}"


def graines(exps: dict, schema: str, methode: str, variante: str = "fp32") -> list[dict]:
    return [e for (s, m, _, v), e in exps.items() if (s, m, v) == (schema, methode, variante)]


# ---------------------------------------------------------------- données

def donnees_jeux(ch: dict) -> None:
    source = "docs/rapport-donnees/chiffres.json (régénéré par tools/stats_donnees.py)"
    noms = {"train": "train", "val": "val", "test": "test", "bolivia": "Bolivie", "test_region": "hors région"}
    lignes = []
    for schema, titre in (("officiel", "Sen1Floods11, officiel"), ("region", "Sen1Floods11, par région")):
        cle = f"sen1floods11_{schema}"
        for s in ("train", "val", "test", HORS[schema]):
            lignes.append([titre if s == "train" else "", noms[s], nombre(ch["splits"][cle][s]),
                           nombre(ch["groupes_splits"][cle]["groupes"][s]), "événements"])
    for s in ("train", "val", "test", "test_region"):
        lignes.append(["CloudSEN12+, par région" if s == "train" else "", noms[s],
                       nombre(ch["cloudsen12_images"]["par_taille"]["509"][s]), "--", "sites"])
    tableau("donnees", "L{4.2cm}lrrl", ["Jeu et découpage", "Partie", "Tuiles", "Groupes", "Unité"], lignes,
            "Tuiles et groupes indépendants de chaque partie. CloudSEN12+ : patchs de 509 pixels seulement ; le nombre "
            "de sites du fichier compte aussi les grands patchs, il n'est donc pas repris ici.", source)
    for s, n in (("train", "csTrain"), ("val", "csVal"), ("test", "csTest"), ("test_region", "csHors")):
        macro(n, nombre(ch["cloudsen12_images"]["par_taille"]["509"][s]))
    macro("csPatchs", nombre(ch["cloudsen12_images"]["patchs"]))
    macro("csSites", nombre(ch["cloudsen12"]["sites_high"]["sites"]))
    for cle, n in (("clair", "csClair"), ("nuage épais", "csEpais"), ("nuage fin", "csFin"), ("ombre", "csOmbre")):
        macro(n, nombre(ch["cloudsen12"]["composition_high"][cle], 1) + r"\,\%")

    sen, lignes = ch["sen1floods11"], []
    for g, parts in sorted(sen["region_split"].items()):
        tenu = g in ("Bolivia", "Paraguay")
        lignes.append([tex(g), sen["date_par_region"][g][0],
                       *(nombre(parts.get(s, 0)) for s in ("train", "val", "test")),
                       nombre(parts.get("bolivie", 0)), pourcent(sen["eau_par_region"][g]),
                       r"\textbf{tenu à l'écart}" if tenu else "train, val, test"])
    tableau("evenements", "llrrrrrL{2.8cm}",
            ["Événement", "Date", "Train", "Val", "Test", "Bolivie", "Eau", "Découpage par région"], lignes,
            "Les onze événements de Sen1Floods11 : tuiles par partie du découpage officiel, part d'eau parmi les "
            "pixels étiquetés, et rôle dans le découpage par région.", source, SERRE)
    macro("senPuces", nombre(sen["puces"]))
    macro("senSansEau", nombre(sen["puces_sans_eau"]))
    macro("senEau", pourcent(sen["pixels"]["tous"]["eau_parmi_valides"]))
    macro("senSansLabel", pourcent(sen["pixels"]["tous"]["nodata"]))
    px = ch["sen1floods11_images"]["classes_pixels"]
    for s, n in (("train", "senEauTrain"), ("test", "senEauTest"), ("test_region", "senEauHors")):
        macro(n, pourcent(px[s]["eau"] / (px[s]["eau"] + px[s]["sec"])))
    hors = sen["region_split"]
    macro("senBolivie", nombre(sum(hors["Bolivia"].values())))
    macro("senParaguay", nombre(sum(hors["Paraguay"].values())))
    macro("lsScenes", nombre(ch["landsat_cloud"]["scenes_train"] + ch["landsat_cloud"]["test_scenes"]))


# ---------------------------------------------------------------- entraînements

def duree(r: dict) -> float:
    return sum(h["duree_s"] for h in r["historique"]) / 3600


def entrainements(exps: dict, donnees: Path) -> None:
    f, q = exps["region", "base", 0, "fp32"]["r"], exps["region", "base", 0, "int4"]["r"]
    cf, cq = f["config"], q["config"]
    lignes = [["Poids de départ", "aléatoires", "ceux du FP32"],
              ["Époques", nombre(cf["epochs"]), nombre(cq["epochs"])],
              ["Learning rate initial", nombre(cf["lr"], 4), nombre(cq["lr"], 4)],
              ["Weight decay", nombre(cf["decroissance"], 4), nombre(cq["decroissance"], 4)],
              ["Taille de lot", *(nombre(c["lot"]) for c in (cf, cq))],
              ["Recadrage (pixels), par tuile et par époque",
               *(f"{c['recadrage']}, {c['recadrages_par_tuile']} fois" for c in (cf, cq))],
              ["Poids de la classe eau dans la perte", *(nombre(c["poids_eau"]) for c in (cf, cq))],
              ["Évaluation sur la val", *(f"toutes les {c['eval_chaque']} époques" for c in (cf, cq))]]
    tableau("reglages", "L{6.6cm}L{4cm}L{4.6cm}", ["Réglage", "FP32", "Affinage (témoin, INT8, INT4)"], lignes,
            "Réglages lus dans la configuration enregistrée avec les résultats (modèle de base, graine 0).",
            f"experiments/{cf['nom']}/resultats.json et {cq['nom']}/resultats.json")
    macro("nbBandes", nombre(len(cf["bandes"])))
    macro("largeurs", ", ".join(map(str, cf["largeurs"])))

    lignes, total = [], 0.0
    for (s, m, g, v), e in sorted(exps.items(), key=lambda x: (x[0][3] != "fp32", x[0])):
        r = e["r"]
        n = len(r["historique"])
        if n != r["config"]["epochs"]:
            raise ValueError(f"{e['nom']} : {n} époques sur {r['config']['epochs']}")
        total += duree(r)
        lignes.append([METHODES[m], "région" if s == "region" else s, VARIANTES[v], str(g), str(n),
                       str(r["epoch_retenue"] + 1), nombre(duree(r), 1), str(r["config"]["threads"]),
                       pourcent(r["meilleure_val_iou_eau"])])
    tableau("entrainements", "lllrrrrrr",
            ["Méthode", "Découpage", "Variante", "Graine", "Époques", "Retenue", "Heures", "Fils", "IoU eau (val)"],
            lignes, "Entraînements terminés et mesurés, tous sur Sen1Floods11. « Retenue » : époque gardée, celle du "
            "meilleur IoU de l'eau sur la val. Heures : somme des durées d'époque ; les fils de calcul diffèrent et "
            "des calculs ont tourné en parallèle, donc ces durées ne comparent pas les méthodes.",
            "experiments/*/resultats.json", SERRE)
    macro("nbRuns", str(len(exps)))
    macro("nbRunsQ", str(sum(v in ("int8", "int4") for *_, v in exps)))
    macro("heuresTotal", nombre(total, 0))

    lignes, faits = [], 0
    for s in ("region", "officiel"):
        for m, prevu in PREVUES.items():
            n = [len(graines(exps, s, m, v)) for v in VARIANTES]
            faits += sum(n)
            lignes.append([METHODES[m], "par région" if s == "region" else s, *(f"{k} / {prevu}" for k in n)])
    tableau("avancement", "llrrrr", ["Méthode", "Découpage", "FP32", "Témoin affiné", "INT8", "INT4"], lignes,
            "Graines mesurées sur graines prévues, Sen1Floods11. L'ensemble de 5 s'ajoute dès que les cinq graines de "
            "base existent. Le protocole P1 demande le découpage par région ; l'officiel sert à se comparer à la "
            "littérature.", "experiments/ et docs/protocoles-experimentaux.md (P1)")
    macro("faitsRegion", str(sum(k[0] == "region" for k in exps)))
    macro("prevusVariante", str(sum(PREVUES.values())))
    macro("prevusJeu", str(4 * sum(PREVUES.values())))
    macro("nbBase", str(len(graines(exps, "region", "base"))))
    macro("nbSSN", str(len(graines(exps, "region", "ssn"))))
    macro("nbMulti", str(len(graines(exps, "region", "multi"))))
    macro("nbEvid", str(len(graines(exps, "region", "evidentielle"))))
    macro("runsCloud", str(len(list((donnees / "experiments").glob("unet_cs12_*")))))
    macro("conformes", str(len(list((donnees / "experiments").glob("*/p2_conforme.json")))))

    lancement = (donnees / "experiments" / "nuit_l5_evidentielle.sh").read_text(encoding="utf-8")
    if "_gradient_montant' || exit 1" not in lancement or "for g in 0 1 2" not in lancement:
        raise ValueError("le script de lancement évidentiel n'exige plus le code corrigé : revoir le texte")
    lignes = []
    for (_, m, g, v), e in exps.items():
        if m == "evidentielle":
            h = [x["val_iou_eau"] for x in e["r"]["historique"] if x.get("val_iou_eau") is not None]
            lignes.append([str(g), VARIANTES[v], pourcent(h[0]), pourcent(h[len(h) // 2]), pourcent(max(h)), "après"])
    tableau("correction", "rlrrrl", ["Graine", "Variante", "1\\textsuperscript{re} évaluation", "Mi-parcours",
                                     "Meilleure", "Correction"], lignes,
            "IoU de l'eau sur la val pendant l'entraînement de la tête évidentielle corrigée. Avant la correction, "
            "cette valeur restait à 0.", "experiments/*evidentielle*/resultats.json, nuit_l5_evidentielle.sh")


# ---------------------------------------------------------------- résultats

def iou_evenement(e: dict, split: str, g: str) -> float:
    return e["r"]["splits"][split]["par_groupe"][g]["iou_eau"]


def reference(exps: dict, protocole: str) -> None:
    biais = re.search(r"valait\s+(0,\d+) au lieu de (0,\d+)", protocole)
    if not biais:
        raise ValueError("biais de l'E-AURC corrigé le 24/12 absent des protocoles")
    macro("biaisAvant", biais[1].replace(",", "{,}"))
    macro("biaisApres", biais[2].replace(",", "{,}"))
    m = re.search(r"référence MNDWI : (\d+),(\d) %", protocole)
    if not m:
        raise ValueError("référence MNDWI absente des protocoles")
    mndwi = float(f"{m[1]}.{m[2]}") / 100
    off = exps["officiel", "base", 0, "fp32"]
    eau = off["i"]["splits"]["test"]["msp"]["iou_par_classe"][1]
    macro("mndwi", pourcent(mndwi))
    macro("eauOfficiel", pourcent(eau))
    macro("gainMndwi", nombre(100 * (eau - mndwi), 1))
    macro("miouOfficiel", pourcent(off["i"]["splits"]["test"]["msp"]["miou"]))
    if eau <= mndwi:
        raise ValueError("le U-Net ne dépasse plus MNDWI : revoir le verdict du texte")
    n_vu = off["r"]["splits"]["test"]["par_groupe"]["Paraguay"]["n_tuiles"]
    n_pas = exps["region", "base", 0, "fp32"]["r"]["splits"]["test_region"]["par_groupe"]["Paraguay"]["n_tuiles"]
    macro("paraguayTuilesVu", str(n_vu))
    lignes = [["officiel", "0", pourcent(off["r"]["meilleure_val_iou_eau"]), pourcent(eau),
               pourcent(iou_evenement(off, "bolivia", "Bolivia")),
               pourcent(iou_evenement(off, "test", "Paraguay")) + r"\,*"]]
    for e in graines(exps, "region", "base"):
        lignes.append(["par région", str(e["r"]["config"]["graine"]), pourcent(e["r"]["meilleure_val_iou_eau"]),
                       pourcent(e["i"]["splits"]["test"]["msp"]["iou_par_classe"][1]),
                       pourcent(iou_evenement(e, "test_region", "Bolivia")),
                       pourcent(iou_evenement(e, "test_region", "Paraguay"))])
    tableau("reference", "lrrrrr", ["Découpage", "Graine", "Val", "Test", "Bolivie", "Paraguay"], lignes,
            f"IoU de l'eau du U-Net de base en FP32. (*) Le modèle officiel a vu le Paraguay : valeur sur les "
            f"{n_vu} tuiles de test de cet événement, contre {n_pas} tuiles pour le découpage par région.",
            "experiments/unet_s1f11_*_g*/resultats.json et incertitude.json")
    reg = exps["region", "base", 0, "fp32"]
    vu, pas = iou_evenement(off, "test", "Paraguay"), iou_evenement(reg, "test_region", "Paraguay")
    macro("paraguayVu", pourcent(vu))
    macro("paraguayPasVu", pourcent(pas))
    macro("paraguayEcart", nombre(100 * (vu - pas), 1))


def temperature(exps: dict) -> None:
    lignes, mieux, n = [], 0, 0
    for s in ("officiel", "region"):
        for e in graines(exps, s, "base"):
            for k in ("test", HORS[s]):
                x = e["i"]["splits"][k]["msp"]
                a, b = x["ece_brut"], x["ece_temp"]
                if k != "test":
                    mieux, n = mieux + (b < a), n + 1
                lignes.append([NOMS_TEST[s, k], str(e["r"]["config"]["graine"]), nombre(e["i"]["temperature"], 2),
                               pourcent(a, 2), pourcent(b, 2), "oui" if b < a else r"\textbf{non}"])
    tableau("temperature", "lrrrrl", ["Découpage et test", "Graine", "$T$", "ECE avant", "ECE après", "Mieux ?"],
            lignes, "Temperature scaling du modèle de base FP32. $T$ est réglée sur la val seule.",
            "experiments/unet_s1f11_*_g*/incertitude.json")
    macro("tempMieux", str(mieux))
    macro("tempTotal", str(n))
    affines = [e["i"]["splits"]["test_region"]["msp"] for (s, m, _, v), e in exps.items()
               if (s, m) == ("region", "base") and v != "fp32"]
    macro("tempAffinesPire", str(sum(x["ece_temp"] > x["ece_brut"] for x in affines)))
    macro("tempAffinesTotal", str(len(affines)))
    for m, nom in (("evidentielle", "Evid"), ("ssn", "SSN")):
        es = graines(exps, "region", m)
        macro("ece" + nom, fourchette([100 * e["i"]["splits"]["test"]["msp"]["ece_brut"] for e in es], 1) + r"\,\%")
        macro("eceTemp" + nom, fourchette([100 * e["i"]["splits"]["test"]["msp"]["ece_temp"] for e in es], 2) + r"\,\%")
        macro("temp" + nom, fourchette([e["i"]["temperature"] for e in es], 2))


def fp32(exps: dict) -> None:
    for split, nom, titre in (("test", "fptest", "test « dans la distribution »"),
                              ("test_region", "fphors", "test hors région (Bolivie et Paraguay)")):
        lignes = []
        for m, prevu in PREVUES.items():
            es = graines(exps, "region", m)
            scores = ("msp", "entropie", "msp_temp") if m == "base" else (PROPRE[m], "msp")
            for j, s in enumerate(scores):
                x = [e["i"]["splits"][split][s] for e in es]
                tete = [METHODES[m], f"{len(es)} / {prevu}", fourchette([100 * v["miou"] for v in x], 1)]
                lignes.append([*(tete if j == 0 else ["", "", ""]), SCORES[s],
                               fourchette([100 * v["ece"] for v in x], 2) if j == 0 or s == "msp_temp" else "",
                               fourchette([v["auroc"] for v in x], 3), fourchette([1000 * v["eaurc"] for v in x], 2)])
        lignes.append(["Ensemble de 5", "0 / 1", "--", "--", "--", "--", "--"])
        tableau(nom, "@{}L{1.8cm}rL{2.3cm}L{1.9cm}L{2.5cm}L{2.7cm}L{2.5cm}@{}",
                ["Méthode", "Graines", "mIoU (\\%)", "Score", "ECE (\\%)", "AUROC", "E-AURC ($\\times$1000)"], lignes,
                f"Méthodes en FP32, découpage par région, {titre}. Moyenne des graines, puis (min – max). Mesures au "
                "pixel. mIoU et AUROC : plus haut est meilleur ; ECE et E-AURC : plus bas est meilleur.",
                "experiments/unet_s1f11_region_*/incertitude.json", SERRE, 27)

    def ea(m: str, s: str, split: str = "test_region") -> list[float]:
        return [1000 * e["i"]["splits"][split][s]["eaurc"] for e in graines(exps, "region", m)]

    base = ea("base", "msp")
    macro("eaBaseHors", fourchette(base, 2))
    macro("eaBaseMin", nombre(min(base), 2))
    macro("eaBaseEcart", nombre(max(base) - min(base), 2))
    test = ea("base", "msp", "test")
    macro("eaBaseTestMin", nombre(min(test), 2))
    macro("eaBaseTestMax", nombre(max(test), 2))
    macro("eaBaseTestEcart", nombre(max(test) - min(test), 2))
    macro("eaEvidTest", fourchette(ea("evidentielle", "msp", "test"), 2))
    if min(ea("evidentielle", "msp", "test")) <= max(test):
        raise ValueError("l'évidentielle ne fait plus moins bien que la base sur le test : revoir le texte")
    macro("eaBaseMax", nombre(max(base), 2))
    macro("eaBaseFacteur", nombre(max(base) / min(base), 1))
    macro("eaEvidHors", fourchette(ea("evidentielle", "vacuite"), 2))
    for m, n in (("ssn", "SSN"), ("multi", "Multi")):
        macro(f"ea{n}Propre", fourchette(ea(m, PROPRE[m]), 2))
        macro(f"ea{n}Msp", fourchette(ea(m, "msp"), 2))
        for split in ("test", "test_region"):
            if any(a <= b for a, b in zip(ea(m, PROPRE[m], split), ea(m, "msp", split), strict=True)):
                raise ValueError(f"{m} : l'information mutuelle ne fait plus moins bien que MSP, revoir le texte")
    for s in ("entropie", "msp_temp"):
        ecart = max(abs(a - b) for k in ("test", "test_region")
                    for a, b in zip(ea("base", "msp", k), ea("base", s, k), strict=True))
        if ecart > 0.02:
            raise ValueError("les scores du modèle de base ne sont plus équivalents au pixel, revoir le texte")
    for e in graines(exps, "region", "ssn"):
        lettre = "AB"[e["r"]["config"]["graine"]]
        macro("ssnMiou" + lettre, pourcent(e["i"]["splits"]["test_region"]["msp"]["miou"]))
        macro("ssnBolivie" + lettre, pourcent(iou_evenement(e, "test_region", "Bolivia")))
        macro("ssnVal" + lettre, pourcent(e["r"]["meilleure_val_iou_eau"]))
    lignes = []
    for m in PREVUES:
        for e in graines(exps, "region", m):
            g = [iou_evenement(e, "test_region", k) for k in ("Bolivia", "Paraguay")]
            lignes.append([METHODES[m], str(e["r"]["config"]["graine"]), *(pourcent(v) for v in g),
                           pourcent(e["i"]["splits"]["test_region"]["msp"]["iou_par_classe"][1])])
    tableau("parevenement", "lrrrr", ["Méthode", "Graine", "Bolivie (15)", "Paraguay (67)", "Les deux (82)"], lignes,
            "IoU de l'eau hors région en FP32, par événement (nombre de tuiles entre parenthèses).",
            "experiments/unet_s1f11_region_*/resultats.json et incertitude.json")
    figure_points(exps)


def figure_points(exps: dict) -> None:
    """Un point par graine : E-AURC hors région de chaque méthode et score, puis des variantes de la graine 0."""
    rangs = [("base", "msp", "fp32")]
    for m, s in PROPRE.items():
        rangs += [(m, s, "fp32"), (m, "msp", "fp32")]
    rangs += [("base", "msp", v) for v in ("affine", "int8", "int4")]
    pas = 0.55
    L = [r"\begin{tikzpicture}[x=0.85cm,y=1cm]"]
    bas = -pas * (len(rangs) - 0.3)
    for x in range(0, 13, 2):
        L.append(rf"\draw[black!15] ({x},0.35) -- ({x},{bas:.2f});")
        L.append(rf"\node[font=\scriptsize,below] at ({x},{bas:.2f}) {{{x}}};")
    for i, (m, s, v) in enumerate(rangs):
        y = -pas * i
        nom = f"{METHODES[m]}, {SCORES[s]}" + ("" if v == "fp32" else f", {VARIANTES[v]} (graine 0)")
        L.append(rf"\node[font=\scriptsize,left] at (-0.15,{y:.2f}) {{{nom}}};")
        couleur = "incertain" if v != "fp32" else ("accent" if s == "msp" else "non")
        for e in graines(exps, "region", m, v):
            val = 1000 * e["i"]["splits"]["test_region"][s]["eaurc"]
            if val > 12.5:
                raise ValueError("E-AURC hors de la figure : élargir l'axe")
            L.append(rf"\fill[{couleur},opacity=0.75] ({val:.3f},{y:.2f}) circle[radius=2.4pt];")
    L += [rf"\node[font=\scriptsize,below] at (6,{bas - 0.35:.2f}) "
          r"{E-AURC hors région ($\times$1000), plus bas est meilleur};", r"\end{tikzpicture}", ""]
    C._ecrire("figpoints", "\n".join(L))


def quantification(exps: dict) -> None:
    lignes, deltas, pires = [], [], 0
    for s in ("region", "officiel"):
        for k in ("test", HORS[s]):
            x = {v: exps[s, "base", 0, v]["i"]["splits"][k]["msp"] for v in VARIANTES}
            for v in VARIANTES:
                lignes.append([NOMS_TEST[s, k] if v == "fp32" else "", VARIANTES[v], pourcent(x[v]["miou"]),
                               pourcent(x[v]["iou_par_classe"][1]),
                               pourcent(x[v]["ece_brut"], 2), pourcent(x[v]["ece_temp"], 2),
                               nombre(x[v]["auroc"], 3), nombre(1000 * x[v]["eaurc"], 2)])
            for a, b in (("affine", "int8"), ("affine", "int4"), ("fp32", "int4")):
                det = x[b]["eaurc"] / x[a]["eaurc"] - 1
                seg = 1 - x[b]["miou"] / x[a]["miou"]
                if (a, b) == ("affine", "int4"):
                    pires += det > seg
                    cle = {"region": "Reg", "officiel": "Off"}[s] + ("Test" if k == "test" else "Hors")
                    macro("det" + cle, signe(det))
                    macro("seg" + cle, signe(seg))
                deltas.append([NOMS_TEST[s, k] if (a, b) == ("affine", "int8") else "",
                               f"{VARIANTES[a]} $\\to$ {VARIANTES[b]}", signe(det), signe(seg),
                               signe(det - seg, "pts")])
    tableau("quantif", "L{3.6cm}lrrrrrr",
            ["Découpage et test", "Variante", "mIoU", "IoU eau", "ECE av.", "ECE ap.", "AUROC", "E-AURC"], lignes,
            "Modèle de base, graine 0, score MSP : FP32, témoin affiné, INT8 et INT4 émulés sur PC. ECE avant et après "
            "température ; E-AURC multipliée par 1000.", "experiments/unet_s1f11_*_g0*/incertitude.json",
            r"\footnotesize")
    tableau("deltas", "L{3.8cm}lrrr",
            ["Découpage et test", "Passage", r"$\Delta$dét", r"$\Delta$seg", r"$\Delta$dét $-$ $\Delta$seg"], deltas,
            r"$\Delta$dét : hausse relative de l'E-AURC ; $\Delta$seg : baisse relative de la mIoU. Positif = "
            "dégradation. Une seule graine, sans intervalle : ce tableau montre la taille des écarts, pas un verdict.",
            "experiments/unet_s1f11_*_g0*/incertitude.json")
    macro("deltaPires", str(pires))

    def miou(s: str, v: str, k: str) -> float:
        return 100 * exps[s, "base", 0, v]["i"]["splits"][k]["msp"]["miou"]

    pertes = [miou(s, "fp32", k) - miou(s, "int4", k) for s in HORS for k in ("test", HORS[s])]
    macro("perteMax", nombre(max(pertes), 1))
    if max(pertes) > 10:
        raise ValueError("l'arrêt technique des 10 points est atteint : revoir le texte")
    for v, n in (("fp32", "Fp"), ("affine", "Temoin"), ("int8", "IntHuit"), ("int4", "IntQuatre")):
        hors = exps["region", "base", 0, v]["i"]["splits"]["test_region"]["msp"]
        macro("miouHors" + n, nombre(miou("region", v, "test_region"), 1) + r"\,\%")
        macro("eaHors" + n, nombre(1000 * hors["eaurc"], 2))
        macro("miouBol" + n, nombre(miou("officiel", v, "bolivia"), 1) + r"\,\%")
    for split, n in (("test", "Test"), ("test_region", "Hors")):
        te, q = (1000 * exps["region", "base", 0, v]["i"]["splits"][split]["msp"]["eaurc"] for v in ("affine", "int4"))
        macro("eaEcartBits" + n, ("+" if q > te else "") + nombre(q - te, 2))
    macro("coutAffinage", nombre(miou("region", "fp32", "test_region") - miou("region", "affine", "test_region"), 1))
    macro("coutBits", nombre(miou("region", "affine", "test_region") - miou("region", "int4", "test_region"), 1))
    macro("coutBitsHuit", nombre(miou("region", "affine", "test_region") - miou("region", "int8", "test_region"), 1))
    macro("coutAffinageBol", nombre(miou("officiel", "fp32", "bolivia") - miou("officiel", "affine", "bolivia"), 1))
    macro("coutBitsBol", nombre(miou("officiel", "affine", "bolivia") - miou("officiel", "int4", "bolivia"), 1))


def signe(x: float, unite: str = r"\%") -> str:
    """+10,6 % : variation relative avec son signe."""
    return ("+" if x >= 0 else "") + nombre(100 * x, 1) + rf"\,{unite}"


def lire_npz(chemin: Path, *noms: str) -> list[list]:
    """Tableaux d'un .npz (numpy) sans numpy : octets, entiers et flottants de 64 bits ; (n, 2, 2) devient 4 n."""
    sortie = []
    with zipfile.ZipFile(chemin) as z:
        for nom in noms:
            if nom + ".npy" not in z.namelist():
                raise KeyError(f"{nom} absent de {chemin}")
            b = z.read(nom + ".npy")
            debut = 10 + struct.unpack("<H", b[8:10])[0]
            tete = ast.literal_eval(b[10:debut].decode("latin1"))
            code, octets = {"<f8": ("d", 8), "<i8": ("q", 8), "|b1": ("?", 1)}[tete["descr"]]
            if b[6] != 1 or tete["fortran_order"]:
                raise ValueError(f"{chemin} : format de {nom} non prévu")
            sortie.append(list(struct.unpack(f"<{(len(b) - debut) // octets}{code}", b[debut:])))
    return sortie


def auroc(score: list[float], positif: list[bool]) -> float:
    oui, non = ([s for s, p in zip(score, positif, strict=True) if p == c] for c in (True, False))
    return sum((a > b) + 0.5 * (a == b) for a in oui for b in non) / (len(oui) * len(non))


def detail_tuiles(e: dict, split: str) -> dict[str, float]:
    """Effectifs, part d'eau et AUROC du taux d'erreur réel, à partir des valeurs par tuile sauvegardées."""
    conf, mauv, f1, err, doute, valides = lire_npz(
        e["sorties"] / f"{split}.npz", "confusion", "mauvaise", "f1", "taux_erreur", "moyen_msp", "n_valides")
    ok = [k for k, n in enumerate(valides) if n]
    eau = {k: (conf[4 * k + 2] + conf[4 * k + 3]) / valides[k] for k in ok}  # lignes de la matrice = vérité
    m = [mauv[k] for k in ok]
    if abs(auroc([doute[k] for k in ok], m) - e["i"]["splits"][split]["msp"]["auroc_tuile"]) > 1e-3:
        raise ValueError(f"{e['nom']}, {split} : l'AUROC à la tuile ne se retrouve pas dans sorties/")
    return {"n": len(ok), "mauvaises": sum(m), "erreur": auroc([err[k] for k in ok], m),
            "eau_mauvaises": median(eau[k] for k in ok if mauv[k]),
            "eau_autres": median(eau[k] for k in ok if not mauv[k] and f1[k] == f1[k])}


def etendue(v: list[float], d: int) -> str:
    return rf"\mbox{{{nombre(min(v), d)} à {nombre(max(v), d)}}}"


def tuiles(exps: dict) -> None:
    lignes, tous, details = [], [], {"test": [], "test_region": []}
    for split, titre in (("test", "test"), ("test_region", "hors région")):
        for m in PREVUES:
            es = graines(exps, "region", m)
            x = [e["i"]["splits"][split]["msp_temp"] for e in es]
            b = [e["i"]["splits"][split]["msp"] for e in es]
            t = [detail_tuiles(e, split) for e in es]
            details[split] += t
            tous += [(split, v["auroc_tuile"]) for v in b]
            lignes.append([titre if m == "base" else "", METHODES[m], str(len(es)),
                           ", ".join(str(v["mauvaises"]) for v in t) + f" sur {t[0]['n']}",
                           fourchette([v["spearman_tuile"] for v in b], 2),
                           fourchette([v["auroc_tuile"] for v in b], 2), fourchette([v["auroc_tuile"] for v in x], 2),
                           fourchette([v["erreur"] for v in t], 2)])
    tableau("tuiles", "@{}lL{1.7cm}rL{2.5cm}L{1.9cm}L{1.9cm}L{1.9cm}L{1.95cm}@{}",
            ["Test", "Méthode", "Graines", "Mauvaises, par graine", "Spearman", "AUROC, MSP", "AUROC, MSP temp.",
             "AUROC, erreur réelle"], lignes,
            "À l'échelle de la tuile, FP32, découpage par région. Spearman : lien entre le score moyen et le taux "
            "d'erreur de la tuile. AUROC : le score moyen sépare-t-il les tuiles mauvaises (F1 de l'eau sous 0,5) des "
            "autres ? 0,5 = hasard ; au-dessus, les tuiles mauvaises ont plus de doute. Dernière colonne : même "
            "calcul avec le vrai taux d'erreur à la place du doute, inconnu en vol, comme point de comparaison. Une "
            "tuile du test, sans pixel étiqueté, est exclue.",
            "experiments/unet_s1f11_region_*/incertitude.json et sorties/*.npz", SERRE, 27)
    for split, n in (("test", "Test"), ("test_region", "Hors")):
        v = [a for s, a in tous if s == split]
        macro("tuileMin" + n, nombre(min(v), 2))
        macro("tuileMax" + n, nombre(max(v), 2))
        d = details[split]
        macro("tuileN" + n, str(d[0]["n"]))
        macro("tuileMauv" + n, etendue([x["mauvaises"] for x in d], 0))
        macro("tuileErr" + n, etendue([x["erreur"] for x in d], 2))
        macro("tuileEauMauv" + n, etendue([100 * x["eau_mauvaises"] for x in d], 1) + r"\,\%")
        macro("tuileEauAutres" + n, etendue([100 * x["eau_autres"] for x in d], 1) + r"\,\%")
    sous = sum(a < 0.5 for s, a in tous if s == "test")
    macro("tuileSousHasard", str(sous))
    macro("tuileModeles", str(len(details["test"])))
    macro("tuilePas", nombre(1 / min(x["mauvaises"] for x in details["test"]), 2))


def couts(exps: dict) -> None:
    base = exps["region", "base", 0, "fp32"]["r"]
    lignes = []
    for m in PREVUES:
        r = graines(exps, "region", m)[0]["r"]
        lignes.append([METHODES[m], nombre(r["parametres"]), nombre(r["mac_par_pixel"]),
                       r"$\times$ " + nombre(r["mac_par_pixel"] / base["mac_par_pixel"], 2)])
    lignes.append(["Ensemble de 5 (calculé)", nombre(5 * base["parametres"]), nombre(5 * base["mac_par_pixel"]),
                   r"$\times$ " + nombre(5, 2)])
    tableau("couts", "lrrr", ["Méthode", "Paramètres", "Opérations par pixel", "Relatif à la base"], lignes,
            "Coût du réseau, compté et non mesuré sur une carte (13 bandes, 2 classes). Les 50 tirages du SSN se font "
            "hors du réseau et s'ajoutent à cette ligne. L'ensemble vaut cinq fois la base par construction.",
            "experiments/unet_s1f11_region_*/resultats.json")
    macro("parametres", nombre(base["parametres"]))
    macro("macs", nombre(base["mac_par_pixel"]))


def ecart_documents(exps: dict) -> None:
    """Le tableau T25 suivi par git date d'avant les dernières graines : combien en compte-t-il ?"""
    noms = {"Base": "base", "Évidentielle": "evidentielle", "SSN": "ssn", "Têtes multiples (3)": "multi"}
    lignes = []
    for t in C.lire_table_md(DEPOT / "docs" / "tableau-t25-region.md", "Test"):
        if t["Méthode"] in noms:
            m = noms[t["Méthode"]]
            lignes.append([METHODES[m], t["Graines"], f"{len(graines(exps, 'region', m))} / {PREVUES[m]}"])
    if len(lignes) != len(noms):
        raise ValueError("docs/tableau-t25-region.md a changé de forme")
    tableau("ecart", "lrr", ["Méthode", "Document T25", "Ce rapport"], lignes,
            "Graines comptées par le tableau T25 du dépôt et par ce rapport.",
            "docs/tableau-t25-region.md, experiments/")


# ---------------------------------------------------------------- exemple des définitions

def exemple() -> None:
    """Dix pixels inventés, pour expliquer les métriques ; chaque valeur affichée est calculée ici."""
    px = [("eau", "eau", 0.99), ("sec", "sec", 0.98), ("sec", "sec", 0.95), ("eau", "eau", 0.92), ("sec", "sec", 0.90),
          ("sec", "eau", 0.85), ("sec", "sec", 0.80), ("eau", "sec", 0.70), ("sec", "sec", 0.65), ("eau", "eau", 0.60)]
    faux = [v != p for v, p, _ in px]
    lignes, risques = [], []
    for k, (v, p, c) in enumerate(px, 1):
        risques.append(sum(faux[:k]) / k)
        lignes.append([str(k), v, p, nombre(c, 2), nombre(1 - c, 2), r"\textcolor{non}{\textbf{faux}}" if faux[k - 1]
                       else "juste", pourcent(k / 10, 0), pourcent(risques[-1], 0)])
    tableau("exemple", "rllrrlrr",
            ["Pixel", "Vérité", "Prédit", "Confiance", "MSP", "", "Couverture", "Risque"], lignes,
            "Exemple inventé de dix pixels, du plus sûr au moins sûr. Couverture : part des pixels gardés si l'on "
            "s'arrête à cette ligne. Risque : part d'erreurs parmi eux.", "exemple calculé par tableaux.py")
    iou = {}
    for c in ("eau", "sec"):
        inter = sum(v == p == c for v, p, _ in px)
        iou[c] = inter / sum(c in (v, p) for v, p, _ in px)
    macro("exEau", nombre(iou["eau"], 2))
    macro("exSec", nombre(iou["sec"], 2))
    macro("exMiou", nombre((iou["eau"] + iou["sec"]) / 2, 2))
    n_err = sum(faux)
    gagnees = sum(px[j][2] > px[i][2] for i in range(10) if faux[i] for j in range(10) if not faux[j])
    macro("exPaires", str(n_err * (10 - n_err)))
    macro("exGagnees", str(gagnees))
    macro("exAuroc", nombre(gagnees / (n_err * (10 - n_err)), 2))
    ideal = [max(0, k - (10 - n_err)) / k for k in range(1, 11)]
    aurc, opt = sum(risques) / 10, sum(ideal) / 10
    macro("exAurc", nombre(aurc, 3))
    macro("exIdeal", nombre(opt, 3))
    macro("exEaurc", nombre(aurc - opt, 3))
    ece = 0.0
    for nom, groupe in (("Haut", [i for i in range(10) if px[i][2] >= 0.75]),
                        ("Bas", [i for i in range(10) if px[i][2] < 0.75])):
        conf, juste = sum(px[i][2] for i in groupe) / len(groupe), sum(not faux[i] for i in groupe) / len(groupe)
        macro("exConf" + nom, nombre(conf, 2))
        macro("exJuste" + nom, nombre(juste, 2))
        macro("exN" + nom, str(len(groupe)))
        ece += len(groupe) / 10 * abs(conf - juste)
    macro("exEce", nombre(ece, 2))

    def trace(v: list[float]) -> str:
        return " -- ".join(f"({(k + 1) / 10:.1f},{r:.4f})" for k, r in enumerate(v))

    retour = " -- ".join(f"({(k + 1) / 10:.1f},{ideal[k]:.4f})" for k in range(9, -1, -1))
    C._ecrire("figrisque", "\n".join([
        r"\begin{tikzpicture}[x=8cm,y=12cm]",
        r"\draw[->,soft] (0,0) -- (1.06,0) "
        r"node[below left,font=\small,yshift=-10pt] {couverture (part des pixels gardés)};",
        r"\draw[->,soft] (0,0) -- (0,0.3) node[above,font=\small] {risque (part d'erreurs)};",
        *(rf"\node[below,font=\scriptsize] at ({x},0) {{{nombre(x, 1)}}};" for x in (0.2, 0.4, 0.6, 0.8, 1.0)),
        *(rf"\draw[black!15] (0,{y}) -- (1,{y}); \node[left,font=\scriptsize] at (0,{y}) {{{nombre(y, 1)}}};"
          for y in (0.1, 0.2)),
        rf"\fill[accent!15] {trace(risques)} -- {retour} -- cycle;",
        rf"\draw[accent,line width=1.1pt] {trace(risques)};", rf"\draw[non,dashed,line width=1.1pt] {trace(ideal)};",
        r"\node[accent,font=\small,above] at (0.72,0.235) {détecteur de l'exemple};",
        r"\node[non,font=\small] at (0.28,0.022) {détecteur parfait};", r"\end{tikzpicture}", ""]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--donnees", type=Path, default=DEPOT, help="dossier des résultats hors git")
    donnees = p.parse_args().donnees.resolve()
    exps = charger(donnees)
    if list((donnees / "experiments").glob("unet_cs12_*")):
        print("ATTENTION : des résultats CloudSEN12+ existent, le texte du rapport dit qu'il n'y en a pas")
    donnees_jeux(C.lire_json(donnees / "docs" / "rapport-donnees" / "chiffres.json"))
    entrainements(exps, donnees)
    reference(exps, (DEPOT / "docs" / "protocoles-experimentaux.md").read_text(encoding="utf-8"))
    temperature(exps)
    fp32(exps)
    quantification(exps)
    tuiles(exps)
    couts(exps)
    ecart_documents(exps)
    exemple()
    C.finir()


if __name__ == "__main__":
    main()
