"""Tableau FP32 T25 (lot L5) : qualité, détection d'erreurs et coût de chaque méthode, sur Sen1Floods11.

    .venv/bin/python tools/tableau_t25.py --schema region            # affiche
    .venv/bin/python tools/tableau_t25.py --schema region --ecrire   # écrit docs/tableau-t25-region.md

Ne calcule rien sur les images : lit ``experiments/<nom>/incertitude.json`` (``satseg.incertitude``) et les coûts de
``satseg.modeles.methodes.tableau_couts``. Une graine sans ``incertitude.json`` manque au tableau, et la colonne
« Graines » le montre. Moyenne sur les graines, et (min – max) à partir de deux graines : trois graines ne donnent pas
un écart type utile.

Deux scores par méthode entraînée : le sien (vacuité, information mutuelle) et la MSP de sa probabilité moyenne, qui
sert de comparaison à score égal avec ``base``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p1_critere import noms_experiences

from satseg.modeles.methodes import tableau_couts

RACINE = Path(__file__).resolve().parents[1]
PREFIXE = "unet_s1f11"
# méthode -> (nom affiché, scores, graines prévues)
LIGNES = {"base": ("Base", ("msp", "entropie", "msp_temp"), 5),
          "evidentielle": ("Évidentielle", ("vacuite", "msp"), 3),
          "ssn": ("SSN", ("info_mutuelle", "msp"), 3),
          "multi": ("Têtes multiples (3)", ("info_mutuelle", "msp"), 3),
          "ensemble": ("Ensemble de 5", ("info_mutuelle", "msp"), 1)}
SCORES = {"msp": "MSP", "entropie": "entropie", "msp_temp": "MSP, température", "vacuite": "vacuité",
          "info_mutuelle": "information mutuelle"}
SPLITS = {"region": (("test", "Test"), ("test_region", "Hors région")),
          "officiel": (("test", "Test"), ("bolivia", "Bolivie"))}


def fr(v: float, decimales: int) -> str:
    return f"{v:.{decimales}f}".replace(".", ",")


def cellule(valeurs: list[float], decimales: int) -> str:
    """Moyenne, puis (min – max) s'il y a au moins deux graines."""
    t = fr(sum(valeurs) / len(valeurs), decimales)
    return t if len(valeurs) < 2 else f"{t} ({fr(min(valeurs), decimales)} – {fr(max(valeurs), decimales)})"


def charger(experiences: Path, schema: str) -> dict[str, dict[str, dict]]:
    """méthode → nom d'expérience → ``splits`` de son ``incertitude.json``."""
    out = {}
    for m in LIGNES:
        noms = noms_experiences(experiences, PREFIXE, schema, m, "fp32", SPLITS[schema][0][0])
        if m == "ensemble":
            noms = [n for n in noms if n.endswith("_ensemble5")]
        lus = {n: experiences / n / "incertitude.json" for n in noms}
        out[m] = {n: json.loads(f.read_text())["splits"] for n, f in lus.items() if f.is_file()}
    return out


def tableau(donnees: dict[str, dict[str, dict]], schema: str) -> str:
    L = []
    for split, titre in SPLITS[schema]:
        L += [f"### {titre}", "", "| Méthode | Graines | Score | mIoU (%) | IoU eau (%) | ECE (%) | AUROC | E-AURC (× 1000) |",
              "|---|---|---|---|---|---|---|---|"]
        for m, (nom, scores, prevues) in LIGNES.items():
            exps = donnees[m]
            if not exps:
                L.append(f"| {nom} | 0 / {prevues} | — | — | — | — | — | — |")
                continue
            for i, s in enumerate(scores):
                r = [e[split][s] for e in exps.values()]
                q = (cellule([100 * x["miou"] for x in r], 1), cellule([100 * x["iou_par_classe"][1] for x in r], 1),
                     cellule([100 * x["ece"] for x in r], 2)) if i == 0 or s == "msp_temp" else ("", "", "")
                L.append(f"| {nom if i == 0 else ''} | {f'{len(r)} / {prevues}' if i == 0 else ''} | {SCORES[s]} | "
                         f"{q[0]} | {q[1]} | {q[2]} | {cellule([x['auroc'] for x in r], 3)} | "
                         f"{cellule([1000 * x['eaurc'] for x in r], 2)} |")
        L.append("")
    L += ["### Coût (13 bandes, 2 classes)", "", "| Méthode | Paramètres | Opérations par pixel | Relatif à la base |",
          "|---|---|---|---|"]
    couts = tableau_couts(13, 2)
    for m, (nom, _, _) in LIGNES.items():
        c = couts["ensemble5" if m == "ensemble" else m]
        hors = c["mac_hors_reseau_par_pixel"]
        L.append(f"| {nom} | {c['parametres']:,} | {c['mac_par_pixel']:,.0f}".replace(",", " ")
                 + (f" + {hors:,.0f} hors réseau".replace(",", " ") if hors else "")
                 + f" | × {fr(c['mac_relatives'], 2)} |")
    return "\n".join(L) + "\n"


def page(donnees: dict[str, dict[str, dict]], schema: str) -> str:
    manque = [LIGNES[m][0] for m, e in donnees.items() if len(e) < LIGNES[m][2]]
    etat = (f"**Tableau partiel** : graines manquantes pour {', '.join(manque)}. Une méthode incomplète ne se classe pas."
            if manque else "Toutes les graines prévues y sont.")
    noms = [n for e in donnees.values() for n in e]
    return (f"# Tableau FP32 (T25), Sen1Floods11, découpage `{schema}`\n\n"
            f"Écrit par `tools/tableau_t25.py --schema {schema} --ecrire`, ne pas modifier à la main.\n\n{etat}\n\n"
            "Moyenne des graines, puis (min – max). E-AURC au pixel : plus bas est meilleur. AUROC : le score signale-t-il les\n"
            "pixels mal classés ? ECE : celle de la probabilité moyenne, avant température sauf sur la ligne « température ».\n"
            + ("Le test hors région n'a que 2 événements : ces chiffres orientent, ils ne concluent pas.\n" if schema == "region" else "")
            + "La conclusion de P1 se prend sur CloudSEN12+, pas ici.\n\n"
            + tableau(donnees, schema) + "\nExpériences lues : " + ", ".join(f"`{n}`" for n in noms) + ".\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--schema", default="region", choices=sorted(SPLITS))
    p.add_argument("--experiences", type=Path, default=RACINE / "experiments")
    p.add_argument("--ecrire", action="store_true", help="écrit docs/tableau-t25-<schéma>.md")
    a = p.parse_args(argv)
    texte = page(charger(a.experiences, a.schema), a.schema)
    if a.ecrire:
        (RACINE / "docs" / f"tableau-t25-{a.schema}.md").write_text(texte)
    print(texte)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
