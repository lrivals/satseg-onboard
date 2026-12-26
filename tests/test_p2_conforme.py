"""Protocole P2 (L7) sur de fausses sorties par tuile : contrôle (i), décalage, seuils empruntés, ligne de commande."""

import json

import numpy as np
import pytest

from satseg.incertitude import SCORES, ecrire_sorties
from tools import p2_conforme as P

ALPHA = 0.1


def fausses_sorties(rng, n_groupes, par_groupe, decalage=0.0, nom="G"):
    """Score moyen u ~ U(0, 1) ; tuile mauvaise (F1 = 0,2) avec probabilité u² + décalage, sinon F1 = 0,9."""
    n = n_groupes * par_groupe
    s = {"groupes": np.repeat([f"{nom}{g}" for g in range(n_groupes)], par_groupe)}
    u = rng.random(n)
    for sc in SCORES:
        s[f"moyen_{sc}"] = u
    s["f1"] = np.where(rng.random(n) < np.clip(u ** 2 + decalage, 0, 1), 0.2, 0.9)
    s["f1"][rng.random(n) < 0.1] = np.nan                    # tuiles sans classe d'intérêt : bonnes
    for calib in ("brut", "temp"):
        h = np.zeros((n, 2, 100), np.int64)
        for i, a in enumerate(rng.uniform(1.5, 6, n) - 3 * decalage):
            p = rng.beta(max(a, 0.3), 1.5, 200)
            h[i, 1] = np.bincount(np.clip((p * 100).astype(int), 0, 99), minlength=100)
        s[f"hist_proba_{calib}"] = h
    return s


def jeu(rng, decalage_hd=0.0, groupes_hd=40):
    return {"val": fausses_sorties(rng, 150, 4, nom="V"), "test": fausses_sorties(rng, 150, 4, nom="T"),
            "test_region": fausses_sorties(rng, groupes_hd, 4, decalage_hd, nom="R")}


def test_controle_i_tient_sur_donnees_echangeables():
    r = P.analyser(jeu(np.random.default_rng(0)), "test_region", n_tirages=100)
    for sc in SCORES:
        c = r["controle"][f"{sc}|alpha={ALPHA}|f1<0.5"]
        assert c["ok"] and c["risque_moyen"] > ALPHA - 0.03 and c["part_gardee_moyenne"] > 0.3
    ligne = r["tuile"][f"msp|alpha={ALPHA}|f1<0.5"]
    assert ligne["test"]["risque"] <= ALPHA + 0.03
    assert ligne["garantie_casse_hors_distribution"] is False
    assert r["pixel"][f"brut|alpha={ALPHA}"]["test"]["fnr_moyen"] <= ALPHA + 0.02


def test_garantie_casse_sous_decalage():
    r = P.analyser(jeu(np.random.default_rng(1), decalage_hd=0.35), "test_region", n_tirages=20)
    ligne = r["tuile"][f"msp|alpha={ALPHA}|f1<0.5"]
    assert ligne["test_region"]["risque"] > ALPHA + 0.05
    assert ligne["garantie_casse_hors_distribution"] is True
    assert r["pixel"][f"brut|alpha={ALPHA}"]["garantie_casse_hors_distribution"] is True


def test_un_seul_groupe_hors_distribution_ne_tranche_pas():
    r = P.analyser(jeu(np.random.default_rng(2), groupes_hd=1), "test_region", n_tirages=10)
    ligne = r["tuile"][f"msp|alpha={ALPHA}|f1<0.5"]
    assert np.isnan(ligne["test_region"]["ic_bas"]) and ligne["garantie_casse_hors_distribution"] is None


def test_seuils_empruntes_a_un_autre_modele():
    rng = np.random.default_rng(3)
    fp32 = P.analyser(jeu(rng), "test_region", n_tirages=10)
    autre = P.analyser(jeu(rng, decalage_hd=0.2), "test_region", seuils=fp32["seuils"])
    assert autre["seuils"] == fp32["seuils"] and autre["controle"] == {}


def test_ligne_de_commande(tmp_path):
    rng = np.random.default_rng(4)
    exp = tmp_path / "exp" / "m"
    (exp / "sorties").mkdir(parents=True)
    (exp / "resultats.json").write_text(json.dumps({"config": {"schema": "region"}}))
    for split, s in jeu(rng).items():
        ecrire_sorties(exp / "sorties" / f"{split}.npz", s)
    assert P.main(["--nom", "m", "--experiences", str(tmp_path / "exp"), "--tirages", "10"]) == 0
    r = json.loads((exp / "p2_conforme.json").read_text())
    assert r["hors_distribution"] == "test_region" and r["seuils_depuis"] is None
    exp2 = tmp_path / "exp" / "m2"
    (exp2 / "sorties").mkdir(parents=True)
    (exp2 / "resultats.json").write_text((exp / "resultats.json").read_text())
    for split, s in jeu(rng).items():
        ecrire_sorties(exp2 / "sorties" / f"{split}.npz", s)
    assert P.main(["--nom", "m2", "--experiences", str(tmp_path / "exp"), "--seuils-depuis", "m"]) == 0
    r2 = json.loads((exp2 / "p2_conforme.json").read_text())
    assert r2["seuils"] == r["seuils"] and r2["seuils_depuis"] == "m"


def test_schema_sans_hors_distribution_refuse(tmp_path):
    """CloudSEN12+ en split officiel n'a pas de test hors distribution : P2 refuse au lieu de comparer le test à
    lui-même."""
    exp = tmp_path / "exp" / "m"
    exp.mkdir(parents=True)
    (exp / "resultats.json").write_text(json.dumps({"config": {"schema": "officiel", "jeu": "cloudsen12"}}))
    with pytest.raises(SystemExit, match="hors distribution"):
        P.main(["--nom", "m", "--experiences", str(tmp_path / "exp")])
