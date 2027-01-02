"""Critère P1 (L8) sur de fausses sorties par tuile, à qualité de détection connue pour chaque méthode."""

import json

import numpy as np
import pytest

from satseg import metriques as M
from satseg.incertitude import ecrire_sorties
from tools import p1_critere as P

METH = list(P.METHODES_P1)
B = M.N_CASES_SCORE


def sorties(qualites: dict[str, float], rng, n_groupes=40, par_groupe=3, bruit=0.0, taux_erreur=0.05):
    """Une expérience : pour chaque score, la part ``q`` des erreurs tombe dans la case la plus incertaine (le
    reste est uniforme) ; plus ``q`` est grand, plus l'E-AURC est petite. ``bruit`` : écart de ``q`` par groupe."""
    n = n_groupes * par_groupe
    s = {"ids": np.array([f"t{i:04d}" for i in range(n)]),
         "groupes": np.repeat([f"S{g:03d}" for g in range(n_groupes)], par_groupe)}
    px, e = 10_000, int(10_000 * taux_erreur)
    s["confusion"] = np.tile(np.array([[px * 0.7, e / 2], [e / 2, px * 0.3 - e]]), (n, 1, 1))
    jitter = rng.normal(0, bruit, n_groupes) if bruit else np.zeros(n_groupes)
    for score, q in qualites.items():
        h = np.zeros((n, 2, B))
        h[:, 0, : B // 2] = (px - e) / (B // 2)
        for i in range(n):
            qi = float(np.clip(q + jitter[i // par_groupe], 0, 1))
            h[i, 1, :] = (1 - qi) * e / B
            h[i, 1, -1] += qi * e
        s[f"score_{score}"] = h
    return s


def ecrire(dossier, qualites_par_variante: dict[str, dict[str, float]], rng, **kw):
    """Les 7 méthodes, 3 graines (ensemble : une expérience), pour chaque variante ; ``qualites[m]`` par méthode."""
    for v, q in qualites_par_variante.items():
        suf = P.SUFFIXES[v]
        for g in range(3):
            base = {"msp": q["msp"], "entropie": q["entropie"], "msp_temp": q["msp_temp"]}
            ecrire_sorties(dossier / f"m_region_g{g}{suf}" / "sorties" / "test_region.npz", sorties(base, rng, **kw))
            for m, sc in (("evidentielle", "vacuite"), ("ssn", "info_mutuelle"), ("multi", "info_mutuelle")):
                ecrire_sorties(dossier / f"m_region_{m}_g{g}{suf}" / "sorties" / "test_region.npz",
                               sorties({sc: q[m], "msp": q[m]}, rng, **kw))
        ecrire_sorties(dossier / f"m_region_ensemble5{suf}" / "sorties" / "test_region.npz",
                       sorties({"info_mutuelle": q["ensemble"], "msp": q["ensemble"]}, rng, **kw))


QUAL = dict(zip(METH, np.linspace(0.2, 0.8, 7)))


def test_noms_des_experiences(tmp_path):
    ecrire(tmp_path, {"fp32": QUAL, "int4": QUAL}, np.random.default_rng(0), n_groupes=3)
    assert P.noms_experiences(tmp_path, "m", "region", "base", "fp32", "test_region") == \
        ["m_region_g0", "m_region_g1", "m_region_g2"]
    assert P.noms_experiences(tmp_path, "m", "region", "ssn", "int4", "test_region") == \
        ["m_region_ssn_g0_int4", "m_region_ssn_g1_int4", "m_region_ssn_g2_int4"]
    assert P.noms_experiences(tmp_path, "m", "region", "ensemble", "fp32", "test_region") == ["m_region_ensemble5"]
    assert P.noms_experiences(tmp_path, "m", "region", "base", "affine", "test_region") == []


def test_meme_classement_ne_change_pas(tmp_path):
    ecrire(tmp_path, {v: QUAL for v in ("fp32", "affine", "int8", "int4")}, np.random.default_rng(1))
    r = P.analyser(tmp_path, "m", "region", n_tirages=100)
    c = r["comparaisons"]["affine->int4"]
    assert c["complet"] and c["n_inversees"] == 0 and c["classement_change"] is False
    assert c["tau"] == pytest.approx(1.0) and c["classement_reference"] == METH[::-1]
    assert not any(v["plus_vite"] for v in c["vitesse"].values())


def test_classement_inverse_et_net_change(tmp_path):
    inverse = dict(zip(METH, np.linspace(0.8, 0.2, 7)))
    ecrire(tmp_path, {"fp32": QUAL, "affine": QUAL, "int8": QUAL, "int4": inverse}, np.random.default_rng(2),
           bruit=0.02)
    c = P.analyser(tmp_path, "m", "region", n_tirages=200)["comparaisons"]["affine->int4"]
    assert c["n_inversees"] == 21 and c["tau"] == pytest.approx(-1.0)
    assert all(p["nette"] for p in c["paires_inversees"]) and c["classement_change"] is True


def _series(points, largeur, rng):
    """Séries à E-AURC ``points`` ; tirages autour de chaque point, de demi-largeur ``largeur``, indépendants."""
    return {m: P.Serie([m], e, 0.8, e + rng.uniform(-largeur, largeur, 500), np.full(500, 0.8))
            for m, e in zip(METH, points)}


def test_inversions_dans_le_bruit_ne_suffisent_pas():
    """Classement retourné entre méthodes presque égales, aux intervalles larges : aucune inversion n'est nette."""
    rng = np.random.default_rng(3)
    points = [1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06]
    ref, cmp = _series(points, 0.5, rng), _series(points[::-1], 0.5, rng)
    c = P.comparer(ref, cmp)
    assert c["n_inversees"] >= P.PAIRES_MIN and not any(p["nette"] for p in c["paires_inversees"])
    assert c["classement_change"] is False
    # mêmes points, intervalles étroits : les inversions deviennent nettes et le classement change
    etroit = P.comparer(_series([s.eaurc for s in ref.values()], 0.001, rng),
                        _series([s.eaurc for s in cmp.values()], 0.001, rng))
    assert etroit["n_inversees"] == c["n_inversees"] and etroit["classement_change"] is True


def test_detection_qui_se_degrade_plus_vite(tmp_path):
    degrade = dict(QUAL, ssn=QUAL["ssn"] / 3)        # la détection du SSN s'effondre, la mIoU ne bouge pas
    ecrire(tmp_path, {"fp32": QUAL, "affine": QUAL, "int8": QUAL, "int4": degrade}, np.random.default_rng(4),
           bruit=0.02)
    v = P.analyser(tmp_path, "m", "region", n_tirages=200)["comparaisons"]["affine->int4"]["vitesse"]
    assert v["ssn"]["plus_vite"] and v["ssn"]["delta_det"] > 0.1 and v["ssn"]["delta_seg"] == pytest.approx(0)
    assert not v["msp"]["plus_vite"]


def test_partiel_et_ligne_de_commande(tmp_path):
    ecrire(tmp_path, {v: QUAL for v in ("fp32", "affine", "int8", "int4")}, np.random.default_rng(5), n_groupes=5)
    for d in tmp_path.glob("m_region_multi_g*_int4"):
        (d / "sorties" / "test_region.npz").unlink()
    with pytest.raises(SystemExit, match="multi/int4"):
        P.analyser(tmp_path, "m", "region", n_tirages=20)
    assert P.main(["--prefixe", "m", "--experiences", str(tmp_path), "--tirages", "20", "--partiel"]) == 0
    r = json.loads((tmp_path / "p1_m_region.json").read_text())
    assert r["manquants"] == ["multi/int4"] and "multi" not in r["series"]["affine"]
    assert r["comparaisons"]["affine->int4"]["classement_change"] is None
    assert set(r["comparaisons"]) == {"affine->int4", "affine->int8", "fp32->int4", "fp32->int8"}
    assert "Analyse partielle" in (tmp_path / "p1_m_region.md").read_text()


def test_seuil_de_quatre_paires_et_nettete_des_deux_cotes():
    rng = np.random.default_rng(6)
    points = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    ref = _series(points, 0.01, rng)
    trois = _series([2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 7.0], 0.01, rng)      # 3 paires inversées, nettes
    assert P.comparer(ref, trois)["n_inversees"] == 3 and P.comparer(ref, trois)["classement_change"] is False
    quatre = _series([2.0, 1.0, 4.0, 3.0, 6.0, 7.0, 5.0], 0.01, rng)     # 4 paires inversées
    c = P.comparer(ref, quatre)
    assert c["n_inversees"] == 4 and c["tau"] < 0.7 and c["classement_change"] is True
    # les paires ne sont nettes que dans la référence : pas de changement
    flou = _series([2.0, 1.0, 4.0, 3.0, 6.0, 7.0, 5.0], 5.0, rng)
    c = P.comparer(ref, flou)
    assert c["n_inversees"] == 4 and not any(p["nette"] for p in c["paires_inversees"])
    assert c["classement_change"] is False


def test_graines_inegales_entre_variantes(tmp_path):
    ecrire(tmp_path, {v: QUAL for v in ("fp32", "affine", "int8", "int4")}, np.random.default_rng(7), n_groupes=5)
    (tmp_path / "m_region_ssn_g2_int4" / "sorties" / "test_region.npz").unlink()
    with pytest.raises(SystemExit, match="m_region_ssn_g2"):
        P.analyser(tmp_path, "m", "region", n_tirages=20)
    r = P.analyser(tmp_path, "m", "region", n_tirages=20, partiel=True)
    assert r["series"]["int4"]["ssn"]["experiences"] == ["m_region_ssn_g0_int4", "m_region_ssn_g1_int4"]
    assert r["series"]["affine"]["ssn"]["experiences"] == ["m_region_ssn_g0_affine", "m_region_ssn_g1_affine"]
    assert "m_region_ssn_g2_affine" in r["graines_ecartees"] and r["manquants"] == []


def test_score_msp_des_methodes_entrainees(tmp_path):
    ecrire(tmp_path, {v: QUAL for v in ("fp32", "affine", "int8", "int4")}, np.random.default_rng(8), n_groupes=5)
    r = P.analyser(tmp_path, "m", "region", n_tirages=20, score_entraine="msp")
    assert r["score_entraine"] == "msp" and r["comparaisons"]["affine->int4"]["complet"]


def test_raccourcis_de_calcul_au_bit_pres():
    """Sommes par groupe et mIoU par tirage : exactement les valeurs des formules directes, comptes non entiers."""
    rng = np.random.default_rng(9)
    c = 10.0 ** rng.uniform(-6, 6, (200, 4, 4))
    c[::3, 1], c[::3, :, 1] = 0, 0                   # classe absente
    c[0] = 0                                         # aucune classe
    np.testing.assert_array_equal(P._miou_tirages(c), [M.miou(x) for x in c])
    g = rng.integers(0, 7, 200)
    attendu = np.zeros((7, 4, 4))
    np.add.at(attendu, g, c)
    noms = np.array([f"S{i}" for i in range(7)])
    np.testing.assert_array_equal(P._par_groupe({"c": c, "groupes": noms[g]}, np.arange(200), noms, "c"), attendu)
