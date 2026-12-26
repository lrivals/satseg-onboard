"""Méthodes d'incertitude entraînées et ensemble (L5) : têtes, pertes, tirages, agrégation, entraînement, sorties.

Tenseurs synthétiques, réseaux minuscules et données synthétiques de même structure que Sen1Floods11 ; aucun accès
aux vraies données.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from torch import nn

from satseg import metriques as M
from satseg import entrainer as E
from satseg import incertitude as I
from satseg import reprise
from satseg.data import jeux as J
from satseg.data import splits as S
from satseg.data.splits import Tuile
from satseg.modeles import methodes as MT
from satseg.modeles import unet as U

AUTRES = ("evidentielle", "ssn", "multi")


# ---------------------------------------------------------------- réseaux

@pytest.mark.parametrize("methode,canaux", [("base", 2), ("evidentielle", 2), ("ssn", 2 * 12), ("multi", 3 * 2)])
def test_formes_des_sorties(methode, canaux):
    m = MT.construire(methode, 13, 2, (4, 8, 16)).eval()
    with torch.no_grad():
        y = m(torch.rand(2, 13, 32, 32))
    assert y.shape == (2, canaux, 32, 32)
    if methode == "evidentielle":
        assert y.min() >= 0
    with pytest.raises(ValueError, match="divisible"):
        m(torch.zeros(1, 13, 30, 32))


@pytest.mark.parametrize("methode", MT.METHODES)
@pytest.mark.parametrize("largeurs", [U.LARGEURS, (8, 16)])
def test_liste_blanche_finn_des_tetes(methode, largeurs):
    U.verifier_operations_finn(MT.construire(methode, 13, 2, largeurs), 13)


def test_la_liste_blanche_voit_bien_les_tetes():
    """Une tête hors liste blanche (sigmoïde) ajoutée à un modèle à ``sans_garde`` est refusée."""
    m = MT.construire("evidentielle", 4, 2, (4, 8))
    m.evidence = nn.Sigmoid()
    with pytest.raises(ValueError, match="Sigmoid"):
        U.verifier_operations_finn(m, 4)


def test_fabriques_passent_aux_tetes():
    vues = []

    def conv(*a, **k):
        vues.append("conv")
        return nn.Conv2d(*a, **k)

    MT.construire("multi", 4, 2, (8, 16), {"tetes": 3}, conv=conv, relu=nn.ReLU)
    assert len(vues) == (2 * 2 + 1 + 2) + 3 * 2      # tronc sans tête, puis deux convolutions par tête


def test_base_inchange():
    torch.manual_seed(0)
    a = MT.construire("base", 13, 2)
    torch.manual_seed(0)
    b = U.UNetCompact(13, 2)
    assert type(a) is U.UNetCompact and a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())


def test_options():
    assert MT.options_completes("ssn", {"rang": 4}) == {"rang": 4, "echantillons": 20, "echantillons_test": 50}
    with pytest.raises(ValueError, match="inconnues"):
        MT.options_completes("multi", {"rang": 4})
    with pytest.raises(ValueError, match="inconnue"):
        MT.options_completes("mimo")


def test_couts():
    t = MT.tableau_couts(13, 2)
    assert set(t) == set(MT.METHODES) | {"ensemble5"}
    assert t["base"]["parametres"] == 538_066 and t["evidentielle"]["parametres"] == 538_066
    assert t["ensemble5"]["mac_par_pixel"] == 5 * t["base"]["mac_par_pixel"]
    assert 1 < t["ssn"]["parametres_relatifs"] < 1.01 and t["ssn"]["mac_hors_reseau_par_pixel"] > 0
    assert 1 < t["multi"]["mac_relatives"] < 1.5


# ---------------------------------------------------------------- pertes

def _lot(b=2, k=2, h=8, graine=0):
    g = torch.Generator().manual_seed(graine)
    cible = torch.randint(0, k, (b, h, h), generator=g)
    cible[:, 0, :3] = J.IGNORE
    return cible, g


@pytest.mark.parametrize("methode", MT.METHODES)
def test_masque_respecte(methode):
    """Les pixels sans label ne changent ni la perte ni le gradient."""
    cible, g = _lot()
    m = MT.construire(methode, 3, 2, (4, 8))
    canaux = m(torch.zeros(1, 3, 8, 8)).shape[1]
    perte = MT.Perte(methode, 2, torch.tensor([1.0, 2.0]))
    s = torch.rand((2, canaux, 8, 8), generator=g)
    if methode == "ssn":
        s[:, 2:4] = -3.0                              # log-variances raisonnables
    autre = s.clone()
    autre[:, :, 0, :3] = 50 * torch.rand((2, canaux, 3), generator=g)
    s.requires_grad_(True)
    a = perte(s, cible, 3, torch.Generator().manual_seed(1))
    b = perte(autre, cible, 3, torch.Generator().manual_seed(1))
    assert torch.isfinite(a) and a.item() == pytest.approx(b.item(), rel=1e-5)
    a.backward()
    assert s.grad[:, :, 0, :3].abs().max() == 0 and s.grad.abs().max() > 0


def test_perte_base_est_l_entropie_croisee():
    cible, g = _lot()
    s = torch.randn((2, 2, 8, 8), generator=g)
    w = torch.tensor([1.0, 2.0])
    ref = nn.CrossEntropyLoss(weight=w, ignore_index=-1)(s, cible)
    assert torch.equal(MT.Perte("base", 2, w)(s, cible, 7, None), ref)
    # têtes multiples : moyenne des entropies croisées des têtes
    s3 = torch.randn((2, 6, 8, 8), generator=g)
    attendu = np.mean([nn.CrossEntropyLoss(weight=w, ignore_index=-1)(s3[:, 2 * i:2 * i + 2], cible).item()
                       for i in range(3)])
    assert MT.Perte("multi", 2, w)(s3, cible).item() == pytest.approx(attendu, rel=1e-6)


def test_kl_et_recuit():
    assert MT.kl_dirichlet_uniforme(torch.ones(1, 3, 2, 2)).abs().max() < 1e-6
    assert (MT.kl_dirichlet_uniforme(torch.full((1, 3, 2, 2), 5.0)) > 0).all()
    assert [MT.coef_kl_recuit(e, 10) for e in (0, 5, 10, 25)] == [0.0, 0.5, 1.0, 1.0]


@pytest.mark.parametrize("forme", ["mse", "log"])
def test_perte_evidentielle_valeurs_limites(forme):
    cible = torch.tensor([[[0, 1], [1, 0]]])
    un = nn.functional.one_hot(cible, 2).permute(0, 3, 1, 2).float()
    sure = MT.perte_evidentielle(1e6 * un, cible, coef_kl=1.0, forme=forme)
    nulle = MT.perte_evidentielle(torch.zeros(1, 2, 2, 2), cible, coef_kl=1.0, forme=forme)
    fausse = MT.perte_evidentielle(1e3 * (1 - un), cible, coef_kl=1.0, forme=forme)
    assert sure < 1e-4 < nulle < fausse
    if forme == "mse":                                # α = 1 : p̂ = 1/2, Σ (1/4 + 1/4 / 3) = 2/3, KL nulle
        assert nulle.item() == pytest.approx(2 / 3, rel=1e-6)


@pytest.mark.parametrize("forme", ["mse", "log"])
def test_perte_evidentielle_diminue_sur_un_probleme_jouet(forme):
    """L'eau est le pixel où la bande 0 dépasse 0,5 : la perte baisse, la vacuité aussi."""
    torch.manual_seed(0)
    x = torch.rand(8, 3, 16, 16)
    cible = (x[:, 0] > 0.5).long()
    cible[:, :2] = J.IGNORE
    m = MT.construire("evidentielle", 3, 2, (4, 8))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    perte = MT.Perte("evidentielle", 2, options={"perte": forme, "recuit_kl": 10})
    vac0 = MT.predire("evidentielle", m, x)["vacuite"].mean()
    pertes = []
    for pas in range(60):
        m.train()
        opt.zero_grad()
        loss = perte(m(x), cible, epoch=pas // 6)
        loss.backward()
        opt.step()
        pertes.append(loss.item())
    p = MT.predire("evidentielle", m, x)
    assert np.mean(pertes[-5:]) < 0.6 * np.mean(pertes[:5])
    assert p["vacuite"].mean() < vac0
    valide = cible != J.IGNORE
    assert (p["proba"].argmax(1) == cible)[valide].float().mean() > 0.9


def test_evidence_eteinte_se_rallume():
    """Sortie « eau » négative partout (cas du 26/12) : l'évidence repart, alors qu'une ReLU seule reste à 0."""
    torch.manual_seed(0)
    x = torch.rand(4, 3, 16, 16)
    cible = (x[:, 0] > 0.5).long()
    perte = MT.Perte("evidentielle", 2)
    eau = {}
    for crochet in (True, False):
        torch.manual_seed(1)
        m = MT.construire("evidentielle", 3, 2, (4, 8))
        if not crochet:
            m.evidence = nn.ReLU()
        with torch.no_grad():
            m.unet.tete.weight[1] = 0
            m.unet.tete.bias[1] = -0.5
        assert m(x)[:, 1].max() == 0
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad()
            perte(m(x), cible).backward()
            opt.step()
        eau[crochet] = m(x)[:, 1][cible == 1].gt(0).float().mean().item()
    assert eau[False] == 0 and eau[True] > 0.9


def test_perte_ssn_sans_variance_est_l_entropie_croisee():
    cible, g = _lot()
    mu = torch.randn((2, 2, 8, 8), generator=g)
    s = torch.cat([mu, torch.full((2, 2, 8, 8), -10.0), torch.zeros(2, 2 * 3, 8, 8)], 1)
    ref = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0]), ignore_index=-1)(mu, cible)
    p = MT.perte_ssn(s, cible, 2, 3, 10, torch.tensor([1.0, 2.0]), torch.Generator().manual_seed(0))
    assert p.item() == pytest.approx(ref.item(), abs=1e-2)


def test_perte_ssn_diminue():
    torch.manual_seed(0)
    x = torch.rand(4, 3, 16, 16)
    cible = (x[:, 0] > 0.5).long()
    m = MT.construire("ssn", 3, 2, (4, 8), {"rang": 2})
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    perte = MT.Perte("ssn", 2, options={"rang": 2, "echantillons": 8})
    g = torch.Generator().manual_seed(0)
    pertes = []
    for _ in range(40):
        opt.zero_grad()
        loss = perte(m(x), cible, 0, g)
        loss.backward()
        opt.step()
        pertes.append(loss.item())
    assert np.mean(pertes[-5:]) < 0.6 * np.mean(pertes[:5])


# ---------------------------------------------------------------- tirages du SSN

def test_ssn_reproductible_a_graine_fixee():
    s = torch.randn(1, 2 * 5, 4, 4)
    a = MT.echantillonner_ssn(s, 2, 3, 6, torch.Generator().manual_seed(3))
    b = MT.echantillonner_ssn(s, 2, 3, 6, torch.Generator().manual_seed(3))
    c = MT.echantillonner_ssn(s, 2, 3, 6, torch.Generator().manual_seed(4))
    assert a.shape == (6, 1, 2, 4, 4) and torch.equal(a, b) and not torch.equal(a, c)
    # tirages antithétiques : la moyenne d'un nombre pair de tirages est μ
    assert torch.allclose(a.mean(0), s[:, :2], atol=1e-5)


def test_ssn_covariance_de_rang_bas():
    """Var(η) = P Pᵀ + D : le facteur couple deux pixels éloignés, la diagonale non."""
    mu = torch.zeros(1, 1, 1, 2)
    logvar = torch.full((1, 1, 1, 2), np.log(0.5))
    facteur = torch.tensor([1.0, -2.0]).reshape(1, 1, 1, 2)          # rang 1, K = 1
    eta = MT.echantillonner_ssn(torch.cat([mu, logvar, facteur], 1), 1, 1, 20_000,
                                torch.Generator().manual_seed(0))[:, 0, 0, 0]
    cov = torch.cov(eta.T)
    assert cov[0, 0].item() == pytest.approx(1.5, rel=0.05) and cov[1, 1].item() == pytest.approx(4.5, rel=0.05)
    assert cov[0, 1].item() == pytest.approx(-2.0, rel=0.05)


# ---------------------------------------------------------------- agrégation et prédictions

def test_agreger_membres_valeurs_connues():
    pareils = torch.tensor([0.9, 0.1])[None, :, None].repeat(4, 1, 3)
    a = MT.agreger_membres(pareils)
    assert torch.allclose(a["proba"], pareils[0].double()) and a["info_mutuelle"].max() < 1e-9
    assert a["desaccord"].max() == 0
    opposes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])[:, :, None]
    a = MT.agreger_membres(opposes)
    assert a["entropie"].item() == pytest.approx(1.0) and a["info_mutuelle"].item() == pytest.approx(1.0, abs=1e-6)
    assert a["desaccord"].item() == 0.5
    p = torch.distributions.Dirichlet(torch.ones(3)).sample((5, 6, 6)).permute(0, 3, 1, 2)
    a = MT.agreger_membres(p)
    for k in ("entropie", "info_mutuelle", "desaccord"):
        assert a[k].shape == (6, 6) and a[k].min() >= 0 and a[k].max() <= 1
    assert (a["info_mutuelle"] <= a["entropie"] + 1e-12).all()


@pytest.mark.parametrize("methode", MT.METHODES)
def test_predire_formes_et_bornes(methode):
    torch.manual_seed(0)
    m = MT.construire(methode, 3, 2, (4, 8), {"echantillons_test": 6} if methode == "ssn" else None)
    o = {"echantillons_test": 6} if methode == "ssn" else None
    r = MT.predire(methode, m, torch.rand(2, 3, 8, 8), o, torch.Generator().manual_seed(0))
    assert r["proba"].shape == (2, 2, 8, 8) and torch.allclose(r["proba"].sum(1), torch.ones(2, 8, 8), atol=1e-5)
    if methode == "evidentielle":
        assert r["vacuite"].shape == (2, 8, 8) and 0 < r["vacuite"].min() and r["vacuite"].max() <= 1
    if methode in ("ssn", "multi"):
        assert r["membres"].shape == ((6 if methode == "ssn" else 3), 2, 2, 8, 8)


def test_vacuite_sans_evidence():
    m = MT.construire("evidentielle", 3, 2, (4, 8))
    with torch.no_grad():
        m.unet.tete.weight.zero_()
        m.unet.tete.bias.fill_(-1.0)                  # ReLU : évidence nulle partout
    r = MT.predire("evidentielle", m, torch.rand(1, 3, 8, 8))
    assert torch.allclose(r["vacuite"], torch.ones(1, 8, 8)) and torch.allclose(r["proba"], torch.full_like(r["proba"], 0.5))


# ---------------------------------------------------------------- entraînement (données synthétiques)

TUILES = ([Tuile(f"Ghana_{i}", "train", "Ghana") for i in range(4)] + [Tuile("Spain_1", "train", "Spain"),
          Tuile("Ghana_9", "val", "Ghana"), Tuile("Spain_8", "val", "Spain"), Tuile("Spain_2", "test", "Spain"),
          Tuile("Bolivia_1", "test_region", "Bolivia"), Tuile("Paraguay_1", "test_region", "Paraguay")])
H = 32


@pytest.fixture
def donnees(tmp_path: Path):
    rng = np.random.default_rng(0)
    for d in ("S2Hand", "LabelHand"):
        (tmp_path / "raw" / d).mkdir(parents=True)
    for t in TUILES:
        img = rng.integers(0, 3000, (13, H, H)).astype(np.int16)
        lab = (img[7] < 900).astype(np.int16)
        lab[0, :3] = -1
        tifffile.imwrite(tmp_path / "raw" / "S2Hand" / f"{t.id}_S2Hand.tif", img)
        tifffile.imwrite(tmp_path / "raw" / "LabelHand" / f"{t.id}_LabelHand.tif", lab)
    S.ecrire(TUILES, tmp_path / "splits" / "sen1floods11_region.csv", S.REGION_SEN1FLOODS11)
    return tmp_path


def config(d: Path, methode: str = "base", **k) -> E.Config:
    options = {"rang": 3, "echantillons": 4, "echantillons_test": 6} if methode == "ssn" else {}
    return E.Config(largeurs=(4, 8), epochs=3, lot=2, recadrage=16, recadrages_par_tuile=1, eval_chaque=1,
                    threads=1, donnees=dict(racine=d / "raw", dossier_splits=d / "splits"), methode=methode,
                    options=options, **k)


def lancer(d: Path, sous: str, methode: str, **k):
    cfg = config(d, methode)
    return cfg, E.entrainer(cfg, d / sous / "ck", d / sous / "exp", **k)


def test_noms_d_experience():
    assert E.Config().nom == "unet_s1f11_region_g0" and E.Config().options == {}
    assert E.Config(methode="ssn", schema="officiel", graine=2).nom == "unet_s1f11_officiel_ssn_g2"
    assert E.Config(methode="multi").options == {"tetes": 3}
    with pytest.raises(ValueError):
        E.Config(methode="mimo")


@pytest.mark.parametrize("methode", AUTRES)
def test_reprise_identique_a_l_entrainement_continu(donnees, methode):
    cfg, continu = lancer(donnees, "continu", methode)
    assert cfg.nom == f"unet_s1f11_region_{methode}_g0"
    assert set(continu["splits"]) == {"val", "test", "test_region"} and continu["config"]["methode"] == methode
    assert all(np.isfinite(h["perte"]) for h in continu["historique"])
    assert lancer(donnees, "coupe", methode, arret_apres=1)[1] is None
    _, repris = lancer(donnees, "coupe", methode)
    a = torch.load(donnees / "continu" / "ck" / cfg.nom / "meilleur.pt", weights_only=True)
    b = torch.load(donnees / "coupe" / "ck" / cfg.nom / "meilleur.pt", weights_only=True)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert continu["splits"] == repris["splits"]
    assert [h["perte"] for h in continu["historique"]] == [h["perte"] for h in repris["historique"]]


def test_checkpoint_d_avant_l5_reprend(donnees):
    """Un ``reprise.pt`` écrit avant L5 (configuration sans ``methode`` ni ``options``) reprend à l'identique."""
    cfg, continu = lancer(donnees, "continu", "base")
    lancer(donnees, "coupe", "base", arret_apres=1)
    ck = donnees / "coupe" / "ck" / cfg.nom / "reprise.pt"
    etat = reprise.charger(ck)
    for cle in E.AJOUTS_CONFIG:
        del etat["config"][cle]
    torch.save(etat, ck)
    _, repris = lancer(donnees, "coupe", "base")
    assert continu["splits"] == repris["splits"]


# ---------------------------------------------------------------- sorties par tuile

def _faux_checkpoint(tmp: Path, d: Path, methode: str, graine: int = 0) -> str:
    cfg = config(d, methode, graine=graine)
    exp, ck = tmp / "exp" / cfg.nom, tmp / "ck" / cfg.nom
    exp.mkdir(parents=True)
    ck.mkdir(parents=True)
    norm = J.Normalisation(J.BANDES_S2, (float(graine),) * 13, (3000.0,) * 13)
    (exp / "resultats.json").write_text(json.dumps(dict(config=asdict(cfg), normalisation=norm.vers_dict())))
    torch.manual_seed(graine)
    torch.save(MT.construire(methode, 13, 2, cfg.largeurs, cfg.options).state_dict(), ck / "meilleur.pt")
    return cfg.nom


@pytest.mark.parametrize("methode", MT.METHODES)
def test_produire_chaque_methode(tmp_path, donnees, methode):
    nom = _faux_checkpoint(tmp_path, donnees, methode)
    r = I.produire(nom, tmp_path / "ck", tmp_path / "exp", threads=1)
    attendus = I.SCORES + I.SCORES_METHODE[methode]
    assert r["methode"] == methode and set(r["splits"]["val"]) == set(attendus) and r["temperature"] > 0
    so = I.charger_sorties(tmp_path / "exp" / nom / "sorties" / "test_region.npz")
    base = {"ids", "groupes", "confusion", "calib_brut", "calib_temp", "hist_proba_brut", "hist_proba_temp", "f1",
            "mauvaise", "part_interet", "taux_erreur", "n_valides", "n_classes", "temperature"}
    assert set(so) == base | {f"{p}_{s}" for s in attendus for p in ("score", "moyen")}
    n = len(so["ids"])
    assert so["confusion"].sum() == so["n_valides"].sum() == n * (H * H - 3)
    for s in attendus:
        assert so[f"score_{s}"].shape == (n, 2, M.N_CASES_SCORE) and so[f"score_{s}"].sum() == so["n_valides"].sum()
        assert ((0 <= so[f"moyen_{s}"]) & (so[f"moyen_{s}"] <= 1)).all()


def test_produire_ssn_reproductible(tmp_path, donnees):
    nom = _faux_checkpoint(tmp_path, donnees, "ssn")
    I.produire(nom, tmp_path / "ck", tmp_path / "exp", threads=1)
    a = I.charger_sorties(tmp_path / "exp" / nom / "sorties" / "val.npz")
    I.produire(nom, tmp_path / "ck", tmp_path / "exp", threads=1)
    b = I.charger_sorties(tmp_path / "exp" / nom / "sorties" / "val.npz")
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_ensemble(tmp_path, donnees):
    noms = [_faux_checkpoint(tmp_path, donnees, "base", g) for g in range(3)]
    r = I.produire_ensemble(noms, dossier_checkpoints=tmp_path / "ck", dossier_experiences=tmp_path / "exp",
                            threads=1)
    assert r["nom"] == "unet_s1f11_region_ensemble3" and r["membres"] == noms
    assert set(r["splits"]["test"]) == set(I.SCORES + I.SCORES_METHODE["ensemble"])
    so = I.charger_sorties(tmp_path / "exp" / r["nom"] / "sorties" / "val.npz")
    assert so["moyen_info_mutuelle"].shape == (len(so["ids"]),) and so["moyen_info_mutuelle"].max() > 0
    # chaque membre garde sa normalisation : l'ensemble d'un seul modèle répété redonne ce modèle
    cfg, norm, m = I._charger_experience(noms[1], tmp_path / "ck", tmp_path / "exp")
    jeu_brut = J.Sen1Floods11("val", None, **E._chemins(cfg))
    jeu = J.Sen1Floods11("val", norm, **E._chemins(cfg))
    z_ens = I.PredicteurEnsemble([(m, norm), (m, norm)])(jeu_brut[0]["image"])[0]
    assert torch.allclose(torch.softmax(z_ens, 0), torch.softmax(I.logits_tuile(m, jeu[0]["image"]), 0).double(),
                          atol=1e-6)
    with pytest.raises(ValueError, match="même graine"):
        I.produire_ensemble([noms[0], noms[0]], "x", tmp_path / "ck", tmp_path / "exp", threads=1)
    with pytest.raises(ValueError, match="base"):
        I.produire_ensemble([noms[0], _faux_checkpoint(tmp_path, donnees, "ssn", 5)], "y", tmp_path / "ck",
                            tmp_path / "exp", threads=1)


# ---------------------------------------------------------------- GPU (lancé en tête du notebook Colab ; sauté ailleurs)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="pas de GPU")
@pytest.mark.parametrize("methode", MT.METHODES)
def test_cuda_entrainement_et_sorties(tmp_path, donnees, methode):
    """Sur GPU : entraînement, reprise et sorties par tuile tournent, et suivent le CPU aux arrondis près."""
    cfg = config(donnees, methode)
    cpu = E.entrainer(cfg, tmp_path / "cpu" / "ck", tmp_path / "cpu" / "exp")
    assert E.entrainer(cfg, tmp_path / "gpu" / "ck", tmp_path / "gpu" / "exp", arret_apres=1, appareil="cuda") is None
    gpu = E.entrainer(cfg, tmp_path / "gpu" / "ck", tmp_path / "gpu" / "exp", appareil="cuda")
    for hc, hg in zip(cpu["historique"], gpu["historique"]):
        assert hg["perte"] == pytest.approx(hc["perte"], rel=5e-2, abs=1e-2)
    r = I.produire(cfg.nom, tmp_path / "gpu" / "ck", tmp_path / "gpu" / "exp", threads=1, appareil="cuda")
    assert set(r["splits"]["val"]) == set(I.SCORES + I.SCORES_METHODE[methode])


def test_choisir_appareil():
    assert E.choisir_appareil("cpu") == "cpu"
    assert E.choisir_appareil("auto") == ("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            E.choisir_appareil("cuda")
