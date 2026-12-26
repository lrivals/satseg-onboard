"""Méthodes d'incertitude entraînées (T23) et ensemble (T24), lot L5 : têtes, pertes, prédictions, coûts.

Quatre méthodes, toutes bâties sur le U-Net compact de ``satseg.modeles.unet`` (mêmes largeurs, mêmes briques) :

- ``base`` : le U-Net seul, entropie croisée pondérée (L3). Rien ne change pour elle.
- ``evidentielle`` : segmentation évidentielle (Sensoy et al. 2018, *Evidential Deep Learning to Quantify
  Classification Uncertainty*, arXiv:1806.01768), appliquée à chaque pixel. Le réseau sort des évidences e ≥ 0 ;
  Dirichlet α = e + 1, S = Σ α, probabilité moyenne α / S, vacuité K / S.
- ``ssn`` : Stochastic Segmentation Networks (Monteiro et al. 2020, arXiv:2006.06015). Le réseau sort la moyenne,
  la log-variance diagonale et un facteur de rang ``rang`` d'une gaussienne sur les logits de **toute la tuile** ;
  l'échantillonnage se fait hors du réseau.
- ``multi`` : têtes multiples sur tronc partagé. ``tetes`` têtes indépendantes, chacune conv 3 × 3 + BN + ReLU +
  conv 1 × 1, sur les caractéristiques du dernier bloc du U-Net ; perte = moyenne des entropies croisées des têtes.

L'ensemble (T24) n'est pas un modèle : ``agreger_membres`` réunit les probabilités de M modèles ``base`` entraînés à
graines différentes (``satseg.incertitude.produire_ensemble``).

**Compatibilité FINN.** Chaque réseau ne contient que les briques de ``unet.OPERATIONS_FINN`` (vérifié par
``verifier_operations_finn``) ; tout le reste (Dirichlet, tirages gaussiens du SSN, softmax et moyennes) est du
post-traitement hors réseau, sur le processeur à côté du FPGA.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import nn

from satseg.modeles.unet import LARGEURS, UNetCompact, nombre_parametres, operations_par_pixel

METHODES = ("base", "evidentielle", "ssn", "multi")
# Hyperparamètres par méthode, fixés avant les entraînements (rangés dans la configuration de chaque expérience).
OPTIONS_DEFAUT: dict[str, dict] = {
    "base": {},
    # perte « mse » (espérance de l'erreur quadratique, la plus stable chez Sensoy 2018) ou « log » (log-vraisemblance
    # de type II) ; poids de la KL recuit linéairement de 0 à 1 sur ``recuit_kl`` époques (Sensoy 2018 : 10).
    "evidentielle": {"perte": "mse", "recuit_kl": 10},
    # rang 10, 20 tirages à l'entraînement, comme Monteiro 2020 ; tirages antithétiques (ε et −ε) ; 50 au test.
    "ssn": {"rang": 10, "echantillons": 20, "echantillons_test": 50},
    "multi": {"tetes": 3},
}
EPS_VARIANCE = 1e-5
BORNES_LOGVAR = (-10.0, 10.0)
IGNORE = -1


def options_completes(methode: str, options: dict | None = None) -> dict:
    """Options par défaut de ``methode`` complétées par ``options`` ; une clé inconnue est refusée."""
    if methode not in METHODES:
        raise ValueError(f"méthode {methode!r} inconnue : {METHODES}")
    options = dict(options or {})
    inconnues = set(options) - set(OPTIONS_DEFAUT[methode])
    if inconnues:
        raise ValueError(f"options inconnues pour {methode} : {sorted(inconnues)}")
    return OPTIONS_DEFAUT[methode] | options


# ---------------------------------------------------------------- réseaux

def _gradient_montant(_module, grad_entree, grad_sortie):
    """Crochet arrière de la ReLU d'évidence : garde le gradient négatif (la perte veut plus d'évidence) là où la ReLU
    l'annule ; ailleurs, gradient habituel."""
    g = grad_sortie[0]
    return (torch.where(g < 0, g, grad_entree[0]),)


class ModeleEvidentiel(nn.Module):
    """U-Net suivi d'une ReLU : la sortie ``(B, K, H, W)`` est l'évidence e ≥ 0.

    Pourquoi ReLU et pas softplus ni exp : ReLU est dans la liste blanche FINN et devient une ``QuantReLU`` de
    Brevitas, donc des évidences entières non signées en sortie, sans table ni seuil de plus. Softplus n'est pas une
    brique de la liste blanche, et exp déborde vite en virgule fixe.

    Défaut de ReLU : évidence nulle, gradient nul. Mesuré le 26/12/2026 (découpage region, graine 0) : la sortie « eau »
    est devenue négative sur tous les pixels d'eau, et l'IoU de l'eau est restée à 0 pendant 15 époques. D'où
    ``_gradient_montant`` : à l'entraînement FP32, une évidence nulle reçoit quand même le gradient qui demande de
    l'augmenter. La sortie du réseau, donc le graphe exporté, ne change pas.
    """

    def __init__(self, n_bandes: int, n_classes: int, largeurs: Sequence[int] = LARGEURS,
                 conv: Callable = nn.Conv2d, relu: Callable = lambda: nn.ReLU(inplace=False)):
        super().__init__()
        self.n_classes = n_classes
        self.unet = UNetCompact(n_bandes, n_classes, largeurs, conv, relu)
        self.evidence = relu()
        if isinstance(self.evidence, nn.ReLU):  # pas QuantReLU : elle sature aussi en haut
            self.evidence.register_full_backward_hook(_gradient_montant)

    def sans_garde(self, x: torch.Tensor) -> torch.Tensor:
        return self.evidence(self.unet.sans_garde(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.unet.verifier_taille(x)
        return self.sans_garde(x)


class ModeleSSN(nn.Module):
    """U-Net dont la tête 1 × 1 sort ``K (2 + rang)`` canaux : moyenne μ, log-variance diagonale, facteur P.

    Une tête 1 × 1 à ``K (2 + rang)`` canaux équivaut aux trois têtes 1 × 1 séparées de Monteiro 2020. Le réseau
    reste un U-Net de la liste blanche FINN ; la gaussienne de rang bas et ses tirages (``echantillonner_ssn``) sont
    calculés hors réseau, à partir de ces canaux.
    """

    def __init__(self, n_bandes: int, n_classes: int, largeurs: Sequence[int] = LARGEURS, rang: int = 10,
                 conv: Callable = nn.Conv2d, relu: Callable = lambda: nn.ReLU(inplace=False)):
        super().__init__()
        self.n_classes, self.rang = n_classes, rang
        self.unet = UNetCompact(n_bandes, n_classes * (2 + rang), largeurs, conv, relu)

    def sans_garde(self, x: torch.Tensor) -> torch.Tensor:
        return self.unet.sans_garde(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.unet.verifier_taille(x)
        return self.sans_garde(x)


class ModeleMulti(nn.Module):
    """Tronc U-Net partagé et ``tetes`` têtes indépendantes ; sortie ``(B, tetes · K, H, W)``, tête par tête.

    Choix de la variante : les têtes multiples sur tronc partagé plutôt que MIMO (Havasi et al. 2021,
    arXiv:2010.06610). MIMO demande d'empiler M tuiles différentes à l'entrée pendant l'entraînement et beaucoup de
    capacité, ce qu'un U-Net de 0,5 M de paramètres n'a pas. Ici chaque tête a sa conv 3 × 3, pour qu'elles puissent
    diverger au-delà d'une simple combinaison linéaire des mêmes caractéristiques ; leur diversité ne vient que de leur
    initialisation propre. Le graphe ne contient que des convolutions, BN, ReLU et une concaténation finale.
    """

    def __init__(self, n_bandes: int, n_classes: int, largeurs: Sequence[int] = LARGEURS, tetes: int = 3,
                 conv: Callable = nn.Conv2d, relu: Callable = lambda: nn.ReLU(inplace=False)):
        super().__init__()
        if tetes < 2:
            raise ValueError("au moins deux têtes")
        self.n_classes, self.n_tetes = n_classes, tetes
        self.tronc = UNetCompact(n_bandes, None, largeurs, conv, relu)
        c = self.tronc.canaux_tronc
        self.tetes = nn.ModuleList(
            nn.Sequential(conv(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), relu(),
                          conv(c, n_classes, 1, bias=True))
            for _ in range(tetes))

    def sans_garde(self, x: torch.Tensor) -> torch.Tensor:
        f = self.tronc.sans_garde(x)
        return torch.cat([t(f) for t in self.tetes], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.tronc.verifier_taille(x)
        return self.sans_garde(x)


def construire(methode: str, n_bandes: int, n_classes: int, largeurs: Sequence[int] = LARGEURS,
               options: dict | None = None, **fabriques) -> nn.Module:
    """Réseau de ``methode`` ; ``fabriques`` (``conv``, ``relu``) passent à la QAT (L6)."""
    o = options_completes(methode, options)
    if methode == "base":
        return UNetCompact(n_bandes, n_classes, largeurs, **fabriques)
    if methode == "evidentielle":
        return ModeleEvidentiel(n_bandes, n_classes, largeurs, **fabriques)
    if methode == "ssn":
        return ModeleSSN(n_bandes, n_classes, largeurs, rang=o["rang"], **fabriques)
    return ModeleMulti(n_bandes, n_classes, largeurs, tetes=o["tetes"], **fabriques)


# ---------------------------------------------------------------- outils communs aux pertes

def _valides_et_poids(cible: torch.Tensor, poids: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cible sans ``IGNORE`` (remplacé par 0), masque des pixels valides, poids par pixel (0 hors masque)."""
    valide = cible != IGNORE
    y = torch.where(valide, cible, torch.zeros_like(cible))
    w = poids.to(device=y.device, dtype=torch.float32)[y] if poids is not None else torch.ones(y.shape, device=y.device)
    return y, valide, w * valide


def _moyenne_ponderee(par_pixel: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Σ w l / Σ w, comme ``CrossEntropyLoss(weight=…, ignore_index=…)`` ; les pixels hors masque ont w = 0."""
    return (par_pixel * w).sum() / w.sum().clamp_min(1e-12)


# ---------------------------------------------------------------- évidentielle

def kl_dirichlet_uniforme(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(α) ‖ Dir(1, …, 1)) par pixel ; ``alpha`` de forme ``(B, K, H, W)``."""
    k = alpha.shape[1]
    s = alpha.sum(1)
    return (torch.lgamma(s) - math.lgamma(k) - torch.lgamma(alpha).sum(1)
            + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(s)[:, None])).sum(1))


def perte_evidentielle(evidence: torch.Tensor, cible: torch.Tensor, poids: torch.Tensor | None = None,
                       coef_kl: float = 1.0, forme: str = "mse") -> torch.Tensor:
    """Perte de Sensoy 2018 au pixel, moyenne pondérée sur les pixels valides.

    - ``mse`` : E_{p ~ Dir(α)} ‖y − p‖² = Σ_k (y_k − p̂_k)² + p̂_k (1 − p̂_k) / (S + 1), p̂ = α / S ;
    - ``log`` : log-vraisemblance de type II, Σ_k y_k (log S − log α_k) ;

    plus ``coef_kl`` · KL(Dir(α̃) ‖ Dir(1)), α̃ = y + (1 − y) α : on ne pénalise que l'évidence des mauvaises classes.
    """
    y, _, w = _valides_et_poids(cible, poids)
    alpha = evidence + 1.0
    s = alpha.sum(1, keepdim=True)
    un = nn.functional.one_hot(y, alpha.shape[1]).permute(0, 3, 1, 2).to(alpha.dtype)
    if forme == "mse":
        p = alpha / s
        donnee = ((un - p) ** 2 + p * (1 - p) / (s + 1)).sum(1)
    elif forme == "log":
        donnee = (un * (torch.log(s) - torch.log(alpha))).sum(1)
    else:
        raise ValueError(f"forme de perte évidentielle {forme!r} inconnue")
    par_pixel = donnee
    if coef_kl > 0:
        par_pixel = par_pixel + coef_kl * kl_dirichlet_uniforme(un + (1 - un) * alpha)
    return _moyenne_ponderee(par_pixel, w)


def coef_kl_recuit(epoch: int, recuit: int) -> float:
    """min(1, epoch / recuit) : 0 à la première époque, 1 à partir de ``recuit`` (Sensoy 2018)."""
    return 1.0 if recuit <= 0 else min(1.0, epoch / recuit)


# ---------------------------------------------------------------- SSN

def parametres_ssn(sortie: torch.Tensor, n_classes: int, rang: int):
    """Découpe la sortie ``(B, K (2 + r), H, W)`` en μ ``(B, K, H, W)``, variance D et facteur P ``(B, r, K, H, W)``."""
    b, _, h, w = sortie.shape
    mu = sortie[:, :n_classes]
    logvar = sortie[:, n_classes:2 * n_classes].clamp(*BORNES_LOGVAR)
    facteur = sortie[:, 2 * n_classes:].reshape(b, rang, n_classes, h, w)
    return mu, torch.exp(logvar) + EPS_VARIANCE, facteur


def echantillonner_ssn(sortie: torch.Tensor, n_classes: int, rang: int, n: int,
                       gen: torch.Generator | None = None, antithetique: bool = True) -> torch.Tensor:
    """``n`` tirages des logits ``(n, B, K, H, W)`` : η = μ + P ε_r + √D ε, ε_r ~ N(0, I_r) partagé par toute la
    tuile (corrélation spatiale), ε ~ N(0, I) par pixel. Hors réseau : post-traitement.

    ``antithetique`` : la seconde moitié des tirages reprend la première au signe près, symétrique autour de μ
    (Monteiro 2020), ce qui réduit la variance de l'estimation de Monte-Carlo. Reproductible avec ``gen``."""
    mu, d, facteur = parametres_ssn(sortie, n_classes, rang)
    b = mu.shape[0]
    m = (n + 1) // 2 if antithetique else n
    # Tirés sur le CPU (générateur CPU) puis copiés : mêmes tirages sur CPU et sur GPU.
    eps_r = torch.randn((m, b, rang), generator=gen, dtype=mu.dtype).to(mu.device)
    eps_d = torch.randn((m, *mu.shape), generator=gen, dtype=mu.dtype).to(mu.device)
    if antithetique:
        eps_r, eps_d = torch.cat([eps_r, -eps_r])[:n], torch.cat([eps_d, -eps_d])[:n]
    return mu + torch.einsum("sbr,brkhw->sbkhw", eps_r, facteur) + d.sqrt() * eps_d


def perte_ssn(sortie: torch.Tensor, cible: torch.Tensor, n_classes: int, rang: int, n: int,
              poids: torch.Tensor | None = None, gen: torch.Generator | None = None) -> torch.Tensor:
    """− log (1/n) Σ_s p(y | η_s), par log-sum-exp sur les tirages ; log p(y | η) = Σ_pixels w_y log softmax(η)_y.

    Normalisée par Σ w sur les pixels valides, pour rester à l'échelle de l'entropie croisée de ``base``."""
    y, _, w = _valides_et_poids(cible, poids)
    eta = echantillonner_ssn(sortie, n_classes, rang, n, gen)
    logp = torch.log_softmax(eta, dim=2).gather(2, y[None, :, None].expand(n, -1, 1, -1, -1))[:, :, 0]
    ll = (logp * w).flatten(2).sum(2)                                  # (n, B)
    return -(torch.logsumexp(ll, dim=0) - math.log(n)).sum() / w.sum().clamp_min(1e-12)


# ---------------------------------------------------------------- multi

def logits_tetes(sortie: torch.Tensor, n_tetes: int) -> torch.Tensor:
    """``(B, M K, H, W)`` → ``(M, B, K, H, W)``."""
    b, mk, h, w = sortie.shape
    return sortie.reshape(b, n_tetes, mk // n_tetes, h, w).transpose(0, 1)


# ---------------------------------------------------------------- pertes et prédictions par méthode

class Perte:
    """Perte d'entraînement de ``methode`` : ``perte(sortie, cible, epoch, gen)``.

    Pour ``base``, exactement ``CrossEntropyLoss(weight=poids, ignore_index=-1)`` (``epoch`` et ``gen`` ignorés)."""

    def __init__(self, methode: str, n_classes: int, poids: torch.Tensor | None = None,
                 options: dict | None = None):
        self.methode, self.n_classes, self.poids = methode, n_classes, poids
        self.options = options_completes(methode, options)
        self.ce = nn.CrossEntropyLoss(weight=poids, ignore_index=IGNORE)

    def __call__(self, sortie: torch.Tensor, cible: torch.Tensor, epoch: int = 0,
                 gen: torch.Generator | None = None) -> torch.Tensor:
        o = self.options
        if self.methode == "base":
            return self.ce(sortie, cible)
        if self.methode == "evidentielle":
            return perte_evidentielle(sortie, cible, self.poids, coef_kl_recuit(epoch, o["recuit_kl"]), o["perte"])
        if self.methode == "ssn":
            return perte_ssn(sortie, cible, self.n_classes, o["rang"], o["echantillons"], self.poids, gen)
        z = logits_tetes(sortie, o["tetes"])
        return torch.stack([self.ce(zi, cible) for zi in z]).mean()


@torch.no_grad()
def predire(methode: str, modele: nn.Module, x: torch.Tensor, options: dict | None = None,
            gen: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Prédiction d'un lot ``(B, C, H, W)``, réseau en mode évaluation, puis post-traitement hors réseau.

    Toujours ``proba`` ``(B, K, H, W)`` (probabilité moyenne, celle qui donne la segmentation). Selon la méthode :
    ``logits`` (``base``), ``vacuite`` ``(B, H, W)`` (``evidentielle``), ``membres`` ``(M, B, K, H, W)``
    (probabilités des tirages du SSN ou des têtes)."""
    o = options_completes(methode, options)
    modele.eval()
    s = modele(x)
    if methode == "base":
        return dict(logits=s, proba=torch.softmax(s, 1))
    if methode == "evidentielle":
        alpha = s + 1.0
        somme = alpha.sum(1, keepdim=True)
        return dict(proba=alpha / somme, vacuite=(alpha.shape[1] / somme)[:, 0])
    if methode == "ssn":
        membres = torch.softmax(echantillonner_ssn(s, modele.n_classes, o["rang"], o["echantillons_test"], gen), 2)
    else:
        membres = torch.softmax(logits_tetes(s, o["tetes"]), 2)
    return dict(proba=membres.mean(0), membres=membres)


# ---------------------------------------------------------------- agrégation de membres (SSN, têtes, ensemble)

def agreger_membres(membres: torch.Tensor) -> dict[str, torch.Tensor]:
    """Probabilités de M membres ``(M, K, …)`` → proba moyenne ``(K, …)`` et scores ``(…)`` dans ``[0, 1]`` :

    - ``entropie`` : entropie de la moyenne / log K (incertitude totale) ;
    - ``info_mutuelle`` : H(moyenne) − moyenne des H(membre), / log K (désaccord des membres, part épistémique) ;
    - ``desaccord`` : part des membres dont l'argmax diffère de celui de la moyenne.

    Sert au SSN (tirages), aux têtes multiples et à l'ensemble de modèles ``base`` (T24)."""
    p = membres.double().clamp(1e-12, 1.0)
    k = p.shape[1]
    moyenne = p.mean(0)
    h_moy = -(moyenne * moyenne.log()).sum(0) / math.log(k)
    h_membres = (-(p * p.log()).sum(1) / math.log(k)).mean(0)
    pred = moyenne.argmax(0)
    desaccord = (p.argmax(1) != pred[None]).double().mean(0)
    return dict(proba=moyenne, entropie=h_moy.clamp(0, 1), info_mutuelle=(h_moy - h_membres).clamp(0, 1),
                desaccord=desaccord)


# ---------------------------------------------------------------- coût (T25)

def cout(methode: str, n_bandes: int, n_classes: int, largeurs: Sequence[int] = LARGEURS,
         options: dict | None = None) -> dict:
    """Paramètres et multiplications-additions par pixel du réseau ; ``mac_hors_reseau_par_pixel`` compte le
    post-traitement du SSN (tirages : n K (r + 1) multiplications-additions par pixel, softmax non compté)."""
    o = options_completes(methode, options)
    m = construire(methode, n_bandes, n_classes, largeurs, o)
    hors = o["echantillons_test"] * n_classes * (o["rang"] + 1) if methode == "ssn" else 0
    return dict(parametres=nombre_parametres(m), mac_par_pixel=operations_par_pixel(m, n_bandes),
                mac_hors_reseau_par_pixel=float(hors))


def tableau_couts(n_bandes: int, n_classes: int, largeurs: Sequence[int] = LARGEURS, n_ensemble: int = 5) -> dict:
    """Coût de chaque méthode pour le tableau T25, ensemble de ``n_ensemble`` modèles ``base`` compris."""
    t = {m: cout(m, n_bandes, n_classes, largeurs) for m in METHODES}
    t[f"ensemble{n_ensemble}"] = {k: v * n_ensemble for k, v in t["base"].items()}
    base = t["base"]
    for v in t.values():
        v["parametres_relatifs"] = v["parametres"] / base["parametres"]
        v["mac_relatives"] = v["mac_par_pixel"] / base["mac_par_pixel"]
    return t


if __name__ == "__main__":
    import json

    print(json.dumps({"sen1floods11_13_bandes": tableau_couts(13, 2), "cloudsen12_4_bandes": tableau_couts(4, 4)},
                     indent=1))
