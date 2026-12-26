# Plan et tâches

Plan de travail tiré de [cadrage.md](cadrage.md). Rien n'est commencé. `@toi` : décision ou action du responsable ;
`@ia` : un agent peut la faire et la vérifier seul ; `@attente(...)` : dépend d'un tiers ou du matériel. Taille :
S (< 1 h), M (une demi-journée), L (plusieurs jours).

Les tâches d'une phase partent sur le suivi quand la phase précédente est close.

Protocoles, critères d'arrêt fixés avant mesure et lots d'implémentation : [protocoles-experimentaux.md](protocoles-experimentaux.md).

## Phase 0 — Décisions de cadrage

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T01 | ✅ Carte et chaîne : Kria KV260, FINN + Brevitas (INT4/INT8 sur carte) et Vitis AI DPU (INT8) | @toi | S |
| T02 | ✅ Jeux de départ : Sen1Floods11 et CloudSEN12+ dès le départ | @toi | S |
| T03 | ✅ Calcul : CPU local pour les petits U-Net, Colab + Drive pour les ensembles, les modèles de fondation et FLAIR | @toi | S |
| T04 | ✅ Ordre des axes : A, puis B et C sur ses modèles, D en parallèle | @toi | S |
| T05 | ✅ Autonomie : phases 1 à 3 sans validation intermédiaire, arrêt à T33 et avant la carte | @toi | S |
| T06 | Lire les deux articles qui pèsent sur la nouveauté de A : Myojin 2020 (accès éditeur) et Nurzhakyp 2026 (accès libre) ; dire si A reste neuf | @toi | M |

## Phase 1 — Données et environnement

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T10 | ✅ Lire licences et accès de Sen1Floods11, CloudSEN12+, 95-Cloud, WorldFloods, FLAIR, PASTIS ; noter dans `docs/donnees.md` | @ia | M |
| T11 | ✅ Environnement Python (PyTorch, Brevitas, rasterio, torchgeo) aux versions figées | @ia | S |
| T12 | ✅ Télécharger Sen1Floods11 (images et masques) dans `data/raw/` | @ia | M |
| T12b | ✅ Télécharger CloudSEN12+ dans `data/raw/` (patchs `high` seulement, voir `docs/donnees.md`) ; en file de calcul. Fait le 23/12 : 10 000 patchs 509, sans échec | @ia | M |
| T13 | ✅ Split par région pour chacun des deux jeux : une région entière tenue à l'écart pour le test, avec un test qui refuse une tuile présente dans deux splits | @ia | S |
| T14 | ✅ Statistiques des deux jeux (images de CloudSEN12+ comptées par le cron à leur arrivée) : bandes, classes, déséquilibre, tuiles sans label (compléter `tools/stats_donnees.py` et `docs/rapport-donnees/`) | @ia | S |
| T15 | ✅ Archives Drive des jeux (skill drive-data-archives ; Sen1Floods11 envoyé, CloudSEN12+ après T12b) et gabarit de notebook Colab avec reprise | @ia | M |
| T10 | Lire licences et accès de Sen1Floods11, CloudSEN12+, 95-Cloud, WorldFloods, FLAIR, PASTIS ; noter dans `docs/donnees.md` | @ia | M |
| T11 | Environnement Python (PyTorch, Brevitas, rasterio, torchgeo) aux versions figées | @ia | S |
| T12 | Télécharger Sen1Floods11 (images et masques) dans `data/raw/` | @ia | M |
| T12b | Télécharger CloudSEN12+ dans `data/raw/` | @ia | M |
| T13 | Split par région pour chacun des deux jeux : une région entière tenue à l'écart pour le test, avec un test qui refuse une tuile présente dans deux splits | @ia | S |
| T14 | Statistiques des deux jeux : bandes, classes, déséquilibre, tuiles sans label (compléter `tools/stats_donnees.py` et `docs/rapport-donnees/`) | @ia | S |
| T15 | Archives Drive des jeux (skill drive-data-archives) et gabarit de notebook Colab avec reprise, si T03 le prévoit | @ia | M |
| T16 | Relire le pipeline de données et le split | @toi | S |

## Phase 2 — Axe A en FP32

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T20 | ✅ U-Net compact sans attention, FP32 : mIoU sur validation et sur la région tenue à l'écart. Sen1Floods11 : IoU eau 84,4 % sur le test officiel (MNDWI 68,3 %) ; hors région Bolivie 81,1 %, Paraguay 65,3 % (`docs/protocoles-experimentaux.md`, section 2) | @ia | M |
| T21 | Métriques communes : mIoU, ECE, AUROC de détection d'erreurs, courbe risque-couverture, au pixel et à l'image, avec tests | @ia | M |
| T22 | ✅ Scores d'incertitude sans réentraînement : 1 − probabilité maximale, entropie ; temperature scaling (Sen1Floods11, modèles de graine 0, tableau partiel dans `docs/protocoles-experimentaux.md`, section 2) | @ia | S |
| T23 | Méthodes entraînées : SSN, tête évidentielle, sorties multiples | @ia | L |
| T24 | Ensemble de 5 comme borne haute | @ia | M |
| T25 | Tableau FP32 : qualité, détection d'erreurs, coût en paramètres et en opérations | @ia | S |

## Phase 3 — Axe A quantifié, en émulation

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T30 | Quantization-aware training INT8 et INT4 (Brevitas) de chaque méthode de T20 à T23, avec son témoin FP32 affiné de la même façon (décision du 25/12, `--depuis` sans `--bits`). Code prêt le 24/12 (`satseg/quantif.py`, `--bits`, `--depuis`) ; modèles de base de graine 0 faits (tâche 43b2, INT4 à moins de 4 points de mIoU du FP32) ; CloudSEN12+ dans `notebooks/colab_cs12.ipynb`, le reste de Sen1Floods11 après L5 | @ia | L |
| T31 | Même tableau qu'en T25 pour INT8 et INT4 ; classement des méthodes d'incertitude par précision. Début (base, graine 0, Sen1Floods11) dans `docs/protocoles-experimentaux.md`, section 5 | @ia | M |
| T32 | Appliquer le critère d'arrêt : le classement change-t-il entre FP32 et INT4 ? Note dans `docs/resultats-a.md`. Outil prêt le 25/12 (`tools/p1_critere.py`), en attente des sorties de Colab | @ia | S |
| T33 | Décider : continuer A sur carte, ou passer à B. Jeu et règle fixés le 23/12 : CloudSEN12+ hors région, au moins 4 paires inversées sur 21 dont une nette (protocoles, P1) | @toi | S |

## Phase 4 — Axe A sur carte

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T40 | Chaînes de synthèse pour le U-Net de base : FINN pour INT4/INT8, Vitis AI pour l'INT8 sur DPU | @ia | L |
| T41 | Mettre la KV260 en route et la relier au PC | @attente(KV260, partagée avec un autre projet) | M |
| T42 | Qualité remesurée sur la carte : écart avec l'émulation, par méthode | @ia | M |
| T43 | Latence, énergie, ressources de chaque méthode d'incertitude | @ia | M |
| T44 | Test sur un autre capteur ou une autre région (prépare C) | @ia | M |
| T45 | Relire les résultats de A et choisir la forme de publication | @toi | S |

## Phase 5 — Axe B, distillation

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T50 | Professeur : meilleur FP32 de A, ou modèle de fondation affiné sur le même jeu | @ia | L |
| T51 | Élève U-Net compact entièrement entier, distillé, en INT8 puis INT4 | @ia | L |
| T52 | Robustesse de l'élève sur la région tenue à l'écart et détection d'erreurs | @ia | M |
| T53 | Élève sur carte (réutilise T40 à T43) | @ia | M |

## Phase 6 — Axe C, nouveau capteur

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T60 | Choisir le capteur cible : Landsat 8/9 (95-Cloud) ou Sentinel-2 dégradé à la résolution d'un petit satellite | @toi | S |
| T61 | Mesurer la chute de qualité sans adaptation | @ia | M |
| T62 | Réentraîner la tête seule avec 1, 2, 4, 8, 16 images annotées ; comparer au réentraînement complet | @ia | L |
| T63 | Effet de l'adaptation sur la détection d'erreurs | @ia | M |

## Phase 7 — Axe D, FLAIR

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T70 | Licence et téléchargement d'un sous-ensemble de FLAIR | @ia | M |
| T71 | U-Net (encodeur ResNet) avec 100 % et 10 % des labels | @ia | L |
| T72 | Modèle de fondation, encodeur gelé puis affiné, mêmes proportions | @ia | L |
| T73 | Tableau qualité / coût d'entraînement / coût d'inférence | @ia | S |

## Phase 8 — Base d'articles et synthèse

| Id | Tâche | Qui | Taille |
|---|---|---|---|
| T80 | Rédiger les fiches des articles de la base `satellite` | @ia | M |
| T81 | Déposer dans la base les PDF hors arXiv (liste dans `docs/litterature.md`) | @toi | M |
| T82 | Carte des questions ouvertes de la base ; mettre à jour la nouveauté de chaque axe | @ia | M |
| T83 | Synthèse des résultats des quatre axes | @ia | M |
