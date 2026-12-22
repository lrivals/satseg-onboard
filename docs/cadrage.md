# Cadrage

Synthèse du cadrage de départ (22/12/2026). Tout ce qui suit est une intention, rien n'est encore mesuré. La
littérature et ses limites sont dans [litterature.md](litterature.md).

## Constat

La segmentation d'images satellite « classique » est un terrain bien occupé. Les questions ouvertes portent sur le
déploiement à bord :

- tenir dans un budget matériel (FPGA, quelques watts) ;
- résister au changement de capteur ou de région ;
- savoir quand la prédiction est fausse.

Les travaux trouvés traitent ces trois questions séparément. Le projet cherche à les réunir, avec des mesures faites
sur la carte et non en émulation.

## Les quatre axes

| Axe | Question | Nouveauté | Risque | Rôle dans le projet |
|---|---|---|---|---|
| **A. Segmentation qui signale ses erreurs** | Mesurée sur carte, la quantification dégrade-t-elle la détection d'erreurs plus vite que le mIoU ? | moyenne à forte | moyen | axe principal |
| **B. Distillation vers un modèle entier** | Un petit CNN INT8/INT4 garde-t-il la robustesse d'un grand modèle ? | moyenne | faible à moyen | repli si A donne un résultat négatif ; réutilise les modèles et mesures de A |
| **C. Adaptation à un nouveau capteur** | Combien d'images annotées faut-il si seule la tête est réentraînée ? | moyenne | moyen | prolonge le décalage de capteur de A |
| **D. Occupation du sol en France (FLAIR)** | Que vaut un modèle de fondation face à U-Net ? | faible | faible | indépendant, sans FPGA ; banc d'essai rapide de la chaîne d'entraînement |

Ordre proposé : A d'abord. B et C réutilisent ses modèles, ses données et son banc de mesure. D peut avancer en
parallèle car il ne dépend ni de la carte ni de A.

### À éviter

- Un simple portage de U-Net pour les nuages sur FPGA : déjà fait (Cratere 2025, Kněžík 2025, Nurzhakyp 2026).
- Préentraîner son propre modèle de fondation : calcul coûteux, modèles ouverts disponibles.
- Une énième adaptation de SAM : créneau très chargé.

## Axe A : protocole

L'effet de la quantification sur la confiance est déjà étudié en classification, avec des conclusions divergentes
(Kuang 2023, Ferianc 2021). L'apport tient à quatre points réunis, qu'aucun travail trouvé ne combine :

1. segmentation dense ;
2. décalage de capteur ou de région ;
3. mesure sur FPGA, pas en émulation (Nurzhakyp 2026 : 13,92 points de Jaccard perdus en plus sur la carte) ;
4. coût matériel de l'incertitude.

| Élément | Choix |
|---|---|
| Données | Sen1Floods11 (petit, masques d'eau) pour démarrer ; CloudSEN12+ (10 000 patchs Sentinel-2) pour comparer à Kněžík 2025 |
| Test | une région entière tenue à l'écart de l'entraînement |
| Modèle | U-Net compact sans attention (les couches d'attention exigent du flottant avec les chaînes d'outils FPGA courantes) |
| Incertitude | 1 − probabilité maximale (référence), entropie, SSN, évidentiel, sorties multiples ; ensemble de 5 comme borne haute |
| Précision | FP32, INT8, INT4 en quantization-aware training |
| Qualité | mIoU, ECE, AUROC de détection d'erreurs, courbe risque-couverture ; au pixel et à l'image |
| Matériel | latence, énergie, ressources (LUT, BRAM, DSP) ; qualité remesurée sur la carte |

**Critère d'arrêt.** Si le classement des méthodes d'incertitude ne change pas entre FP32 et INT4, l'axe A devient
un résultat négatif court et B prend le relais.

**Contrainte de chaîne d'outils.** Un DPU Vitis AI ne fait que de l'INT8. L'INT4 sur carte passe par
Brevitas + FINN (flot de données). Le choix de la carte et de la chaîne décide donc ce qui est mesurable sur carte.

## Axe B : distillation

Professeur : meilleur modèle FP32 de A, ou modèle de fondation (Prithvi, TerraMind) affiné. Élève : U-Net compact
entièrement entier (INT8 puis INT4). Mesures : écart de mIoU, robustesse sur la région ou le capteur tenu à l'écart,
qualité de la détection d'erreurs de l'élève. Référence : Schmalstieg 2026 (distillation de Prithvi, sans FPGA ni
accélérateur entier).

## Axe C : adaptation à un nouveau capteur

Entraîner sur Sentinel-2, tester sur un autre capteur ou une autre résolution (Landsat 8/9, Sentinel-2 dégradé à
la résolution d'un capteur de petit satellite). Ne réentraîner que la tête avec 1, 2, 4, 8, 16 images annotées.
Courbe qualité / nombre d'images, comparée au réentraînement complet. Références : Mateo-Garcia 2023 (quatre images),
Du 2025 (−46,7 % de mIoU), Szywala 2026.

## Axe D : FLAIR

U-Net (encodeur ResNet) contre un modèle de fondation affiné (Prithvi, TerraMind, DINOv3) sur FLAIR, avec 100 % et
10 % des labels, encodeur gelé et affinage complet (les deux régimes changent le classement : GEO-Bench-2). Coût
d'entraînement et d'inférence relevé.

## Jeux de données

Licences et accès à vérifier avant tout téléchargement.

| Jeu | Contenu | Axes |
|---|---|---|
| Sen1Floods11 | Sentinel-1/2, masques d'eau, sous-ensemble annoté à la main | A, B, C |
| CloudSEN12+ | 10 000 patchs Sentinel-2, nuages | A, C |
| 95-Cloud / 38-Cloud | Landsat 8, nuages | C (autre capteur) |
| WorldFloods | Sentinel-2, inondations | A, B (comparaison) |
| FLAIR (IGN) | aérien 20 cm + séries Sentinel-2, France | D |
| PASTIS | séries temporelles de cultures, France | D, incertitude (comparaison avec Rey 2025) |

## Calcul

Petits U-Net entraînés sur CPU (22 threads, 62 Go, pas de GPU) ; ensembles, modèles de fondation et affinage FLAIR
sur GPU (Colab, avec jeux archivés sur le Drive). Synthèse et mesures matérielles sur une **Kria KV260** : FINN +
Brevitas pour l'INT4 et l'INT8 sur carte (flot de données), DPU Vitis AI pour un INT8 comparable aux travaux sur DPU.

## Décisions (22/12/2026)

| Sujet | Décision |
|---|---|
| Carte et chaîne (T01) | Kria KV260 ; FINN + Brevitas pour INT4 et INT8 sur carte ; DPU Vitis AI pour l'INT8 comparable à Nurzhakyp 2026 |
| Jeux de départ (T02) | Sen1Floods11 et CloudSEN12+ dès le départ : Sen1Floods11 pour la mise au point, CloudSEN12+ pour la comparaison avec Kněžík 2025 |
| Calcul (T03) | CPU local pour les petits U-Net ; Colab + Drive pour les ensembles, les modèles de fondation et FLAIR |
| Ordre des axes (T04) | A d'abord ; B et C sur ses modèles ; D en parallèle |
| Autonomie (T05) | phases 1 à 3 menées sans validation intermédiaire ; arrêt au critère T33 et avant tout travail sur la carte |
