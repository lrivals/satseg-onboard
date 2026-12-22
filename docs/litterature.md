# Segmentation d'images satellite par IA : littérature et axes de projet

*22 décembre 2026*

## Constat

Sur imagerie satellite, la segmentation « classique » est un terrain bien occupé. Les questions encore ouvertes portent sur le déploiement : tenir dans un budget matériel, résister au changement de capteur, et savoir quand la prédiction est fausse. Dans les articles trouvés, ces trois questions sont presque toujours traitées séparément.

Mention **(non lu en intégralité)** : seul le résumé ou un extrait a été lu. Les articles sans mention ont été lus via un compte rendu automatique de leur texte.

## Ce que montre la littérature

### Modèles de fondation contre U-Net

Un U-Net reste une référence difficile à battre, donc indispensable dans tout protocole. [Marsocci 2024](https://doi.org/10.48550/arXiv.2412.04204) (PANGAEA, preprint) gèle les encodeurs : U-Net entraîné de zéro figure dans les deux premiers sur 6 jeux de données sur 11 avec tous les labels, et sur 2 seulement avec 10 % des labels.

[Simumba 2025](https://doi.org/10.48550/arXiv.2511.15658) (GEO-Bench-2, preprint) affine tout le réseau et nuance ce résultat : aucun modèle ne domine partout. Les modèles spécialisés (TerraMind, Prithvi, Clay) gagnent quand le multispectral compte ; ConvNeXt et DINOv3 sont devant en RGB haute résolution. L'article dit ne pas évaluer l'incertitude.

**Lecture critique.** Les deux protocoles ne sont pas comparables (encodeur gelé contre fine-tuning complet). Selon GEO-Bench-2, plus de 20 % des paires de modèles changent d'ordre entre les deux régimes.

### Compression et embarqué

| Article | Modèle | Plateforme | Précision | Qualité | Vitesse | Puissance | Données |
|---|---|---|---|---|---|---|---|
| [Cratere 2025](https://doi.org/10.1109/JMASS.2025.3533018) | U-Net élagué, 1,94 M → 26,6 k paramètres | Ultra96-V2, Vitis AI (DPU) | INT8 | accuracy 98,46 → 98,04 % | 37,45 FPS (tuiles 256×256) | 2,4 à 3 W | 16 scènes Sentinel-2 |
| [Kněžík 2025](https://doi.org/10.48550/arXiv.2509.20991) (preprint, accepté à EDHPC 2025) | U-Net modifié sans skip connections + module CPU | Zynq 7000 / UltraScale+, FINN, Brevitas | 4 bits (8 bits aux extrémités) | mIoU 69,42 → 68,48 | 324 ms sur FPGA (512×512) | non donnée | L8-Biome, CloudSEN12+, KappaSet |
| [Nurzhakyp 2026](https://doi.org/10.1109/access.2026.3735017) (non lu en intégralité) | U-Net | ZCU102, Vitis AI 3.0 (DPU) | INT8 | perte de 4 à 6 points de Jaccard sur 95-Cloud en quantification simple | env. 203 ms | env. 10 à 27× plus d'images par watt que le CPU ARM, selon le modèle | 95-Cloud, GhalamClouds |
| [Schmalstieg 2026](https://doi.org/10.48550/arXiv.2609.20441) (preprint) | EfficientViT-B0 0,7 M, distillé de Prithvi 300 M | Jetson Xavier NX | INT8/FP16 mixte | écart ≤ 0,4 pt d'IoU avec le professeur sur WorldFloods | 4,94 ms (512×512) | non relevée | Sen1Floods11 + 2 500 images pseudo-annotées |
| [Du 2025](https://doi.org/10.48550/arXiv.2512.01181) (preprint) | ViT compressé env. 16×, 1,2 Go → 73 Mo | IMAGIN-e (ISS) ; Myriad 2 au sol | FP16 | perte ≤ 0,21 pt en FP32 → FP16 | env. 5,5 s par tuile | pic à 7,26 W (banc HyperScout-2) | nuages, inondations, etc. |

**Lecture critique.**

- Ces lignes ne se classent pas entre elles : tailles de tuile, tâches et métriques diffèrent.
- Les labels de Cratere viennent des classes SCL, un masque produit automatiquement. L'accuracy mesure donc un accord avec un autre algorithme. De plus, l'évaluation des modèles image porte sur 500 tuiles.
- Kněžík n'a pas optimisé le repliement pour UltraScale+, d'où une latence identique sur les deux cartes.
- Nurzhakyp signale un piège majeur : l'INT8 émulé sur PC ne prédit pas le résultat sur DPU (13,92 points de Jaccard perdus en plus pour MobileNetV3 sur 95-Cloud). Il faut donc mesurer sur carte.
- Schmalstieg indique que les couches d'attention exigent du flottant avec sa chaîne d'outils, et n'a testé ni FPGA ni accélérateur entier.

[Wang 2026](https://doi.org/10.48550/arXiv.2607.03760) (GeoSAM-Lite, preprint, non lu en intégralité) propose un SAM allégé sans prompt pour l'embarqué.

### Écart entre entraînement et capteur réel

Un modèle entraîné sur Sentinel-2 peut s'effondrer sur un autre capteur. Du 2025 mesure une baisse de 46,7 % du mIoU en segmentation de nuages lors du passage à Kanyini (75 m), alors que la détection d'inondations s'améliore légèrement.

[Mateo-Garcia 2023](https://doi.org/10.1038/s41598-023-34436-w) a réentraîné un modèle avec quatre images annotées du capteur embarqué, puis l'a renvoyé en orbite. [Szywala 2026](https://doi.org/10.48550/arXiv.2610.11735) (IRT Saint Exupéry, preprint) rapporte un écart semblable sur Φsat-2, corrigé par réentraînement, mais avec 16 scènes d'entraînement et 8 de test.

L'apprentissage incrémental existe déjà pour cette tâche : [Tasar 2019](https://doi.org/10.1109/JSTARS.2019.2925416) (non lu en intégralité), [Lenczner 2022](https://doi.org/10.48550/arXiv.2201.01029) (preprint, non lu en intégralité), [Marsocci 2022](https://doi.org/10.48550/arXiv.2205.11319) (preprint, non lu en intégralité) et [Wu 2026](https://doi.org/10.48550/arXiv.2604.03212) (ProtoFlow, preprint, non lu en intégralité).

### Incertitude et détection d'erreurs

[Rey 2025](https://doi.org/10.48550/arXiv.2510.19586) (preprint) compare modèles déterministes, ensembles et Stochastic Segmentation Networks (SSN) :

- 1 − probabilité maximale fait mieux que l'entropie pour repérer les erreurs ;
- les ensembles sont les meilleurs quand on rejette les pixels incertains, les SSN arrivent deuxièmes avec environ 1,01× les paramètres, contre 5× pour l'ensemble ;
- la détection d'erreurs au pixel reste faible, l'échelle de l'image est plus exploitable.

[Gonzalez-Calabuig 2025](https://doi.org/10.48550/arXiv.2511.10370) (SHRUG-FM, preprint accepté à CVPR EarthVision 2026) combine détection hors distribution et incertitude, sur une seule tâche (804 images de brûlis) et sans mesure matérielle.

Sur FPGA, [Chen 2024](https://doi.org/10.48550/arXiv.2406.14593) (preprint) accélère des réseaux bayésiens à sorties multiples : 0,89 ms et 4,383 W, mais pour LeNet sur MNIST. La segmentation n'est pas évaluée. [Myojin 2020](https://doi.org/10.1007/978-3-030-61616-8_3) (non lu en intégralité) applique déjà du MC Dropout binarisé sur FPGA à des images satellite de navires : c'est l'antériorité à lire en premier.

### Quantification et incertitude : l'antériorité à connaître

L'effet de la quantification sur la confiance est déjà étudié, mais les travaux trouvés portent sur la classification ou la régression, et leurs conclusions divergent.

| Article | Tâche | Résultat |
|---|---|---|
| [Kuang 2023](https://doi.org/10.48550/arXiv.2309.13866) (atelier ICCV, non lu en intégralité) | CIFAR-100, PathMNIST | la calibration se dégrade avec la précision, surtout avec des activations 4 bits |
| [Ferianc 2021](https://doi.org/10.48550/arXiv.2102.11062) (UAI) | MNIST, CIFAR-10, régression | l'incertitude des réseaux bayésiens résiste ; effondrement sur CIFAR-10 à 4 bits ou moins en activation |
| [Xia 2021](https://doi.org/10.48550/arXiv.2111.08163) (atelier NeurIPS, non lu en intégralité) | CIFAR-100, ImageNet | les prédictions peu confiantes sont celles qui changent le plus après quantification |
| [Singhal 2024](https://doi.org/10.48550/arXiv.2403.01076) (preprint, non lu en intégralité) | vision, modèle préentraîné | utilise l'incertitude pour écarter les prédictions douteuses d'un réseau quantifié |

Côté segmentation satellite, l'incertitude est étudiée sans matériel : [Dechesne 2021](https://doi.org/10.3390/rs13193836) (Bayesian U-Net, CNES, non lu en intégralité) et [Raj 2026](https://doi.org/10.1109/iciet70550.2026.11712637) (SegFormer évidentiel en une seule passe, non lu en intégralité). [Ferianc 2021b](https://doi.org/10.1007/978-3-030-86365-4_39) (ComBiNet, non lu en intégralité) propose un réseau bayésien compact de segmentation, 0,7 M de paramètres pour la version S, et renvoie les mesures matérielles à de futurs travaux.

À lire aussi : [Ekim 2024](https://doi.org/10.48550/arXiv.2412.13394) (preprint, non lu en intégralité) et [Kondylatos 2025](https://doi.org/10.48550/arXiv.2503.07082) (accepté à ICCV 2025, non lu en intégralité).

## Axes proposés

| Axe | Question | Nouveauté probable | Risque |
|---|---|---|---|
| **A. Segmentation FPGA qui signale ses erreurs** | En segmentation, la quantification mesurée sur carte dégrade-t-elle la détection d'erreurs plus vite que le mIoU ? | moyenne à forte | moyen |
| **B. Distillation vers un modèle 100 % entier** | Un petit CNN garde-t-il la robustesse du professeur en INT8/INT4 ? | moyenne | faible à moyen |
| **C. Adaptation légère à un nouveau capteur** | Combien d'images annotées faut-il en ne mettant à jour que la tête ? | moyenne | moyen |
| **D. Occupation du sol en France** | Que vaut un modèle de fondation contre U-Net sur FLAIR ? | faible | faible |

### Axe A, protocole

La question seule n'est plus neuve en classification. L'apport tient à quatre points réunis : segmentation dense, décalage de capteur ou de région, mesure sur FPGA et non en émulation, coût matériel de l'incertitude. Aucun travail trouvé ne réunit les quatre.

1. **Données.** Sen1Floods11 (petit, masques eau) ou CloudSEN12+ (10 000 patchs Sentinel-2).
2. **Modèle.** U-Net compact sans attention.
3. **Incertitude.** 1 − probabilité maximale, SSN, évidentiel, sorties multiples, ensemble de 5 comme borne haute.
4. **Quantification.** FP32, INT8, INT4 en quantization-aware training.
5. **Mesures.** mIoU, ECE, courbe risque-couverture, puis latence, énergie et ressources. Refaire les mesures de qualité sur la carte, pas seulement en émulation.
6. **Décalage.** Tester sur une région ou un capteur absent de l'entraînement.

Critère d'arrêt : si le classement des méthodes d'incertitude ne change pas entre FP32 et INT4, l'axe devient un résultat négatif court, et B prend le relais.

### À éviter

- Un simple portage de U-Net pour les nuages sur FPGA : Cratere 2025, Kněžík 2025 et Nurzhakyp 2026 l'ont déjà fait.
- Préentraîner son propre modèle de fondation : coût de calcul élevé et modèles ouverts déjà disponibles.
- Une énième adaptation de SAM : le créneau est très chargé, et [Li 2025](https://doi.org/10.48550/arXiv.2512.08730) (SegEarth-OV3, preprint, non lu en intégralité) utilise déjà SAM 3 sans entraînement.

## Données

| Jeu | Contenu | Usage |
|---|---|---|
| Sen1Floods11 | 252 images annotées à la main citées par Schmalstieg 2026 | démarrage rapide, axes A et B |
| CloudSEN12+ | 10 000 patchs Sentinel-2 | axe A, comparaison avec Kněžík 2025 |
| [FLAIR](https://doi.org/10.48550/arXiv.2310.13336) (Garioud 2023, NeurIPS D&B, non lu en intégralité) | IGN, aérien 20 cm + séries Sentinel-2, 817 km² | axe D |
| PASTIS | env. 2 433 séries temporelles, 18 cultures, France | incertitude, comparaison avec Rey 2025 |

## Revue à lire en premier

[Leonard 2026](https://doi.org/10.1145/3800686) (ACM Computing Surveys) recense 66 expériences d'apprentissage automatique sur FPGA pour l'observation de la Terre. L'INT8 y représente la moitié des implémentations.

Ses lacunes identifiées appuient deux axes :

- **Axe A.** Une seule étude recensée quantifie l'incertitude (Myojin 2020), et les auteurs proposent de rejeter les prédictions trop peu confiantes à bord.
- **Axe B.** La distillation n'apparaît que dans une étude, et la réponse aux catastrophes reste inexplorée sur FPGA.

## Coverage

Les articles ont été lus sous forme de comptes rendus automatiques ou d'extraits : vérifier un chiffre exact dans l'article avant de le reprendre. Recherches faites sur le web, Lacuna Research, OpenAlex et SciSpace ; les preprints des dernières semaines peuvent manquer. Les textes complets de Nurzhakyp 2026 et de Myojin 2020 n'ont pas été lus, or ils pèsent sur la nouveauté de l'axe A.
