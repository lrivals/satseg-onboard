# Protocoles expérimentaux

*23 décembre 2026. Plan seulement : rien n'est entraîné ni mesuré ici.*

Ce document part de l'état de l'art, de l'état du projet et des jeux de données, puis fixe cinq protocoles et l'ordre
des lots qui les réalisent. Chaque critère de succès et d'arrêt est fixé **avant** la mesure. Les chiffres viennent
soit d'un article cité, soit d'un fichier du projet nommé à côté. Les coûts de calcul sont des estimations de ce plan,
non mesurées, à recaler par le lot L1.

Abréviations :

- **MSP** : 1 − probabilité maximale, le score d'incertitude de référence.
- **ECE** : expected calibration error (15 intervalles, sur les pixels valides).
- **AUROC** : aire sous la courbe ROC de détection d'erreurs (pixel bien ou mal classé).
- **AURC** : aire sous la courbe risque-couverture.
- **E-AURC** : AURC moins celle d'un détecteur parfait de même exactitude. Elle sert à comparer deux modèles qui ne
  font pas le même nombre d'erreurs.
- **QAT** : quantization-aware training.
- **CRC** : conformal risk control.

## 1. Ce que dit l'état de l'art pour ce projet

Les lacunes A1 à D3 sont celles de la carte des manques de la base d'articles du projet. Elles sont rappelées en
une ligne à chaque point.

1. **Les segmenteurs quantifiés mesurés sur carte ne rapportent que l'exactitude et le débit**, jamais la
   calibration ni la détection d'erreurs (Nurzhakyp 2026, *On-Board Cloud Segmentation on Xilinx ZCU102* ;
   Kněžík 2025, *Fast-SEnSeI*, arXiv:2509.20991 ; Cratere 2025). La revue de C. Léonard et al. 2025 (*FPGA-Enabled Machine
   Learning Applications in Earth Observation*, arXiv:2506.03938) ne recense qu'une étude d'incertitude sur FPGA,
   Myojin 2020, non lue.
   → **A1** (détection d'erreurs d'un segmenteur quantifié sur carte) et **A4** (coût matériel de l'incertitude).
2. **L'émulation ne prédit pas la carte.** Sur DPU ZCU102, MobileNetV3 quantifié en PTQ passe de 80,15 % de
   Jaccard en émulation à 66,23 % sur la carte (95-Cloud), et l'émulation inverse l'ordre des modes de
   quantification (Nurzhakyp 2026, §IV-A et IV-B). Personne ne dit si cet écart touche aussi la confiance.
   → **A2** (écart émulation / carte).
3. **L'effet de la quantification sur la confiance n'est connu qu'en classification, et les résultats divergent.**
   - Ferianc 2021 (arXiv:2102.11062) : pas de perte notable à 8 bits, effondrement vers 4 bits d'activation.
   - Kuang 2023 (arXiv:2309.13866) : la calibration se dégrade, surtout avec des activations à 4 bits.
   - Gu 2026 (*Precision-Induced Miscalibration*) : ResNet-50 sur ImageNet passe de 3,21 % d'ECE en FP32 à 12,34 %
     en INT8 PTQ, ramenée à 4,56 % par une correction de température sans données (Tables 2 et 13).

   Ces chiffres ne se transposent pas à la segmentation.
   → **A3** (effet de la quantification sur la confiance).
4. **Quel détecteur prendre comme référence.** Rey 2025 (*Uncertainty evaluation of segmentation models for Earth
   observation*, arXiv:2510.19586, PASTIS, 3 graines) trouve que :
   - MSP repère mieux les erreurs que l'entropie ;
   - les ensembles sont les meilleurs pour rejeter des pixels, et les SSN arrivent deuxièmes avec environ
     1,01 fois les paramètres ;
   - la détection d'erreurs au pixel reste faible, et l'échelle de l'image est plus exploitable.

   D'où les références de P1 et une décision prise à l'échelle de la tuile (P2).
   → **A1** et **A4**.
5. **Sous décalage, la confiance reste haute alors que l'exactitude s'effondre.**
   - Hors saison, l'ECE d'un Prithvi de segmentation de cultures passe de 0,004 à 0,401 (Kolluru 2026,
     arXiv:2610.08810, §3.2).
   - Un temperature scaling calé sur des données propres ne corrige rien sous décalage : ECE de 0,400 avant,
     0,403 après (Lehmann 2026, *Beyond Accuracy*, arXiv:2608.16614, §IV-E, en classification).

   Un détecteur d'erreurs se valide donc sur des données décalées.
   → **A5** (incertitude sous décalage cumulé à la quantification).
6. **La prédiction conforme est absente du corpus.** C'est la méthode qui fixe un seuil de rejet sur des données
   réservées pour garantir un taux d'erreur. La section incertitude de l'état de l'art le note. Les références de
   méthode sont hors de la base : Angelopoulos et Bates 2021 (*A Gentle Introduction to Conformal Prediction*,
   arXiv:2107.07511) et Angelopoulos et al. 2022 (*Conformal Risk Control*, arXiv:2208.02814).
   → lacune nouvelle, hors de la carte A1 à D3 : une garantie de risque à bord survit-elle à la quantification et
   au décalage ? (P2).
7. **L'ampleur d'un changement de capteur est imprévisible.** En passant de Sentinel-2 à Kanyini, la mIoU des nuages
   chute de 46,7 % alors que celle des inondations gagne 3,4 % (Du 2025, arXiv:2512.01181, §2.2). Aucun jeu du corpus
   ne combine décalage de région et de capteur pour une même tâche (section jeux de l'état de l'art).
   → **C2** (causes du décalage de capteur) et **A5** (P3).
8. **Distillation.** Les élèves de Schmalstieg 2026 (arXiv:2609.20441) restent à moins de 2 points d'IoU du
   professeur Prithvi. L'élève à attention ne passe pas en INT8 complet. Personne ne mesure la calibration de
   l'élève, et le taux de fausses alarmes de l'élève quantifié se contredit dans le même article : 4,8 % puis 9,6 %
   dans un tableau, « moins d'un point » dans le texte.
   → **B1** (élève entier sur FPGA), **B2** (fausses alarmes de l'élève quantifié) et **B3** (calibration de
   l'élève) (P5).
9. **Hygiène de protocole.** Les écarts de quelques points entre modèles ne se lisent qu'avec plusieurs graines et
   un protocole fixé, et la variance entre graines est rarement rapportée (Corley 2026, *No One Knows the State of
   the Art in Geospatial Foundation Models*, arXiv:2605.12678).
   → **D3** (répétitions), et toutes les graines de ce plan.

## 2. Où en est le projet

**Fait (phases 0 et 1, début de la phase 2), au 24/12/2026.**

- Décisions de cadrage : KV260, FINN + Brevitas et Vitis AI, deux jeux de départ, CPU et Colab
  (`docs/cadrage.md`, section Décisions).
- Licences des six jeux lues (`docs/donnees.md`) :
  - CloudSEN12+ : CC0 ;
  - Sen1Floods11 : aucune licence publiée ;
  - 95-Cloud : CC0 ;
  - 38-Cloud : « Unknown » sur Kaggle ;
  - WorldFloods : CC BY-NC 4.0 ;
  - FLAIR : Etalab 2.0 ;
  - PASTIS : CC BY 4.0.
- Environnement figé : torch 2.15.0+cpu, Brevitas 0.13.4, la version que clone la branche `main` de FINN
  (`docs/environnement.md`).
- Sen1Floods11, sous-ensemble annoté à la main : 446 puces (S1, S2, masques), 1,7 Go dans `data/raw/sen1floods11/`
  (`docs/donnees.md`, section T12). Archivé sur le Drive (`docs/taches.md`, T15).
- CloudSEN12+ : les 10 000 patchs `high` 509 × 509, sans échec (tâche du 23/12, terminée à 22 h 29), 15 Go, sur le
  PC seulement (`docs/data-drive.md`). Les 847 patchs `high` 2000 × 2000 ne sont pas téléchargés.
- 38-Cloud (17 Go) et le complément 95-Cloud (18 Go) téléchargés (`docs/donnees.md`).
- Découpages par région (`data/splits/*_region.csv`, compte dans `docs/rapport-donnees/chiffres.json`) :
  - Sen1Floods11 : 213 puces en train, 75 en val, 76 en test et 82 en test hors région (Bolivie et Paraguay) ;
  - CloudSEN12+, patchs 509 lus par le chargeur : 8 095 en train, 485 en val, 925 en test et 495 en test hors
    région (Océanie, 99 sites). Les CSV comptent aussi les 847 patchs 2000 × 2000 (10 847 lignes) ; le chargeur
    les écarte d'après les métadonnées.
- Statistiques et rapport de données (`tools/stats_donnees.py`, `docs/rapport-donnees/`), régénérés par le cron
  sur CloudSEN12+ complet.
- Chargeurs (L1), métriques et prédiction conforme (L2), U-Net compact et boucle d'entraînement (L3), scores sans
  réentraînement et temperature scaling (L4), code de L5 (méthodes entraînées, ensemble), P2 (L7). Le chargeur
  CloudSEN12+ est vérifié sur les vrais fichiers (noms de bandes, bordure 509 → 512 en bas et à droite, classes),
  environ 29 ms de lecture par patch.
- 189 tests passent, 4 sautés (`pytest`, 25/12/2026).

**Premiers résultats (T20, U-Net compact FP32, Sen1Floods11, 13 bandes, graine 0).** 538 066 paramètres,
49 136 MAC par pixel, 30 époques sur CPU (tâches de calcul 44fe et 9e71, sorties dans `experiments/`, modèles dans
`checkpoints/`). Le critère de L3 est atteint.

| Découpage | Val : IoU eau | Test : IoU eau | Hors région, IoU eau par événement |
|---|---|---|---|
| officiel | 81,9 % | **84,4 %** (référence MNDWI : 68,3 %) | Bolivie 80,9 % (le Paraguay est dans le train) |
| par région | 84,9 % | 85,3 % | **Bolivie 81,1 %, Paraguay 65,3 %** (69,3 % en tout) |

Le Paraguay, absent du train, perd 14,5 points par rapport au modèle du split officiel qui l'a vu (79,8 % sur
le test officiel). Le test hors région ne compte que 2 événements : ces chiffres illustrent, ils ne concluent pas.

**Tableau FP32 partiel (L4, T22), mêmes modèles.** Scores sans réentraînement, température calée sur la val
(`experiments/<nom>/incertitude.json`, sorties par tuile dans `sorties/`). AUROC et E-AURC au pixel.

| Modèle | Température | Split | mIoU | ECE avant → après | AUROC | E-AURC |
|---|---|---|---|---|---|---|
| officiel | 0,738 | test | 91,0 % | 1,31 % → 0,28 % | 0,919 | 0,0042 |
| officiel | 0,738 | Bolivie | 88,5 % | 4,13 % → 1,96 % | 0,920 | 0,0033 |
| par région | 0,810 | test | 91,4 % | 0,61 % → 0,22 % | 0,917 | 0,0048 |
| par région | 0,810 | hors région | 83,0 % | 0,77 % → 0,56 % | 0,953 | 0,0016 |

- Le modèle est trop peu confiant (T < 1) ; la température divise l'ECE par 1,4 à 5.
- Avec 2 classes, MSP, entropie et MSP après température rangent les pixels dans le même ordre : même AUROC et même
  E-AURC au pixel. Ils ne se distinguent qu'à l'échelle de la tuile, et sur les 4 classes de CloudSEN12+.
- **Correction du 24/12 (cases du score).** Les histogrammes du score avaient 1 000 cases de même largeur. Après
  température, la moitié des pixels du test officiel tombaient dans la première : l'E-AURC de `msp_temp` valait
  0,0025 au lieu de 0,0042 (valeur exacte), et ce biais aurait faussé le classement par E-AURC de P1. Les cases
  sont désormais logarithmiques près de 0 (`satseg.metriques.case_score`, 2 000 cases) et le softmax se calcule
  en float64 ; l'écart à la valeur exacte est sous 0,00001 sur ce test. Les AUROC et E-AURC de `resultats.json`
  (entraînement) ont été calculées avant cette correction ; celles d'`incertitude.json` font foi.

**En cours.**

- L5 : entraînements des méthodes et de l'ensemble sur Colab (`notebooks/colab_l5.ipynb`), à lancer par le
  responsable.

**Attend le responsable du projet.**

- T16 : relire le pipeline de données et les splits.
- T06 : lire Myojin 2020 et Nurzhakyp 2026 en entier. Cette lecture confirme ou non la nouveauté de A ; elle ne
  bloque aucune expérience.
- Décider s'il pourra publier des poids entraînés sur Sen1Floods11, faute de licence (`docs/donnees.md`, point 1).

## 3. Les données face aux questions

Chiffres tirés de `docs/rapport-donnees/chiffres.json`, produit par `tools/stats_donnees.py`, sauf mention contraire.

| Jeu | Usage prévu | État | Licence | Taille, classes, déséquilibre | Découpage et fuite | Écart avec la littérature |
|---|---|---|---|---|---|---|
| Sen1Floods11 (annoté à la main) | A, mise au point (P1, P2) ; B (P5) | présent (1,7 Go) et sur le Drive | aucune publiée | 446 puces 512², 13 bandes S2 ; eau = 9,5 % des pixels valides en train, 15,9 % en Bolivie ; 13 % de pixels sans label en train ; 52 puces sans eau | le split officiel répartit **les mêmes 10 événements** entre train, val et test (puces voisines de part et d'autre) ; le test hors région n'a que **2 événements** (Bolivie 15 puces, Paraguay 67) | les articles utilisent le split officiel (252 puces en train, test de 90 puces, Bolivie à part) : notre split par région n'est pas comparable |
| CloudSEN12+ (`high`, 509²) | A, conclusion (P1, P2) ; source de P3 | présent : 10 000 patchs (15 Go) ; pas sur le Drive | CC0 | 4 classes : clair 55,1 %, nuage épais 26,4 %, nuage fin 9,6 %, ombre 8,8 % (part moyenne par patch, `high`) ; patchs 509 complétés à 512 | 2 847 sites, aucun à cheval sur deux splits ; jusqu'à 5 dates par site ; test hors région : **99 sites** d'Océanie (495 patchs 509 ; 125 sites en comptant les 2000 × 2000) | Kněžík 2025 entraîne sur L8-Biome + CloudSEN12 + KappaSet réunis : pas comparable |
| 38-Cloud et 95-Cloud (Landsat 8) | P3, décalage de capteur (test seulement) | présents (17 + 18 Go), pas sur le Drive | 95-Cloud CC0 ; 38-Cloud « Unknown » | 4 bandes (R, V, B, PIR), 384², nuage binaire ; 38-Cloud : 8 400 patchs de train (18 scènes), 5 155 non vides ; test : 9 201 patchs (20 scènes) ; 95-Cloud : 34 701 patchs (75 scènes de train) | vérité du test de 38-Cloud **en scènes entières seulement** (aucun masque de patch de test) ; scènes indépendantes : 95 en tout | Cloud-Net : 78,50 % d'IoU sur le test de 38-Cloud, entraîné sur 38-Cloud (arXiv:1901.10077, Table 1) : référence dans le domaine, pas comparable à un transfert |
| WorldFloods v2 | B, comparaison avec Schmalstieg 2026 | à télécharger (76 Go) | CC BY-NC 4.0 | 509 paires S2 et masques | splits publiés | test de Schmalstieg 2026 |
| FLAIR, PASTIS | D ; incertitude (Rey 2025 sur PASTIS) | à télécharger (Colab) | Etalab 2.0 ; CC BY 4.0 | voir `docs/donnees.md` | — | hors des protocoles prioritaires |

Le compte des groupes indépendants par split (sites, régions) a été ajouté le 23/12 à `tools/stats_donnees.py`
(clé `groupes_splits`).

**Ce que ces limites imposent.**

1. **Sen1Floods11 ne peut pas porter seul une conclusion sur le décalage.** Le test hors région repose sur
   2 événements, dont un de 67 puces. Un intervalle de confiance calculé par puce surestimerait la précision. Les
   résultats hors région de Sen1Floods11 se donnent donc par événement, comme illustration. La conclusion de
   l'axe A (critère T33) se juge sur CloudSEN12+, avec 99 sites hors région (décision 1, prise le 23/12).
2. **Le test « dans la distribution » de Sen1Floods11 mesure de l'interpolation.** Il partage ses événements avec
   le train. Il ne se présente jamais comme une mesure de généralisation.
3. **Intervalles par groupe.** Tout intervalle de confiance se calcule par bootstrap sur les groupes indépendants
   (sites pour CloudSEN12+, événements pour Sen1Floods11, scènes pour Landsat), jamais sur les pixels ni les tuiles.
   Le jeu de calibration de P2 se tire lui aussi par site, sinon l'échangeabilité exigée par la prédiction conforme
   ne tient pas.
4. **Calibration sans toucher au test.** Le temperature scaling et les seuils conformes se calent sur la val.
   La val de Sen1Floods11 (75 puces, 9 événements) est petite : P2 n'y donne qu'une illustration.
5. **Masques.** Les pixels sans label (−1) de Sen1Floods11 et la bordure de remplissage 509 → 512 de CloudSEN12+
   sortent de toutes les métriques.
6. **CloudSEN12+ : patchs 509 seulement.** Les 10 000 patchs 509 sont là (T12b fini le 23/12) ; les 847 patchs
   2000 × 2000 ne sont pas téléchargés, et le chargeur les écarte.
7. **Poids publiables.** Faute de licence de Sen1Floods11, les poids qu'on publierait viendraient de CloudSEN12+.
8. **P3 demande un travail de préparation.**
   - Les classes de CloudSEN12+ se ramènent au binaire de Landsat : nuage = épais + fin ; ombre et clair = clair.
     La convention de 38-Cloud pour les nuages fins reste à vérifier dans son README.
   - Il faut garder seulement les bandes communes (B2, B3, B4, B8 contre B2 à B5 de Landsat 8).
   - Il faut ramener les deux capteurs à une même radiométrie (réflectance TOA si les métadonnées des scènes le
     permettent).
   - Il faut recomposer les scènes de test de 38-Cloud.
9. **Le professeur Prithvi publié pour Sen1Floods11 a vu le Paraguay** (vérifié le 23/12). La fiche du modèle
   (`ibm-nasa-geospatial/Prithvi-EO-1.0-100M-sen1floods11`) donne ses scores sur le test du split officiel, et ne
   tient à part que la Bolivie (« unseen, holdout flood event in Bolivia »). Or le split officiel range 39 puces du
   Paraguay en train, 14 en val et 14 en test (`data/splits/sen1floods11_officiel.csv`). Pour P5, deux choix : soit
   on n'évalue que sur la Bolivie (15 puces, un seul événement), soit on réaffine le professeur sur notre train par
   région. Le second est préférable si P5 a lieu.

## 4. Protocoles expérimentaux

Les protocoles sont classés par rapport intérêt / coût. Pour l'ordre d'exécution, voir la partie 5 : P2 et P3
réutilisent les sorties de P1.

Le même tableau de méthodes sert partout :

- **Scores sans réentraînement** : MSP, entropie, MSP après temperature scaling.
- **Méthodes entraînées** : tête évidentielle, SSN, sorties multiples.
- **Borne haute** : ensemble de 5.

Les sorties sauvegardées par modèle restent légères : par tuile, les métriques, les scores agrégés et un
histogramme à 100 cases des probabilités, séparé pour les pixels vrais positifs et les autres. Ces histogrammes
suffisent à P2 et évitent de stocker des cartes de probabilités, qui pèseraient de l'ordre de 1 Go par modèle sur
CloudSEN12+ (estimation de ce plan).

### P2 — Une garantie de risque à bord survit-elle à la quantification et au décalage ?

- **Question.** On cale par prédiction conforme le seuil qui décide de garder ou d'écarter une tuile. La garantie de
  risque tient-elle en INT8 et en INT4 ? Et sur la région tenue à l'écart ?
- **Hypothèse.**
  - Dans la distribution, la garantie tient si l'on calibre sur les sorties de la précision déployée.
  - Calibrer en FP32 puis déployer en INT4 la casse.
  - Le décalage de région la casse quelle que soit la précision (point 5 de la partie 1).
- **Lacune visée.** Prédiction conforme absente du corpus (point 6), A5 (décalage cumulé à la quantification), et A2
  par analogie (le seuil d'une précision vaut-il pour une autre ?).
- **Règle de décision, fixée maintenant.**
  - Une tuile est **mauvaise** si le F1 de la classe d'intérêt (eau ; nuage = épais + fin) est inférieur à 0,5.
    Le F1 ne se calcule que si cette classe couvre au moins 0,5 % des pixels valides, dans la vérité ou dans la
    prédiction. Sinon, la tuile est bonne.
  - Une tuile est **gardée** si son score d'incertitude moyen est sous le seuil λ.
  - Le CRC contrôle le risque P(tuile gardée et mauvaise) ≤ α, une perte monotone en λ.
  - Variante au pixel : le CRC contrôle le taux de faux négatifs de la classe d'intérêt (nuage ou eau manqués), en
    seuillant la probabilité. C'est le protocole de segmentation d'Angelopoulos et al. 2022.
- **Jeux et découpage.**
  - CloudSEN12+ pour la conclusion : calibration sur la val (560 patchs, 172 sites), test sur le test (1 008) et sur
    le test hors région (521, Océanie).
  - Sen1Floods11 en illustration.
  - Dans la distribution, on tire 200 fois au hasard la partition calibration / test, par site, dans val ∪ test.
  - Le test hors région reste fixe.
- **Références.**
  - Angelopoulos et al. 2022 : CRC du taux de faux négatifs sur des polypes. Hors de la base, autre domaine : non
    comparable. Il sert de méthode, pas de chiffre.
  - Rien de comparable en télédétection dans le corpus.
- **Métriques.**
  - Risque empirique comparé à α ∈ {0,05 ; 0,10}.
  - Taux de tuiles gardées (le prix de la garantie).
  - Taux de faux négatifs au pixel.
  - Pour chaque précision : seuil calé en FP32 contre seuil recalé sur la précision déployée.
- **Critère fixé avant la mesure.**
  - (i) Contrôle : dans la distribution, le risque moyen sur les 200 tirages doit rester ≤ α + 0,01. Sinon, c'est
    un bug, et l'on s'arrête pour le corriger.
  - (ii) « La garantie casse » sur le test hors région si la borne basse de l'intervalle à 95 %, par bootstrap sur
    les sites, dépasse α.
  - (iii) « La quantification casse la garantie » si le seuil FP32 appliqué à l'INT4 donne, dans la distribution,
    un risque dont la borne basse à 95 % dépasse α.
  - Les deux réponses (oui ou non) sont des résultats.
- **Graines.** Les 3 graines de P1. 200 tirages de calibration.
- **Coût et lieu.** S : calcul a posteriori sur les sorties sauvegardées, quelques minutes sur CPU local.
- **Risques et biais.**
  - Plusieurs dates par site rompent l'échangeabilité : on tire par site.
  - Seuil de « tuile mauvaise » arbitraire : il est fixé ici et l'on rapporte aussi 0,3 et 0,7 en annexe.
  - Petit jeu de calibration sur Sen1Floods11.

### P1 — La quantification change-t-elle le classement des détecteurs d'erreurs ? (axe A en émulation, T20 à T33)

- **Question.** En segmentation, de FP32 à INT8 puis INT4 (QAT Brevitas) :
  - le classement des méthodes d'incertitude change-t-il ?
  - la détection d'erreurs se dégrade-t-elle plus vite que la mIoU ?
- **Hypothèse.** À 8 bits, rien de net ne change. À 4 bits d'activation, la calibration et la détection se
  dégradent plus vite que la mIoU, surtout hors région (points 3 et 5 de la partie 1).
- **Lacunes visées.** A1 et A3 en émulation, A5 pour le décalage de région.
- **Jeux et découpage.**
  - Sen1Floods11 S2 en 13 bandes, split par région, pour la mise au point.
  - CloudSEN12+, split par région, pour la conclusion, en 4 bandes (décision 3, prise le 23/12).
  - Une passe FP32 supplémentaire sur le split officiel de Sen1Floods11, seulement pour se comparer à la
    littérature.
- **Références.**
  - MNDWI > 0, sans entraînement : 68,3 % d'IoU sur l'eau du test officiel de Sen1Floods11 (Schmalstieg 2026,
    Table II). Comparable sur le même test et la même classe.
  - U-Net de 31 M de paramètres entraîné de zéro : 83,1 % d'IoU sur l'eau (Clay v1.5, arXiv:2611.35966, §4 ;
    split à vérifier). U-Net de PANGAEA : 91,42 % de mIoU (arXiv:2412.04204, Table 5). Ces modèles sont bien plus
    grands que le nôtre : ordre de grandeur seulement.
  - Kněžík 2025 en 4 bits : 69,42 → 68,48 de mIoU (L8-Biome + CloudSEN12 + KappaSet). Pas comparable (autre
    entraînement), indicatif.
  - Rey 2025 pour le classement attendu en FP32 (PASTIS : pas comparable).
- **Métriques.**
  - mIoU et IoU par classe.
  - ECE.
  - AUROC et E-AURC au pixel.
  - À l'échelle de la tuile : corrélation de Spearman entre score moyen et taux d'erreur, et AUROC de « tuile
    mauvaise » (définition de P2).
  - Coût en paramètres et en opérations.
- **Témoin FP32 affiné (décision du 25/12).** La QAT part des poids FP32 et les affine 10 époques de plus (lr 1e-4).
  Comparé au FP32 seul, un modèle quantifié mélange donc deux effets : l'affinage et les bits. Les premières QAT de
  Sen1Floods11 (section 5) montrent que l'affinage seul peut coûter plusieurs points hors région. Chaque modèle FP32
  reçoit donc un **témoin affiné** : le même affinage que la QAT, sans quantification ni calibration (mêmes poids et
  normalisation de départ, mêmes époques, même lr, mêmes tirages de données ; `--depuis` sans `--bits`, nom
  `<nom FP32>_affine`). On obtient quatre variantes par méthode et par graine : FP32, témoin affiné, INT8, INT4.
  - L'effet de la quantification se mesure **contre le témoin affiné** : témoin → INT8 → INT4.
  - L'effet de l'affinage se lit entre le FP32 et son témoin.
  - L'effet total (FP32 → INT4) est rapporté à côté.
- **Critère fixé avant la mesure (critère T33, décision 2, prise le 23/12 ; référence décidée le 25/12).** Dans ce
  critère, « FP32 » désigne le **témoin affiné** (même entraînement que l'INT4 aux bits près). **Décision prise le
  25/12 au soir, pour le responsable et en son absence** : la quantification se juge contre le témoin affiné. Le
  même calcul contre le FP32 entraîné de zéro est rapporté à côté. Aucune mesure sur CloudSEN12+ n'existait au
  moment de cette décision.
  - Le classement se fait par E-AURC au pixel, sur le test hors région de CloudSEN12+, en moyenne sur les graines,
    pour les 7 méthodes.
  - « Le classement change » si deux conditions tiennent à la fois :
    - (a) le τ de Kendall entre les classements FP32 et INT4 est inférieur à 0,7, soit au moins 4 paires
      inversées sur 21 ;
    - (b) au moins une paire s'inverse, et son écart d'E-AURC a un intervalle à 95 % (bootstrap par site) qui
      exclut 0 en FP32 comme en INT4.
  - Sinon, le classement ne change pas : l'axe A devient un résultat négatif court, et B prend le relais (T33).
  - Seconde question. Écrivons Δdét la hausse relative de l'E-AURC et Δseg la baisse relative de la mIoU, de FP32
    à INT4. On dit « la détection se dégrade plus vite » si l'intervalle à 95 % de Δdét − Δseg exclut 0 du côté
    positif. On le dit méthode par méthode.
- **Arrêts techniques.**
  - Le U-Net FP32 doit dépasser MNDWI (68,3 % d'IoU sur l'eau, test officiel). Sinon, on corrige avant d'aller plus
    loin.
  - Si la QAT INT4 perd plus de 10 points de mIoU par rapport au FP32, on revoit la recette de quantification avant
    de comparer les incertitudes. Ce seuil est un choix de ce plan.
- **Graines.** 5 pour le modèle de base (elles forment l'ensemble). 3 pour chaque autre méthode et chaque
  variante. Total : 14 entraînements par variante et par jeu, 56 par jeu (FP32, témoin affiné, INT8, INT4). Les
  témoins et les QAT sont des affinages courts (10 époques).
- **Coût et lieu.**
  - Sen1Floods11 : de l'ordre de 1 à 3 h CPU par entraînement à 8 threads, soit 40 à 130 h en tout (estimation à
    recaler par L1). Par la file de calcul, la nuit.
  - CloudSEN12+ : environ 40 fois plus de tuiles d'entraînement. Il passe sur Colab, ensembles compris (décision
    T03).
  - La QAT et le témoin affiné partent des poids FP32 et ne demandent qu'un affinage court : le témoin ajoute 10
    époques aux 50 du FP32 (30), de l'INT8 (10) et de l'INT4 (10), soit environ 20 % de calcul en plus.
  - Notebooks Colab : `notebooks/colab_l5.ipynb` (Sen1Floods11 : FP32 et témoins ; la QAT de Sen1Floods11 passe par
    la file de calcul du PC) et `notebooks/colab_cs12.ipynb` (CloudSEN12+ : les quatre variantes). Tous deux sont
    testés en local sur un petit jeu synthétique, reprise comprise (`tests/test_colab_l5.py`,
    `tests/test_colab_cs12.py`, marqués `lent`).
- **Risques et biais.**
  - Un modèle qui fait moins d'erreurs change la base de l'AUROC et de l'AURC : d'où l'E-AURC (Geifman et al.,
    arXiv:1805.08206, hors de la base).
  - Le temperature scaling se cale sur la val, jamais sur le test.
  - L'INT8 de Brevitas n'est pas celui du DPU (`docs/environnement.md`) : l'INT8 sur DPU relève de P4.
  - Le U-Net doit rester dans les briques que FINN sait convertir, sinon P4 sera impossible : convolutions, ReLU,
    MaxPool, suréchantillonnage au plus proche, Concat (`docs/environnement.md`).

### P3 — Double décalage : région et capteur (Sentinel-2 vers Landsat 8), sous quantification

- **Question.** Des modèles entraînés sur CloudSEN12+ (Sentinel-2) et appliqués à Landsat 8 :
  - leurs détecteurs d'erreurs gardent-ils leur classement ?
  - le seuil conforme de P2 tient-il, en FP32 comme en INT4 ?
  - la résolution explique-t-elle à elle seule la chute ?
- **Hypothèse.** Le décalage de capteur dégrade plus la détection que le décalage de région, et les deux se cumulent
  avec la quantification (point 7 de la partie 1).
- **Lacunes visées.** A5, C2 (causes du décalage de capteur) et le manque d'un jeu à double décalage (section jeux
  de l'état de l'art).
- **Jeux et découpage.**
  - Entraînement : les modèles CloudSEN12+ de P1, en 4 bandes communes (décision 3, prise le 23/12).
  - Test : les 95 scènes de 38-Cloud et 95-Cloud. Aucune n'a servi à l'entraînement : les 75 scènes de train de
    95-Cloud deviennent elles aussi du test.
  - Contrôle de résolution : le test de CloudSEN12+ dégradé à 30 m, en inférence seulement. Il isole la résolution
    du reste du changement de capteur.
- **Références.**
  - Cloud-Net : 78,50 % d'IoU, et Cloud-Net+ : 88,85 %, sur le test de 38-Cloud, entraînés sur Landsat 8
    (arXiv:1901.10077, Table 1, et arXiv:2001.08768, Table III). Ce sont des plafonds dans le domaine, pas comparables à un transfert.
  - Du 2025 : −46,7 % de mIoU sur les nuages vers un autre capteur. Autre capteur : indicatif.
- **Métriques.** Celles de P1, au pixel et à la scène (IoU nuage, ECE, E-AURC). Risque conforme de P2.
- **Critère fixé avant la mesure.**
  - « Le capteur dégrade plus que la région » si l'E-AURC sur Landsat dépasse celle du test Océanie, avec un
    intervalle à 95 % (bootstrap par scène et par site) qui exclut 0.
  - Changement de classement : même règle τ que P1.
  - Arrêt et bascule : si l'IoU nuage en FP32 sur Landsat est inférieure à 0,3, le modèle a échoué. P3 se réduit
    alors à une question : l'incertitude signale-t-elle l'échec ? On le mesure par l'AUROC du score moyen de la
    tuile pour séparer les tuiles Landsat des tuiles Sentinel-2.
- **Graines.** Celles de P1 (inférence seulement).
- **Coût et lieu.** M pour la préparation : classes, bandes, radiométrie, recomposition des scènes. Inférence de
  42 modèles sur environ 35 000 patchs : quelques dizaines d'heures CPU (estimation), par la file de calcul ou
  sur Colab.
- **Risques et biais.**
  - Conventions d'annotation différentes (nuage fin, ombre) : l'écart mesuré mêle capteur et annotation, ce qui
    sera dit.
  - Les choix de radiométrie font partie du résultat.
  - Les patchs vides de Landsat (38,6 % du train de 38-Cloud) gonflent l'exactitude : on rapporte aussi les
    métriques sur les patchs non vides.

### P4 — Sur la carte : écart émulation / carte de la confiance, et coût de l'incertitude (phase 4)

**Dépend du responsable du projet (T33) et de la KV260, partagée avec un autre projet. Rien n'est fait avant.**

- **Question.**
  - L'écart entre émulation et carte touche-t-il la calibration et la détection d'erreurs ?
  - Un détecteur signale-t-il une panne de la carte ?
  - Combien coûte chaque méthode d'incertitude en latence, énergie et ressources ?
- **Hypothèse.**
  - En FINN, le calcul est bit-exact, donc les sorties sur carte égalent l'émulation QONNX.
  - Sur DPU, l'écart existe (Nurzhakyp 2026) et se voit d'abord sur l'ECE.
  - SSN et sorties multiples coûtent peu. L'ensemble coûte environ 5 fois plus.
- **Lacunes visées.** A2 et A4.
- **Jeux.** Les tests de P1 (CloudSEN12+ hors région en priorité) et ceux de P3.
- **Références.**
  - Nurzhakyp 2026 : 13,92 points de Jaccard perdus en plus sur DPU (95-Cloud, MobileNetV3). Pas comparable :
    autre modèle, autre jeu.
  - Kněžík 2025 : 324 ms pour une tuile 512² sur FPGA avec FINN (autre carte, autre réseau).
  - Cratere 2025 : 2,4 à 3 W sur DPU Ultra96 (autre réseau).
- **Métriques.**
  - Écart carte − émulation pour la mIoU, l'ECE et l'E-AURC.
  - Latence par tuile et débit.
  - Puissance et énergie par tuile, par les capteurs de la carte ou un wattmètre (à fixer).
  - LUT, BRAM, URAM et DSP de chaque méthode.
- **Critère fixé avant la mesure.** On dit que « l'émulation prédit la carte » si trois conditions tiennent :
  - |Δ mIoU| ≤ 1 point ;
  - |Δ ECE| ≤ 0,01 ;
  - τ ≥ 0,8 entre les classements sur carte et en émulation.

  Sinon, l'écart est un résultat.
- **Arrêt technique.** Si le U-Net ne tient pas sur la KV260 en 512², on passe en 256² ou on réduit les largeurs.
- **Graines.** Une graine par méthode (la médiane des 3) ; les 3 graines pour le modèle de base.
- **Coût et lieu.** L. Environ 14 générations FINN, longues chacune, et une image DPU qui accepte plusieurs modèles.
  Sur la carte.
- **Risques et biais.**
  - Les versions des chaînes d'outils doivent rester cohérentes (`docs/environnement.md`).
  - Un ensemble exécuté en série et un ensemble en parallèle n'ont pas le même coût : on donne les deux.

### P5 — Repli B : l'élève distillé hérite-t-il de la confiance du professeur ?

- **Question.** Un U-Net compact distillé d'un modèle de fondation, en FP32 puis en INT8 et INT4 :
  - garde-t-il la mIoU hors région ?
  - garde-t-il la calibration et la détection d'erreurs du professeur ?
- **Lacunes visées.** B1, B2 et B3.
- **Jeux.** Sen1Floods11 par région. Professeur réaffiné sur notre train, ou professeur publié évalué sur la
  Bolivie seulement (point 9 de la partie 3). WorldFloods en option, pour comparer avec Schmalstieg.
- **Références.** Schmalstieg 2026, Table II, sur le test officiel de Sen1Floods11 :
  - professeur : 79,1 % d'IoU ;
  - élève distillé : 76,1 % ;
  - même élève entraîné sur les étiquettes à la main : 74,8 %.

  Comparable seulement sur le même test officiel.
- **Métriques.** Celles de P1, pour l'élève et pour le professeur.
- **Critère fixé avant la mesure.** On dit que la distillation est « utile » si deux conditions tiennent :
  - l'élève distillé dépasse d'au moins 1 point d'IoU l'élève entraîné sur les étiquettes à la main, sur le test
    hors région, avec un intervalle à 95 % qui exclut 0 ;
  - son E-AURC n'est pas pire.

  L'élève « hérite de la confiance » si son E-AURC reste dans un intervalle de 20 % autour de celle du professeur.
- **Graines.** 3.
- **Coût et lieu.** L. Professeur sur Colab (GPU), élèves sur CPU.
- **Risques.**
  - Le professeur transmet ses conventions d'annotation.
  - Contradiction B2 : relire la Table IV de Schmalstieg 2026 avant de s'y référer.

L'axe D (FLAIR) n'a pas de protocole ici. Sa nouveauté est faible, il ne dépend ni de A ni de la carte, et il
suivra le principe de Corley 2026 : même décodeur, gel et affinage séparés, au moins 3 graines.

## 5. Plan d'implémentation

Tailles : S (< 1 h), M (une demi-journée), L (plusieurs jours). Les calculs lourds passent par la file de calcul ou
par Colab.

| Lot | Contenu | Réutiliser d'abord | Créer | Tests | Fin quand | Taille, qui | Dépend de |
|---|---|---|---|---|---|---|---|
| L0 | ✅ (24/12) reprendre T12b (CloudSEN12+) et vérifier les stats ; pas d'archive sur le Drive (décision du 23/12) | `tools/telecharger.py` (reprise), `tools/get_datasets.sh push`, `tools/stats_donnees.py` | — | `pytest` existant | 10 000 patchs 509 présents ; stats régénérées | S, @ia | — |
| L1 | Chargeurs Sen1Floods11 et CloudSEN12+ : bandes, normalisation calculée sur le train seul, masques des pixels sans label et du remplissage | `satseg.data.splits` (`Tuile`, `verifier_disjoint`), percentiles du train dans les stats | `satseg/data/jeux.py` | une tuile hors split est refusée ; masques corrects ; normalisation sans val ni test | tests verts et une époque chronométrée (recale tous les coûts de ce plan) | M, @ia | L0 pour CloudSEN12+ |
| L2 | Métriques communes (T21) : mIoU, ECE, AUROC, AURC, E-AURC, risque-couverture, métriques de tuile, bootstrap par groupe, histogrammes par tuile, CRC | `scikit-learn` (ROC) | `satseg/metriques.py`, `satseg/conforme.py` | cas synthétiques à valeur connue : détecteur parfait (E-AURC = 0), modèle calibré (ECE ≈ 0), CRC qui tient α sur des données échangeables | tests verts | M, @ia | — |
| L3 | U-Net compact FP32 (T20) et boucle d'entraînement à graine fixée | `satseg.reprise` (reprise), `satseg.drive_data` (Colab) | `satseg/modeles/unet.py`, `satseg/entrainer.py` | formes ; liste blanche des opérations compatibles FINN ; reprise | IoU eau > 68,3 % sur le test officiel ; chiffres hors région par événement ; tâche de calcul notée | M, @ia | L1, L2 |
| L4 | Scores sans réentraînement et temperature scaling (T22), sauvegarde des sorties par tuile | L2 | `satseg/incertitude.py` | MSP et entropie sur cas connus ; température calée sur la val seule | tableau FP32 partiel | S, @ia | L3 |
| L5 | Tête évidentielle, SSN, sorties multiples (T23) ; ensemble de 5 (T24) ; tableau FP32 (T25) | L3, L4 | dans `satseg/incertitude.py` et `satseg/modeles/` | une passe par méthode ; graine reproductible | tableau T25, 3 graines par méthode | L, @ia | L4 |
| L6 | QAT INT8 et INT4 avec Brevitas (T30) ; tableaux par précision (T31) | L3 à L5, Brevitas 0.13.4 | `satseg/quantif.py` | forme des quantificateurs compatible FINN ; INT4 dans les 10 points de mIoU | tableaux T31 | L, @ia | L5 |
| L7 | P2, prédiction conforme | L2 (`conforme.py`), sorties de L4 et L6 | `tools/p2_conforme.py` | contrôle (i) de P2 sur les sorties FP32 | tableau de risque par précision et par test | S, @ia | L4 (FP32), puis L6 |
| L8 | Critère T32 (règle de P1) et note `docs/resultats-a.md`, puis **arrêt** | L2, L6, L7 | la note | — | note écrite ; T33 posée au responsable | S, @ia | L6, L7, décision 2 |
| L9 | P3 : chargeur Landsat, classes, radiométrie, recomposition des scènes, inférence | L1, L2, modèles CloudSEN12+ | `satseg/data/landsat.py` | scène recomposée identique à la vérité de 38-Cloud ; correspondance des bandes | tableau P3 | M, @ia | L6 |
| L10 | P4 sur carte | `docs/environnement.md` (conteneurs FINN, Vitis AI) | flots de génération | sortie QONNX égale à la sortie PyTorch | tableaux P4 | L, @attente(KV260) | T33 (@toi), carte |
| L11 | P5, distillation | L3 à L6 | professeur sur Colab | — | tableau P5 | L, @ia | T33 (@toi) si B |

L2 ne dépend que de lui-même : il peut démarrer pendant L0, en parallèle de L1.

**État de L8 (25/12) : outil du critère prêt, sans les sorties de Colab.** `tools/p1_critere.py` lit les sorties par
tuile et applique la règle de P1 :

- classement des 7 méthodes par E-AURC au pixel, en moyenne sur les graines ;
- paires inversées et τ de Kendall ;
- paires nettes, par bootstrap par site : les mêmes tirages servent à toutes les méthodes et variantes, ce qui
  apparie les écarts ;
- verdict, puis Δdét − Δseg méthode par méthode, avec intervalle.

La référence est le témoin affiné, et l'annexe le FP32 de zéro. L'outil écrit `experiments/p1_<préfixe>_<schéma>.json`
et `.md`. Il refuse de conclure s'il manque une méthode, ou si une graine manque dans une seule variante. Avec `--partiel`, il garde les méthodes complètes et les graines communes à toutes les variantes, et n'émet de verdict que si les 7 méthodes y sont.
Tests : `tests/test_p1_critere.py`, sur des sorties synthétiques à qualité de détection connue (classement
inchangé, retourné et net, retourné dans le bruit, détection qui s'effondre à mIoU égale). Essai sur les sorties
réelles de graine 0 de Sen1Floods11 (3 scores du modèle de base) : mêmes E-AURC que `incertitude.json`. Avec 2
événements hors région, les intervalles n'y valent rien, et l'outil le signale. Deux choix restent ouverts pour le
responsable :

- le score des méthodes entraînées : leur score propre (vacuité, information mutuelle ; défaut de l'outil) ou la
  MSP de leur probabilité moyenne (`--score-entraine msp`) ;
- les graines des 3 scores du modèle de base : l'outil moyenne sur toutes celles qui existent (5), contre 3 pour
  les autres méthodes.

La note `docs/resultats-a.md` attend les sorties de Colab.

**État de L6 (24/12) : code prêt, premières QAT en file.** `satseg/quantif.py` (Brevitas 0.13.4), `--bits 8` ou
`--bits 4` avec `--depuis <expérience FP32>` dans `satseg.entrainer`, modèles quantifiés lus par
`satseg.incertitude` (tests `tests/test_quantif.py` et `tests/test_entrainer.py`). Recette, fixée avant la mesure :
poids et activations à N bits, échelles flottantes par tenseur ; entrée, première convolution, tête (et évidence
de la tête évidentielle) à 8 bits ; départ des poids et de la normalisation FP32, calibration des échelles sur 16
lots du train, puis 10 époques à lr 1e-4. Liste blanche FINN étendue aux modules Brevitas. Brevitas remplace ses
paramètres d'échelle à chaque chargement : `rattacher_optimiseur` les rend à l'optimiseur après une reprise (sinon
les échelles ne bougeaient plus après une coupure). Essai sur les vraies données, INT4 depuis
`unet_s1f11_region_g0`, **une seule époque** : mIoU 90,5 % sur le test (91,4 % en FP32) et 79,3 % hors région
(83,0 %), dans la limite des 10 points. Commandes :

```bash
python -m satseg.entrainer --schema S --graine G --methode M --bits B --depuis unet_s1f11_S_M_gG   # B = 8 ou 4
python -m satseg.incertitude --nom unet_s1f11_S_M_gG_intB
python -m satseg.entrainer --schema S --graine G --methode M --depuis unet_s1f11_S_M_gG   # témoin FP32 affiné
python -m satseg.incertitude --nom unet_s1f11_S_M_gG_affine
```

**Premières QAT (tâche de calcul 43b2, 24/12) et leur témoin affiné (tâche dcca, 25/12), U-Net de base, graine 0,
Sen1Floods11.** Départ des modèles FP32
ci-dessus, 10 époques à lr 1e-4, sorties dans `experiments/unet_s1f11_<schéma>_g0_int8` et `_int4`. Score MSP
(avec 2 classes, les trois scores donnent les mêmes AUROC et E-AURC au pixel).

| Modèle | Précision | Test : mIoU | Test : E-AURC | Hors région : mIoU | Hors région : ECE avant → après | Hors région : AUROC | Hors région : E-AURC |
|---|---|---|---|---|---|---|---|
| par région | FP32 | 91,4 % | 0,0048 | 83,0 % | 0,77 % → 0,56 % | 0,953 | 0,0016 |
| par région | témoin affiné | 91,6 % | 0,0040 | 79,7 % | 1,23 % → 1,37 % | 0,949 | 0,0020 |
| par région | INT8 | 91,6 % | 0,0029 | 79,6 % | 1,22 % → 1,43 % | 0,949 | 0,0020 |
| par région | INT4 | 91,6 % | 0,0030 | 79,3 % | 0,60 % → 1,43 % | 0,946 | 0,0022 |
| officiel | FP32 | 91,0 % | 0,0042 | 88,5 % (Bolivie) | 4,13 % → 1,96 % | 0,920 | 0,0033 |
| officiel | témoin affiné | 91,0 % | 0,0031 | 88,2 % | 4,29 % → 2,14 % | 0,916 | 0,0035 |
| officiel | INT8 | 90,9 % | 0,0037 | 88,2 % | 4,39 % → 2,28 % | 0,914 | 0,0036 |
| officiel | INT4 | 90,7 % | 0,0036 | 86,8 % | 3,09 % → 1,48 % | 0,924 | 0,0036 |

- INT4 reste à moins de 4 points de mIoU du FP32 partout : l'arrêt technique des 10 points n'est pas atteint.
- **Hors région, le modèle par région perd 3,4 points de mIoU dès l'INT8, autant qu'en INT4** (Paraguay : IoU de
  l'eau 65,3 % en FP32, 57,4 % en INT4). L'INT8 et l'INT4 perdent la même chose. La perte vient donc
  probablement des 10 époques d'affinage, choisies sur la val, plutôt que du nombre de bits. Le temperature
  scaling, calé sur la val, dégrade alors l'ECE hors région (0,60 % → 1,43 %). Sur le test « dans la
  distribution », l'affinage améliore au contraire l'E-AURC (0,0048 → 0,0030).
- Conséquence pour P1 : comparer un modèle INT4 affiné 10 époques de plus à un FP32 qui ne l'est pas mélange deux
  effets. **Décidé le 25/12 : un témoin FP32 affiné de la même façon est ajouté** (P1, « Témoin FP32 affiné »). Celui
  de la graine 0 (les deux découpages) a été calculé par la tâche dcca (25/12, 16 h 09 à 17 h 03) : lignes « témoin
  affiné » du tableau.
- **Le témoin confirme (tâche dcca, 25/12).** Hors région, le témoin affiné du modèle par région tombe à 79,7 %
  de mIoU, comme l'INT8 (79,6 %) et l'INT4 (79,3 %). La perte de 3,3 points vient de l'affinage. Contre le témoin,
  la quantification ne coûte que 0,1 à 0,4 point. En split officiel, sur la Bolivie, le témoin et l'INT8 font
  88,2 %, et l'INT4 coûte 1,4 point de plus (86,8 %). Sur le test officiel, l'E-AURC passe de 0,0031 (témoin) à
  0,0036 (INT4) pendant que la mIoU ne perd que 0,3 point : c'est le type d'écart que mesure P1, à confirmer sur
  plusieurs graines et sur CloudSEN12+.
- Une graine et 2 événements hors région : ces chiffres orientent, ils ne concluent pas.

**CloudSEN12+ (25/12) : notebook prêt, `notebooks/colab_cs12.ipynb`.** **Choix provisoire et réversible, pris par
Claude le 25/12/2026 en l'absence du responsable** : le jeu est téléchargé depuis Hugging Face dans chaque session
Colab, sans rien libérer ni effacer sur le Drive ; seules les sorties (quelques Mo par modèle) vont dans
`MyDrive/SatSegOnboard/runs/`. Le notebook :

- télécharge les 10 000 patchs (reprise possible) ;
- recrée les métadonnées et les découpages : vérifié le 25/12, les CSV obtenus depuis Hugging Face sont identiques
  à l'octet près à ceux du PC (sha256 contrôlées dans le notebook) ;
- écrit le cache de lecture rapide des 4 bandes (`python -m satseg.data.jeux cache`, ~24 Go, 0,5 ms par patch
  contre 20 ms pour les GeoTIFF ; même contenu) ;
- entraîne sur GPU les 7 méthodes de P1, d'abord en FP32 (5 `base`, 3 graines par méthode, ensemble), puis en
  INT8 et INT4 par QAT depuis le FP32 de même méthode et même graine. Il saute ce qui est fini et reprend depuis
  le Drive après une coupure.

Testé en local de bout en bout sur un petit jeu synthétique (`tests/test_colab_cs12.py`, marqué `lent`, ~2 min) :
FP32 puis INT4, ensembles, copie sur un faux Drive, seconde session qui saute tout. Non lancé sur Colab.

**CloudSEN12+ (24/12) : code prêt.** `--jeu cloudsen12` dans `satseg.entrainer`
et `satseg.incertitude` : 4 bandes, 4 classes, poids de classes égaux, meilleur modèle choisi sur la mIoU de la val,
noms `unet_cs12_<schéma>_…`. P2 refuse un schéma sans split hors distribution (CloudSEN12+ officiel). Coût mesuré
sur CPU : environ 3 s par lot de 8 recadrages 256 à 4 fils, soit environ 50 min par époque sur les 8 095 patchs
du train et plus de 20 h par modèle. Les 14 entraînements FP32 de P1 ne tiennent donc pas sur le PC. Le protocole
les prévoit sur Colab : voir le notebook ci-dessus.

**État de L5 (23/12) : code prêt, entraînements sur Colab.** Têtes, pertes et coûts dans
`satseg/modeles/methodes.py`, `--methode` dans `satseg.entrainer`, sorties par tuile et mode ensemble dans
`satseg.incertitude` (tests `tests/test_methodes.py`). Décision du 23/12 : les deux découpages, `region` puis
`officiel`, entraînés sur GPU par `notebooks/colab_l5.ipynb` (une cellule par méthode et par découpage, reprise
depuis le Drive, `--appareil cuda`). Les modèles `base` de graine 0 viennent du PC. Commandes équivalentes, pour
`S` = `region` puis `officiel` :

```bash
python -m satseg.entrainer --schema S --graine G --methode M --threads 8   # M = evidentielle, ssn, multi ; G = 0, 1, 2
python -m satseg.entrainer --schema S --graine G --threads 8               # base, G = 0 à 4 (membres de l'ensemble)
python -m satseg.incertitude --nom unet_s1f11_S_M_gG                       # puis unet_s1f11_S_gG pour la base
python -m satseg.incertitude --ensemble unet_s1f11_S_g0 unet_s1f11_S_g1 unet_s1f11_S_g2 unet_s1f11_S_g3 unet_s1f11_S_g4
```

## 6. Décisions pour le responsable du projet

**Les trois décisions ont été prises le 23/12 : CloudSEN12+, règle (a) et 4 bandes.** Le lot L0 (reprise du
téléchargement) attend le feu vert du responsable. L1 (partie Sen1Floods11) et L2 peuvent démarrer.

1. **Sur quel jeu juger le critère d'arrêt de l'axe A (T33) ?**
   - Options : CloudSEN12+ seul ; Sen1Floods11 seul ; les deux.
   - **Décidé le 23/12 : CloudSEN12+**, avec Sen1Floods11 pour la mise au point. Le test hors région de Sen1Floods11
     ne compte que 2 événements (Bolivie et Paraguay), trop peu pour un intervalle de confiance. Celui de
     CloudSEN12+ compte 99 sites (patchs 509 seuls ; 125 avec les 2000 × 2000).
2. **Quelle règle dit que « le classement des méthodes change » entre FP32 et INT4 ?** Le cadrage la pose sans la
   chiffrer.
   - Options :
     - (a) la règle de P1 : au moins 4 paires de méthodes inversées sur 21 (τ de Kendall < 0,7), dont une
       inversion nette ;
     - (b) une seule inversion nette suffit ;
     - (c) une autre règle.
   - **Décidé le 23/12 : (a)**, fixée avant toute mesure.
3. **CloudSEN12+ en 4 bandes (bleu, vert, rouge, proche infrarouge) ou en 13 ?**
   - En 4 bandes, les mêmes modèles servent au test sur Landsat 8 (P3) sans réentraînement, et l'entrée est plus
     légère pour la carte. Cela coûte de l'ordre d'un point de mIoU dans le réglage de Kněžík 2025 (Table II,
     Sentinel-2 seul : 64,98 en RGB + PIR contre 66,24 avec toutes les bandes), qui n'est pas le nôtre.
   - **Décidé le 23/12 : 4 bandes**.
