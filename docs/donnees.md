# Données : licences et accès

Sources lues le 22/12/2026. Chaque affirmation de licence renvoie à la page lue ; une licence qui n'a pas de source
est notée « pas de licence trouvée ». Ce document ne vaut pas avis juridique.

## Usage prévu

Chaque licence est confrontée à cet usage :

- recherche non commerciale, à titre personnel ;
- dépôt GitHub public qui ne contient que du code, jamais de données ;
- entraînement de modèles ;
- publication d'articles, et peut-être des poids entraînés ;
- copie privée des données sur un Google Drive personnel non partagé, pour Colab ;
- aucune redistribution des données.

## Synthèse

| Jeu | Licence des données | Accès | Verdict |
|---|---|---|---|
| Sen1Floods11 (v1.1) | **pas de licence trouvée** chez l'éditeur ; le catalogue STAC officiel indique `proprietary` | libre, bucket GCS public, sans compte | **douteux** : entraînement et métriques tolérés pour la recherche, publication des poids à faire valider |
| CloudSEN12+ (v1.1) | CC0-1.0 | libre, Hugging Face (non restreint) ou ScienceDataBank | **compatible** |
| 95-Cloud / 38-Cloud | 95-Cloud : CC0 (Kaggle de l'autrice) ; 38-Cloud : « Unknown » sur Kaggle, Apache-2.0 sur le dépôt GitHub | Kaggle, compte gratuit | **compatible sous condition** : ne pas redistribuer, citer ; 38-Cloud reste ambigu |
| WorldFloods (v2) | CC BY-NC 4.0 | libre, Hugging Face (non restreint) | **compatible sous condition** : non commercial, attribution ; poids publiés en non commercial |
| FLAIR #1, #2, FLAIR-HUB (IGN) | Licence Ouverte / Etalab 2.0 | libre, Hugging Face (non restreint) | **compatible** (attribution avec date de mise à jour) |
| PASTIS (et PASTIS-R, PASTIS-HD) | CC BY 4.0 (Zenodo) ; PASTIS-HD : Etalab 2.0 | libre, Zenodo ou Hugging Face | **compatible** (attribution) |

## Sources amont communes

- **Copernicus Sentinel (Sentinel-1 et Sentinel-2).** Accès « free, full and open ». Reproduction, distribution,
  communication au public et adaptation sont permises. En cas de diffusion, la mention à porter est
  « Contains modified Copernicus Sentinel data [année] »
  ([avis juridique de la Commission](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice)).
  Ce cadre couvre les images, pas les annotations ajoutées par les auteurs des jeux.
- **JRC Global Surface Water.** « All data here is produced under the Copernicus Programme and is provided free of
  charge, without restriction of use ». Les publications qui s'en servent doivent citer le jeu et l'article
  ([page de téléchargement du JRC](https://global-surface-water.appspot.com/download)).
- **Landsat (USGS).** « There are no restrictions on the use of Landsat products »
  ([USGS, Collection 2 Level-1](https://www.usgs.gov/landsat-missions/landsat-collection-2-level-1-data)). L'USGS
  demande seulement de citer la source
  ([FAQ USGS](https://www.usgs.gov/faqs/are-landsat-data-cloud-still-considered-be-within-public-domain)).

## Sen1Floods11

**Contenu et format.** Puces de 512 × 512 pixels en GeoTIFF (COG) : Sentinel-1, Sentinel-2, masques d'eau (446 puces
annotées à la main, environ 4 400 à annotation faible), un catalogue STAC, les découpages train/val/test et des
points de contrôle de modèles. L'ensemble pèse environ 14 Go
([README](https://github.com/cloudtostreet/Sen1Floods11/blob/master/README.md)). Le sous-ensemble annoté à la main
et ses découpages font 1,69 Go
([mesure de geo-eval-harness, PR #532](https://github.com/torchgeo/geo-eval-harness/pull/532)).

**Accès.** Libre et sans compte. Le bucket GCS public `gs://sen1floods11` est aussi lisible en HTTPS
(`https://storage.googleapis.com/sen1floods11/v1.1/...`).

**Licence : pas de licence trouvée chez l'éditeur.** Voici ce qui a été vérifié :

| Lieu | Constat |
|---|---|
| [Dépôt GitHub](https://github.com/cloudtostreet/Sen1Floods11) | Aucun fichier LICENSE sur les deux branches (`master`, `preprocessing_fix`) ; l'API GitHub renvoie `license: null` ([API](https://api.github.com/repos/cloudtostreet/Sen1Floods11)). Le README ne parle pas de licence. Il présente le jeu comme « a georeferenced dataset to train and test deep learning flood algorithms », demande de le citer et donne une adresse de support. |
| [Ticket #18 « Missing LICENSE file »](https://github.com/cloudtostreet/Sen1Floods11/issues/18) | Ouvert depuis le 04/10/2024 et toujours sans réponse des mainteneurs. Une relance de septembre 2026 relève que les collections STAC déclarent `proprietary` et que les miroirs tiers en CC BY 4.0 ne sont adossés à aucune licence publiée par l'éditeur. |
| Bucket GCS `sen1floods11` | Aucun fichier dont le nom contient LICENSE, README, `.txt`, `.md` ou `.pdf` (recherche par motif dans l'[API de listage](https://storage.googleapis.com/storage/v1/b/sen1floods11/o?prefix=v1.1/)). À la racine `v1.1/` : `catalog/`, `checkpoints/`, `data/`, `splits/`, un fichier de métadonnées GeoJSON et `catalog.zip`. |
| Catalogue STAC (v1.1) | Les quatre collections déclarent `"license": "proprietary"` sans lien `rel: license` : [annotations manuelles](https://storage.googleapis.com/sen1floods11/v1.1/catalog/sen1floods11_hand_labeled_label/collection.json), [images des puces manuelles](https://storage.googleapis.com/sen1floods11/v1.1/catalog/sen1floods11_hand_labeled_source/collection.json), ainsi que les deux collections à annotation faible. La copie locale (`data/raw/sen1floods11/catalog/collection.json`) dit la même chose. En STAC, `proprietary` signale une licence hors SPDX, qui devrait être donnée par un lien ; ce lien manque ici. |
| [Article CVPRW 2020](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html) | Annonce une diffusion publique (« we are releasing publicly Sen1Floods11 ») et renvoie vers le dépôt GitHub. Aucune licence. |
| TorchGeo | Pas de classe `Sen1Floods11` dans `torchgeo.datasets` (vérifié sur la branche `main` du [dépôt](https://github.com/torchgeo/torchgeo/tree/main/torchgeo/datasets)), donc rien à lire de ce côté. |
| Hugging Face | Les miroirs [blumenstiel/Sen1Floods11](https://huggingface.co/datasets/blumenstiel/Sen1Floods11) et [KozaMateusz/sen1floods11](https://huggingface.co/datasets/KozaMateusz/sen1floods11) n'affichent pas de licence ([recherche HF](https://huggingface.co/api/datasets?search=sen1floods11)). |
| Miroirs déclarant CC BY 4.0 | [EOTDL](https://www.eotdl.com/datasets/sen1floods11) et une [copie Zenodo anonyme](https://zenodo.org/records/8034695). Ces déclarations viennent de tiers et ne renvoient vers aucune licence publiée par l'éditeur ; elles ne font pas foi. |
| Radiant MLHub / Source Cooperative | Aucune fiche Sen1Floods11 trouvée. Le jeu voisin [c2smsfloods](https://registry.opendata.aws/c2smsfloods/) (Cloud to Street et Microsoft) est en CC BY 4.0, mais c'est un autre jeu. |

**Sources amont.** Les images Sentinel-1 et Sentinel-2 relèvent du cadre Copernicus, libre. Les masques d'eau
permanente viennent du JRC Global Surface Water, libre lui aussi. Reste sans licence ce qu'a produit Cloud to Street :
les annotations manuelles, les annotations faibles (Otsu sur S1) et la sélection et le découpage des puces.

**Pratique observée, qui ne vaut pas licence.** Des poids affinés sur Sen1Floods11 sont publiés sous Apache-2.0, par
exemple [Prithvi-EO-2.0-300M-TL-Sen1Floods11](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11).
Le jeu sert aussi de banc d'essai courant (geo-eval-harness, PR #532 citée plus haut).

**Usage prévu.**

- Téléchargement, entraînement, métriques et articles : la diffusion publique est volontaire et le README présente
  le jeu comme fait pour entraîner et tester des algorithmes. Un usage de recherche est donc raisonnablement toléré,
  sans droit écrit.
- Copie sur le Drive privé : acceptable si elle reste non partagée.
- Redistribution : exclue.
- Publication des poids : aucune licence ne l'autorise ; le précédent IBM/NASA ne fait pas foi.

**Citation.**

```bibtex
@inproceedings{bonafilia2020sen1floods11,
  title     = {Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1},
  author    = {Bonafilia, Derrick and Tellman, Beth and Anderson, Tyler and Issenberg, Erica},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  pages     = {210--211},
  year      = {2020}
}
```

Ajouter la mention « Contains modified Copernicus Sentinel data » sur les figures qui montrent des images.

**Verdict : douteux.** Rien ne bloque l'entraînement, les métriques ou les articles, à trois conditions : citer, ne
pas redistribuer, signaler dans l'article l'absence de licence. Il faut en revanche une validation avant de publier
des poids. Conduite proposée :

1. Écrire à l'adresse de support du README pour demander la licence, ou s'associer au ticket #18.
2. Sans réponse, publier les poids seulement s'ils ne permettent pas de reconstruire les données, avec un
   avertissement, ou les réserver aux modèles entraînés sur CloudSEN12+.

## CloudSEN12+

**Contenu et format.** Patchs Sentinel-2 L1C et L2A de 509 × 509 et 2000 × 2000 pixels, complétés à 512 et 2048.
Annotations expertes nuage et ombre (`high`), annotations partielles (`scribble`) et patchs non annotés. Format TACO
(`.mlstac`/`.taco`) sur Hugging Face, GeoTIFF sur ScienceDataBank
([carte isp-uv-es/CloudSEN12Plus](https://huggingface.co/datasets/isp-uv-es/CloudSEN12Plus)). Le jeu complet fait
343 Go en 175 fichiers d'après les
[métadonnées DataCite du DOI 10.57760/sciencedb.17702](https://api.datacite.org/dois/10.57760/sciencedb.17702) ;
on peut ne télécharger que le sous-ensemble utile (L1C `high` 509, par exemple).

**Accès.** Libre et sans formulaire : les dépôts Hugging Face ne sont pas restreints (`gated: false` dans
l'[API](https://huggingface.co/api/datasets/isp-uv-es/CloudSEN12Plus)). Aussi disponible sur
[ScienceDataBank](https://www.scidb.cn/en/detail?dataSetId=2036f4657b094edfbb099053d6024b08&version=V1).

**Licence : CC0-1.0, confirmée par quatre sources concordantes.**

- La [carte Hugging Face isp-uv-es/CloudSEN12Plus](https://huggingface.co/datasets/isp-uv-es/CloudSEN12Plus) porte
  `license: cc0-1.0` et dit : « This new release is licensed under CC0, which puts it in the public domain and
  allows anyone to use, modify, and distribute it without permission or attribution ».
- La [carte tacofoundation/cloudsen12](https://huggingface.co/datasets/tacofoundation/cloudsen12) porte la même
  mention ; c'est elle qui est copiée dans `data/raw/cloudsen12/README.md`.
- L'article [Aybar et al., Data in Brief 56, 110852 (2024)](https://doi.org/10.1016/j.dib.2024.110852), dans sa
  [version intégrale PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11399688/), dit : « This dataset is licensed
  under CC0 ». La rubrique « Data accessibility » renvoie vers Science Data Bank, DOI 10.57760/sciencedb.17702.
  L'article lui-même est sous CC BY 4.0, ce qui concerne le texte et non les données.
- ScienceDataBank, d'après les
  [métadonnées DataCite](https://api.datacite.org/dois/10.57760/sciencedb.17702) : `rightsList` vaut
  « Creative Commons Zero v1.0 Universal » (SPDX `cc0-1.0`).

À noter aussi : TorchGeo classe en CC0-1.0 le sous-ensemble Cloud-S2 de Copernicus-Bench, qui est tiré de CloudSEN12
([table TorchGeo](https://github.com/torchgeo/torchgeo/blob/main/docs/api/datasets/copernicus_bench.csv)).

**Sources amont.** Images Sentinel-2, dans le cadre Copernicus libre (L2A traité par Google Earth Engine, selon la
carte). Le mode `cloudsen12-extra` ajoute Copernicus DEM, ESA WorldCover et d'autres masques, qui ont leurs propres
conditions ; ne pas l'utiliser sans les lire.

**Usage prévu.** Tout est permis : entraînement, articles, poids, copie sur le Drive. CC0 permettrait même la
redistribution, dont on se passe ici.

**Citation.** CC0 n'impose rien, mais l'usage scientifique veut qu'on cite :

```bibtex
@article{aybar2024cloudsen12plus,
  title   = {CloudSEN12+: The largest dataset of expert-labeled pixels for cloud and cloud shadow detection in Sentinel-2},
  author  = {Aybar, Cesar and Bautista, Lesly and Montero, David and Contreras, Julio and Ayala, Daryl and Prudencio, Fernando and Loja, Jhomira and Ysuhuaylas, Luis and Herrera, Fernando and Gonzales, Karen and others},
  journal = {Data in Brief},
  volume  = {56},
  pages   = {110852},
  year    = {2024},
  doi     = {10.1016/j.dib.2024.110852}
}
```

Citer aussi Aybar et al. 2022 (CloudSEN12, Scientific Data 9, 782,
[doi:10.1038/s41597-022-01878-2](https://doi.org/10.1038/s41597-022-01878-2)) et porter la mention Copernicus sur les
figures.

**Verdict : compatible.**

## 95-Cloud et 38-Cloud

**Contenu, format, taille.** Patchs Landsat 8 de 384 × 384 pixels (bandes rouge, vert, bleu et proche infrarouge,
en TIF) avec masques de nuages. 38-Cloud compte 38 scènes. 95-Cloud ajoute 57 scènes d'entraînement et reprend le
test de 38-Cloud ([README 95-Cloud](https://github.com/SorourMo/95-Cloud-An-Extension-to-38-Cloud-Dataset)). Kaggle
annonce environ 17 Go pour 38-Cloud et 18,6 Go pour le complément 95-Cloud (métadonnées des pages Kaggle citées
plus bas).

**Accès.** Kaggle, avec un compte gratuit. Pour obtenir 95-Cloud en entier, il faut télécharger aussi 38-Cloud et
combiner les deux.

**Licence.**

- **95-Cloud** (scènes ajoutées) : « CC0: Public Domain » sur la
  [page Kaggle](https://www.kaggle.com/datasets/sorour/95cloud-cloud-segmentation-on-satellite-images) déposée par
  l'autrice du jeu. Le [dépôt GitHub](https://github.com/SorourMo/95-Cloud-An-Extension-to-38-Cloud-Dataset) n'a
  pas de fichier LICENSE.
- **38-Cloud** : licence « Unknown » sur la
  [page Kaggle](https://www.kaggle.com/datasets/sorour/38cloud-cloud-segmentation-in-satellite-images). Le
  [dépôt GitHub](https://github.com/SorourMo/38-Cloud-A-Cloud-Segmentation-Dataset) est sous Apache-2.0
  ([LICENSE](https://github.com/SorourMo/38-Cloud-A-Cloud-Segmentation-Dataset/blob/master/LICENSE)), mais ce dépôt
  ne contient que le code d'évaluation, un échantillon et le README. Rien ne dit que cette licence couvre les données
  hébergées sur Kaggle.
- **Amont** : Landsat, sans restriction (USGS, voir plus haut). TorchGeo classe en CC0-1.0 le jeu voisin L8 Biome,
  qui n'est pas 38-Cloud ([table TorchGeo](https://github.com/torchgeo/torchgeo/blob/main/docs/api/datasets/benchmark.csv)).

**Usage prévu.**

- 95-Cloud : tout est permis.
- 38-Cloud : licence ambiguë. L'imagerie est libre et le dépôt invite à citer (« If you found this dataset useful
  for your research please cite »). L'entraînement, les métriques et les articles sont donc raisonnables, mais la
  redistribution est exclue.

**Citation.** Mohajerani et Saeedi, « Cloud-Net+: A Cloud Segmentation CNN for Landsat 8 Remote Sensing Imagery
Optimized with Filtered Jaccard Loss Function », arXiv:2001.08768, 2020. Pour 38-Cloud, citer aussi : « Cloud-Net: An
End-To-End Cloud Detection Algorithm for Landsat 8 Imagery », IGARSS 2019, p. 1029-1032, ainsi que l'article MMSP 2018
des mêmes auteurs (BibTeX dans les deux README).

**Verdict : compatible sous condition.** Ne pas redistribuer, citer les trois articles et signaler que la licence de
38-Cloud n'est pas explicite.

## WorldFloods (v2)

**Contenu, format, taille.** 509 paires d'images Sentinel-2 et de masques d'inondation (train, val, test), environ
76 Go ([carte isp-uv-es/WorldFloodsv2](https://huggingface.co/datasets/isp-uv-es/WorldFloodsv2)).

**Accès.** Libre, Hugging Face non restreint
([API](https://huggingface.co/api/datasets/isp-uv-es/WorldFloodsv2)).

**Licence : CC BY-NC 4.0.** La carte dit : « The WorldFloods database and all pre-trained models are released under a
Creative Commons non-commercial licence »
([carte HF](https://huggingface.co/datasets/isp-uv-es/WorldFloodsv2) ;
[README ml4floods](https://github.com/spaceml-org/ml4floods), dont le code est sous LGPL-3.0 ;
[texte de la licence](https://creativecommons.org/licenses/by-nc/4.0/legalcode)).

**Usage prévu.**

- Recherche personnelle sans but commercial : conforme à la clause NC.
- Entraînement, articles et copie privée : permis.
- Poids : les publier sous la même clause non commerciale, avec attribution. La licence couvre les « pre-trained
  models » des auteurs, et la qualification des poids d'un tiers comme œuvre dérivée n'est pas tranchée ; la
  prudence suggère de rester en NC.
- Tout usage commercial ultérieur serait bloqué.

**Citation.**

```bibtex
@article{portales-julia_global_2023,
  title   = {Global flood extent segmentation in optical satellite images},
  author  = {Portalés-Julià, Enrique and Mateo-García, Gonzalo and Purcell, Cormac and Gómez-Chova, Luis},
  journal = {Scientific Reports},
  volume  = {13},
  pages   = {20316},
  year    = {2023},
  doi     = {10.1038/s41598-023-47595-7}
}
```

**Verdict : compatible sous condition.** L'usage doit rester non commercial, avec attribution, et les poids
entraînés sur WorldFloods doivent être publiés en non commercial.

## FLAIR (IGN) : FLAIR #1, FLAIR #2, FLAIR-HUB

**Contenu, format, taille.**

- FLAIR #1 et #2 : orthophotos aériennes à 20 cm (rouge, vert, bleu, proche infrarouge, élévation), labels
  d'occupation du sol et, pour #2, séries Sentinel-2 d'un an. Le dépôt
  [IGNF/FLAIR-1-2](https://huggingface.co/datasets/IGNF/FLAIR-1-2) pèse environ 121 Go.
- FLAIR-HUB : 241 100 patchs en GeoTIFF zippés, 726 Go compressés, avec ces modalités : aérien, SPOT 6/7,
  Sentinel-1 et 2, élévation, labels CoSIA et RPG ([carte IGNF/FLAIR-HUB](https://huggingface.co/datasets/IGNF/FLAIR-HUB)).
  On peut ne télécharger que certaines archives, par domaine et par produit.

**Accès.** Libre, Hugging Face non restreint ([liste IGNF](https://huggingface.co/api/datasets?author=IGNF)).

**Licence : Licence Ouverte / Etalab 2.0.**

- FLAIR #1 et #2 : `license: etalab-2.0`, section « Dataset license » de la
  [carte IGNF/FLAIR-1-2](https://huggingface.co/datasets/IGNF/FLAIR-1-2).
- FLAIR-HUB : « Data by IGN France under the Etalab Open Licence 2.0 »
  ([carte](https://huggingface.co/datasets/IGNF/FLAIR-HUB)). TorchGeo l'indique aussi
  ([table](https://github.com/torchgeo/torchgeo/blob/main/docs/api/datasets/benchmark.csv)).
- Le code ([FLAIR-1](https://github.com/IGNF/FLAIR-1), [FLAIR-2](https://github.com/IGNF/FLAIR-2),
  [FLAIR-HUB](https://github.com/IGNF/FLAIR-HUB)) est sous Apache-2.0.
- La licence impose de mentionner la source (au minimum le nom du concédant) et la date de la dernière mise à jour
  ([texte de la Licence Ouverte 2.0](https://github.com/etalab/licence-ouverte/blob/master/LO.md)). Elle est
  compatible avec CC BY.

**Usage prévu.** Tout est permis, y compris un usage commercial : entraînement, articles, poids, copie sur le Drive.
Mention « IGN, FLAIR, [date de mise à jour] » à porter. La carte FLAIR-HUB ne prévoit pas de conditions distinctes
pour la modalité SPOT 6/7.

**Citation.**

- FLAIR #1 : Garioud et al., « FLAIR #1: semantic segmentation and domain adaptation dataset », arXiv:2211.12979,
  2022.
- FLAIR #2 : Garioud et al., « FLAIR: a Country-Scale Land Cover Semantic Segmentation Dataset From Multi-Source
  Optical Imagery », NeurIPS 2023, arXiv:2310.13336.
- FLAIR-HUB : Garioud, Giordano, David et Gonthier, « FLAIR-HUB: Large-scale multimodal dataset for land cover and
  crop mapping », ISPRS J. Photogramm. Remote Sens. 237, 271-300, 2026,
  [doi:10.1016/j.isprsjprs.2026.04.017](https://doi.org/10.1016/j.isprsjprs.2026.04.017).

Les BibTeX sont dans les cartes HF.

**Verdict : compatible.** Attribution requise.

## PASTIS (PASTIS-R, PASTIS-HD)

**Contenu, format, taille.** 2 433 patchs de 128 × 128 pixels : séries temporelles Sentinel-2 et annotations
sémantiques et panoptiques de parcelles agricoles (18 classes de cultures), en tableaux numpy. PASTIS fait 29 Go
zippés, PASTIS-R (avec Sentinel-1) 54 Go ([README pastis-benchmark](https://github.com/VSainteuf/pastis-benchmark)).
PASTIS-HD ajoute du SPOT 6/7 rééchantillonné à 1 m, pour environ 92 Go
([carte IGNF/PASTIS-HD](https://huggingface.co/datasets/IGNF/PASTIS-HD)).

**Accès.** Libre : Zenodo, ou Hugging Face non restreint pour PASTIS-HD.

**Licence.**

- PASTIS : CC BY 4.0 ([notice Zenodo 5012942](https://zenodo.org/records/5012942) ; même valeur dans
  l'[API Zenodo](https://zenodo.org/api/records/5012942)).
- PASTIS-R : CC BY 4.0 ([notice Zenodo 5735646](https://zenodo.org/records/5735646)).
- PASTIS-HD : Etalab 2.0 ([carte HF](https://huggingface.co/datasets/IGNF/PASTIS-HD)).
- Code : MIT ([dépôt](https://github.com/VSainteuf/pastis-benchmark)).
- TorchGeo classe PASTIS en CC-BY-4.0
  ([table](https://github.com/torchgeo/torchgeo/blob/main/docs/api/datasets/benchmark.csv)).
- Sources amont citées par les auteurs : données Theia/CNES issues de Copernicus, annotations tirées du registre
  parcellaire graphique de l'IGN, et SPOT en données ouvertes via DINAMIS pour PASTIS-HD.

**Usage prévu.** Tout est permis, avec attribution.

**Citation.**

- Sainte Fare Garnot et Landrieu, « Panoptic Segmentation of Satellite Image Time Series with Convolutional
  Temporal Attention Networks », ICCV 2021.
- Pour PASTIS-R, ajouter : Sainte Fare Garnot, Landrieu et Chehata, ISPRS J. Photogramm. Remote Sens., 2022,
  [doi:10.1016/j.isprsjprs.2022.03.012](https://doi.org/10.1016/j.isprsjprs.2022.03.012).

Les BibTeX sont dans le README. Reprendre la mention Theia demandée dans les crédits.

**Verdict : compatible.** Attribution requise.

## Ce qui est téléchargé (T12)

Par `tools/telecharger.py` (reprise, taille et MD5 vérifiés quand la source les donne), dans `data/raw/` (hors git).

| Jeu | Contenu local | Taille | État |
|---|---|---|---|
| Sen1Floods11 v1.1 | sous-ensemble annoté à la main : 446 puces × `S1Hand`, `S2Hand`, `LabelHand`, `JRCWaterHand`, `S1OtsuLabelHand`, et les 4 CSV de `splits/flood_handlabeled` | 1,7 Go | complet (22/12/2026) |
| CloudSEN12+ v1.1 (L1C) | patchs `high` : 10 000 de 509×509 et 847 de 2000×2000 (image 13 bandes L1C + masque) | ~30 Go estimés | partiel : téléchargement interrompu vers 5 990 patchs de 509×509 sur 10 847 (23/12/2026), reprise possible |
| 38-Cloud | `data/raw/38-cloud/` : 8 400 patchs d'entraînement (18 scènes) et 9 201 de test (20 scènes), bandes rouge, vert, bleu, PIR et masques, scènes entières, métadonnées | 17 Go | complet (22/12/2026, zip Kaggle téléchargé à la main) |
| 95-Cloud (complément) | `data/raw/95-cloud/` : 26 301 patchs d'entraînement ajoutés, venus de 60 scènes : les 57 nouvelles et 3 de 38-Cloud (un patch chacune, absent de 38-Cloud) ; avec 38-Cloud, 34 701 patchs sur 75 scènes de train, et le test de 38-Cloud | 18 Go | complet (22/12/2026, zip Kaggle téléchargé à la main) |

**Pourquoi un sous-ensemble de CloudSEN12+.** Le mode L1C complet pèse 95 Go (cinq fichiers `.taco` sur Hugging
Face) et tiendrait sur le disque, mais 49 400 de ses 50 247 patchs portent des étiquettes `scribble` (quelques
traits) ou aucune (`nolabel`), que le plan n'utilise pas : l'axe A mesure la détection d'erreurs pixel par pixel et
demande des masques denses. Seuls les patchs `high` en ont. Les 10 000 patchs `high` de 509×509 sont ceux de la
comparaison avec les travaux publiés ; les 847 grands patchs `high` servent de réserve pour des tests sur grande
scène. Le mode L2A et le mode `extra` ne sont pas pris. `tools/telecharger.py cloudsen12 --labels scribble`
ajoute les autres types d'étiquettes si besoin. Seuls les patchs de 509×509 iront sur le Drive (23 Go libres).

**Sen1Floods11 sans licence publiée.** Téléchargé pour l'entraînement et la mesure, sans redistribution : la copie
sur le Drive personnel non partagé sert seulement à entraîner sur Colab. La publication de poids reste à valider
(point 1 ci-dessous).

**Vérification de 38-Cloud et 95-Cloud (23/12/2026).**

- Comptes conformes aux listes fournies : 8 400 patchs de train et 9 201 de test pour 38-Cloud, 26 301 ajoutés par
  95-Cloud. `training_patches_95-cloud.csv` (34 701 lignes) est exactement l'union des deux trains, sans doublon.
  Les 5 155 patchs non vides de 38-Cloud et les 21 502 de 95-Cloud sont tous présents.
- Les bandes rouge, vert, bleu, PIR et le masque portent les mêmes identifiants dans chaque dossier.
- Les 210 309 fichiers TIF de patch s'ouvrent : images 384×384 en `uint16`, masques 384×384 en `uint8`. Sur 300 patchs tirés
  par dossier (graine 0), lecture complète sans erreur et masques à valeurs dans {0, 1, 255}. Les TIF de patch ne
  sont pas géoréférencés : seuls leurs noms donnent la scène et la position.
- Le test de 38-Cloud n'a pas de masque par patch, seulement 20 masques de scène entière, comme le dit son README.
- 75 masques de scène entière pour le train, mais 74 fichiers de métadonnées `MTL` dans le dossier de 95-Cloud : il
  manque celui de la scène `LC08_L1TP_066011_20160520_20170223_01_T1`. Cela ne gêne que la conversion en réflectance
  TOA de cette scène (P3), qui sera alors écartée ou traitée en comptes numériques.
- Découpage par scène : les 3 patchs de 95-Cloud issus de scènes de 38-Cloud doivent suivre leur scène.
- Licence : les archives ne contiennent aucun fichier de licence, seulement `bibtex.txt` (« please cite these three
  papers »). Le verdict plus haut ne change pas. Ce `bibtex.txt` cite la version publiée de l'article de 95-Cloud :
  Mohajerani et Saeedi, « Cloud and Cloud Shadow Segmentation for Remote Sensing Imagery via Filtered Jaccard Loss
  Function and Parametric Augmentation », IEEE JSTARS, 2021, doi:10.1109/JSTARS.2021.3070786. C'est elle qu'il faut
  citer, plutôt que la prépublication arXiv:2001.08768.

## Règles communes

- Aucune donnée dans git : `data/`, `checkpoints/` et `experiments/` restent hors dépôt.
- Le dossier Drive reste privé : ne jamais le partager, ni par lien.
- Mentionner Copernicus (« Contains modified Copernicus Sentinel data [année] ») sur toute figure qui montre des
  images Sentinel.
- Chaque article cite les jeux utilisés et précise leur licence.

## Points à faire valider

À trancher par le responsable du projet.

1. **Sen1Floods11, publication des poids.** L'éditeur n'a publié aucune licence, le STAC officiel dit `proprietary`
   et le ticket #18 est sans réponse depuis 2024. Faut-il écrire à l'adresse de support avant de publier des poids
   entraînés sur ce jeu ? En attendant, l'entraînement, les métriques et les articles restent possibles, avec
   citation, sans redistribution et en signalant l'absence de licence.
2. **Sen1Floods11, miroirs en CC BY 4.0.** Ne pas s'appuyer sur EOTDL ni sur la copie Zenodo anonyme : aucune ne
   renvoie vers une licence publiée par l'éditeur.
3. **38-Cloud.** Licence « Unknown » sur Kaggle, et l'Apache-2.0 du dépôt GitHub ne couvre pas clairement les
   données. Comme l'axe C ne s'en sert qu'en test, il suffit sans doute de citer et de ne pas redistribuer ; à
   confirmer.
4. **WorldFloods.** Accepter que les poids entraînés dessus soient publiés en non commercial (CC BY-NC 4.0), ou ne
   pas les publier.
5. **CloudSEN12+, mode `extra`.** S'il sert (DEM, WorldCover, autres masques), lire d'abord les licences de ces
   couches.
