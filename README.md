# Segmentation d'images satellite embarquée

Projet de recherche : segmenter des images satellite (inondations, nuages, occupation du sol) avec des réseaux assez
petits pour tourner à bord sur FPGA, et qui signalent leurs propres erreurs.

Question principale : **mesurée sur la carte, la quantification dégrade-t-elle la détection d'erreurs plus vite que
la qualité de segmentation (mIoU) ?**

## Axes

- **A. Segmentation qui signale ses erreurs** : U-Net compact, méthodes d'incertitude, FP32 / INT8 / INT4, mesures sur
  FPGA.
- **B. Distillation** d'un grand modèle vers un petit modèle entièrement entier.
- **C. Adaptation à un nouveau capteur** avec peu d'images annotées, en ne réentraînant que la tête.
- **D. Occupation du sol en France (FLAIR)** : modèle de fondation face à U-Net.

## Fichiers

- [docs/cadrage.md](docs/cadrage.md) : constat, axes, protocoles, jeux de données, décisions.
- [docs/taches.md](docs/taches.md) : plan de travail et tâches par phase (T01 à T83).
- [docs/litterature.md](docs/litterature.md) : revue de la littérature et choix des axes.
- [docs/donnees.md](docs/donnees.md) : licences et accès des jeux, ce qui est téléchargé.
- [docs/environnement.md](docs/environnement.md) : environnement Python figé, chaînes FPGA prévues pour la KV260.
- `python -m satseg.data.splits` : découpages officiels et par région dans `data/splits/` ; `tools/telecharger.py`, `tools/get_datasets.sh`, `tools/stats_donnees.py` : données et statistiques.
- [docs/data-drive.md](docs/data-drive.md) : jeux archivés sur Google Drive, Colab, reprise d'entraînement.

## Règles

- Le test se fait sur une région (ou un capteur) absente de l'entraînement.
- La qualité des modèles quantifiés se remesure sur la carte : l'émulation sur PC ne suffit pas.
- Les données (`data/`), les poids (`checkpoints/`) et les sorties d'expériences (`experiments/`) restent hors de git.
- Les licences des jeux de données se lisent avant le téléchargement.

État : phase 1 (données et environnement) faite, relecture T16 attendue. Phase 2 commencée : U-Net compact FP32 entraîné sur Sen1Floods11 (IoU eau 84,4 % sur le test officiel), méthodes d'incertitude à entraîner sur Colab.
