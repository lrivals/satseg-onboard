# Jeux de données sur Google Drive

Les jeux de données ne passent pas par git. Pour les retrouver sur une autre machine ou sur Colab,
chaque jeu prêt est archivé en un tar et copié sur Google Drive, dans `MyDrive/SatSegOnboard/data/`.
Les notebooks et `src/satseg/drive_data.py:prepare_data` vont l'y chercher.

**Le dossier `MyDrive/SatSegOnboard/` est privé et n'est jamais partagé** : pas de lien de partage,
pas de dossier partagé, aucune commande de partage (`rclone link`, partage depuis l'interface du
Drive). Seul le compte du propriétaire y accède, depuis rclone sur le PC et depuis le Drive monté
sur Colab. Les licences des jeux restent celles de leurs sources.

```
MyDrive/SatSegOnboard/
  data/   <jeu>.tar        un tar non compressé par jeu, liens suivis (arborescence de data/)
  runs/   experiments/…    sorties et checkpoints des notebooks, même chemin relatif que dans le dépôt
```

## Mise en place de rclone (une fois par PC)

```bash
sudo apt install rclone
rclone config create gdrive drive scope=drive   # ouvre le navigateur : connexion Google
rclone lsd gdrive:                              # liste les dossiers du Drive
rclone about gdrive:                            # espace libre
```

Les archives vont dans `gdrive:SatSegOnboard/data`. Pour en changer, fixer `DRIVE_REMOTE`
(par exemple `DRIVE_REMOTE=autre:Dossier/data`), lu par `tools/get_datasets.sh` et
`drive_data.prepare_data`. Autres variables : `DATA_DIR` (défaut `data/`), `ARCHIVE_DIR`
(défaut `data_archives/`), `PYTHON` (interpréteur de `tools/telecharger.py`, défaut
`.venv/bin/python` s'il existe, sinon `python3`).

## Obtenir un jeu

```bash
tools/get_datasets.sh check                    # état de chaque jeu
tools/get_datasets.sh download sen1floods11    # téléchargement direct : python tools/telecharger.py sen1floods11
tools/get_datasets.sh download cloudsen12      # python tools/telecharger.py cloudsen12 (patchs 509 « high »)
tools/get_datasets.sh pull cloudsen12          # ou : archive récupérée sur le Drive par rclone
```

`tools/telecharger.py` reprend un téléchargement interrompu et pose le marqueur `.complet` à la
racine du jeu quand tout est là. Un téléchargement long (plus de ~10 minutes) passe par la file
de calcul de la machine plutôt que d'être lancé directement.

## Exporter un jeu

Sur le PC qui a le jeu (marqueur présent, `tools/get_datasets.sh check`) :

```bash
rclone about gdrive:                     # quota d'abord
tools/get_datasets.sh push <jeu>…
rclone ls gdrive:SatSegOnboard/data      # tailles sur le Drive
ls -l data_archives/                     # doivent être identiques ; data_archives/ peut alors être vidé
```

`push` lance `pack` (`data/<racine>` → `data_archives/<jeu>.tar`, liens suivis, `*.zip`, `*.tar`
et `*.part` exclus), puis `rclone copy`. `data_archives/` est ignoré par git.

| Jeu | Taille | Marqueur (`data/…`) | Sur le Drive | Remarque |
|---|---|---|---|---|
| sen1floods11 | 1,7 Go (446 puces × 5 couches, 22/12/2026) | `raw/sen1floods11/.complet` | 22/12/2026 (1 756 538 880 octets, taille vérifiée) | sous-ensemble annoté à la main (S1Hand, S2Hand, LabelHand, JRCWaterHand, S1OtsuLabelHand, splits) |
| cloudsen12 | ~13 Go pour `509/` (estimé à 1,3 Mo par patch), ~17 Go pour `2000/` ; à mesurer après le téléchargement | `raw/cloudsen12/.complet` | **non, décision du 23/12/2026 : reste sur le PC** (voir dessous) | archive limitée à `509/`, aux métadonnées de la racine et au marqueur ; `2000/` reste local |

Tailles par `du -shL data/raw/<jeu>` (pour cloudsen12, sans `2000/` :
`du -shL --exclude=2000 data/raw/cloudsen12`). Après un envoi, remplir la colonne « Sur le
Drive » avec la date. Quota : environ 23 Go libres sur ce Drive au moment de la mise en place ;
vérifier `rclone about gdrive:` avant chaque gros envoi.

**cloudsen12 reste sur le PC (décision du 23/12/2026).** Le Drive n'a plus qu'environ 4,9 Go libres, et
l'archive de `509/` ferait environ 13 Go. CloudSEN12+ est donc téléchargé et gardé en local seulement : ni `pack`,
ni `push` vers le Drive, et rien n'est retiré du Drive pour lui faire de la place. Pour Colab (choix provisoire et
réversible du 25/12/2026, pris par Claude en l'absence du responsable) : `notebooks/colab_cs12.ipynb` télécharge le
jeu depuis Hugging Face dans chaque session (`tools/telecharger.py cloudsen12`, qui écrit aussi
`cloudsen12_l1c_meta.parquet`), et seules les sorties vont dans `runs/`. Le cache `cache_*` (lecture rapide,
`python -m satseg.data.jeux cache`) reste hors des archives.

**cloudsen12 et `2000/`** : `tools/telecharger.py cloudsen12 --tailles 509 2000` peut aussi
récupérer les patchs 2000x2000, beaucoup plus lourds. `pack` les exclut (table `EXCLUDE` de
`tools/get_datasets.sh`) : l'archive du Drive ne contient que les patchs 509x509, et un PC ou une
session Colab qui la récupère n'a pas `2000/`. Pour s'en servir ailleurs, les télécharger
directement sur place.

## Accès

**Un jeu présent est utilisé tel quel ; sinon il est récupéré sur le Drive** ; en dernier
recours il est téléchargé, mais seulement sur Colab.

| Où | Jeu absent |
|---|---|
| PC, ligne de commande | `tools/get_datasets.sh pull <jeu>` (ou `download <jeu>`) |
| PC, notebook | la cellule de setup lance `pull` (rclone) ; sinon elle s'arrête avec la commande |
| Colab | Drive monté + `unpack` ; sinon téléchargement direct (`tools/telecharger.py`) |

```python
from satseg import drive_data
drive_data.prepare_data("sen1floods11")   # "ready" | "drive" | "rclone" | "download"
```

## Sorties des notebooks et reprise

Gabarit : `notebooks/colab_entrainement.ipynb`. Sur Colab, l'entraînement tourne dans
`drive_data.PeriodicSync("experiments/<run>", ...)` : le dossier est copié dans
`MyDrive/SatSegOnboard/runs/experiments/<run>/` toutes les 10 min et à la fin. Le checkpoint
(`satseg.reprise.sauver`, écrit en `.tmp` puis renommé) contient modèle, optimiseur, scheduler,
epoch, configuration et états aléatoires ; la cellule de setup appelle `restore_outputs`, puis
`satseg.reprise.reprendre` repart de la dernière epoch copiée. Sur le PC :

```bash
make harvest       # json, csv, md, png, txt (sans poids)
make harvest-all   # tout, checkpoints compris
```

### Notebook L5 (`notebooks/colab_l5.ipynb`)

Entraînements du lot L5 sur GPU (`docs/protocoles-experimentaux.md`). Ouvrir le notebook depuis GitHub dans Colab
(branche `phase2-incertitude`), choisir un GPU (Exécution > Modifier le type d'exécution), puis Exécution > Tout
exécuter. Chaque expérience copie `checkpoints/<nom>/` et `experiments/<nom>/` dans `runs/` ; une session coupée
reprend en relançant tout : ce qui a `incertitude.json` est sauté. Les découpages sont régénérés sur place
(`python -m satseg.data.splits`) et comparés aux empreintes des CSV du PC. Les modèles `base` de graine 0 entraînés
sur le PC sont copiés dans `runs/` par rclone (`rclone copy checkpoints/<nom> gdrive:SatSegOnboard/runs/checkpoints/<nom>`,
de même pour `experiments/<nom>`). Récupérer les sorties sur le PC : `make harvest` (ou `make harvest-all` avec les
poids).

## Pièges

- Seul le tar est lu sur le Drive, d'un bloc ; jamais les fichiers à travers le montage.
- `pack` écrit `<jeu>.tar.part`, puis le renomme : un `.tar` est complet. Un `.part` resté là
  peut être supprimé.
- Gros envoi (> 10 Go) : le Drive met des minutes à finaliser ; rclone peut renvoyer tout le
  fichier sans le dire (le total de `--progress` augmente d'une archive). Ne pas relancer `push`
  (il reconstruit l'archive) : renvoyer le tar existant, puis comparer les tailles :
  `rclone copy data_archives/<jeu>.tar gdrive:SatSegOnboard/data --progress --timeout 30m`.
- Un jeu modifié en local doit être renvoyé ; `pull` ne remplace jamais un jeu présent.
- `requirements.txt` fige PyTorch CPU : le notebook Colab l'installe sans `torch` ni
  `torchvision` pour garder le PyTorch CUDA de Colab.
