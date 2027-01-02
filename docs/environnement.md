# Environnement Python

Environnement de travail sur PC (Linux x86_64, CPU seul) : données, U-Net FP32, incertitude, quantification INT8 / INT4
en émulation avec Brevitas. Les chaînes FPGA (FINN, Vitis AI) tournent dans leurs propres conteneurs et ne sont pas
installées ici (voir la dernière section).

- `requirements.txt` : environnement complet et figé (dépendances directes et transitives, toutes en `==`).
- `pyproject.toml` : nom du paquet (`satseg-onboard`, code dans `src/satseg/`), dépendances directes, réglages pytest.

## Recréer l'environnement

Il faut CPython 3.12 (testé avec 3.12.4). L'environnement est isolé : pas de `--system-site-packages`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt        # torch et torchvision CPU via l'index download.pytorch.org/whl/cpu
.venv/bin/pip install -e . --no-deps               # paquet satseg (src/) : python -m satseg.data.splits
.venv/bin/python -m pytest tests/test_environnement.py -q
```

`requirements.txt` commence par `--extra-index-url https://download.pytorch.org/whl/cpu` : pip y prend
`torch==2.15.0+cpu` et `torchvision==0.29.2+cpu`, sans aucun paquet `nvidia-*` (environ 2 Go en tout au lieu de
plusieurs Go de bibliothèques CUDA). Le test de fumée vérifie les imports (torch, torchvision, brevitas, rasterio,
torchgeo, tacoreader), fait passer un tenseur 1x4x64x64 dans une `QuantConv2d` Brevitas à poids 4 bits et vérifie que
`torch.cuda.is_available()` vaut `False`.

Toute la suite de tests, un processus par fichier, 4 à la fois (les autres options vont à pytest, par exemple
`-m "not lent"` pour écarter les essais des notebooks) :

```bash
.venv/bin/python tools/lancer_tests.py
```

La commande échoue si le nombre de tests exécutés diffère de celui que pytest trouve. `python -m pytest` lance les mêmes
tests l'un après l'autre.

Pour limiter les threads d'un calcul : `OMP_NUM_THREADS=4 .venv/bin/python ...` (ou `torch.set_num_threads(4)`).

Après un changement de dépendance : modifier `pyproject.toml`, installer dans un environnement neuf, relancer le test,
puis régénérer `requirements.txt` avec `pip freeze --all --exclude pip` (en gardant l'en-tête).

## Versions retenues

| Paquet | Version | Pourquoi |
|---|---|---|
| Python | 3.12 | torchgeo 0.10 exige Python >= 3.12 ; tacoreader 0.5.3 et Brevitas couvrent 3.12 ; c'est aussi le Python du conteneur FINN (Ubuntu 24.04). |
| torch | 2.15.0+cpu | Version la plus récente dans la plage testée par Brevitas (PyTorch >= 2.5 et <= 2.15 ; plus récent = non testé). torch 2.16 existe mais sort de cette plage. |
| torchvision | 0.29.2+cpu | Publiée le même jour que torch 2.15.0, roue `py3-none` qui accepte torch >= 2.14. |
| brevitas | 0.13.4 | Dernière version (septembre 2026) ; c'est exactement la version figée par la branche principale de FINN (voir plus bas). |
| torchgeo | 0.10.1 | Dernière version ; exige torch >= 2.2, rasterio >= 1.4.3, geopandas >= 1.0, lightning, timm, segmentation-models-pytorch (installés comme dépendances). |
| rasterio | 1.5.2 | Dernière version, roue avec GDAL 3.12 intégré (pas de GDAL système à installer). |
| tacoreader | 0.5.3 | Version citée par la carte de CloudSEN12+ (`tacoreader.load("tacofoundation:cloudsen12-l1c")`). Les versions 2.x lisent le format TACO 2 et ne sont pas celles de la carte. Vérifié : `tacoreader.load` lit la table des 50 247 patchs de cloudsen12-l1c avec pandas 3.1. |
| geopandas | 1.2.1 | Tiré par torchgeo (tacoreader 0.5.3 n'en a pas besoin). |
| numpy, pandas, pyarrow, matplotlib, tifffile, scipy, scikit-learn, tqdm, pyyaml, pytest | voir `pyproject.toml` | Dernières versions compatibles ; `tools/stats_donnees.py` redonne exactement les mêmes chiffres et figures qu'avant (aucun écart dans `docs/rapport-donnees/`). |

Brevitas est installé sans ses options d'export (`brevitas[export]` : onnx, onnxoptimizer, qonnx). L'export QONNX vers
FINN se fera dans le conteneur FINN (voir ci-dessous) ; s'il faut l'essayer sur PC, ajouter `qonnx` et `onnx` dans un
environnement séparé et vérifier qu'ils n'imposent pas numpy < 2.

## Chaînes FPGA pour la KV260 (non installées)

La KV260 porte un Zynq UltraScale+ K26 (`xck26-sfvc784-2LV-c`). Deux chaînes sont prévues : FINN (réseaux à
quantification arbitraire, dont INT4, compilés en flux de données) et Vitis AI (DPU DPUCZDX8G, INT8 seulement). Aucune
des deux ne s'installe dans `.venv` : chacune a son conteneur Docker et son Vivado.

### FINN

- **Version** : v1.0.0-alpha, publiée le 6 septembre 2026 (pré-version ; la dernière version stable est v0.10.1, juillet
  2024). La branche principale (`main`) avance depuis.
- **Conteneur** : image construite localement par `run-docker.sh` depuis `docker/Dockerfile.finn` (base
  `ubuntu:noble`, donc Ubuntu 24.04, Python 3.12). Lancer sans `sudo` : `bash ./run-docker.sh` (shell),
  `bash ./run-docker.sh build_dataflow <dossier>` ou `build_custom <dossier>`. Variables `FINN_XILINX_PATH` et
  `FINN_XILINX_VERSION` obligatoires. Une installation locale sans Docker existe aussi depuis v1.0 (Python >= 3.12,
  Ubuntu 24.04).
- **Vivado / Vitis** : 2024.2 (version stable de v1.0) ; 2025.1 et 2025.2 annoncées comme testées et utilisables. XRT
  2024.2. Au moins 8 Go de RAM pour une cible Zynq UltraScale+.
- **Brevitas figé par FINN** (clonés par `fetch-repos.sh`, avec QONNX et finn-hlslib) :
  - v1.0.0-alpha : commit Brevitas `aad4d5a` (février 2026), situé entre 0.12.1 et 0.13.0 ;
  - branche `main` : commit `06133f4`, identique à l'étiquette **v0.13.4**, la version de ce projet.
- **PyTorch du conteneur** : torch 2.8.0 / torchvision 0.23.0 (roues CUDA 12.6) ; numpy 1.24.1 (v1.0.0-alpha) ou
  1.26.4 (`main`), onnx 1.17.0 / 1.22.0.
- **KV260** : cible prise en charge par le flux complet (bitfile, DMA, pilote Python PYNQ) sous le nom `KV260_SOM`
  (`pynq_part_map["KV260_SOM"] = "xck26-sfvc784-2LV-c"` dans `src/finn/util/basic.py`) ; la documentation parle de
  « Kria SOM ». Les fichiers de carte viennent de XilinxBoardStore (`KV260_BDF_COMMIT`).

### Vitis AI

- **Version pour la KV260 : Vitis AI 3.0** (janvier 2023). C'est la dernière version qui fournit le DPU DPUCZDX8G
  (IP 4.1), son design de référence et une image de carte pour la KV260 : `xilinx-kv260-dpu-v2022.2-v3.0.0.img.gz`.
  Vivado / Vitis / PetaLinux **2022.2**, noyau Linux 5.15. Cible du compilateur : `DPUCZDX8G_ISA1_B4096`,
  `arch.json` sous `/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/`.
- **Versions suivantes** : Vitis AI 3.5 (juin 2023, Vivado / PetaLinux 2023.1) garde le DPUCZDX8G 4.1 « non mis à jour »
  (IP mûre) : pas de nouveau design de référence ni d'image de carte pour MPSoC, la documentation conseille 3.0 pour
  évaluer ces cibles et 3.5 si nécessaire en production. Les branches v4.0 (2024.1) et v5.0 (2025.1) du dépôt GitHub
  annoncent « No DPU IP updates » pour le DPUCZDX8G, ni nouvelle image de carte ; la v5.0 ne change pas le
  compilateur.
- **Conteneur** : `xilinx/vitis-ai-pytorch-cpu`, lancé depuis la racine du dépôt Vitis-AI par
  `./docker_run.sh xilinx/vitis-ai-pytorch-cpu:<étiquette>`, puis `conda activate vitis-ai-pytorch`. Figer l'étiquette
  de la 3.0 (`ubuntu2004-3.0.0.106` dans les projets KV260 publiés) : `latest` pointe sur la 3.5.
- **PyTorch du quantizer** (`vai_q_pytorch`, paquet `pytorch_nndct`) : PyTorch 1.11 et 1.12 en 3.0 (conteneur sous
  Python 3.7) ; 1.13 et 2.0 en 3.5.
- **Cohérence** : l'empreinte de l'architecture DPU est inscrite dans le `.xmodel`, et VART refuse un modèle compilé
  pour une autre empreinte. Quantizer, compilateur, runtime et image de carte doivent donc venir de la même version.

### Incompatibilités possibles avec l'environnement du projet

- **FINN et Brevitas** : FINN exporte et lit du QONNX produit par la version de Brevitas qu'il clone. Avec la
  branche `main` de FINN, c'est Brevitas 0.13.4, la même que ce projet. Avec v1.0.0-alpha, c'est un Brevitas
  antérieur à 0.13.0 : un modèle entraîné ici peut avoir des quantificateurs ou des noms de paramètres qu'il ne
  connaît pas. Règle retenue : sauvegarder seulement le `state_dict` et la définition du modèle (en Brevitas) ici,
  faire l'export QONNX (`brevitas.export.export_qonnx`) dans le conteneur FINN, avec son Brevitas, puis vérifier sur
  quelques images que la sortie QONNX exécutée (`qonnx` / `finn` en Python) égale la sortie PyTorch.
- **FINN et torch / numpy** : le conteneur FINN tourne avec torch 2.8 et numpy 1.x, ce projet avec torch 2.15 et
  numpy 2.5. Un `state_dict` sauvé par `torch.save` se recharge en principe avec un torch plus ancien, mais il ne faut
  y mettre que des tenseurs (pas d'objets numpy ni de classes du projet). Le code du modèle doit rester compatible
  avec torch 2.8 (pas d'API trop récente).
- **Opérateurs FINN** : la compilation en flux de données ne prend que les couches qu'elle sait convertir (le rapport
  de conversion de v1.0 indique pourquoi un nœud reste hors du matériel). Le U-Net doit s'en tenir à des briques
  connues : convolutions, ReLU quantifiées, MaxPool (désormais couche `Pool` unifiée), suréchantillonnage au plus
  proche (`Upsampler`), `Concat` pour les sauts. Une couche non convertie reste en logiciel ou bloque la compilation.
- **Vitis AI et ce projet** : le quantizer Vitis AI (PyTorch 1.12 ou 2.0) ne lit pas les modèles Brevitas. Le chemin
  DPU est : modèle FP32 en PyTorch pur, poids exportés en `state_dict`, puis quantification INT8 (PTQ ou QAT) par
  `vai_q_pytorch` dans le conteneur, puis compilation par `vai_c_xir`. Le DPUCZDX8G ne fait que de l'INT8 avec des
  échelles en puissance de deux : l'INT4 n'existe que du côté FINN, et les chiffres INT8 émulés par Brevitas ne
  remplacent pas ceux du quantizer Vitis AI.

### Sources

- Brevitas, versions de PyTorch prises en charge (>= 2.5, <= 2.15) et historique : https://github.com/Xilinx/brevitas
- FINN, versions publiées : https://github.com/Xilinx/finn/releases
- FINN v1.0.0-alpha, notes de version (Vivado 2024.2, 2025.1 et 2025.2 testées) : https://github.com/Xilinx/finn/discussions/1689
- FINN, prise en main (Docker, `run-docker.sh`, Vivado 2024.2, cartes) : https://finn.readthedocs.io/en/latest/getting_started.html
- FINN, dépôts et commits figés (Brevitas, QONNX, fichiers de carte KV260) : https://github.com/Xilinx/finn/blob/main/fetch-repos.sh
  et https://github.com/Xilinx/finn/blob/v1.0.0-alpha/fetch-repos.sh
- FINN, conteneur (Ubuntu 24.04, torch 2.8.0) : https://github.com/Xilinx/finn/blob/main/docker/Dockerfile.finn
- FINN, carte `KV260_SOM` : https://github.com/Xilinx/finn/blob/main/src/finn/util/basic.py
- Vitis AI, compatibilité des versions du DPUCZDX8G : https://xilinx.github.io/Vitis-AI/3.5/html/docs/reference/version_compatibility.html
- Vitis AI 3.0, notes de version (PyTorch 1.11 et 1.12, 2022.2) : https://xilinx.github.io/Vitis-AI/3.0/html/docs/reference/release_notes_3.0.html
- Vitis AI 3.0, prise en main Zynq UltraScale+ (KV260, image de carte, conteneur) : https://xilinx.github.io/Vitis-AI/3.0/html/docs/quickstart/mpsoc.html
- Vitis AI 3.5, notes de version (PyTorch 1.13 et 2.0, 2023.1, DPUCZDX8G non mis à jour) : https://xilinx.github.io/Vitis-AI/3.5/html/docs/reference/release_notes.html
- Vitis AI 3.5, intégration du DPU (MPSoC : utiliser 3.0 pour évaluer) : https://xilinx.github.io/Vitis-AI/3.5/html/docs/workflow-system-integration.html
- Vitis AI, versions v4.0 et v5.0 (DPUCZDX8G sans mise à jour) : https://github.com/Xilinx/Vitis-AI/releases
- Projet KV260 publié avec l'étiquette `ubuntu2004-3.0.0.106` et le contrôle d'empreinte : https://github.com/carson-pol/KV260-yolox-vitis-ai
