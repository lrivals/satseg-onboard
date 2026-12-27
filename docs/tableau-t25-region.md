# Tableau FP32 (T25), Sen1Floods11, découpage `region`

Écrit par `tools/tableau_t25.py --schema region --ecrire`, ne pas modifier à la main.

**Tableau partiel** : graines manquantes pour Base, SSN, Têtes multiples (3), Ensemble de 5. Une méthode incomplète ne se classe pas.

Moyenne des graines, puis (min – max). E-AURC au pixel : plus bas est meilleur. AUROC : le score signale-t-il les
pixels mal classés ? ECE : celle de la probabilité moyenne, avant température sauf sur la ligne « température ».
Le test hors région n'a que 2 événements : ces chiffres orientent, ils ne concluent pas.
La conclusion de P1 se prend sur CloudSEN12+, pas ici.

### Test

| Méthode | Graines | Score | mIoU (%) | IoU eau (%) | ECE (%) | AUROC | E-AURC (× 1000) |
|---|---|---|---|---|---|---|---|
| Base | 2 / 5 | MSP | 91,5 (91,4 – 91,5) | 85,4 (85,3 – 85,5) | 0,81 (0,61 – 1,00) | 0,916 (0,915 – 0,917) | 3,97 (3,14 – 4,80) |
|  |  | entropie |  |  |  | 0,916 (0,915 – 0,917) | 3,97 (3,14 – 4,80) |
|  |  | MSP, température | 91,5 (91,4 – 91,5) | 85,4 (85,3 – 85,5) | 0,30 (0,22 – 0,38) | 0,916 (0,915 – 0,917) | 3,97 (3,14 – 4,80) |
| Évidentielle | 3 / 3 | vacuité | 91,2 (90,9 – 91,4) | 84,9 (84,4 – 85,2) | 11,64 (11,01 – 12,22) | 0,919 (0,914 – 0,923) | 5,37 (5,11 – 5,75) |
|  |  | MSP |  |  |  | 0,920 (0,915 – 0,923) | 5,36 (5,10 – 5,73) |
| SSN | 1 / 3 | information mutuelle | 90,4 | 83,4 | 20,67 | 0,596 | 19,61 |
|  |  | MSP |  |  |  | 0,902 | 3,16 |
| Têtes multiples (3) | 1 / 3 | information mutuelle | 91,5 | 85,3 | 0,67 | 0,798 | 7,63 |
|  |  | MSP |  |  |  | 0,918 | 3,95 |
| Ensemble de 5 | 0 / 1 | — | — | — | — | — | — |

### Hors région

| Méthode | Graines | Score | mIoU (%) | IoU eau (%) | ECE (%) | AUROC | E-AURC (× 1000) |
|---|---|---|---|---|---|---|---|
| Base | 2 / 5 | MSP | 81,6 (80,3 – 83,0) | 66,8 (64,4 – 69,3) | 1,10 (0,77 – 1,43) | 0,933 (0,913 – 0,953) | 2,48 (1,61 – 3,36) |
|  |  | entropie |  |  |  | 0,933 (0,913 – 0,953) | 2,48 (1,61 – 3,36) |
|  |  | MSP, température | 81,6 (80,3 – 83,0) | 66,8 (64,4 – 69,3) | 1,19 (0,56 – 1,81) | 0,933 (0,913 – 0,953) | 2,48 (1,61 – 3,36) |
| Évidentielle | 3 / 3 | vacuité | 80,2 (78,6 – 83,2) | 64,3 (61,2 – 69,7) | 10,55 (9,51 – 11,48) | 0,933 (0,924 – 0,949) | 2,75 (2,02 – 3,19) |
|  |  | MSP |  |  |  | 0,933 (0,925 – 0,949) | 2,75 (2,02 – 3,16) |
| SSN | 1 / 3 | information mutuelle | 67,1 | 40,2 | 19,63 | 0,862 | 11,49 |
|  |  | MSP |  |  |  | 0,961 | 2,53 |
| Têtes multiples (3) | 1 / 3 | information mutuelle | 80,0 | 63,8 | 1,19 | 0,830 | 11,00 |
|  |  | MSP |  |  |  | 0,938 | 2,41 |
| Ensemble de 5 | 0 / 1 | — | — | — | — | — | — |

### Coût (13 bandes, 2 classes)

| Méthode | Paramètres | Opérations par pixel | Relatif à la base |
|---|---|---|---|
| Base | 538 066 | 49 136 | × 1,00 |
| Évidentielle | 538 066 | 49 136 | × 1,00 |
| SSN | 538 440 | 49 488 + 1 100 hors réseau | × 1,01 |
| Têtes multiples (3) | 545 142 | 56 112 | × 1,14 |
| Ensemble de 5 | 2 690 330 | 245 680 | × 5,00 |

Expériences lues : `unet_s1f11_region_g0`, `unet_s1f11_region_g1`, `unet_s1f11_region_evidentielle_g0`, `unet_s1f11_region_evidentielle_g1`, `unet_s1f11_region_evidentielle_g2`, `unet_s1f11_region_ssn_g0`, `unet_s1f11_region_multi_g0`.
