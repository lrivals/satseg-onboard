"""Tableau T25 : moyennes relues dans les JSON, graines manquantes visibles, variantes quantifiées exclues."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import tableau_t25 as T  # noqa: E402


def _experience(racine, nom, scores, miou, eaurc):
    d = racine / nom
    (d / "sorties").mkdir(parents=True)
    (d / "sorties" / "test.npz").touch()
    r = dict(miou=miou, iou_par_classe=[0.9, miou - 0.1], ece=0.01, auroc=0.95, eaurc=eaurc)
    (d / "incertitude.json").write_text(json.dumps({"splits": {s: {k: r for k in scores} for s in ("test", "test_region")}}))


def test_moyennes_et_graines_manquantes(tmp_path):
    base = ("msp", "entropie", "msp_temp")
    _experience(tmp_path, "unet_s1f11_region_g0", base, 0.90, 0.002)
    _experience(tmp_path, "unet_s1f11_region_g1", base, 0.80, 0.004)
    _experience(tmp_path, "unet_s1f11_region_g0_int4", base, 0.10, 0.9)
    _experience(tmp_path, "unet_s1f11_region_ssn_g0", ("info_mutuelle", "msp"), 0.85, 0.001)
    d = T.charger(tmp_path, "region")
    assert [len(d[m]) for m in T.LIGNES] == [2, 0, 1, 0, 0]
    texte = T.page(d, "region")
    assert "| Base | 2 / 5 | MSP | 85,0 (80,0 – 90,0) | 75,0 (70,0 – 80,0) | 1,00 (1,00 – 1,00) | 0,950 (0,950 – 0,950) | 3,00 (2,00 – 4,00) |" in texte
    assert "| SSN | 1 / 3 | information mutuelle | 85,0 | 75,0 | 1,00 | 0,950 | 1,00 |" in texte
    assert "| Évidentielle | 0 / 3 | — |" in texte
    assert "Tableau partiel" in texte and "int4" not in texte
