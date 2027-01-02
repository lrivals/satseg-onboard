"""``tools/lancer_tests.py`` sur de petits dossiers de tests : réussite, échec, et tests qui ne vont pas au bout."""

from tools import lancer_tests as L


def _lancer(dossier, capsys, *options, **fichiers):
    dossier.mkdir()
    for nom, code in fichiers.items():
        (dossier / f"test_{nom}.py").write_text(code)
    return L.main(["-j", "2", "--dossier", str(dossier), *options]), capsys.readouterr().out


def test_compte_et_code_de_retour(tmp_path, capsys):
    bon = "import pytest\ndef test_a(): pass\n@pytest.mark.skip\ndef test_b(): pass\n"
    code, sortie = _lancer(tmp_path / "bon", capsys, un=bon, deux="def test_c(): pass\n")
    assert code == 0 and "3 tests exécutés (2 passed, 1 skipped), 3 trouvés par pytest" in sortie
    code, sortie = _lancer(tmp_path / "filtre", capsys, "-k", "test_c", un=bon, deux="def test_c(): pass\n")
    assert code == 0 and "1 tests exécutés (1 passed), 1 trouvés par pytest" in sortie
    code, sortie = _lancer(tmp_path / "echec", capsys, un=bon, deux="def test_c(): assert False\n")
    assert code == 1 and "ÉCHEC : test_deux.py" in sortie
    # le processus s'arrête avec le code 0 avant la fin : seul le compte le révèle
    code, sortie = _lancer(tmp_path / "arret", capsys, un=bon, deux="import os\ndef test_c(): os._exit(0)\n")
    assert code == 1 and "2 tests exécutés" in sortie and "différent du nombre trouvé" in sortie
