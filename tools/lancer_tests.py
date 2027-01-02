"""Toute la suite de tests, comme ``python -m pytest``, avec un processus par fichier de tests.

    .venv/bin/python tools/lancer_tests.py                  # 4 processus à la fois, un fil de calcul chacun
    .venv/bin/python tools/lancer_tests.py -j 2 -m "not lent"   # les autres options vont à pytest

Les fichiers qui portent la marque ``lent`` (essais des notebooks) partent en premier, puis les plus gros. Les tests que
pytest trouve dans tout le dossier sont comptés à part : la commande échoue si les fichiers n'en ont pas exécuté
exactement autant. Bibliothèque standard seulement.
"""

from __future__ import annotations

import argparse
import compileall
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
RESULTAT = re.compile(r"(\d+) (passed|failed|skipped|xfailed|xpassed)")


def pytest(*args: str) -> tuple[int, str, float]:
    """(code de retour, sortie, secondes) de pytest, lancé à la racine du dépôt."""
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--color=no", *args], cwd=RACINE,
                       env={"OMP_NUM_THREADS": "1"} | os.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, errors="replace")
    return r.returncode, r.stdout, time.monotonic() - t0


def trouves(sortie: str) -> int | None:
    """Nombre de tests retenus d'après la dernière ligne de ``pytest --collect-only -q`` ; ``None`` si illisible."""
    derniere = sortie.strip().rpartition("\n")[2]
    if derniere.startswith("no tests collected"):
        return 0
    n = re.match(r"(\d+)(?:/\d+)? tests? collected", derniere)
    return int(n[1]) if n and "error" not in derniere else None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("-j", "--processus", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--dossier", type=Path, default=RACINE / "tests")
    a, options = p.parse_known_args(argv)
    dossier = a.dossier.resolve()
    # Les essais des notebooks vérifient que src/ et tools/ ne changent pas, dates des dossiers comprises : les
    # __pycache__ sont créés avant, pas par un autre fichier de tests pendant ce contrôle.
    for d in ("src", "tools"):
        compileall.compile_dir(RACINE / d, quiet=2)
    fichiers = sorted(dossier.rglob("test_*.py"), key=lambda f: (
        "@pytest.mark.lent" not in f.read_text(encoding="utf-8"), -f.stat().st_size, f.name))
    t0 = time.monotonic()
    comptes = dict.fromkeys(("passed", "failed", "skipped", "xfailed", "xpassed"), 0)
    echecs = []
    with ThreadPoolExecutor(a.processus) as ex:
        taches = {ex.submit(pytest, "-q", str(f), *options): f.name for f in fichiers}
        collecte = ex.submit(pytest, "--collect-only", "-q", str(dossier), *options)
        for t in as_completed(taches):
            code, sortie, duree = t.result()
            faits = RESULTAT.findall(sortie.strip().rpartition("\n")[2])
            for n, quoi in faits:
                comptes[quoi] += int(n)
            ok = code in (0, 5)  # 5 : aucun test retenu dans ce fichier (par exemple -m "not lent")
            print(f"{'ok   ' if ok else 'ÉCHEC'} {sum(int(n) for n, _ in faits):4d} tests {duree:7.1f} s  {taches[t]}",
                  flush=True)
            if not ok:
                echecs.append(taches[t])
                print(sortie, flush=True)
    attendus, executes = trouves(collecte.result()[1]), sum(comptes.values())
    print(f"\n{executes} tests exécutés ({', '.join(f'{n} {q}' for q, n in comptes.items() if n)}), "
          f"{attendus} trouvés par pytest, {len(fichiers)} fichiers, {time.monotonic() - t0:.0f} s")
    if echecs:
        print("ÉCHEC :", ", ".join(sorted(echecs)))
    if executes != attendus:
        print("ÉCHEC : nombre de tests exécutés différent du nombre trouvé")
        if attendus is None:
            print(collecte.result()[1])
    return int(bool(echecs) or executes != attendus or not executes)


if __name__ == "__main__":
    sys.exit(main())
