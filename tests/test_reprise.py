"""Reprise d'entraînement : un arrêt après la 2e epoch puis une reprise donnent le même modèle
qu'un entraînement continu de 3 epochs avec la même graine."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from satseg.reprise import charger, reprendre, sauver  # noqa: E402

CONFIG = {"lr": 0.1, "epochs": 3, "graine": 0}


def _graine(g):
    torch.manual_seed(g)
    np.random.seed(g)
    random.seed(g)


def _objets():
    modele = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(modele.parameters(), lr=CONFIG["lr"], momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    return modele, opt, sched


def _epoch(modele, opt):
    """Une epoch dont les données dépendent des trois générateurs aléatoires."""
    for _ in range(3):
        x = torch.randn(8, 4) + float(np.random.rand()) + random.random()
        y = x.sum(dim=1, keepdim=True)
        opt.zero_grad()
        torch.nn.functional.mse_loss(modele(x), y).backward()
        opt.step()


def _entrainer(ck, modele, opt, sched, jusqua):
    debut, _ = reprendre(ck, modele, opt, sched)
    for epoch in range(debut, jusqua):
        _epoch(modele, opt)
        sched.step()
        sauver(ck, modele, opt, sched, epoch, CONFIG, perte=0.0)


def test_reprise_egale_continu(tmp_path):
    _graine(0)
    continu = _objets()
    _entrainer(tmp_path / "continu.pt", *continu, jusqua=3)

    ck = tmp_path / "run" / "checkpoint.pt"
    _graine(0)
    _entrainer(ck, *_objets(), jusqua=2)           # arrêt simulé après la 2e epoch
    assert charger(ck)["epoch"] == 1

    _graine(123)                                   # nouvelle session : autre état aléatoire
    modele, opt, sched = _objets()                 # poids initiaux différents
    assert reprendre(ck, modele, opt, sched)[0] == 2
    _graine(123)
    modele, opt, sched = _objets()
    _entrainer(ck, modele, opt, sched, jusqua=3)

    for a, b in zip(continu[0].parameters(), modele.parameters()):
        assert torch.equal(a, b)
    assert sched.last_epoch == continu[2].last_epoch == 3
    assert opt.param_groups[0]["lr"] == pytest.approx(CONFIG["lr"] * 0.5 ** 3)
    epoch_suivante, config = reprendre(ck, *_objets())
    assert (epoch_suivante, config) == (3, CONFIG)
    assert charger(ck)["extra"] == {"perte": 0.0}
    assert not list(ck.parent.glob("*.tmp"))


def test_reprendre_absent(tmp_path):
    modele, opt, sched = _objets()
    avant = [p.clone() for p in modele.parameters()]
    assert reprendre(tmp_path / "rien.pt", modele, opt, sched) == (0, None)
    assert all(torch.equal(a, b) for a, b in zip(avant, modele.parameters()))
    assert charger(tmp_path / "rien.pt") is None


def test_reprendre_vers_un_autre_appareil(tmp_path):
    """Reprise d'un modèle placé hors CPU (GPU sur Colab) : le checkpoint est lu sur CPU, car les états
    aléatoires de torch doivent rester des ByteTensor CPU ; poids et optimiseur rejoignent l'appareil du modèle
    au chargement. Ici « meta » tient lieu d'appareil non CPU : un checkpoint lu vers lui ne se recharge pas."""
    ck = tmp_path / "checkpoint.pt"
    _graine(0)
    _entrainer(ck, *_objets(), jusqua=1)
    modele, opt, sched = _objets()
    assert reprendre(ck, modele, opt, sched, map_location="meta")[0] == 1
    assert all(p.device.type == "cpu" for p in modele.parameters())
