"""Caminhos de results/, cores, formato dos números, caches (tabelas, spikes) e GIFs por link."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML
from matplotlib import animation

from utils import resolve, ROOT

from ..graficos.base import COLORS


RESULTS = resolve("results")


ANIM, CACHE = RESULTS / "animacoes", RESULTS / "guia"


GRAY, DARK = "#d9d9d6", "#555555"


def cached_frame(path, make):
    """A tabela de `path` (CSV); se não existe, make() gera e grava."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        make().to_csv(path, index=False)
    return pd.read_csv(path)


def cached_spikes(path, make):
    """Os spikes (i, t) de `path` (npz); se não existe, make() gera e grava."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        i, t = make()
        np.savez(path, i=i, t=t)
    with np.load(path) as f:
        return f["i"], f["t"]


def show_gif(path):
    """Mostra um GIF de results/animacoes/ por link (o arquivo fica fora do notebook)."""
    return HTML(f'<img src="{path.relative_to(ROOT).as_posix()}">')


def gif(path, make):
    """Mostra o GIF `path` por link; se ele não existe, make(path) gera (as animações rodam uma vez só)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        make(path)
    return show_gif(path)


def _save(fig, frame, n, path, fps, dpi=70):
    anim = animation.FuncAnimation(fig, frame, frames=n, interval=1000 / fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer="pillow", fps=fps, dpi=dpi)
    plt.close(fig)
    return path


def _cores(xi):
    """A memória de cada neurônio (−1: fundo) e a cor de cada grupo (memórias, depois o fundo)."""
    group = np.where((xi > 0).any(0), (xi > 0).argmax(0), -1)
    to_rgb = plt.matplotlib.colors.to_rgb
    return group, np.array([to_rgb(COLORS[k]) for k in range(len(xi))] + [to_rgb(DARK)])


def num(x):
    """O número com 2 casas e vírgula decimal, como no artigo (sem "−0,00")."""
    return f"{round(x, 2) + 0.0:.2f}".replace(".", ",").replace("-", "−")
