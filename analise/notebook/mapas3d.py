"""A 7.2 em 3D (Mapas3D.ipynb): o mapa de energia como uma superfície (CP1, CP2, E), com as trajetórias das redes
andando sobre ela. Usa as mesmas simulações de mapas.py (pista parcial, só ruído, esquecimento)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection  # noqa: F401  (o rastro 3D usa Line3DCollection)
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from ..graficos.base import COLORS
from .comum import _save
from .mapas import (BIN, TRAIL, _base, _dominante, _esquecimento_runs, _idx, _m_now, _painel_m, _pista_runs,
                    _reativacao_runs, _rotulo)

__all__ = ["fig_mapas_3d", "gif_pista_3d", "gif_reativacao_3d", "gif_esquecimento_3d"]

VIEW = dict(elev=40, azim=-60)   # câmera fixa: os três braços (as três memórias) e o centro à vista
LIFT = 0.02          # o rastro fica um pouco acima da superfície (fração da altura do mapa), para não sumir nela


def _superficie(ax, field, title, zlim=None, levels=None):
    """O mapa (xc, yc, Z) como superfície; as regiões não visitadas (NaN) ficam de fora."""
    xc, yc, Z = field
    ax.computed_zorder = False                                   # desenha na ordem: a superfície e, por cima, o rastro
    X, Y = np.meshgrid(xc, yc)
    Zm = np.ma.masked_invalid(Z)
    lo, hi = zlim if zlim else (np.nanmin(Z), np.nanmax(Z))
    ax.plot_surface(X, Y, Zm, cmap="viridis", vmin=lo, vmax=hi, rstride=1, cstride=1, linewidth=0, antialiased=False,
                    alpha=0.75)
    ax.set(xlabel="CP1", ylabel="CP2", zlabel="E", zlim=(lo, hi + 0.15 * (hi - lo)))
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)
    return hi - lo


def _altura(energy, P, span):
    """A altura de cada estado no gráfico: a energia dele (na mesma função do mapa), um pouco acima da superfície."""
    return np.asarray(energy(P), float) + LIFT * span


def _estrelas(ax, lab, energy, span):
    for k in range(len(lab.xi)):
        q = lab.proj(lab.xi[k])[0]
        ax.scatter(*q, _altura(energy, lab.xi[k][None], span)[0], s=160, marker="*", c=COLORS[k], edgecolors="k",
                   depthshade=False, zorder=10)


def _rastro3d(ax):
    lc = Line3DCollection([np.zeros((2, 3))], linewidths=2.4, colors=[(0, 0, 0, 0)])
    ax.add_collection3d(lc)
    head = ax.scatter([], [], [], s=70, edgecolors="k", depthshade=False)
    return lc, head


def _set_rastro3d(lc, head, q, z, color, head_color):
    q, z = q[-TRAIL:], z[-TRAIL:]
    pts = np.c_[q, z]
    seg = np.stack([pts[:-1], pts[1:]], 1) if len(pts) > 1 else np.empty((0, 2, 3))
    from matplotlib.colors import to_rgba
    rgba = np.tile(to_rgba(color), (len(seg), 1))
    if len(seg):
        rgba[:, 3] = np.linspace(0.15, 1, len(seg))
    lc.set_segments(seg)
    lc.set_color(rgba)
    head._offsets3d = ([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]])
    head.set_facecolor(head_color)


def _anima3d(runs, data, path, suptitle, frames, fps, trail_color="white"):
    """2 × 3: em cima, a superfície de energia de cada rede (a LIF na da covariância) com o rastro andando sobre ela, e
    a câmera girando devagar; embaixo, o m de cada memória no tempo, com um cursor."""
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, len(runs), height_ratios=[1.6, 1])
    art = []
    for c, r in enumerate(runs):
        ax = fig.add_subplot(gs[0, c], projection="3d")
        ax.view_init(**VIEW)
        lab = r["lab"]
        span = _superficie(ax, lab.field, r["name"] + (" (superfície da covariância)" if r["lif"] else ""))
        _estrelas(ax, lab, lab.energy, span)
        lc, head = _rastro3d(ax)
        z = _altura(lab.energy, r["P"], span)
        art.append(dict(ax=ax, lc=lc, head=head, z=z, q=lab.proj(r["P"]),
                        cursor=_painel_m(fig.add_subplot(gs[1, c]), r, data.digits)))
    fig.axes[1].legend(fontsize=8, loc="center right")
    fig.suptitle(suptitle, y=0.99, fontsize=13)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.07, hspace=0.15, wspace=0.12)

    def frame(f):
        for r, a in zip(runs, art):
            i = _idx(r, f, frames)
            k = _dominante(_m_now(r, i))
            _set_rastro3d(a["lc"], a["head"], a["q"][: i + 1], a["z"][: i + 1], trail_color,
                          COLORS[k] if k is not None else "white")
            a["cursor"].set_xdata([r["x"][i]] * 2)
        return []

    return _save(fig, frame, frames, path, fps)


def fig_mapas_3d():
    """A Fig. 7 em 3D: as superfícies de energia da ±1 e da covariância (com pista parcial) e a LIF final sobre a da
    covariância, com a trajetória de cada memória (do começo ao fim)."""
    fig = plt.figure(figsize=(18, 5.5))
    for k in range(3):
        runs, data = _pista_runs(k)
        for c, r in enumerate(runs):
            ax = fig.axes[c] if len(fig.axes) > c else fig.add_subplot(1, 3, c + 1, projection="3d")
            lab = r["lab"]
            if k == 0:
                span = _superficie(ax, lab.field, r["name"] + (" (superfície da covariância)" if r["lif"] else ""))
                _estrelas(ax, lab, lab.energy, span)
                ax.view_init(**VIEW)
                ax._span = span
            q, z = lab.proj(r["P"]), _altura(lab.energy, r["P"], ax._span)
            ax.plot(q[:, 0], q[:, 1], z, color=COLORS[k], lw=2.2, zorder=9)
            ax.scatter(*q[0], z[0], s=50, facecolors="white", edgecolors=COLORS[k], depthshade=False, zorder=10)
    fig.suptitle("Mapas de energia em 3D, com a recuperação de cada memória a partir da metade de cima "
                 "(○ início, ★ memória)", fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.03, wspace=0.05)
    return fig


def gif_pista_3d(path, k=1, frames=40, fps=8):
    """Com pista parcial, em 3D: a recuperação da memória k nas três redes."""
    runs, data = _pista_runs(k)
    return _anima3d(runs, data, path, f"Com pista parcial: recuperação da memória {data.digits[k]} (3D)", frames, fps,
                    trail_color=COLORS[k])


def gif_reativacao_3d(path, frames=90, fps=8):
    """Só com ruído, sem pista, em 3D (c = 1)."""
    runs, data = _reativacao_runs()
    return _anima3d(runs, data, path, "Só com ruído, sem pista (c = 1), em 3D (bolinha colorida: uma memória com "
                    "m ≥ 0,5)", frames, fps)


def gif_esquecimento_3d(path, seed=101, frames=14, fps=8):
    """O esquecimento em 3D, ciclo por ciclo: uma coluna por memória; em cima, a superfície da covariância com as
    forças do ciclo (os vales das memórias sobem quando c cai) e o rastro da LIF no teste com a pista daquela memória;
    embaixo, o m das três memórias."""
    cycles, cov, data, info = _esquecimento_runs(seed)
    M, digits = len(data.xi), data.digits
    Zs = np.concatenate([cy["field"][2][np.isfinite(cy["field"][2])] for cy in cycles])
    zlim = (Zs.min(), Zs.max())
    span = zlim[1] - zlim[0]
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, M, height_ratios=[1.6, 1])
    axes3d = [fig.add_subplot(gs[0, k], projection="3d") for k in range(M)]
    axesm = [fig.add_subplot(gs[1, k]) for k in range(M)]
    title = fig.suptitle("", y=0.99, fontsize=13)
    state, art = dict(cycle=-1), {}

    def draw_cycle(cy):
        for k in range(M):
            ax, axm, r = axes3d[k], axesm[k], cy["tests"][k]
            ax.clear(), axm.clear()
            ax.view_init(**VIEW)
            _superficie(ax, cy["field"], f"memória {digits[k]}: c = {cy['c'][k]:.2f} "
                                         f"({_rotulo(cy['c'][k], info['c50'])})", zlim=zlim)
            _estrelas(ax, cov, cy["energy"], span)
            lc, head = _rastro3d(ax)
            art[k] = dict(lc=lc, head=head, q=cov.proj(r["P"]), z=_altura(cy["energy"], r["P"], span),
                          cursor=_painel_m(axm, r, digits))
            axm.set_title(f"pista do {digits[k]}: " + axm.get_title())
        axesm[0].legend(fontsize=8, loc="center right")
        title.set_text(f"Esquecimento da rede {seed} em 3D: ciclo {cy['n']} de 8 (a força cai 12% por ciclo; "
                       f"c₅₀ = {info['c50']:.2f})")

    def frame(f):
        n, rr = divmod(f, frames)
        cy = cycles[n]
        if state["cycle"] != n:
            draw_cycle(cy)
            state["cycle"] = n
        for k in range(M):
            r, a = cy["tests"][k], art[k]
            i = _idx(r, rr, frames)
            kk = _dominante(_m_now(r, i))
            _set_rastro3d(a["lc"], a["head"], a["q"][: i + 1], a["z"][: i + 1], COLORS[k],
                          COLORS[kk] if kk is not None else "white")
            a["cursor"].set_xdata([r["x"][i]] * 2)
        return []

    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.07, hspace=0.15, wspace=0.12)
    return _save(fig, frame, len(cycles) * frames, path, fps)
