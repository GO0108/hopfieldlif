"""As animações da 7.2: as três redes (Hopfield clássica ±1, clássica com covariância e LIF final) no mapa de energia e
na rede, em três situações: com pista parcial, só com ruído (reativações) e ao longo do esquecimento.

Cada situação vira uma lista de "runs" (um por painel), com o mesmo formato: os estados ±1 no caminho (P) e o eixo x
de cada estado, o overlap m das memórias no tempo (e o eixo dele), os eventos, os pesos W e os neurônios da pista. Os
dois animadores (_anima_mapa e _anima_rede) desenham qualquer lista de runs.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

from evaluator import Evaluator, event_times, overlap, overlap_bins, pattern_events
from model import Hopfield, HopfieldCov
from run import c0_plan, cycle_params
from utils import load_config, resolve

from ..graficos.base import COLORS, Fig, FIRE, INPUT, SILENT
from ..graficos.classica import VanillaPlots
from .artigo import _mapa_cov
from .comum import _save

__all__ = ["gif_pista", "gif_pista_rede", "gif_reativacao_mapa", "gif_reativacao_rede", "gif_esquecimento_mapa",
           "gif_esquecimento_redes", "SIGMA_FAVORAVEL"]

DT, WINDOW, BIN = 0.004, 25, 0.025          # LIF: estado a cada 4 ms, aceso = disparou nos últimos 100 ms; m em 25 ms
TRAIL = 12                                  # quantos estados do rastro ficam visíveis (somem aos poucos)
def SIGMA_FAVORAVEL(key):
    """O σ gaussiano em que cada clássica mais converge no teste de H1 (a grade relativa comum)."""
    from .tabelas import sigma_favoravel
    return sigma_favoravel({"±1": "clássica ±1", "cov": "clássica com covariância"}[key])


# ---------------------------------------------------------------- as simulações

def _base():
    """O mapa da covariância (com o plano PCA), o da ±1, os dados e a pista."""
    cov, data, half = _mapa_cov()
    pm = Evaluator(Hopfield(data.xi), data, reps=cov.reps, **half)
    VanillaPlots(pm), VanillaPlots(cov)                                   # calcula os dois mapas (landscape)
    return pm, cov, data


def _estados(i, t, N, T):
    """Os estados ±1 da LIF a cada DT s (aceso: disparou nos últimos WINDOW × DT s) e o tempo de cada um."""
    nb = int(round(T / DT))
    spk = np.zeros((nb, N), bool)
    keep = t < T
    spk[(t[keep] / DT).astype(int), np.asarray(i)[keep]] = True
    P = np.where(np.array([spk[max(0, b - WINDOW + 1): b + 1].any(0) for b in range(nb)]), 1, -1)
    return P, (np.arange(nb) + 1) * DT


def _run_lif(net, data, i, t, T, name, cue=(), cue_until=0.0, events=True):
    cells = [np.flatnonzero(x > 0) for x in data.xi]
    N = data.xi.shape[1]
    P, x = _estados(i, t, N, T)
    m = overlap_bins(i, t, cells, T, BIN, n=N)
    return dict(name=name, P=P, x=x, xlabel="tempo (s)", m=m, xm=(np.arange(m.shape[1]) + 0.5) * BIN,
                ev=event_times(i, t, cells, T, n=N) if events else [], W=net.gain * net.W, cue=np.asarray(cue, int),
                cue_until=cue_until, lif=True)


def _run_classica(lab, data, P, name, x, xlabel, cue=(), cue_until=0.0, events=False):
    m = np.array([[overlap(s, xi) for s in P] for xi in data.xi])
    ev = [(k, x[a], x[min(b, len(x) - 1)]) for k, a, b in pattern_events(m, 0.5, 3)] if events else []
    return dict(name=name, P=P, x=x, xlabel=xlabel, m=m, xm=x, ev=ev, W=lab.net.W, cue=np.asarray(cue, int),
                cue_until=cue_until, lif=False)


def _pista_runs(k):
    """Com pista parcial (o protocolo dos testes): a metade de cima da memória k presa; as clássicas até o ponto fixo,
    a LIF por 300 ms (pista por t_cue, depois só os presos)."""
    from .simulacoes import _rede
    pm, cov, data = _base()
    j, N = k * cov.reps, data.xi.shape[1]
    cue, clamp = np.flatnonzero(cov.cues[j] > 0), cov.clamp[j]
    runs = []
    for lab, name in ((pm, "Hopfield clássica ±1"), (cov, "clássica com covariância")):
        lab.net.recall(lab.cues[j], seed=j, every=2, clamp=clamp)
        P = lab.net.path
        runs.append(_run_classica(lab, data, P, name, np.arange(len(P)) * 2 / (N - len(clamp)), "varreduras",
                                  cue=clamp, cue_until=np.inf) | dict(lab=lab))
    net = _rede("0/1")
    net.recall(cov.cues[j], seed=j, clamp=clamp)
    i, t = net.spikes
    runs.append(_run_lif(net, data, i, t, net.T, "LIF final", cue=clamp, cue_until=np.inf, events=False) | dict(lab=cov))
    return runs, data


def _reativacao_runs(sweeps=120, noise_seed=0):
    """Só com ruído, sem pista, com as três memórias na mesma força (c = 1, a rede da Fig. 1): as clássicas por
    `sweeps` varreduras a partir de tudo apagado, no σ mais favorável a cada uma; a LIF no repouso de 3 s da Fig. 1."""
    from .simulacoes import _rede, rede_final
    pm, cov, data = _base()
    runs = []
    for lab, key, name in ((pm, "±1", "Hopfield clássica ±1"), (cov, "cov", "clássica com covariância")):
        s = SIGMA_FAVORAVEL(key)
        P = lab.net.noise_rest(sweeps, s, seed=noise_seed)
        runs.append(_run_classica(lab, data, P, f"{name}, σ = {s:.3g}", np.arange(1, sweeps + 1), "varreduras",
                                  events=True) | dict(lab=lab))
    rede = rede_final()
    runs.append(_run_lif(_rede("0/1"), data, rede["i"], rede["t"], 3.0, "LIF final (repouso, Fig. 1)") | dict(lab=cov))
    return runs, data


# ---------------------------------------------------------------- os desenhos

def _trail(ax):
    lc = LineCollection([], linewidths=2.2, zorder=5)
    ax.add_collection(lc)
    head = ax.scatter([], [], s=90, zorder=7, edgecolors="k")
    return lc, head


def _set_trail(lc, head, q, color, head_color):
    """O rastro dos últimos TRAIL estados, cada vez mais apagado para trás; a cabeça na cor `head_color`."""
    q = q[-TRAIL:]
    seg = np.stack([q[:-1], q[1:]], 1) if len(q) > 1 else np.empty((0, 2, 2))
    rgba = np.tile(to_rgba(color), (len(seg), 1))
    rgba[:, 3] = np.linspace(0.1, 1, len(seg)) if len(seg) else []
    lc.set_segments(seg)
    lc.set_color(rgba)
    head.set_offsets(q[-1:])
    head.set_facecolor(head_color)


def _idx(r, f, frames):
    """O estado do run r no quadro f (todos os runs vão do começo ao fim no mesmo número de quadros)."""
    return int(round(f / (frames - 1) * (len(r["P"]) - 1)))


def _m_now(r, i):
    """O m das memórias no estado i do run r."""
    if not r["lif"]:
        return r["m"][:, i]
    return r["m"][:, min(int(r["x"][i] / BIN), r["m"].shape[1] - 1)]


def _dominante(m):
    """A memória com m ≥ 0,5 (a maior), ou None."""
    k = int(np.argmax(m))
    return k if m[k] >= 0.5 else None


def _painel_m(axm, r, digits, color_cue="purple"):
    for k, d in enumerate(digits):
        axm.plot(r["xm"], r["m"][k], color=COLORS[k], lw=1.4, label=f"memória {d}")
    for k, a, b in r["ev"]:
        axm.axvspan(a, b, color=COLORS[k], alpha=0.2, lw=0)
    if np.isfinite(r["cue_until"]) and r["cue_until"] > 0:
        axm.axvspan(0, r["cue_until"], color=color_cue, alpha=0.08, lw=0)
    axm.axhline(0.5, color="gray", ls=":", lw=0.8)
    n = len(r["ev"])
    axm.set(xlabel=r["xlabel"], ylabel="overlap m", ylim=(-0.1, 1.08),
            title="m de cada memória" + (f" ({n} evento{'s' if n != 1 else ''})" if r["ev"] or "repouso" in r["name"]
                                         or "σ" in r["name"] else ""))
    return axm.axvline(0, color="k", lw=1)


def _anima_mapa(runs, data, path, suptitle, frames, fps, trail_color=None):
    """2 × 3: em cima, o mapa de energia de cada rede (a LIF no da covariância) com o rastro e o estado lido no canto;
    embaixo, o m de cada memória no tempo, com um cursor. A cabeça do rastro pega a cor da memória com m ≥ 0,5."""
    digits, side = data.digits, int(np.sqrt(data.xi.shape[1]))
    fig, axes = plt.subplots(2, len(runs), figsize=(6 * len(runs), 8.5), gridspec_kw=dict(height_ratios=[1.35, 1]))
    art = []
    for c, r in enumerate(runs):
        ax = axes[0, c]
        Fig.energy_map(ax, r["lab"], r["name"] + ("\n(no mapa da covariância)" if r["lif"] else ""))
        lc, head = _trail(ax)
        inset = ax.inset_axes([0.72 if c == 0 else 0.0, 0.70, 0.28, 0.28])
        inset.set(xticks=[], yticks=[])
        img = inset.imshow(-np.ones((side, side)), cmap="gray_r", vmin=-1, vmax=1)
        art.append(dict(lc=lc, head=head, img=img, cursor=_painel_m(axes[1, c], r, digits)))
    axes[1, 0].legend(fontsize=8, loc="center right")
    fig.suptitle(suptitle, y=0.995, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    def frame(f):
        for r, a in zip(runs, art):
            i = _idx(r, f, frames)
            k = _dominante(_m_now(r, i))
            _set_trail(a["lc"], a["head"], r["lab"].proj(r["P"][: i + 1]), trail_color or "white",
                       COLORS[k] if k is not None else "white")
            a["img"].set_data(r["P"][i].reshape(side, side))
            a["cursor"].set_xdata([r["x"][i]] * 2)
        return []

    return _save(fig, frame, frames, path, fps)


def _anima_rede(runs, data, path, suptitle, frames, fps, max_edges=1500):
    """1 × 3: os neurônios num círculo, agrupados por memória, com os pesos mais fortes (verde positivo); preto: aceso
    (na LIF, disparou nos últimos 100 ms); contorno roxo: a pista. O título diz o tempo e o m de cada memória."""
    xy, group = Fig.circle(data.xi)
    digits = "/".join(str(d) for d in data.digits)
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 6.4))
    paint = lambda mask, on, off: np.where(mask[:, None], to_rgba(on), to_rgba(off))
    dots, titles = [], []
    for ax, r in zip(axes, runs):
        Fig.weights(ax, r["W"], xy, group, max_edges=max_edges)
        dots.append(ax.scatter(*xy.T, s=22, zorder=3))
        titles.append(ax.set_title(r["name"]))
    fig.suptitle(suptitle + "  (preto: aceso; contorno roxo: pista)", y=0.99, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def frame(f):
        for c, r in enumerate(runs):
            i = _idx(r, f, frames)
            on = r["P"][i] > 0
            cue = np.isin(np.arange(len(xy)), r["cue"]) & (r["x"][i] <= r["cue_until"])
            dots[c].set_facecolor(paint(on, FIRE, SILENT))
            dots[c].set_edgecolor(paint(cue, INPUT, "none"))
            dots[c].set_linewidths(1.5)
            dots[c].set_sizes(np.where(on, 45, 18))
            m = _m_now(r, i)
            when = f"{r['x'][i]:.2f} s" if r["lif"] else f"{r['x'][i]:.1f} varreduras"
            extra = " (+ inibição global k)" if r["lif"] else ""
            titles[c].set_text(f"{r['name']}{extra}\n{when} · m({digits}) = " + " / ".join(f"{v:.2f}" for v in m))
        return []

    return _save(fig, frame, frames, path, fps)


# ---------------------------------------------------------------- 1 · com pista parcial

def gif_pista(path, k=1, frames=40, fps=8):
    """Com pista parcial: a recuperação da memória k nas três redes, no mapa de energia e no m."""
    runs, data = _pista_runs(k)
    return _anima_mapa(runs, data, path, f"Com pista parcial: recuperação da memória {data.digits[k]} "
                       "(a metade de cima presa)", frames, fps, trail_color=COLORS[k])


def gif_pista_rede(path, k=1, frames=40, fps=8):
    """A mesma recuperação de gif_pista, vista na rede."""
    runs, data = _pista_runs(k)
    return _anima_rede(runs, data, path, f"Com pista parcial: memória {data.digits[k]}", frames, fps)


# ---------------------------------------------------------------- 2 · reativações (só ruído)

def gif_reativacao_mapa(path, frames=90, fps=8):
    """Só com ruído, sem pista: as três redes no mapa de energia e no m (faixas: eventos)."""
    runs, data = _reativacao_runs()
    return _anima_mapa(runs, data, path, "Só com ruído, sem pista (c = 1): as redes reativam memórias? "
                       "(cabeça colorida: uma memória com m ≥ 0,5)", frames, fps)


def gif_reativacao_rede(path, frames=90, fps=8):
    """O mesmo de gif_reativacao_mapa, visto na rede."""
    runs, data = _reativacao_runs()
    return _anima_rede(runs, data, path, "Só com ruído, sem pista", frames, fps)


# ---------------------------------------------------------------- 3 · esquecimento

def _esquecimento_runs(seed=101, T=1.5):
    """O esquecimento da rede `seed`: a cada ciclo, o mapa da covariância com as forças c(n) do ciclo (no plano de
    c = 1) e o teste com pista de cada memória na LIF final com as mesmas forças (pista por t_cue, depois livre)."""
    from .simulacoes import _rede
    cfg = cycle_params(load_config(resolve("configs/esquecimento.json")))
    Y = cfg["cycles"]
    _, cov, data = _base()
    c0 = c0_plan(cfg, data.digits).query("seed == @seed").sort_values("mem").c0.to_numpy()
    net, ref = _rede("0/1"), HopfieldCov(data.patterns)
    net.T = T
    cycles = []
    for n in range(Y["n"]):
        c = c0 * Y["gamma"] ** n
        ref.set_strength(c)
        net.set_strength(c)
        tests = []
        for k in range(len(data.xi)):
            j = k * cov.reps
            net.recall(cov.cues[j], seed=seed * 100 + n * 10 + k, clamp=())
            i, t = net.spikes
            tests.append(_run_lif(net, data, i, t, T, f"pista do {data.digits[k]}", cue=np.flatnonzero(cov.cues[j] > 0),
                                  cue_until=net.t_cue) | dict(lab=cov))
        energy = lambda S, W=ref.W.copy(), b=ref.b.copy(): -0.5 * np.einsum("ni,ij,nj->n", S, W, S) - S @ b
        cycles.append(dict(n=n, c=c, field=cov.energy_field(energy), energy=energy, tests=tests))
    return cycles, cov, data, dict(c50=Y["c50"])


def _rotulo(c, c50):
    rel = c / c50
    return "acima de c₅₀" if rel > 1.02 else "em c₅₀" if rel > 0.98 else "abaixo de c₅₀"


def gif_esquecimento_mapa(path, seed=101, frames=14, fps=8):
    """O esquecimento no mapa, um ciclo depois do outro: uma coluna por memória; em cima, o mapa da covariância com as
    forças do ciclo e o rastro da LIF no teste com pista daquela memória; embaixo, o m das três memórias."""
    cycles, cov, data, info = _esquecimento_runs(seed)
    M, digits, side = len(data.xi), data.digits, int(np.sqrt(data.xi.shape[1]))
    Zs = np.concatenate([cy["field"][2][np.isfinite(cy["field"][2])] for cy in cycles])
    levels = np.linspace(Zs.min(), Zs.max(), 21)
    fig, axes = plt.subplots(2, M, figsize=(6 * M, 8.5), gridspec_kw=dict(height_ratios=[1.35, 1]))
    title = fig.suptitle("", y=0.995, fontsize=13)
    state, art = dict(cycle=-1), {}

    def draw_cycle(cy):
        for k in range(M):
            ax, axm, r = axes[0, k], axes[1, k], cy["tests"][k]
            ax.clear(), axm.clear()
            cf = ax.contourf(*cy["field"], levels=levels, cmap="viridis", extend="both")
            for kk in range(M):
                ax.scatter(*cov.proj(cov.xi[kk])[0], s=250, marker="*", c=COLORS[kk], edgecolors="k", zorder=6)
            ax.set(xlabel="CP1", ylabel="CP2", title=f"memória {digits[k]}: c = {cy['c'][k]:.2f} "
                                                     f"({_rotulo(cy['c'][k], info['c50'])})")
            lc, head = _trail(ax)
            inset = ax.inset_axes([0.0, 0.70, 0.28, 0.28])
            inset.set(xticks=[], yticks=[])
            art[k] = dict(lc=lc, head=head, img=inset.imshow(-np.ones((side, side)), cmap="gray_r", vmin=-1, vmax=1),
                          cursor=_painel_m(axm, r, digits))
            axm.set_title(f"pista do {digits[k]}: " + axm.get_title())
        axes[1, 0].legend(fontsize=8, loc="center right")
        if "cbar" not in art:
            art["cbar"] = fig.colorbar(cf, ax=axes[0, :].tolist(), label="energia E (covariância)", shrink=0.8)
        title.set_text(f"Esquecimento da rede {seed}: ciclo {cy['n']} de 8 (a força cai 12% por ciclo; "
                       f"c₅₀ = {info['c50']:.2f})")

    def frame(f):
        n, rr = divmod(f, frames)
        cy = cycles[n]
        if state["cycle"] != n:
            draw_cycle(cy)
            state["cycle"] = n
        for k in range(M):
            r = cy["tests"][k]
            i = _idx(r, rr, frames)
            kk = _dominante(_m_now(r, i))
            _set_trail(art[k]["lc"], art[k]["head"], cov.proj(r["P"][: i + 1]), COLORS[k],
                       COLORS[kk] if kk is not None else "white")
            art[k]["img"].set_data(r["P"][i].reshape(side, side))
            art[k]["cursor"].set_xdata([r["x"][i]] * 2)
        return []

    fig.subplots_adjust(left=0.05, right=0.88, top=0.92, bottom=0.07, hspace=0.3, wspace=0.25)
    return _save(fig, frame, len(cycles) * frames, path, fps)


def gif_esquecimento_redes(path, seed=101, frames=14, fps=8, max_edges=1500):
    """O mesmo esquecimento (mesmos quadros), na rede: uma coluna por memória testada, com os pesos G·c·W do ciclo
    (afinam quando c cai); preto: disparou nos últimos 100 ms; contorno roxo: a pista."""
    cycles, cov, data, info = _esquecimento_runs(seed)
    M, digits = len(data.xi), data.digits
    xy, group = Fig.circle(data.xi)
    vmax = max(np.abs(cy["tests"][0]["W"]).max() for cy in cycles)
    fig, axes = plt.subplots(1, M, figsize=(6 * M, 6.4))
    title = fig.suptitle("", y=0.99, fontsize=13)
    paint = lambda mask, on, off: np.where(mask[:, None], to_rgba(on), to_rgba(off))
    state, dots, titles = dict(cycle=-1), [], []

    def draw_cycle(cy):
        dots.clear(), titles.clear()
        for k, ax in enumerate(axes):
            ax.clear()
            Fig.weights(ax, cy["tests"][k]["W"], xy, group, vmax=vmax, max_edges=max_edges)
            dots.append(ax.scatter(*xy.T, s=22, zorder=3))
            titles.append(ax.set_title(""))
        title.set_text(f"Esquecimento da rede {seed}: ciclo {cy['n']} de 8, a rede no teste com pista de cada memória "
                       "(preto: aceso; contorno roxo: pista)")

    def frame(f):
        n, rr = divmod(f, frames)
        cy = cycles[n]
        if state["cycle"] != n:
            draw_cycle(cy)
            state["cycle"] = n
        for k in range(M):
            r = cy["tests"][k]
            i = _idx(r, rr, frames)
            on, t = r["P"][i] > 0, r["x"][i]
            cue = np.isin(np.arange(len(xy)), r["cue"]) & (t <= r["cue_until"])
            dots[k].set_facecolor(paint(on, FIRE, SILENT))
            dots[k].set_edgecolor(paint(cue, INPUT, "none"))
            dots[k].set_linewidths(1.5)
            dots[k].set_sizes(np.where(on, 45, 18))
            m = _m_now(r, i)
            titles[k].set_text(f"pista do {digits[k]}, c = {cy['c'][k]:.2f} ({_rotulo(cy['c'][k], info['c50'])})\n"
                               f"{t:.2f} s · m = " + " / ".join(f"{v:.2f}" for v in m))
        return []

    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02, wspace=0.05)
    return _save(fig, frame, len(cycles) * frames, path, fps)
