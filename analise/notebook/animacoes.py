"""Animações (GIFs em results/animacoes/): sincronia, repouso da rede, H1, esquecimento, reativação."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from data import Data
from evaluator import chi, event_times, overlap, overlap_bins, pattern_events, sync
from model import Hopfield, HopfieldCov
from run import c0_plan, cycle_params
from utils import load_config, resolve, seed_of

from ..graficos.base import COLORS, Fig, INHIB, WEIGHTS
from ..graficos.resultados import _test_rgb
from .comum import DARK, GRAY, num, _cores, _save
from .conceitos import _desenha_rede, _grade, INHIB_OFF, _populacao, _titulo_m, _trens
from .simulacoes import rede_final


def gif_sincronia(path, n=12, rate=20, T=2.0, t_max=0.5, frames=50, fps=8):
    """Animação dos dois grupos de fig_sincronia: os disparos aparecem no tempo, com a janela de ±10 ms em volta do
    instante atual e S e χ calculados até ali."""
    groups = _trens(n, rate, T)
    fig, axes = plt.subplots(2, 2, figsize=(10, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    def frame(f):
        now = t_max * (f + 1) / frames
        for col, ((i, t), name, color) in enumerate(zip(groups, ("independentes", "juntos"), ("gray", COLORS[1]))):
            a, b = axes[0, col], axes[1, col]
            a.clear(); b.clear()
            seen = t <= now
            a.scatter(t[seen], i[seen], s=40, c=color, marker="|")
            a.axvspan(now - 0.01, now + 0.01, color="gold", alpha=0.4)
            s, c = sync(i[seen], t[seen], np.arange(n)), chi(i[seen], t[seen], np.arange(n), max(now, 0.02))
            a.set(xlim=(0, t_max), ylim=(-1, n), title=f"{name}: S = {num(s)},  χ = {num(c)}")
            _populacao(b, t[seen], n, t_max)
            b.set_xlabel("tempo (s)")
    fig.tight_layout()
    return _save(fig, frame, frames, path, fps)


def gif_rede_repouso(rede, xi, digits, T, path, bin=0.025, fps=8):
    """Animação de um repouso da rede final: o círculo (os neurônios acendem quando disparam; o disco da inibição
    global, com os disparos), a grade 14×14 e m_k. Por
    janela de 25 ms, m_k = (fração da memória k que disparou) − (fração do resto); evento: m_k ≥ 0,5 por ≥ 3 janelas."""
    N = xi.shape[1]
    i, t = rede["i"], rede["t"]
    cells = [np.flatnonzero(x > 0) for x in xi]
    m = overlap_bins(i, t, cells, T, bin, n=N)
    ev = [(k, int(round(a / bin)), int(round(b / bin))) for k, a, b in event_times(i, t, cells, T, n=N)]
    nb = m.shape[1]
    group, colors = _cores(xi)
    fig = plt.figure(figsize=(8, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.2], width_ratios=[1.15, 1])
    ax_c, ax_g, ax_m = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    xy, dots_e, disc = _desenha_rede(ax_c, xi, rede)
    ax_c.set_title("a rede (centro: inibição global)", fontsize=9)
    img = ax_g.imshow(_grade(ax_g, np.zeros(N, bool), group, colors)); ax_g.set(xticks=[], yticks=[])
    ax_g.set_xlabel("claro: memória · forte: disparou · cinza: fundo", fontsize=8)
    tb = (np.arange(nb) + 0.5) * bin
    lines = [ax_m.plot([], [], c=COLORS[k], label=f"memória {d}")[0] for k, d in enumerate(digits)]
    ax_m.axhline(0.5, c="k", ls=":", lw=1)
    ax_m.set(xlim=(0, T), ylim=(-0.2, 1.05), xlabel="tempo (s)", ylabel="$m_k$")
    ax_m.legend(fontsize=8, ncol=3, loc="upper right")
    title = fig.suptitle(_titulo_m(m, 0, digits, ev, "janela"), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    win = [(t >= b * bin) & (t < (b + 1) * bin) for b in range(nb)]
    def frame(f):
        on_e = np.zeros(N, bool); on_e[np.unique(i[win[f]])] = True
        face = np.where(on_e[:, None], colors[np.where(group >= 0, group, len(colors) - 1)], plt.matplotlib.colors.to_rgb(GRAY))
        dots_e.set_facecolor(face); dots_e.set_sizes(np.where(on_e, 40, 14))
        n_e = int(win[f].sum())                                     # a inibição global: ∝ disparos na janela
        disc.set_facecolor(plt.matplotlib.colors.to_rgb(INHIB if n_e else INHIB_OFF))
        disc.set_sizes([min(600 + 10 * n_e, 1400)])
        img.set_data(_grade(ax_g, on_e, group, colors))
        title.set_text(f"t = {1000 * (f + 1) * bin:.0f} ms · " + _titulo_m(m, f, digits, ev, "janela"))
        for k, line in enumerate(lines):
            line.set_data(tb[:f + 1], m[k, :f + 1])
    return _save(fig, frame, nb, path, fps, dpi=60)


def gif_h1(path, seed=101, steps=120, frames=None, fps=8):
    """H1 em tempo real, só com ruído, sem pista, nas forças c⁰ da rede `seed`: a LIF com a sua entrada Poisson (o
    repouso do ciclo 0, em janelas de 25 ms) e as clássicas ±1 e com covariância com ruído gaussiano no campo, no σ
    mais favorável a cada uma (varreduras); cada uma na grade 14×14 com m_k embaixo."""
    from .simulacoes import repousos_rede
    from .tabelas import sigma_favoravel
    cfg = cycle_params(load_config(resolve("configs/esquecimento.json")))
    data = Data(**cfg["data"])
    xi, digits, N = data.xi, data.digits, data.xi.shape[1]
    c0 = c0_plan(cfg, digits).query("seed == @seed").sort_values("mem").c0.to_numpy()
    i, t = repousos_rede(seed, cycles=(0,))[0][0]
    lif_on = np.array([np.isin(np.arange(N), i[(t >= b * 0.025) & (t < (b + 1) * 0.025)]) for b in range(steps)])
    panels = {"LIF, entrada Poisson (ν = 6 Hz)": lif_on}
    for name, Net in (("clássica ±1", Hopfield), ("clássica com covariância", HopfieldCov)):
        s_ = sigma_favoravel(name)
        net = Net(xi)
        net.set_strength(c0)
        panels[f"{name}, σ = " + f"{s_:.3g}".replace(".", ",")] = net.noise_rest(steps, s_, seed_of("gif_h1", seed, name)) > 0
    ms = {k: np.array([[overlap(s, x) for s in on] for x in xi]) for k, on in panels.items()}
    evs = {k: pattern_events(m, 0.5, 3) for k, m in ms.items()}
    group, colors = _cores(xi)
    n = frames or steps
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.8), gridspec_kw=dict(height_ratios=[2.2, 1]))
    imgs, lines, titles = [], [], []
    for col, (name, on) in enumerate(panels.items()):
        imgs.append(axes[0, col].imshow(_grade(None, on[0], group, colors)))
        axes[0, col].set(xticks=[], yticks=[])
        titles.append(axes[0, col].set_title(name, fontsize=9))
        b = axes[1, col]
        lines.append([b.plot([], [], c=COLORS[k])[0] for k in range(len(xi))])
        b.axhline(0.5, c="k", ls=":", lw=1)
        b.set(xlim=(0, steps), ylim=(-0.2, 1.05), xlabel="janela de 25 ms" if col == 0 else "varredura")
    axes[1, 0].set_ylabel("$m_k$")
    fig.suptitle(f"H1 em tempo real: só ruído, sem pista (rede {seed}, forças do ciclo 0)", fontsize=11)
    fig.tight_layout()

    def frame(f):
        for col, (name, on) in enumerate(panels.items()):
            imgs[col].set_data(_grade(None, on[f], group, colors))
            current = [digits[k] for k, a, b in evs[name] if a <= f < b]
            titles[col].set_text(name + (f"\nevento: memória {current[0]}" if current else "\n"))
            for k, line in enumerate(lines[col]):
                line.set_data(np.arange(f + 1), ms[name][k, :f + 1])
    return _save(fig, frame, n, path, fps, dpi=60)


def gif_esquecimento(esq, xi, digits, path, win=0.05, hold=4, fps=8, gap=2.0):
    """Como a rede esquece, ciclo a ciclo. Em cima, à esquerda: a rede no mesmo círculo do rede_repouso.gif, com as
    conexões de cada memória com espessura ∝ c; os neurônios acendem com os disparos do teste com pista (contorno
    preto: pista presa), em janelas de `win` s. Em cima, à direita: o empurrão de um surto da memória num vizinho,
    (n − 1)·(G·c/N − k) mV (excitação menos a inibição global), contra os `gap` mV que faltam até o limiar (com a
    entrada Poisson, o potencial médio fica em ≈ 18 mV).
    Embaixo: o que cada pista recupera no fim do teste e m ao longo dos ciclos."""
    gamma = float(esq["c"][0, 1] / esq["c"][0, 0])                       # c = c⁰·γ^ciclo
    cycles, P, N = esq["cycles"], len(xi), xi.shape[1]
    G, T, c50, kg = float(esq["G"]), float(esq["T"]), float(esq["c50"]), float(esq["k"])
    c = esq["c"]
    m = np.array([[overlap(np.where(esq["states"][j, k], 1, -1), xi[k], np.flatnonzero(esq["clamps"][j, k]))
                   for j in range(len(cycles))] for k in range(P)])
    rede = rede_final()                                                         # a mesma rede desenhada na 3.7
    xy, group = Fig.circle(xi)
    cells = [np.flatnonzero(group == k) for k in range(P)]
    n = np.array([len(x) for x in cells])
    push = (n - 1)[:, None] * (G * c / N - kg)                     # mV, memórias × ciclos (− k: inibição global)
    colors = np.array([plt.matplotlib.colors.to_rgb(COLORS[k]) for k in range(P)])

    fig = plt.figure(figsize=(10, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1], width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[0, 1])
    sub = gs[1, 0].subgridspec(1, P, wspace=0.08)
    grids = [fig.add_subplot(sub[0, k]) for k in range(P)]
    ax_m = fig.add_subplot(gs[1, 1])

    # a rede: o mesmo círculo do rede_repouso.gif; as arestas E→E de cada memória com espessura e opacidade ∝ c
    _, dots, _ = _desenha_rede(ax, xi, rede, pesos=False)
    green = WEIGHTS(1.0)[:3]
    edges, s_ = [], np.linspace(0, 1, 12)[:, None]
    arc = lambda a, b: (1 - s_) ** 2 * a + 2 * s_ * (1 - s_) * 0.25 * (a + b) + s_ ** 2 * b   # curva para dentro
    for k, cl in enumerate(cells):
        i, j = np.triu_indices(len(cl), 1)
        lc = LineCollection([arc(xy[a], xy[b]) for a, b in zip(cl[i], cl[j])], colors=[green], zorder=2)
        ax.add_collection(lc)
        edges.append(lc)
    is_cue = esq["clamps"].any(axis=(0, 1))
    dots.set_edgecolors(np.where(is_cue[:, None], (0, 0, 0, 1), (0, 0, 0, 0)))
    dots.set_linewidths(0.9)
    ax.set_title("a rede (centro: inibição global) no teste com pista\nverde: pesos, espessura ∝ c", fontsize=8)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=GRAY, mec="k", label="pista (presa)"),
                       Line2D([], [], marker="o", ls="", mfc=COLORS[1], mec="none", label="disparou")],
              fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)

    # o empurrão de um surto
    bars = ax_p.bar(range(P), push[:, 0], color=colors, edgecolor="k", lw=0.5)
    ax_p.axhline(gap, c="r", ls="--", lw=1.2, label=f"{gap:g} mV: o que falta até o limiar (20 − {20 - gap:g})")
    ax_p.legend(fontsize=8, loc="upper right")
    ax_p.set(xticks=range(P), xticklabels=[f"memória {d}\n(n = {k})" for d, k in zip(digits, n)],
             ylim=(min(0, push.min() * 1.3), push.max() * 1.3), ylabel="mV")
    ax_p.set_title(f"por que esquece: o empurrão de um surto\nda memória em cada vizinho = (n − 1)·(G·c/N − k), k = {num(kg)} mV",
                   fontsize=9)
    labels = [ax_p.text(k, 0, "", ha="center", va="bottom", fontsize=8,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1)) for k in range(P)]

    imgs = []
    for k, g in enumerate(grids):
        imgs.append(g.imshow(_test_rgb(esq["states"][0, k], xi[k], np.flatnonzero(esq["clamps"][0, k]), k, apagados=False)))
        g.set(xticks=[], yticks=[])
    grids[1].set_xlabel("o que a pista recupera no fim do teste\nescuro: pista · cor: memória que acendeu · cinza: fundo que acendeu", fontsize=8)
    lines = [ax_m.plot([], [], "o-", c=COLORS[k], ms=4, label=f"memória {d}")[0] for k, d in enumerate(digits)]
    ax_m.axhline(0.5, c="k", ls=":", lw=1, label="lembrada: m ≥ 0,5")
    ax_m.set(xlim=(cycles[0] - 0.3, cycles[-1] + 0.3), ylim=(-0.25, 1.05), xlabel="ciclo", ylabel="m")
    ax_m.legend(fontsize=7, loc="lower left", ncol=2)
    title = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    n_win = int(round(T / win))
    frames = [(j, w) for j in range(len(cycles)) for w in list(range(n_win)) + [n_win - 1] * hold]
    sc, sk, si, st = esq["spk_cycle"], esq["spk_mem"], esq["spk_i"], esq["spk_t"]
    def frame(f):
        j, w = frames[f]
        # cada grupo mostra o teste da sua própria pista; o fundo, o de qualquer teste
        sel = (sc == j) & (st >= w * win) & (st < (w + 1) * win)
        fired = np.zeros(N, bool)
        for k in range(P):
            fired[np.intersect1d(si[sel & (sk == k)], cells[k])] = True
        fired[np.intersect1d(si[sel], np.flatnonzero(group < 0))] = True
        face = np.where(fired[:, None], np.where(group[:, None] >= 0, colors[np.maximum(group, 0)], plt.matplotlib.colors.to_rgb(DARK)),
                        plt.matplotlib.colors.to_rgb(GRAY))
        dots.set_facecolor(face); dots.set_sizes(np.where(fired, 40, 14))
        for k, lc in enumerate(edges):
            r = c[k, j] / c.max()
            lc.set_linewidth(0.2 + 1.0 * r); lc.set_alpha(0.1 + 0.6 * r)
        for k in range(P):
            bars[k].set_height(push[k, j])
            ok = push[k, j] >= gap
            bars[k].set_hatch("" if ok else "//")
            labels[k].set_position((k, push[k, j]))
            labels[k].set_text(f"c = {num(c[k, j])}\n{num(push[k, j])} mV" + ("" if ok else "\nnão chega"))
            imgs[k].set_data(_test_rgb(esq["states"][j, k], xi[k], np.flatnonzero(esq["clamps"][j, k]), k, apagados=False))
            grids[k].set_title(f"m = {num(m[k, j])}", fontsize=9, color="black" if m[k, j] >= 0.5 else "#e34948")
        for k, line in enumerate(lines):
            line.set_data(cycles[:j + 1], m[k, :j + 1])
        title.set_text(f"ciclo {cycles[j]}: c = c⁰·{num(gamma)}^{cycles[j]} (os pesos de cada memória caem "
                       f"{round(100 * (1 - gamma))}% por ciclo) · "
                       f"teste t = {1000 * (w + 1) * win:.0f} ms")
    return _save(fig, frame, len(frames), path, fps, dpi=60)


def gif_reativacao(repousos, xi, digits, T, path, c=None, bin=0.025, step=2, fps=10):
    """Animação dos repousos de uma rede em alguns ciclos do esquecimento ({ciclo: (i, t)}): a grade 14×14 a cada
    `step` janelas de 25 ms, o m_k do repouso daquele ciclo e quantas reativações já houve. Com a força caindo, as
    reativações somem. c: {ciclo: força média}, para o título."""
    N = xi.shape[1]
    cells = [np.flatnonzero(x > 0) for x in xi]
    group, colors = _cores(xi)
    data = {}
    for cyc, (i, t) in repousos.items():
        m = overlap_bins(i, t, cells, T, bin, n=N)
        ev = [(k, int(round(a / bin)), int(round(b / bin))) for k, a, b in event_times(i, t, cells, T, n=N)]
        on = [np.isin(np.arange(N), i[(t >= b * bin) & (t < (b + 1) * bin)]) for b in range(m.shape[1])]
        data[cyc] = (m, ev, on)
    frames = [(cyc, b) for cyc in repousos for b in range(0, data[cyc][0].shape[1], step)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(4.8, 6.2), gridspec_kw=dict(height_ratios=[3, 1.3]))
    img = a.imshow(_grade(None, np.zeros(N, bool), group, colors)); a.set(xticks=[], yticks=[])
    title = a.set_title("ciclo 0\nt = 0000 ms · eventos: 0 · evento: memória 0", fontsize=10)
    tb = (np.arange(data[frames[0][0]][0].shape[1]) + 0.5) * bin
    lines = [b.plot([], [], c=COLORS[k], label=f"memória {d}")[0] for k, d in enumerate(digits)]
    b.axhline(0.5, c="k", ls=":", lw=1)
    b.set(xlim=(0, T), ylim=(-0.2, 1.05), xlabel="tempo no repouso (s)", ylabel="$m_k$")
    b.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    fig.tight_layout()
    def frame(f):
        cyc, k = frames[f]
        m, ev, on = data[cyc]
        img.set_data(_grade(None, on[k], group, colors))
        done = sum(1 for _, a_, _ in ev if a_ <= k)
        current = [digits[q] for q, a_, b_ in ev if a_ <= k < b_]
        force = f" (força média {num(c[cyc])})" if c else ""
        title.set_text(f"ciclo {cyc}{force}\nt = {1000 * (k + 1) * bin:.0f} ms · eventos: {done}"
                       + (f" · evento: memória {current[0]}" if current else ""))
        for q, line in enumerate(lines):
            line.set_data(tb[:k + 1], m[q, :k + 1])
    return _save(fig, frame, len(frames), path, fps)


def gif_plano_fase(i, t, xi, digits, T, path, d_a, titulo, c=1.0, bin=0.025, smooth=4, rastro=12, fps=10):
    """O plano de fase a_μ × A_μ animado, um painel por memória (a: fração da memória que disparou, média de
    `smooth` janelas; A: a adaptação média, mV). A bolinha é o estado atual, a linha forte é o rastro recente e a fraca
    é o caminho já percorrido; tracejado: A*, a adaptação em que o vale de a = 1 some. Embaixo, a_μ(t) com o cursor e
    os eventos (faixas)."""
    from .dinamica import PARAMS as P, atividade, delta
    i, t = np.asarray(i, int), np.asarray(t, float)
    tb, a, A = atividade(i, t, xi, T, bin=bin, d_a=d_a)
    a = np.array([np.convolve(x, np.ones(smooth) / smooth, mode="same") for x in a])
    n = (np.asarray(xi) > 0).sum(1)
    A_crit = n * (P["G"] * c / P["N"] - P["k"]) - delta()
    cells = [np.flatnonzero(x > 0) for x in xi]
    ev = event_times(i, t, cells, T, n=xi.shape[1])
    M, nbins = len(xi), a.shape[1]
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, M, height_ratios=[2.4, 1])
    top = [fig.add_subplot(gs[0, m]) for m in range(M)]
    ax_t = fig.add_subplot(gs[1, :])
    y_max = max(A.max(), A_crit.max()) * 1.1 + 0.5
    caminho, recente, ponto = [], [], []
    for m, (ax, d) in enumerate(zip(top, digits)):
        ax.axhline(A_crit[m], color=COLORS[m], ls="--", lw=1)
        ax.text(1.02, A_crit[m], "A*", color=COLORS[m], fontsize=8, va="bottom", ha="right")
        ax.axvspan(0.5, 1.05, color=COLORS[m], alpha=0.06, lw=0)
        caminho.append(ax.plot([], [], "-", color=COLORS[m], lw=0.8, alpha=0.25)[0])
        recente.append(ax.plot([], [], "-", color=COLORS[m], lw=2.2)[0])
        ponto.append(ax.plot([], [], "o", color=COLORS[m], ms=9, mec="k", mew=0.8)[0])
        ax.set(xlim=(-0.03, 1.05), ylim=(-0.5, y_max), xlabel="a (fração acesa)",
               title=f"memória {d} ({n[m]} neurônios)")
        ax.grid(alpha=0.25)
    top[0].set_ylabel("A (adaptação média, mV)")
    for k, t0, t1 in ev:
        ax_t.axvspan(t0, t1, color=COLORS[k], alpha=0.18, lw=0)
    for m, d in enumerate(digits):
        ax_t.plot(tb, a[m], color=COLORS[m], lw=1, alpha=0.35)
    vivas = [ax_t.plot([], [], color=COLORS[m], lw=1.6, label=f"memória {d}")[0] for m, d in enumerate(digits)]
    cursor = ax_t.axvline(0, color="k", lw=1)
    ax_t.set(xlim=(0, T), ylim=(-0.03, 1.05), xlabel="tempo (s)", ylabel="a")
    ax_t.legend(fontsize=8, ncol=M, loc="upper right")
    title = fig.suptitle(titulo, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def frame(f):
        lo = max(0, f - rastro)
        for m in range(M):
            caminho[m].set_data(a[m, :f + 1], A[m, :f + 1])
            recente[m].set_data(a[m, lo:f + 1], A[m, lo:f + 1])
            ponto[m].set_data([a[m, f]], [A[m, f]])
            vivas[m].set_data(tb[:f + 1], a[m, :f + 1])
        cursor.set_xdata([tb[f]])
        title.set_text(f"{titulo} · t = {1000 * tb[f]:.0f} ms")
    return _save(fig, frame, nbins, path, fps, dpi=80)
