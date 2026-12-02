"""Figuras dos conceitos: pesos, rede, ciclos, adaptação, sincronia, evento, calibração, varreduras."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from evaluator import chi, event_times, overlap_bins, sync
from model import hebb, hebb01, HopfieldCov

from ..graficos.base import COLORS, Fig, INHIB
from .comum import GRAY, num


def fig_pesos_circulo(xi):
    """Os pesos das três regras na rede circular (neurônios agrupados por memória; verde positivo, vermelho
    negativo; só as 3000 conexões mais fortes)."""
    xy, group = Fig.circle(xi)
    Ws = {"Hebb ±1": hebb(xi), "0/1 (Amit & Brunel)": hebb01(xi), "covariância": HopfieldCov(xi).W}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    notes = ("o fundo (−1 em todas) fica todo conectado", "só dentro de cada memória", "dentro: +; entre memórias: −")
    for ax, (name, W), note in zip(axes, Ws.items(), notes):
        Fig.weights(ax, W, xy, group)
        ax.set_title(f"{name}\n{note}", fontsize=10)
    fig.text(0.5, 0.02, "verde: excita · vermelho: inibe · anel: cor da memória (cinza: fundo)", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig_pesos_matriz(xi):
    """As matrizes de pesos N×N das três regras, com os neurônios ordenados por memória (o fundo por último);
    vermelho negativo, verde positivo, cada painel na sua escala."""
    P = len(xi)
    group = np.where((xi > 0).any(0), (xi > 0).argmax(0), -1)
    order = np.argsort(np.where(group < 0, P, group), kind="stable")
    edges = np.cumsum([(group == k).sum() for k in range(P)])
    Ws = {"Hebb ±1": hebb(xi), "0/1 (Amit & Brunel)": hebb01(xi), "covariância": HopfieldCov(xi).W}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (name, W) in zip(axes, Ws.items()):
        W = W[np.ix_(order, order)]
        v = np.abs(W).max()
        im = ax.imshow(W, cmap="RdYlGn", vmin=-v, vmax=v, interpolation="nearest")
        for e in edges:
            ax.axhline(e - 0.5, c="k", lw=0.4)
            ax.axvline(e - 0.5, c="k", lw=0.4)
        ax.set(xticks=[], yticks=[], title=name, xlabel="memórias | fundo", ylabel="memórias | fundo")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig


def _desenha_rede(ax, xi, rede=None, pesos=True):
    """A rede final num círculo: os neurônios no anel (as conexões 0/1 dentro de cada memória) e a inibição global como
    um disco no centro. Devolve as posições, os pontos dos neurônios e o disco."""
    xy, group = Fig.circle(xi)
    if pesos:
        Fig.weights(ax, hebb01(xi), xy, group, max_edges=1500)
    else:                                                            # só o anel (quem chama desenha os pesos)
        ax.scatter(*(1.07 * xy).T, s=8, c=[COLORS[g] if g >= 0 else "#b5b4ae" for g in group], marker="s", linewidths=0)
        ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect="equal")
        ax.axis("off")
    dots = ax.scatter(*xy.T, s=14, c=GRAY, zorder=3)
    disc = ax.scatter([0], [0], s=600, c=INHIB_OFF, edgecolors=INHIB, linewidths=1, zorder=3)
    ax.text(0, -0.32, "inibição global\n(acende com os disparos)", ha="center", va="top", fontsize=7, color=INHIB, zorder=4)
    return xy, dots, disc


INHIB_OFF = "#f4b6b6"                                                # o disco da inibição global, apagado


def fig_rede(xi, rede):
    """A rede final: os neurônios (as memórias e o fundo), as conexões 0/1 e a inibição global."""
    fig, ax = plt.subplots(figsize=(6, 6))
    _desenha_rede(ax, xi, rede)
    ax.set_title("anel: neurônios (cor da memória; cinza: fundo)\ncentro: inibição global", fontsize=10)
    legend = (("#1a9e3f", "pesos: só dentro da memória (0/1)"),
              (INHIB, f"cada disparo tira {num(float(rede['k']))} mV de todos"))
    ax.legend(handles=[Line2D([], [], c=c, lw=2, label=t) for c, t in legend],
              loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    fig.text(0.5, 0.01, f"+ entrada Poisson em todos: 100 fontes externas por neurônio, a ν_ext = {float(rede['nu']):g} Hz",
             ha="center", fontsize=9)
    return fig


def fig_ciclos(c50, gamma, factors, n, xi, k=1, show=(0, 4, 8)):
    """O esquecimento imposto: a força c de cada memória multiplica os pesos dela (w = c·ξξ/N) e cai a cada ciclo,
    c = c⁰·γ^ciclo. À direita, a memória k desenhada com intensidade ∝ c nos ciclos `show`."""
    c0 = c50 / gamma ** (n - 1) * np.asarray(factors)
    fig, (ax, im) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    cycles = np.arange(n)
    for j, c in enumerate(c0):
        ax.plot(cycles, c * gamma ** cycles, marker="o", c=plt.cm.Blues(0.4 + 0.25 * j), label=f"c⁰ = {num(c)}")
    ax.axhline(c50, c="r", ls="--", label=f"c₅₀ = {num(c50)}")
    ax.text(0, c50 * 0.88, "abaixo de c₅₀: a recuperação cai à metade", color="r", fontsize=8)
    ax.set(xlabel="ciclo", ylabel="força c (multiplica os pesos)", title=f"$c = c^0 \\cdot {num(gamma)}^{{\\mathrm{{ciclo}}}}$")
    ax.legend(fontsize=8)
    side = int(np.sqrt(xi.shape[1]))
    pattern = (xi[k] > 0).reshape(side, side)
    rows = [np.hstack([np.pad(pattern * c * gamma ** s, 1) for s in show]) for c in c0]
    im.imshow(np.vstack(rows), cmap="gray_r", vmin=0, vmax=c0.max())
    step = side + 2
    im.set(xticks=step * np.arange(len(show)) + step / 2, xticklabels=[f"ciclo {s}" for s in show],
           yticks=step * np.arange(len(c0)) + step / 2, yticklabels=[f"c⁰ = {num(c)}" for c in c0],
           title="a memória enfraquece (intensidade ∝ c)")
    fig.tight_layout()
    return fig


def adaptacao_trace(d_a=0.5, current=1.2, T=300, dt=0.05, tau=20, tau_a=300, mu=12, theta=20, reset=10, ref=2):
    """Um LIF com corrente constante (mV/ms) e adaptação: τ du/dt = −(u − μ) − A + τ·I; dA/dt = −A/τ_a; a cada
    disparo, u → reset e A → A + d_a. Devolve tempo (ms), u, A (mV) e os disparos."""
    t = np.arange(0, T, dt)
    u, A, spikes, last = np.full(len(t), float(mu)), np.zeros(len(t)), [], -np.inf
    for k in range(1, len(t)):
        A[k] = A[k - 1] - dt * A[k - 1] / tau_a
        if t[k] - last < ref:
            u[k] = reset
            continue
        u[k] = u[k - 1] + dt * ((mu - u[k - 1] - A[k]) / tau + current)
        if u[k] >= theta:
            spikes.append(t[k])
            u[k], A[k], last = reset, A[k] + d_a, t[k]
    return t, u, A, np.array(spikes)


def fig_adaptacao(d_a=0.5, so_potencial=False):
    """O mesmo neurônio com corrente constante, sem e com adaptação: A cresce a cada disparo e o neurônio desacelera.
    so_potencial: só o painel de u."""
    if so_potencial:
        fig, a = plt.subplots(figsize=(8, 2.8))
    else:
        fig, (a, b) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    for da, color in ((0.0, "gray"), (d_a, COLORS[1])):
        t, u, A, spikes = adaptacao_trace(da)
        a.plot(t, u, c=color, lw=1, label=f"$d_a$ = {num(da)} mV: {len(spikes)} disparos")
        if not so_potencial:
            b.plot(t, A, c=color)
    a.axhline(20, c="r", ls=":", lw=1)
    a.set(ylabel="u (mV)", title="mesma corrente constante; com adaptação, os disparos se espaçam")
    a.legend(fontsize=8, loc="lower right")
    if so_potencial:
        a.set_xlabel("tempo (ms)")
    else:
        b.set(xlabel="tempo (ms)", ylabel="A (mV)")
    fig.tight_layout()
    return fig


def fig_c50(grade, nu, c50):
    """A calibração em ν: o m e o R medianos (as 3 memórias e as réplicas) para cada força c; c₅₀ = onde m cruza 0,5."""
    g = grade[np.isclose(grade.nu_ext, nu)].groupby("c")[["m", "R"]].median()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(g.index, g.m, "o-", c=COLORS[0], label="m mediano (teste com pista)")
    ax.axhline(0.5, c="k", ls=":", lw=1)
    ax.plot([c50, c50], [0, 0.5], c="r", lw=1.5)
    ax.annotate(f"c₅₀ = {num(c50)}", (c50, 0.5), xytext=(c50 + 0.15, 0.3), color="r", arrowprops=dict(arrowstyle="->", color="r"))
    ax.set(xlabel="força c (a mesma nas 3 memórias)", ylabel="m", ylim=(0, 1.05), title=f"calibração em ν = {nu:g} Hz")
    b = ax.twinx()
    b.plot(g.index, g.R, "s--", c=COLORS[1], label="R mediano (eventos/s no repouso)")
    b.set_ylabel("R (eventos/s)", color=COLORS[1])
    fig.legend(fontsize=8, loc="center right", bbox_to_anchor=(0.88, 0.45))
    fig.tight_layout()
    return fig


def _trens(n=12, rate=20, T=2.0, jitter=0.002, seed=0):
    """Dois grupos de n neurônios com a mesma taxa: independentes e juntos (todos disparam nos mesmos instantes,
    com `jitter` s de diferença)."""
    rng = np.random.default_rng(seed)
    ind = [np.sort(rng.uniform(0, T, rng.poisson(rate * T))) for _ in range(n)]
    events = rng.uniform(0, T, rng.poisson(rate * T))
    syn = [np.sort(np.clip(events + rng.normal(0, jitter, len(events)), 0, T - 1e-6)) for _ in range(n)]
    flat = lambda trains: (np.concatenate([np.full(len(x), k) for k, x in enumerate(trains)]), np.concatenate(trains))
    return flat(ind), flat(syn)


def _populacao(ax, t, n, t_max, bin=0.01):
    """A atividade média do grupo em janelas de 10 ms (o que χ compara com a de cada neurônio)."""
    edges = np.arange(0, t_max + bin, bin)
    ax.bar(edges[:-1], np.histogram(t, edges)[0] / n, width=bin, align="edge", color="k")
    ax.set(xlim=(0, t_max), ylim=(0, 1), ylabel="média\npor 10 ms")


def fig_sincronia(n=12, rate=20, T=2.0, t_max=0.5):
    """S e χ em dois grupos de mesma taxa, independentes e juntos, com a atividade média por janela embaixo. Devolve a
    figura e (S, χ) de cada grupo: S fica alto nos dois; χ separa."""
    groups = _trens(n, rate, T)
    fig, axes = plt.subplots(2, 2, figsize=(10, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    out = []
    for col, ((i, t), name, color) in enumerate(zip(groups, ("independentes", "juntos"), ("gray", COLORS[1]))):
        s, c = sync(i, t, np.arange(n)), chi(i, t, np.arange(n), T)
        out.append((s, c))
        axes[0, col].scatter(t, i, s=40, c=color, marker="|")
        axes[0, col].set(title=f"{name}: S = {num(s)},  χ = {num(c)}", ylabel="neurônio" if col == 0 else None)
        _populacao(axes[1, col], t, n, t_max)
        axes[1, col].set_xlabel("tempo (s)")
    fig.text(0.5, 0.01, "S = fração dos disparos com outro a menos de 10 ms · "
             f"χ ≈ 1/√N = {num(1 / np.sqrt(n))} se independentes, ≈ 1 se juntos (a média por janela varia muito)",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig, out[0], out[1]


def fig_evento(i, t, xi, digits, T, bin=0.025, t_max=1.5):
    """O critério de evento nos primeiros t_max s: m_k em janelas de 25 ms; um evento é m_k ≥ 0,5 por ≥ 3 janelas
    (75 ms), a maior entre as memórias (faixa na cor da memória). Picos mais curtos não contam."""
    cells = [np.flatnonzero(x > 0) for x in xi]
    m = overlap_bins(i, t, cells, T, bin, n=xi.shape[1])
    tb = (np.arange(m.shape[1]) + 0.5) * bin
    ev = event_times(i, t, cells, T, n=xi.shape[1])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k, d in enumerate(digits):
        ax.plot(tb, m[k], c=COLORS[k], label=f"memória {d}")
    for k, a, b in ev:
        if a < t_max:
            ax.axvspan(a, b, color=COLORS[k], alpha=0.25)
    if ev and ev[0][1] < t_max:
        k, a, b = ev[0]
        ax.annotate("evento: ≥ 0,5 por ≥ 75 ms", ((a + b) / 2, 1.0), xytext=((a + b) / 2, 1.1), ha="center", fontsize=8)
    inside = np.zeros(m.shape[1], bool)
    for _, a, b in ev:
        inside[int(round(a / bin)):int(round(b / bin))] = True
    short = np.flatnonzero((m.max(0) >= 0.5) & ~inside & (tb < t_max))
    if len(short):
        ax.annotate("pico curto: não conta", (tb[short[0]], m[:, short[0]].max()), xytext=(15, -35),
                    textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.axhline(0.5, c="k", ls=":", lw=1)
    ax.set(xlabel="tempo (s)", ylabel="$m_k$ (janelas de 25 ms)", ylim=(-0.2, 1.2), xlim=(0, t_max))
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def _grade(ax, on, group, colors):
    """O estado como imagem 14×14: neurônios acesos na cor da memória (fundo em cinza escuro), sobre o desenho claro
    das memórias."""
    base = np.where(group[:, None] >= 0, 0.82 + 0.18 * colors[np.maximum(group, 0)], 1.0)
    rgb = base.copy()
    rgb[on] = colors[np.where(group[on] >= 0, group[on], len(colors) - 1)]
    side = int(np.sqrt(len(group)))
    return rgb.reshape(side, side, 3)


def _titulo_m(m, f, digits, ev, unit):
    current = [digits[k] for k, a, b in ev if a <= f < b]
    ms = " · ".join(f"m{d} = {num(m[k, f])}" for k, d in enumerate(digits))
    return f"{unit} {f + 1}" + (f" · evento: memória {current[0]}" if current else "") + f"\n{ms}"


def fig_varredura_ganho(table, escolhido):
    """m e a fração do fundo acesa por G: a janela em que a LIF ±1 recupera sem acender o fundo (sombreada)."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(table.G, table.m, "o-", c=COLORS[0], label="m (recuperação)")
    ax.plot(table.G, table["fundo aceso"], "s--", c="gray", label="fundo aceso")
    ok = table[(table.m > 0) & (table["fundo aceso"] == 0)].G
    ax.axvspan(ok.min() - 1, ok.max() + 1, color=COLORS[2], alpha=0.2, label="janela")
    ax.axvline(escolhido, c="k", ls=":", lw=1)
    ax.set(xlabel="ganho G", ylabel="fração", title=f"LIF ±1: G escolhido = {escolhido:g}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_exploracao(df, escolhido=(360, 0.5, 0.5)):
    """A exploração do repouso: quantas memórias tiveram evento em 3 s, por ganho G (x) e inibição global k (y), um
    painel por adaptação d_a; ★ no escolhido (G, k, d_a)."""
    adapts = sorted(df.adapt.unique())
    fig, axes = plt.subplots(1, len(adapts), figsize=(4 * len(adapts), 3.4), sharey=True)
    for ax, a in zip(np.atleast_1d(axes), adapts):
        t = df[df.adapt == a].pivot_table("n_mem", index="k", columns="G")
        ax.imshow(t.values, cmap="Greens", vmin=0, vmax=3, origin="lower", aspect="auto")
        for (r, c), v in np.ndenumerate(t.values):
            ax.text(c, r, f"{round(v)}", ha="center", va="center", fontsize=9,    # média arredondada (como no artigo)
                    color="white" if v > 2.2 else "black")
            if v == 3:                                                  # as três memórias em todas as sementes
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="k", lw=1.6))
        ax.set(xticks=range(len(t.columns)), xticklabels=[f"{x:g}" for x in t.columns],
               yticks=range(len(t.index)), yticklabels=[f"{y:g}".replace(".", ",") for y in t.index],
               xlabel="ganho G", title=f"adaptação $d_a$ = {num(a)} mV")
        if a == escolhido[2]:
            ax.plot(list(t.columns).index(escolhido[0]) + 0.3, list(t.index).index(escolhido[1]) + 0.27, "*", ms=11,
                    color="gold", mec="k", mew=0.6)                     # no canto da célula, sem cobrir o número
    np.atleast_1d(axes)[0].set_ylabel("inibição global k (mV)")
    n = df.seed.nunique() if "seed" in df else 1
    nu = f", ν_ext = {df.nu.iloc[0]:g} Hz" if "nu" in df else ""
    fig.suptitle(f"memórias com evento num repouso de 3 s (de 3; média de {n} sementes{nu})" if n > 1 else
                 f"memórias com evento num repouso de 3 s (de 3{nu})", fontsize=10)
    fig.tight_layout()
    return fig
