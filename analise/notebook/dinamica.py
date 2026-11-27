"""Uma energia reduzida das assembleias, o limiar c*, o plano de fase a × A e os regimes da calibração.

a_μ ∈ [0, 1] é a fração acesa da memória μ (n_μ neurônios). A energia (em mV × neurônios) é

    E(a) = Σ_μ (Δ + A_μ) n_μ a_μ  −  ½ Σ_μ (G c_μ / N) (n_μ a_μ)²  +  ½ k (Σ_μ n_μ a_μ)²

o custo de acender (Δ: a distância do potencial médio ao limiar; A: a adaptação), o ganho da própria memória e a
inibição global. É uma aproximação para visualizar, não a dinâmica exata da LIF.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analise.graficos.base import COLORS

from .comum import num

__all__ = ["delta", "c_estrela", "energia", "atividade", "tabela_c_estrela", "fig_energia_1d", "fig_energia_2d",
           "fig_plano_fase", "fig_regimes", "PARAMS"]

def _params():
    """G, k, d_a, τ_a (s), C, J e ν_ext da rede final (configs/calibracao.json e a calibração)."""
    from utils import DEFAULT_CONFIG, load_config, resolve
    from .simulacoes import _nu
    base, cal = load_config(DEFAULT_CONFIG)["lif"], load_config(resolve("configs/calibracao.json"))
    L = {**base, **cal["lif"]}
    return dict(G=L["gain"], k=L["w_glob"], N=196, d_a=L["adapt"], tau_a=L["tau_a"] / 1000, C=cal["ext"]["C"],
                J=cal["ext"]["J"], nu=_nu(), u_rest=L["mu"], threshold=L["threshold"], tau=L["tau"] / 1000)


PARAMS = _params()


def delta(nu=PARAMS["nu"], u_rest=PARAMS["u_rest"], threshold=PARAMS["threshold"], tau=PARAMS["tau"], C=PARAMS["C"],
          J=PARAMS["J"]):
    """Δ (mV): o limiar menos o potencial médio com a entrada Poisson (u_rest + τ C J ν)."""
    return threshold - (u_rest + tau * C * J * nu)


def c_estrela(n, G=PARAMS["G"], k=PARAMS["k"], N=PARAMS["N"], d=None):
    """A força acima da qual a memória acesa (a = 1) é um vale: dE/da < 0 em a = 1."""
    d = delta() if d is None else d
    return (d / np.asarray(n, float) + k) * N / G


def energia(a, n, c, G=PARAMS["G"], k=PARAMS["k"], N=PARAMS["N"], d=None, A=0.0):
    """E(a): a (…, M) frações acesas; n, c, A por memória (M)."""
    d = delta() if d is None else d
    x = np.asarray(a, float) * np.asarray(n, float)                   # neurônios acesos de cada memória
    return ((d + np.asarray(A, float)) * x).sum(-1) - 0.5 * (G * np.asarray(c, float) / N * x ** 2).sum(-1) \
        + 0.5 * k * x.sum(-1) ** 2


def atividade(i, t, xi, T, bin=0.025, d_a=PARAMS["d_a"], tau_a=PARAMS["tau_a"]):
    """a_μ(t): a fração da memória μ que disparou em cada bin; A_μ(t): a adaptação média da memória (mV), o filtro
    d_a·Σ exp(−(t − t_k)/τ_a) dos disparos, no fim de cada bin. Devolve (tempos, a [M × bins], A [M × bins])."""
    i, t = np.asarray(i, int), np.asarray(t, float)
    nb = int(round(T / bin))
    edges = np.arange(nb + 1) * bin
    a, A = np.zeros((len(xi), nb)), np.zeros((len(xi), nb))
    decay = np.exp(-bin / tau_a)
    for m, x in enumerate(xi):
        cells = np.flatnonzero(x > 0)
        sel = np.isin(i, cells)
        counts = np.histogram(t[sel], edges)[0]
        a[m] = np.array([len(np.unique(i[sel][(t[sel] >= lo) & (t[sel] < lo + bin)])) for lo in edges[:-1]]) / len(cells)
        acc = 0.0
        for b in range(nb):                                            # A médio: decai e soma d_a por disparo
            acc = acc * decay + d_a * counts[b] / len(cells)
            A[m, b] = acc
    return edges[:-1] + bin / 2, a, A


def tabela_c_estrela(xi, digits, c50):
    """c* de cada memória (pelo tamanho) contra o c₅₀ medido na calibração."""
    n = (np.asarray(xi) > 0).sum(1)
    return pd.DataFrame({"dígito": digits, "n (neurônios)": n, "c* previsto": np.round(c_estrela(n), 2),
                         "c₅₀ medido": round(float(c50), 2)}).set_index("dígito")


def fig_energia_1d(n, cs, labels=None, A=(0,), titulo=None):
    """E(a) de uma memória de n neurônios para cada força em cs (e cada adaptação em A); ● = vale em a = 1."""
    a = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    cmap = plt.get_cmap("Blues")
    combos = [(c, A_) for A_ in A for c in cs]
    for j, (c, A_) in enumerate(combos):
        E = energia(a[:, None], [n], [c], A=[A_])
        lab = labels[j] if labels else f"c = {num(c)}" + (f", A = {num(A_)} mV" if len(A) > 1 else "")
        ls = "--" if len(A) > 1 and A_ != A[0] else "-"
        line, = ax.plot(a, E, ls=ls, color=cmap(0.35 + 0.6 * (j + 1) / len(combos)), label=lab)
        slope = E[-1] - E[-2]
        if slope < 0:
            ax.plot(1, E[-1], "o", color=line.get_color())
    ax.axhline(0, color="gray", lw=0.6, ls=":")
    ax.set(xlabel="a (fração da memória acesa)", ylabel="E (mV · neurônios)",
           title=titulo or f"Uma memória de {n} neurônios: c* = {num(float(c_estrela(n)))}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_energia_2d(xi, digits, pair=(1, 2), ks=(0, 0.5), c=1.0, rede=None, T=3.0):
    """O mapa E(a_μ, a_ν) de duas memórias (as outras apagadas), um painel por k; com `rede` (i, t), a trajetória da
    LIF (média de 100 ms) por cima."""
    n = (np.asarray(xi) > 0).sum(1)[list(pair)]
    g = np.linspace(0, 1, 81)
    X, Y = np.meshgrid(g, g)
    fig, axes = plt.subplots(1, len(ks), figsize=(4.6 * len(ks), 4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        E = energia(np.stack([X, Y], -1), n, [c, c], k=k)
        im = ax.contourf(X, Y, E, levels=30, cmap="viridis")
        ax.contour(X, Y, E, levels=12, colors="w", linewidths=0.4, alpha=0.6)
        cut = energia(np.stack([np.ones_like(g), g], -1), n, [c, c], k=k)     # a memória 1 acesa, a 2 subindo
        barreira = cut.max() - cut[0]
        ax.plot(1, g[cut.argmax()], "x", color="w", ms=10, mew=2)
        for p in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            ax.plot(*p, "o", color="w", ms=7, mec="k", clip_on=False)
        if rede is not None:
            _, a, _ = atividade(rede[0], rede[1], xi, T)
            a = np.array([np.convolve(x, np.ones(4) / 4, mode="same") for x in a])   # média de 100 ms
            ax.plot(a[pair[0]], a[pair[1]], "-", color=COLORS[3], lw=0.8, alpha=0.9, zorder=5)
            ax.plot(a[pair[0]], a[pair[1]], "o", color=COLORS[3], ms=2.5, alpha=0.9, zorder=5)
        ax.set(xlabel=f"a (memória {digits[pair[0]]})", ylabel=f"a (memória {digits[pair[1]]})",
               title=f"k = {num(k)} mV: barreira para a 2ª acender = {barreira:.0f}")
        fig.colorbar(im, ax=ax, label="E")
    fig.suptitle("Energia das assembleias (○: vales; ×: barreira)", y=1.0)
    fig.tight_layout()
    return fig


def fig_plano_fase(redes, xi, digits, T=3.0, c=1.0, smooth=4):
    """Plano de fase a_μ × A_μ de cada memória, uma rede por painel ({título: (i, t, d_a)}); a em média móvel de
    `smooth` janelas de 25 ms; tracejado: o A em que o vale de a = 1 some (A* = n (G c/N − k) − Δ)."""
    p = PARAMS
    fig, axes = plt.subplots(1, len(redes), figsize=(5.2 * len(redes), 4), squeeze=False, sharey=True)
    n = (np.asarray(xi) > 0).sum(1)
    for ax, (title, (i, t, d_a)) in zip(axes[0], redes.items()):
        _, a, A = atividade(i, t, xi, T, d_a=d_a)
        a = np.array([np.convolve(x, np.ones(smooth) / smooth, mode="same") for x in a])
        for m, d in enumerate(digits):
            ax.plot(a[m], A[m], "-", color=COLORS[m], lw=0.8, alpha=0.8, label=f"memória {d}")
            ax.plot(a[m, -1], A[m, -1], "o", color=COLORS[m])
            A_crit = n[m] * (p["G"] * c / p["N"] - p["k"]) - delta()
            ax.axhline(A_crit, color=COLORS[m], ls="--", lw=0.8)
        ax.set(xlabel=f"a (fração da memória que disparou, média de {smooth * 25} ms)", title=title)
    axes[0, 0].set_ylabel("A (adaptação média, mV)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def _regime(g):
    """O regime de um ponto da grade (todas as memórias com a mesma força): pelo número de memórias com evento por
    repouso e pela recuperação com pista."""
    mem = g.groupby("seed").n_ev.apply(lambda x: (x > 0).sum()).mean()
    if mem >= 1.5:
        return 3                                                            # alterna
    if mem > 0:
        return 2                                                            # travada numa memória
    return 1 if g.m.median() >= 0.5 else 0                                  # só com pista / sem vale


REGIMES = ["sem vale (esquece)", "só com pista", "travada (1 memória)", "alterna"]


def fig_regimes(grade, nu, c50, factors=(0.7, 1.0, 1.3), gamma=0.88, cycles=8):
    """Os regimes da grade da calibração ν_ext × c, com c₅₀ e o esquecimento (setas: c⁰ = c₅₀ f/γ⁸ → c₅₀ f, no ν
    escolhido)."""
    c0 = [c50 * f / gamma ** cycles for f in factors]
    from matplotlib.colors import ListedColormap
    lab = grade.groupby(["c", "nu_ext"]).apply(_regime).unstack()
    cs, nus = lab.index.to_numpy(), lab.columns.to_numpy()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    cmap = ListedColormap(["#e0e0e0", "#9ecae1", "#fdae6b", "#41ab5d"])
    ax.imshow(lab.to_numpy(), origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5,
              extent=(-0.5, len(nus) - 0.5, -0.5, len(cs) - 0.5))
    yc = lambda c: np.interp(c, cs, np.arange(len(cs)))
    ax.axhline(yc(c50), color="k", ls=":", lw=1)
    ax.text(len(nus) - 0.45, yc(c50), f" c₅₀ = {num(c50)}", va="center", fontsize=8)
    x = list(nus).index(nu) if nu in nus else 0
    for j, c in enumerate(c0):
        ax.annotate("", xy=(x + 0.15 * (j - 1), yc(c * gamma ** cycles)), xytext=(x + 0.15 * (j - 1), yc(c)),
                    arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
    for j, name in enumerate(REGIMES):
        ax.plot([], [], "s", color=cmap(j), ms=10, label=name)
    ax.plot([], [], "k-", marker=r"$\downarrow$", ls="none", label="esquecimento (c⁰ → ciclo 8)")
    ax.set(xticks=range(len(nus)), xticklabels=[f"{v:g}" for v in nus], yticks=range(len(cs)),
           yticklabels=[num(c) for c in cs], xlabel="ν_ext (Hz)", ylabel="força c", title="Regimes do repouso")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.12, 1))
    fig.tight_layout()
    return fig
