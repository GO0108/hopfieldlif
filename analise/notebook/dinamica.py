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

__all__ = ["fig_entrada", "delta", "c_estrela", "energia", "atividade", "tabela_c_estrela", "fig_energia_1d", "fig_energia_2d",
           "fig_plano_fase", "fig_regimes", "PARAMS", "linhas_fase", "fig_diagrama_fase"]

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
    return 1 if g.m.median() >= 0.5 else 0                                  # só com pista / nem com pista


REGIMES = ["nem com pista (esquece)", "só com pista", "travada (1 memória)", "alterna"]


def fig_regimes(grade, nu, c50, factors=(0.7, 1.0, 1.3), gamma=0.9, cycles=8):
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
    ax.plot(x, yc(1.0), "*", ms=13, color="gold", mec="k", mew=0.8, zorder=5)  # o ponto escolhido (ν, c = 1)
    for j, name in enumerate(REGIMES):
        ax.plot([], [], "s", color=cmap(j), ms=10, label=name)
    ax.plot([], [], "*", ms=11, color="gold", mec="k", mew=0.8, ls="none", label=f"escolhido (ν_ext = {nu:g} Hz, c = 1)")
    ax.plot([], [], "k-", marker=r"$\downarrow$", ls="none", label="esquecimento (c⁰ → ciclo 8)")
    ax.set(xticks=range(len(nus)), xticklabels=[f"{v:g}" for v in nus], yticks=range(len(cs)),
           yticklabels=[num(c) for c in cs], xlabel="ν_ext (Hz)", ylabel="força c", title="Regimes do repouso")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.12, 1))
    fig.tight_layout()
    return fig


FASES = ["sem reativação", "travada (1 memória)", "alterna", "lampejos (< 100 ms)"]
FASE_CORES = ["#e0e0e0", "#fdae6b", "#41ab5d", "#c7b3e5"]


def _fase(g):
    """O regime de um ponto (c, d_a) pelas sementes: sem eventos, lampejos (eventos curtos), travada ou alterna."""
    mem = g.memorias.mean()
    if mem < 0.5:
        return 0
    if g.duracao_ms.median() <= 100:
        return 3
    return 2 if mem >= 1.5 else 1


def linhas_fase(das, r_on, n_lock, n_vale, T_min=0.075, p=None):
    """As fronteiras do modelo reduzido no plano (d_a, c). A adaptação de uma memória acesa a r_on disparos/s tende a
    A_on = d_a r_on τ_a; ela apaga quando A chega a A* = n (G c/N − k) − Δ. Daí:
      c* (o vale existe):        A* > 0                          → c = (Δ/n + k) N/G
      trava:                     A_on < A*                       → c = ((A_on + Δ)/n + k) N/G
      lampejo (< T_min):         A(T_min) = A_on (1 − e^(−T/τ_a)) > A*  → c = ((A_on (1 − e^(−T/τ_a)) + Δ)/n + k) N/G"""
    p = p or PARAMS
    d, r = np.asarray(das, float), np.asarray(r_on, float)
    A_on = d * r * p["tau_a"]
    c_de = lambda A, n: ((A + delta()) / n + p["k"]) * p["N"] / p["G"]
    return dict(vale=np.full_like(d, c_de(0, n_vale)), trava=c_de(A_on, n_lock),
                lampejo=c_de(A_on * (1 - np.exp(-T_min / p["tau_a"])), n_lock))


def fig_diagrama_fase(df, xi, digits, c50=0.4, factors=(0.7, 1.0, 1.3), gamma=0.9, cycles=8,
                      animadas=(0, 0.25, 0.5, 1.0, 2.0), escolhido=(0.5, 1.0)):
    """Diagrama de fase força c × adaptação d_a (ν escolhido): cores = regime simulado (5 repousos por ponto), número =
    memórias com evento por repouso; linhas = fronteiras do modelo reduzido (linhas_fase), com r_on medido; ★ = a rede
    final; ○ = os d_a animados; setas = o esquecimento (c⁰ → ciclo 8) em d_a = 0,5."""
    from matplotlib.colors import ListedColormap
    lab = df.groupby(["c", "d_a"]).apply(_fase).unstack()
    mem = df.groupby(["c", "d_a"]).memorias.mean().unstack()
    cs, das = lab.index.to_numpy(), lab.columns.to_numpy()
    xd = lambda v: np.interp(v, das, np.arange(len(das)))
    def yc(v):                                   # c → posição na grade (linear entre as linhas; extrapola nas pontas)
        v = np.asarray(v, float)
        y = np.interp(v, cs, np.arange(len(cs)))
        y = np.where(v < cs[0], (v - cs[0]) / (cs[1] - cs[0]), y)
        return np.where(v > cs[-1], len(cs) - 1 + (v - cs[-1]) / (cs[-1] - cs[-2]), y)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    cmap = ListedColormap(FASE_CORES)
    ax.imshow(lab.to_numpy(), origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5,
              extent=(-0.5, len(das) - 0.5, -0.5, len(cs) - 0.5))
    for (r, c), v in np.ndenumerate(mem.to_numpy()):
        ax.text(c, r, f"{v:.1f}".replace(".", ","), ha="center", va="center", fontsize=7, color="#333333")
    # fronteiras teóricas, com a taxa de uma memória acesa medida em cada d_a
    r_on = df.groupby("d_a").r_on.median().reindex(das).interpolate().bfill().ffill().to_numpy()
    n = (np.asarray(xi) > 0).sum(1)
    fino = np.linspace(das[0], das[-1], 300)
    L = linhas_fase(fino, np.interp(fino, das, r_on), n_lock=n.max(), n_vale=n.min())
    estilo = dict(vale=("k", ":", f"c* (o vale existe: recupera com pista; memória de {n.min()})"),
                  trava=("#7f2704", "-", f"trava: A_on < A* (memória de {n.max()})"),
                  lampejo=("#54278f", "--", "lampejo: A chega a A* em < 75 ms"))
    for key, (cor, ls, nome) in estilo.items():
        ax.plot(xd(fino), yc(L[key]), color=cor, ls=ls, lw=2, label=nome)
    # a rede final, os d_a animados e o esquecimento
    for d in animadas:
        ax.plot(xd(d), yc(1.0), "o", mfc="none", mec="k", ms=13, mew=1.3)
    ax.plot(xd(escolhido[0]), yc(escolhido[1]), "*", color="gold", mec="k", ms=17, zorder=6, label="rede final")
    for j, f in enumerate(factors):
        x0 = xd(escolhido[0]) + 0.22 * (j - 1)
        c0 = c50 * f / gamma ** cycles
        ax.annotate("", xy=(x0, yc(c50 * f)), xytext=(x0, yc(c0)), arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
    ax.plot([], [], "o", mfc="none", mec="k", ms=9, ls="none", label="d_a animados (c = 1)")
    ax.plot([], [], "k", marker=r"$\downarrow$", ls="none", ms=10, label="esquecimento (c⁰ → ciclo 8)")
    for j, name in enumerate(FASES):
        ax.plot([], [], "s", color=FASE_CORES[j], ms=10, label=name)
    ax.set(xticks=range(len(das)), xticklabels=[f"{v:g}".replace(".", ",") for v in das],
           yticks=range(len(cs)), yticklabels=[num(c) for c in cs], xlim=(-0.5, len(das) - 0.5),
           ylim=(-0.5, len(cs) - 0.5), xlabel="adaptação d_a (mV)", ylabel="força c (as três memórias)",
           title=f"Diagrama de fase da rede final (ν_ext = {PARAMS['nu']:g} Hz); número: memórias com evento por repouso")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    return fig


def fig_entrada(df, u_rest=12.0, theta=20.0, escolhida=(100, 0.5, 6.0)):
    """Por que 100 fontes de 0,5 mV. (a) O potencial de um neurônio sem a rede (aproximação gaussiana: média
    u_rest + C·J·τ·ν, desvio σ_V = J·√(C·ν·τ/2)) com a mesma média de entrada (6 mV) para cada (C, J_ext): só a
    nossa flutuação alcança o limiar. (b) Eventos de reativação da rede final por repouso de 3 s, pela média da
    entrada; tracejado: a média que leva o potencial ao limiar."""
    g_ = lambda x: f"{x:g}".replace(".", ",")
    cores = {(100, 0.5): "C0", (1000, 0.05): "C1", (1000, 0.1): "C2"}
    nome = lambda C, J: f"{C} fontes × {g_(J)} mV" + (" (Brunel 2000)" if (C, J) == (1000, 0.1) else
                                                         " (nossa)" if (C, J) == escolhida[:2] else "")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    u = np.linspace(14, 22, 400)
    C0, J0, mu0 = escolhida
    for (C, J), cor in cores.items():
        nu = mu0 / (C * J * 0.02)
        sd = J * np.sqrt(C * nu * 0.02 / 2)
        dens = np.exp(-0.5 * ((u - u_rest - mu0) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        a.plot(u, dens, c=cor, label=f"{nome(C, J)}: σ_V = {num(sd)} mV")
        a.fill_between(u, dens, where=u >= theta, color=cor, alpha=0.3, lw=0)
    a.axvline(theta, c="k", ls="--", lw=1)
    a.text(theta, a.get_ylim()[1] * 0.95, " limiar", va="top", fontsize=8)
    a.set(xlabel="potencial sem a rede (mV)", ylabel="densidade", yticks=[],
          title=f"(a) mesma média ({g_(u_rest + mu0)} mV), flutuações diferentes")
    a.legend(fontsize=7, loc="upper left", frameon=False)
    g = df.groupby(["C", "J", "media"]).mean(numeric_only=True).reset_index()
    for (C, J), cor in cores.items():
        d = g[(g.C == C) & (g.J == J)]
        b.plot(d.media, d.eventos, "o-", c=cor, label=nome(C, J))
    b.axvline(theta - u_rest, c="k", ls="--", lw=1)
    b.text(theta - u_rest, b.get_ylim()[1] * 0.95, " média no limiar", va="top", fontsize=8)
    b.plot([mu0], [g[(g.C == C0) & (g.J == J0) & (g.media == mu0)].eventos.iloc[0]], "*", ms=14, c="C0", mec="k",
           label=f"escolhida (ν_ext = {g_(mu0 / (C0 * J0 * 0.02))} Hz)")
    b.set(xlabel="média da entrada C·J_ext·τ_m·ν_ext (mV)", ylabel="eventos por repouso de 3 s",
          title="(b) reativação da rede final (c = 1, 3 sementes)")
    b.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    return fig
