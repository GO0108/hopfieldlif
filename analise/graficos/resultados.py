"""Resultados: raster do repouso, curvas do esquecimento, H1–H3, grades de recordação, teste de ruído."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from evaluator import overlap
from utils import seed_boot

from .base import BACKGROUND, COLORS, side_of


def _groups(xi):
    """O grupo de cada neurônio: k se só a memória k o usa, P se mais de uma (compartilhado), P + 1 se nenhuma (fundo)."""
    P, on = len(xi), np.asarray(xi) > 0
    return np.where(on.sum(0) == 1, on.argmax(0), np.where(on.any(0), P, P + 1))


def rest_raster(i, t, xi, T, events=(), digits=None, bg=None, ax=None):
    """Raster de um repouso: neurônios de uma memória só (cor da memória), de mais de uma (preto) e do fundo (cinza);
    os eventos de reativação sombreados na cor da memória reativada. bg = quantos neurônios do fundo mostrar (os
    primeiros; padrão: todos), para as memórias, que são pequenas, não ficarem espremidas. ax: desenha nesse eixo (um
    painel de uma figura maior) em vez de criar a figura."""
    P, group = len(xi), _groups(xi)
    i, t = np.asarray(i, int), np.asarray(t, float)
    background = np.flatnonzero(group == P + 1)
    keep = np.ones(len(group), bool)
    if bg is not None:
        keep[background[bg:]] = False
    kept = np.flatnonzero(keep)
    row = np.full(len(group), -1)
    row[kept[np.argsort(group[kept], kind="stable")]] = np.arange(len(kept))
    colors = np.array(COLORS[:P] + ["black", BACKGROUND])
    digits = digits if digits is not None else range(P)
    novo = ax is None
    fig, ax = plt.subplots(figsize=(12, 4)) if novo else (ax.figure, ax)
    for k, t0, t1 in events:
        ax.axvspan(t0, t1, color=COLORS[k], alpha=0.2, lw=0)
    sel = keep[i]
    ax.scatter(t[sel], row[i[sel]], s=1.5 if bg is None else 4, c=colors[group[i[sel]]], linewidths=0)
    names = [f"memória {d}" for d in digits] + ["compartilhado",
                                                "fundo" if bg is None else f"fundo ({min(bg, len(background))} de {len(background)})"]
    shown = [g for g in range(P + 2) if (group[kept] == g).any()]
    ax.set_yticks([row[kept][group[kept] == g].mean() for g in shown], [names[g] for g in shown])
    ax.set(xlim=(0, T), ylim=(len(kept), -1), xlabel="tempo (s)",
           title=f"repouso de {T:g} s: {len(t)} spikes, {len(events)} reativações (faixas na cor da memória)")
    if novo:
        fig.tight_layout()
    return fig


LEVELS = ["#9ecae1", "#4292c6", "#08519c", "#08306b"]                                # c⁰ do menor ao maior


def _cycle_curves(ax, df, col, ls="-", label="", band=True):
    """Uma curva por nível de c⁰: média por semente e IC de 95% (bootstrap entre sementes) ao longo dos ciclos."""
    for j, (c0, g) in enumerate(df.groupby("c0")):
        b = seed_boot(g, "cycle", col)
        color = LEVELS[j % len(LEVELS)]
        ax.plot(b.index, b["mean"], ls, color=color, marker="o", ms=3, label=f"{label}c⁰ = {c0:.2f}")
        if band:
            ax.fill_between(b.index, b.lo, b.hi, color=color, alpha=0.15, lw=0)


def _mark_design(ax, design):
    """Linha vertical no ciclo da avaliação (lembrada ou esquecida), quando o esquecimento continua depois dele."""
    if design is not None:
        ax.axvline(design, color="gray", lw=0.8, ls="--")
        ax.text(design + 0.15, ax.get_ylim()[1], "avaliação", fontsize=7, color="gray", va="top")


def forgetting_recall(test, classic, cov=None, design=None, simple=False):
    """Fig. 4.1: m × ciclo por nível de c⁰ (c = c⁰·γ^ciclo), média por semente; LIF cheia com IC de 95% (bootstrap
    entre sementes), clássica ±1 tracejada (constante, uma linha) e, se dada, a clássica com covariância (traço e
    ponto, por c⁰); a linha de 0,5 é o critério de lembrada. simple: a ±1 em cinza-escuro por cima das outras e a
    legenda curta ("cov., c⁰ = …"), para impressão."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    _cycle_curves(ax, test, "m", "-", "LIF, ")
    cls = classic.groupby("cycle").m.mean()                                   # constante e igual nos c⁰: uma linha
    ax.plot(cls.index, cls.values, "--", color="#333333" if simple else "gray", lw=1.6 if simple else None,
            zorder=6 if simple else None, label="clássica ±1 (todos os c⁰)")
    if cov is not None:
        _cycle_curves(ax, cov, "m", "-.", "cov., " if simple else "clássica, cov, ", band=False)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.text(0, 0.49, "lembrada (m ≥ 0,5)", ha="left", va="top", fontsize=8, color="gray")
    g1 = test[test.cycle == 1]
    gamma = f"{(g1.c / g1.c0).mean():.2f}".replace(".", "{,}")               # c = c⁰·γ^ciclo
    ax.set(xlabel=rf"ciclo ($c = c^0 \cdot {gamma}^{{\mathrm{{ciclo}}}}$)", ylabel="m no teste (pista parcial)")
    _mark_design(ax, design)
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    return fig


REST_METRICS = {"R": ("R (eventos/s)", "reativações"), "S": ("S", "sincronia S"), "chi": ("χ", "sincronia χ"),
                "r": ("r (disparos/s)", "taxa")}


def forgetting_rest(rest, metrics=("R", "S", "chi", "r"), design=None, logy=()):
    """Fig. 4.2: R, S, χ e r (ou só as `metrics`) de cada memória no repouso × ciclo, por nível de c⁰ (média e IC de
    95% por semente); 4 medidas numa grade 2 × 2, menos numa linha."""
    shape = (2, 2) if len(metrics) == 4 else (1, len(metrics))
    fig, axes = plt.subplots(*shape, figsize=(9, 6.5) if len(metrics) == 4 else (4 * len(metrics), 3.6))
    axes = np.atleast_1d(axes).flat
    for i, (ax, col) in enumerate(zip(axes, metrics)):
        label, title = REST_METRICS[col]
        _cycle_curves(ax, rest, col)
        ax.set(xlabel="ciclo", ylabel=label, title=title)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        if col in ("S", "chi"):
            ax.set_ylim(0, 1.05)
        if col in logy:
            ax.set_yscale("log")
        _mark_design(ax, design)
        if i == 0:
            ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


KEPT, LOST = "#1a9e3f", "#c62828"


def fig_h1(h1):
    """Fig. 5.1 (H1): fração dos testes só com ruído sináptico (sem pista) que convergem para alguma memória, LIF ×
    clássica (no σ em que ela mais converge), média por rede e IC de 95% (bootstrap de sementes)."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for x, (key, name, color) in enumerate((("lif", "LIF", COLORS[0]), ("classica", "clássica", BACKGROUND))):
        v = h1[key]
        ax.bar(x, v["mean"], color=color, width=0.6)
        ax.errorbar(x, v["mean"], [[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], color="k", capsize=6)
        ax.text(x, v["hi"] + 0.03, f"{v['mean']:.2f}", ha="center")
    sig = ", ".join(f"{g:g}" for g in h1["por_sigma"].index)
    ax.set(xticks=[0, 1], xticklabels=["LIF\n(repousos dos ciclos 0–2)", f"clássica\n(melhor σ entre {sig})"],
           ylim=(0, 1.15), ylabel="fração dos testes que converge\npara uma memória",
           title=f"H1: LIF − clássica = {h1['diff']['mean']:.2f} [{h1['diff']['lo']:.2f}; {h1['diff']['hi']:.2f}]")
    fig.tight_layout()
    return fig


H2_METRICS = {"S": ("S", "S (fração coincidente)"), "chi": ("χ", "χ (sincronia de Golomb)"), "R": ("R", "R (reativações/s)")}


def fig_h2(early, h2, metrics=("S", "chi", "R")):
    """Fig. 5.2 (H2): S, χ e R médios nos ciclos iniciais de cada (semente, memória), lembradas × esquecidas no ciclo 8; a
    AUC (P(lembrada > esquecida)) e o IC de 95% por sementes no título."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 4.2))
    rng = np.random.default_rng(0)
    for ax, col in zip(np.atleast_1d(axes), metrics):
        key, label = H2_METRICS[col]
        for x, (ok, name, color) in enumerate(((True, "lembradas", KEPT), (False, "esquecidas", LOST))):
            y = early.loc[early.lembrada == ok, col]
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(y)), y, s=18, color=color, alpha=0.7)
            ax.hlines(y.median(), x - 0.25, x + 0.25, color="k")
        v = h2.loc[key]
        ax.set(xticks=[0, 1], xticklabels=[f"lembradas ({early.lembrada.sum()})", f"esquecidas ({(~early.lembrada).sum()})"],
               ylabel=label + ", ciclos iniciais", title=f"AUC({key}) = {v.auc:.2f} [{v.lo:.2f}; {v.hi:.2f}]")
    fig.suptitle("H2: o repouso dos ciclos iniciais separa as memórias lembradas no ciclo 8? (traço: mediana; 0,5 = acaso)")
    fig.tight_layout()
    return fig


def fig_h3(h3):
    """Fig. 5.3 (H3, D7): AUC de cada preditor (sincronia S e χ, taxa r, força inicial c⁰) e as diferenças
    AUC(sincronia) − AUC(r ou c⁰), com IC de 95% por sementes; corr(sincronia, c⁰) no título."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (table, col, null, title) in zip(axes, ((h3["auc"], "auc", 0.5, "AUC de cada preditor (0,5 = acaso)"),
                                                    (h3["diff"], "est", 0.0, "a sincronia além da taxa e da força"))):
        y = np.arange(len(table))[::-1]
        ax.errorbar(table[col], y, xerr=[table[col] - table.lo, table.hi - table[col]], fmt="o", color="k", capsize=4)
        ax.axvline(null, color="gray", ls=":")
        ax.set(yticks=y, yticklabels=[f"AUC({i})" if col == "auc" else " − ".join(f"AUC({x})" for x in i.split(" − "))
                                      for i in table.index], xlabel="AUC" if col == "auc" else "diferença de AUC", title=title)
    n = h3.get("n", {})
    corr = ", ".join(f"corr({k}) = {v:.2f}" for k, v in h3["corr"].items())
    fig.suptitle(f"H3: {corr}   ({n.get('lembradas', '?')} lembradas, {n.get('esquecidas', '?')} esquecidas)")
    fig.tight_layout()
    return fig


def _mk(ax, m, bin, events, digits):
    """m_k(t) de cada memória por bin, a linha de 0,5 (critério de evento) e os eventos sombreados na cor da memória."""
    x = (np.arange(m.shape[1]) + 0.5) * bin
    for k, a, b in events:
        ax.axvspan(a, b, color=COLORS[k], alpha=0.2, lw=0)
    for k, d in enumerate(digits):
        ax.plot(x, m[k], color=COLORS[k], lw=1.2, label=f"memória {d}")
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.set(xlim=(0, m.shape[1] * bin), ylim=(-0.2, 1.05), ylabel=f"$m_k$ (bin de {1000 * bin:g} ms)")


CUE = "#52514e"                                                         # neurônios presos pela pista


def _test_rgb(fired, x, clamp, k, apagados=True):
    """Imagem de um teste com pista: presos em cinza escuro, os outros neurônios da memória k na cor dela se dispararam
    (num tom claro se não; em branco com apagados=False), e qualquer outro neurônio que disparou em cinza claro."""
    mem, color = np.asarray(x) > 0, np.array(to_rgb(COLORS[k]))
    img = np.ones((len(mem), 3))
    if apagados:
        img[mem] = 0.8 + 0.2 * color
    img[mem & fired] = color
    img[~mem & fired] = 0.8
    img[np.asarray(clamp, int)] = to_rgb(CUE)
    return img.reshape(*(2 * (side_of(np.empty(len(mem))),)), 3)


def forgetting_grid(by_cycle, digits, m_mean=None):
    """O esquecimento: o estado lido no teste com pista de cada memória (linha) em cada ciclo (coluna), com o m;
    lembrada se m ≥ 0,5. m_mean {(ciclo, memória): m}: escreve o m médio dos testes do ciclo (em vez do m deste
    teste) e o cabeçalho "ciclo n" em preto, acima da coluna."""
    cycles = sorted(by_cycle)
    P = len(by_cycle[cycles[0]])
    fig, axes = plt.subplots(P, len(cycles), figsize=(1.6 * len(cycles), 1.7 * P), squeeze=False)
    for c, col in zip(cycles, axes.T):
        for k, (ax, test) in enumerate(zip(col, by_cycle[c])):
            m = overlap(test["state"], test["xi"], test["clamp"]) if m_mean is None else m_mean[(c, k)]
            ax.imshow(_test_rgb(np.asarray(test["state"]) > 0, test["xi"], test["clamp"], k))
            head = f"ciclo {c}\n" if k == 0 and m_mean is None else ""
            ax.set_title(head + f"m = {m:.2f}", fontsize=8, color="black" if m >= 0.5 else "#e34948")
            if k == 0 and m_mean is not None:
                ax.text(0.5, 1.32, f"ciclo {c}", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
            ax.set(xticks=[], yticks=[])
    for k, ax in enumerate(axes[:, 0]):
        ax.set_ylabel(f"memória {digits[k]}", fontsize=9)
    fig.suptitle("esquecimento: o que a pista recupera em cada ciclo (m em vermelho: esquecida, m < 0,5)", fontsize=10)
    fig.tight_layout()
    return fig


def noise_test_fig(m_lif, events_lif, bin, classicas, digits, legend_out=False):
    """O teste de reativação: só ruído, sem pista. Em cima, m_k(t) da LIF num repouso com a sua entrada Poisson (bins
    de `bin` s); embaixo, uma linha por clássica em `classicas` [(nome, m_k por varredura, eventos, σ)], com ruído
    gaussiano σ no campo. Faixas: as convergências para uma memória (m_k ≥ 0,5, a maior, por ≥ 75 ms na LIF e ≥ 3
    varreduras na clássica)."""
    fig, axes = plt.subplots(1 + len(classicas), 1, figsize=(11, 2.3 * (1 + len(classicas))))
    plural = lambda n: f"{n} convergência{'' if n == 1 else 's'} para uma memória"
    reat = lambda n: f"{n} reativaç{'ão' if n == 1 else 'ões'}"
    _mk(axes[0], m_lif, bin, events_lif, digits)
    axes[0].set(xlabel="tempo (s)", ylabel="$m_k$", title=f"LIF, repouso com a entrada Poisson: {reat(len(events_lif))}")
    if legend_out:
        axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    else:
        axes[0].legend(fontsize=7, loc="upper right", ncol=len(digits))
    for ax, (name, m_cls, events_cls, sigma) in zip(axes[1:], classicas):
        _mk(ax, m_cls, 1, list(events_cls), digits)
        ax.set(xlabel="varredura", ylabel="$m_k$", title=f"{name}, ruído gaussiano no campo (σ = {sigma:.3g}): "
                                                        f"{plural(len(events_cls))}")
    fig.tight_layout()
    return fig
