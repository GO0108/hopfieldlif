"""A Hopfield LIF: potencial, raster, varreduras (LIFPlots), animação (AnimateLIF) e mapas da calibração."""
import brian2 as b2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brian2 import mV, second
from matplotlib.colors import to_rgb

from evaluator import Evaluator
from model import HopfieldLIF, WEIGHTS as RULES

from .base import BACKGROUND, COLORS, INPUT, side_of
from .classica import Animate, VanillaPlots


class LIFView:
    """O que muda nos gráficos e na animação da vanilla para a LIF: o eixo x é o tempo; o caminho é o estado
    a cada DT s, lido nos últimos WINDOW passos (disparou: +1, não: −1); na animação o neurônio pisca no
    quadro em que dispara."""
    XLABEL, LEGEND = "tempo (s)", ("disparou neste quadro", "sem disparo")
    DT, WINDOW = 0.004, 6

    def x(self, trace, clamp):
        return np.arange(len(trace)) * self.lab.net.T / len(trace)

    def first(self, k, every=2):
        lab, j = self.lab, k * self.lab.reps
        lab.net.recall(lab.cues[j], clamp=lab.clamp[j], bin_s=self.DT)
        self.spk = lab.net.path > 0
        recent = np.array([self.spk[max(0, t - self.WINDOW + 1): t + 1].any(0) for t in range(len(self.spk))])
        states = np.where(recent, 1, -1)
        return states, lab.energy(states)

    def look(self, r):
        t = self.frames[r]
        return self.spk[t], np.where(self.spk[t], 70, 22), f"t = {1000 * (t + 1) * self.DT:.0f} ms\nenergia E = {self.E[r]:.1f}"


class LIFLabPlots(LIFView, VanillaPlots):
    """Os gráficos da vanilla para um Evaluator com a HopfieldLIF."""


class AnimateLIF(LIFView, Animate):
    """A animação da vanilla para a LIF, quadro a quadro no tempo."""


class LIFPlots:
    """Gráficos da LIF com a pista do config: potencial de membrana, raster, varreduras (σ, G, taxa externa ν) e o
    mapa ganho × ruído. `lif` são os parâmetros da HopfieldLIF; σ e G de cada painel substituem os do config. Com ext,
    a entrada externa Poisson. rule: a regra dos pesos ("hebb" ±1, "hebb01" 0/1)."""
    GROUPS = ("pista", "resto da memória", "fundo")

    def __init__(self, data, lif, cue, k=0, ext=None, rule="hebb"):
        self.data, self.W, self.lif, self.cue, self.k = data, RULES[rule](data.xi), lif, cue, k
        self.ext = ext

    def net(self, sigma=0, gain=1, rate=None):
        """A LIF com ruído σ (mV) e ganho G e, com entrada externa, a taxa ν (None: a do config)."""
        kw = {**self.lif, "sigma": sigma, "gain": gain}
        if self.ext is not None:
            kw["ext"] = {**self.ext, **({} if rate is None else {"rate": rate})}
        return HopfieldLIF(self.W, **kw)

    @staticmethod
    def cases(sigmas, gains):
        """Os pares (σ, G) a mostrar, um painel por par; um valor só vale para todos os painéis."""
        return [(float(s), float(g)) for s, g in np.broadcast(sigmas, gains)]

    @staticmethod
    def label(sigma, gain):
        return f"σ = {sigma:g} mV" + (f", G = {gain:g}" if gain != 1 else "")

    def groups(self):
        """A pista da memória k, quem fica preso, o grupo de cada neurônio (0 pista, 1 resto da memória,
        2 fundo) e a cor de cada grupo."""
        t = self.data.xi[self.k]
        if self.cue.get("cue") == "noise":
            rng = np.random.default_rng(self.cue.get("seed", 1))
            s, c = np.where(rng.random(t.shape) < self.cue.get("noise", 0.1), -t, t), np.array([], int)
        else:
            s, c = Evaluator.half(t, self.cue.get("fraction", 0.5))
        group = np.where(s > 0, 0, np.where(t > 0, 1, 2))
        return s, c, group, np.array([INPUT, COLORS[self.k], BACKGROUND])

    def voltage(self, sigmas=(0, 6), gains=1, simples=False):
        """Potencial de membrana para cada (σ, G): a média de cada grupo (linha grossa) e um neurônio de cada
        (linha fina), com o limiar de disparo e o reset. simples: só as médias e o título sem σ."""
        s, c, group, colors = self.groups()
        cases = self.cases(sigmas, gains)
        fig, axes = plt.subplots(1, len(cases), figsize=(6.5 * len(cases), 4), sharey=True, squeeze=False)
        thr, reset = self.lif.get("threshold", 20), self.lif.get("reset", 10)
        for ax, (sg, G) in zip(axes[0], cases):
            net = self.net(sg, G)
            mon = b2.StateMonitor(net.G, "v", record=True)                  # grava v só aqui, o modelo não muda
            net.net.add(mon)
            net.net.store()
            net.recall(s, clamp=c)
            v, t = np.asarray(mon.v / mV), np.asarray(mon.t / second)
            v_e = v
            for g, (name, color) in enumerate(zip(self.GROUPS, colors)):
                if not simples:
                    ax.plot(t, v_e[group == g][0], c=color, lw=0.6, alpha=0.6)
                ax.plot(t, v_e[group == g].mean(0), c=color, lw=2, label=f"{name} (média)")
            ax.axhline(thr, c="#c62828", ls="--", lw=1, label=f"limiar ({thr} mV)")
            ax.axhline(reset, c="gray", ls=":", lw=1, label=f"reset ({reset} mV)")
            ax.set(xlabel="tempo (s)", ylabel="v (mV)", title=f"{f'G = {G:g}' if simples else self.label(sg, G)}: maior v fora da pista = {v_e[group > 0].max():.1f} mV")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        return fig

    def raster(self, sigmas=(0, 6, 15), gains=1, simples=False):
        """Uma recuperação para cada (σ, G): raster com os neurônios em três grupos e a imagem lida no fim (faixa
        cinza), cada aceso na cor do grupo. simples: título sem σ."""
        s, c, group, colors = self.groups()
        N = len(s)
        row = np.empty(N, int)
        row[np.argsort(group, kind="stable")] = np.arange(N)
        cases = self.cases(sigmas, gains)
        fig, axes = plt.subplots(len(cases), 2, figsize=(11, 3 * len(cases)), squeeze=False,
                                 gridspec_kw=dict(width_ratios=[3, 1]))
        for (ax, ax_img), (sg, G) in zip(axes, cases):
            net = self.net(sg, G)
            out = net.recall(s, clamp=c)
            n, t = net.spikes
            ax.scatter(t, row[n], s=2, c=colors[group[n]], linewidths=0)
            ticks, names = [row[group == j].mean() for j in range(3)], list(self.GROUPS)
            ax.axvspan(net.T - net.readout_window, net.T, color="k", alpha=0.07)
            ax.set_yticks(ticks, names)
            ax.set(xlim=(0, net.T), ylim=(N, -1), xlabel="tempo (s)", title=f"G = {G:g}" if simples else self.label(sg, G))
            img = np.ones((N, 3))
            img[out > 0] = [to_rgb(x) for x in colors[group[out > 0]]]
            ax_img.imshow(img.reshape(side_of(s), side_of(s), 3))
            ax_img.set(xticks=[], yticks=[], title="leitura (fim)")
        fig.tight_layout()
        return fig

    def measure(self, sigma, gain, reps, rate=None):
        """Overlap médio total e frações acesas na pista da memória k."""
        return Evaluator(self.net(sigma, gain, rate), self.data, reps=reps, **self.cue).summary()

    def sweep(self, sigmas=0, gains=1, reps=5, vanilla=None, rates=None):
        """Overlap e frações acesas variando uma coisa: a taxa externa ν (rates), o ganho G ou o ruído σ (o que tiver
        mais de um valor); média de reps pistas por memória. `vanilla` (pontilhado) é o overlap esparso da vanilla.
        Devolve (figura, tabela)."""
        cols = {"overlap_m": "overlap m", "overlap_esparso": "overlap esparso", "resto_aceso": "resto da memória aceso",
                "fundo_aceso": "fundo aceso"}
        s0, G0 = float(np.ravel(sigmas)[0]), float(np.ravel(gains)[0])
        if rates is not None:
            name, fixed = "taxa externa ν (Hz)", f"G = {G0:g}"
            rows = {x: self.measure(s0, G0, reps, rate=x) for x in rates}
        elif np.size(gains) > 1:
            name, fixed, rows = "ganho G", f"σ = {s0:g} mV", {G: self.measure(sg, G, reps) for sg, G in self.cases(sigmas, gains)}
        else:
            name, fixed, rows = "ruído σ (mV)", f"G = {G0:g}", {sg: self.measure(sg, G, reps) for sg, G in self.cases(sigmas, gains)}
        table = pd.DataFrame({x: {v: r[k] for k, v in cols.items() if k in r} for x, r in rows.items()}).T
        table.index = [int(x) if float(x).is_integer() else x for x in table.index]
        table.index.name = name
        fig, ax = plt.subplots(figsize=(7, 4))
        table.plot(ax=ax, marker="o", color=COLORS[:4])
        if vanilla is not None:
            ax.axhline(vanilla, c="k", ls=":", lw=1, label="vanilla (overlap esparso)")
        ax.set(xlabel=name, ylabel="fração / overlap", title=f"LIF: efeito da {name.split(' (')[0]} ({fixed})")
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        return fig, table


def calib_maps(df, value=None, c50=None):
    """Calibração do ruído com o ganho fixo: m mediano (teste com pista parcial) e R mediano (eventos/s no repouso)
    para cada (ruído, c); ★ o ruído escolhido em c = 1 e — o c₅₀ nele. O ruído é a coluna "nu_ext" (taxa Poisson
    externa) ou "sigma" (σ branco). Sem valor escolhido (nenhum serve): só os mapas."""
    col = "nu_ext" if "nu_ext" in df else "sigma"
    sym, xlabel = ("ν", "taxa externa ν (Hz)") if col == "nu_ext" else ("σ", "ruído σ (mV)")
    med = df.groupby(["c", col])[["m", "R"]].median()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (stat, title, cmap, lim) in zip(axes, (("m", "m mediano no teste (pista parcial)", "RdBu", (-1, 1)),
                                                  ("R", "R mediano no repouso (eventos/s)", "viridis", (0, None)))):
        M = med[stat].unstack(col)
        im = ax.imshow(M.values, cmap=cmap, vmin=lim[0], vmax=lim[1] or max(M.values.max(), 1e-9), aspect="auto",
                       origin="lower")
        fig.colorbar(im, ax=ax, label=stat)
        for (r, c), v in np.ndenumerate(M.values):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if stat == "R" or abs(v) > 0.6 else "k")
        xs, ys = list(M.columns), list(M.index)
        ax.set(xticks=range(len(xs)), xticklabels=[f"{x:g}" for x in xs], yticks=range(len(ys)),
               yticklabels=[f"{y:g}" for y in ys], xlabel=xlabel, ylabel="força c (todas as memórias)", title=title)
        if value is not None:
            x = xs.index(value)
            ax.scatter([x], [ys.index(1.0)], marker="*", s=300, c="gold", edgecolors="k", zorder=5, label=f"{sym} escolhido, c = 1")
            if c50 is not None:
                ax.plot([x - 0.45, x + 0.45], [np.interp(c50, ys, range(len(ys)))] * 2, c="gold", lw=3, label=f"c₅₀ = {c50:.2f}")
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("ruído com o ganho fixo" + ("" if value is not None else f": nenhum {sym} com R > 0 e m ≥ 0,5 em c = 1 (BLOCKED)"))
    fig.tight_layout()
    return fig
