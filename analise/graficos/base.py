"""Cores, o desenho da rede em círculo (Fig) e as memórias (DataPlots, memory_versions)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap


COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#a0522d", "#1f3a93", "#b8336a", "#5f9ea0"]


INPUT, FIRE, SILENT, BACKGROUND = "#8e44ad", "black", "#d9d9d6", "#8a8984"         # pista, +1, −1, fundo


INHIB = "#b71c1c"


WEIGHTS = LinearSegmentedColormap.from_list("pesos", ["#c62828", "#f0efec", "#1a9e3f"])  # − → 0 → +


def side_of(s):
    """Lado da imagem quadrada de um estado com N neurônios (14 ou 28)."""
    return int(round(np.sqrt(len(s))))


class Fig:
    """Peças que se repetem nos gráficos; cada uma desenha no eixo `ax` que recebe."""

    @staticmethod
    def grid(ax, rows, digits=(), labels=()):
        """Estados ±1 como imagens quadradas: uma linha por grupo de estados, uma coluna por memória."""
        side = side_of(rows[0][0])
        img = np.vstack([np.hstack([np.pad(s.reshape(side, side), 1, constant_values=-1) for s in row]) for row in rows])
        ax.imshow(img, cmap="gray_r", vmin=-1, vmax=1)
        step = side + 2
        ax.set(xticks=step * np.arange(len(digits)) + step / 2, xticklabels=digits,
               yticks=step * np.arange(len(labels)) + step / 2, yticklabels=labels)

    @staticmethod
    def energy_map(ax, lab, title, ks=None):
        """O mapa de energia de um Evaluator no plano PCA, com as memórias ks (★; todas se None)."""
        xc, yc, Z = lab.field
        ax.figure.colorbar(ax.contourf(xc, yc, Z, 20, cmap="viridis"), ax=ax, label="energia E")
        for k in range(len(lab.xi)) if ks is None else ks:
            ax.scatter(*lab.proj(lab.xi[k])[0], s=250, marker="*", c=COLORS[k], edgecolors="k", zorder=5,
                       label=f"memória {lab.data.digits[k]}")
        ax.set(xlabel="CP1", ylabel="CP2", title=title)

    @staticmethod
    def circle(xi):
        """Posição de cada neurônio num círculo, com os neurônios de cada memória juntos
        (e os que não são de nenhuma no fim); devolve as posições e a memória de cada neurônio."""
        P, N = xi.shape
        group = np.where((xi > 0).any(0), (xi > 0).argmax(0), -1)
        angle = np.empty(N)
        angle[np.argsort(np.where(group < 0, P, group), kind="stable")] = 2 * np.pi * np.arange(N) / N
        return np.c_[np.cos(angle), np.sin(angle)], group

    @staticmethod
    def weights(ax, W, xy, group, vmax=None, max_edges=3000, seed=0):
        """As conexões mais fortes num círculo, em degradê pelo peso (vermelho negativo → verde positivo),
        mais grossas e opacas quanto maior |w|; o anel externo tem a cor da memória de cada neurônio."""
        i, j = np.triu_indices(len(W), 1)
        rank = np.abs(W[i, j]) + 1e-9 * np.random.default_rng(seed).random(len(i))   # desempate entre pesos iguais
        keep = np.argsort(-rank)[:max_edges]
        i, j = i[keep], j[keep]
        w = W[i, j]
        vmax = vmax or np.abs(w).max()
        norm = plt.Normalize(-vmax, vmax)
        colors = WEIGHTS(norm(w))
        colors[:, 3] = 0.05 + 0.45 * np.abs(w) / vmax
        ax.add_collection(LineCollection(np.stack([xy[i], xy[j]], 1), colors=colors, linewidths=0.2 + 2.5 * np.abs(w) / vmax))
        ax.scatter(*(1.07 * xy).T, s=8, c=[COLORS[g] if g >= 0 else "#b5b4ae" for g in group], marker="s", linewidths=0)
        ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect="equal")
        ax.axis("off")
        return plt.cm.ScalarMappable(norm, WEIGHTS)


class DataPlots:
    """As memórias guardadas e quanto elas se sobrepõem."""

    def __init__(self, data):
        self.data = data

    def memories(self):
        """Cada memória em 28×28, em 14×14 e como os pixels guardados (traço ≥ limiar, sem pixels compartilhados)."""
        d = self.data
        small = f"{d.res}×{d.res}" + (f", borrão σ = {d.blur:g}" if d.blur else "")
        rows = [(d.imgs, "28×28"), (d.small, small), (d.patterns.reshape(-1, d.res, d.res), "memória")]
        fig, axes = plt.subplots(3, len(d.digits), figsize=(2 * len(d.digits), 4.2), squeeze=False)
        for r, (imgs, label) in enumerate(rows):
            for k, ax in enumerate(axes[r]):
                ax.imshow(imgs[k], cmap="gray_r")
                ax.set(xticks=[], yticks=[], title=str(d.digits[k]) if r == 0 else f"{int(d.patterns[k].sum())} px" if r == 2 else "")
            axes[r, 0].set_ylabel(label)
        fig.tight_layout()
        return fig

    def preview(self, blur, threshold):
        """memories() com outro borrão gaussiano (σ em px) e outro limiar, nos mesmos exemplos."""
        return DataPlots(self.data.reencode(blur, threshold)).memories()

    def overlap(self):
        """Pixels em comum entre cada par de memórias."""
        d, P = self.data, len(self.data.digits)
        O = (d.patterns @ d.patterns.T).astype(int)
        n = np.diag(O)
        chance = np.mean([n[a] * n[b] for a in range(P) for b in range(a + 1, P)]) / d.patterns.shape[1]   # sorteio
        fig, ax = plt.subplots(figsize=(3.6, 3))
        im = ax.imshow(np.where(np.eye(P, dtype=bool), np.nan, O), cmap="Blues")
        for (r, c), v in np.ndenumerate(O):
            if r != c:
                ax.text(c, r, v, ha="center", va="center", fontsize=8)
        ax.set(xticks=range(P), xticklabels=d.digits, yticks=range(P), yticklabels=d.digits,
               title=f"pixels em comum (acaso ≈ {chance:.0f})")
        fig.colorbar(im, ax=ax)
        return fig


def memory_versions(datas):
    """As memórias guardadas em cada versão dos dados (rótulo → Data): uma coluna por versão, uma linha por dígito."""
    datas = list(datas.items())
    digits = datas[0][1].digits
    fig, axes = plt.subplots(len(digits), len(datas), figsize=(1.3 * len(datas), 1.4 * len(digits)), squeeze=False)
    for c, (label, d) in enumerate(datas):
        axes[0, c].set_title(label, fontsize=9)
        for k, ax in enumerate(axes[:, c]):
            ax.imshow(d.patterns[k].reshape(d.res, d.res), cmap="gray_r")
            ax.set(xticks=[], yticks=[])
            ax.set_xlabel(f"{int(d.patterns[k].sum())} px", fontsize=8)
    for k, ax in enumerate(axes[:, 0]):
        ax.set_ylabel(str(digits[k]))
    fig.tight_layout()
    return fig
