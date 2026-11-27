"""A Hopfield clássica: mapa de energia, trajetórias (VanillaPlots) e a animação (Animate)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from .base import COLORS, Fig, FIRE, INPUT, side_of, SILENT


class VanillaPlots:
    """Gráficos de recuperação e trajetória a partir de um Evaluator (o mapa de energia é calculado uma vez).
    Com ref (outro Evaluator), usa o plano PCA e o mapa de energia dele; a energia é a mesma função.
    dt e window só valem para a LIF (LIFView)."""

    XLABEL = "varreduras"

    def __init__(self, lab, ref=None, dt=None, window=None):
        self.lab = lab
        if dt:
            self.DT = dt
        if window:
            self.WINDOW = window
        if ref is not None:
            lab.proj, lab.field = VanillaPlots(ref).lab.proj, ref.field
        elif not hasattr(lab, "field"):
            lab.landscape()

    def first(self, k, every=2):
        """Recupera de novo a primeira pista da memória k guardando o caminho; devolve (caminho, energia)."""
        lab, j = self.lab, k * self.lab.reps
        lab.net.recall(lab.cues[j], seed=j, every=every, clamp=lab.clamp[j])
        return lab.net.path, lab.net.trace

    def x(self, trace, clamp):
        """Eixo x da energia: varreduras (cada neurônio livre atualizado uma vez)."""
        return np.arange(len(trace)) / (self.lab.xi.shape[1] - len(clamp))

    def recall(self):
        """Exemplos (memória, pista, resultado), a descida da energia e os níveis de energia."""
        lab, first = self.lab, slice(None, None, self.lab.reps)
        E_mem = lab.energy(lab.xi)
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw=dict(width_ratios=[1, 1.3, 1]))
        Fig.grid(a, (lab.xi, lab.cues[first], lab.out[first]), lab.data.digits, ["memória", "pista", "resultado"])
        a.set_title("exemplos")
        for tr, k, cl in zip(lab.traces, lab.who, lab.clamp):
            b.plot(self.x(tr, cl), tr, c=COLORS[k], lw=0.6, alpha=0.4)
        for k, e in enumerate(E_mem):
            b.axhline(e, c=COLORS[k], ls=":", lw=1, label=f"memória {lab.data.digits[k]}")
        b.set(xlabel=self.XLABEL, ylabel="energia E", title="energia durante a recuperação")
        b.legend(fontsize=7)
        groups = {"pistas": (lab.energy(lab.cues), lab.who), "memórias": (E_mem, range(len(lab.xi))),
                  "resultados": (lab.energy(lab.out), lab.who)}
        for x, (e, k) in enumerate(groups.values()):
            c.scatter(x + np.random.default_rng(x).uniform(-0.15, 0.15, len(e)), e, s=12, alpha=0.7,
                      c=[COLORS[i] for i in k])
        c.axhline(lab.net.energy(-np.ones(lab.xi.shape[1])), c="gray", ls="--", lw=1, label="tudo apagado")
        c.set(xticks=range(3), xticklabels=list(groups), ylabel="energia E", title="níveis de energia")
        c.legend(fontsize=8)
        fig.tight_layout()
        return fig

    def trajectory(self, every=2):
        """A recuperação da primeira pista de cada memória sobre o mapa de energia (○ início, × fim,
        ★ memória guardada) e a energia ao longo de cada uma."""
        lab = self.lab
        fig, (ax, ax_e) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw=dict(width_ratios=[1.3, 1]))
        for k, trace in enumerate(self.on_map(ax, "trajetórias da recuperação no mapa de energia", every)):
            ax_e.plot(self.x(trace, lab.clamp[k * lab.reps]), trace, c=COLORS[k], label=f"pista do {lab.data.digits[k]}")
            ax_e.axhline(lab.energy(lab.xi[k])[0], c=COLORS[k], ls=":", lw=1)
        ax_e.set(xlabel=self.XLABEL, ylabel="energia E", title="energia ao longo de cada trajetória (pontilhado: memória)")
        ax_e.legend(fontsize=8)
        fig.tight_layout()
        return fig

    def on_map(self, ax, title, every=2, apagado=False, fim="fim"):
        """O mapa de energia em ax com a recuperação da primeira pista de cada memória (○ início, × fim, ★ memória);
        devolve a energia ao longo de cada uma. apagado: marca também o estado com tudo apagado (◆); fim: o rótulo do ×."""
        lab, traces = self.lab, []
        Fig.energy_map(ax, lab, title)
        for k in range(len(lab.xi)):
            path, trace = self.first(k, every)
            q = lab.proj(path)
            ax.plot(*q.T, c=COLORS[k], lw=1.8)
            ax.scatter(*q[0], s=60, facecolors="white", edgecolors=COLORS[k], linewidths=2, zorder=4)
            ax.scatter(*q[-1], s=90, marker="X", c=COLORS[k], edgecolors="k", zorder=4)
            traces.append(trace)
        marks = [("o", "white", 7, "início (pista)"), ("X", "gray", 8, fim), ("*", "gray", 13, "memória")]
        if apagado:
            ax.scatter(*lab.proj(-np.ones(lab.xi.shape[1]))[0], s=70, marker="D", c="k", zorder=5)
            marks.append(("D", "k", 6, "tudo apagado"))
        ax.legend(handles=[Line2D([], [], marker=m, ls="", mfc=fc, mec="k", ms=s, label=t) for m, fc, s, t in marks],
                  fontsize=8, loc="best")
        return traces


class Animate(VanillaPlots):
    """Animação da recuperação da primeira pista da memória k: a pista entrando em roxo e a rede evoluindo
    (preto +1, cinza −1), com a rede num círculo, a trajetória no mapa de energia e o estado como imagem."""

    LEGEND = ("disparando (+1)", "em silêncio (−1)")

    def __init__(self, lab, k, ref=None, every=2, max_frames=80, input_frames=16, max_edges=3000, seed=0,
                 dt=None, window=None):
        super().__init__(lab, ref, dt, window)
        self.k, self.max_edges, self.seed = k, max_edges, seed
        path, _ = self.first(k, every)
        self.frames = np.unique(np.linspace(0, len(path) - 1, max_frames).astype(int))
        self.states, self.steps = path[self.frames], self.frames * every
        self.E, self.q = lab.energy(self.states), lab.proj(path)
        cue = lab.cues[k * lab.reps]                                    # entrada: acende a pista em ordem de pixel
        self.inputs = np.where(cue > 0)[0]
        self.lit = np.ceil(np.linspace(1, len(self.inputs), input_frames)).astype(int)
        self.input_states = np.array([np.where(np.isin(np.arange(cue.size), self.inputs[:n]), 1, -1) for n in self.lit])
        self.xy, self.group = Fig.circle(lab.xi)

    def look(self, r):
        """Quadro r da recuperação: quem está aceso, o tamanho de cada neurônio (maior: acabou de mudar) e o título."""
        s, prev = self.states[r], self.states[max(r - 1, 0)]
        return s > 0, np.where(s != prev, 90, 22), f"{self.steps[r]} atualizações\nenergia E = {self.E[r]:.1f}"

    def animation(self, fps=8, hold=4):
        lab, k = self.lab, self.k
        fig, (ax, ax_map, ax_img) = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw=dict(width_ratios=[1.2, 1.3, 0.8]))
        fig.suptitle(f"recuperação da memória {lab.data.digits[k]}", fontsize=12, color=COLORS[k])

        scale = Fig.weights(ax, lab.net.W, self.xy, self.group, max_edges=self.max_edges, seed=self.seed)
        fig.colorbar(scale, ax=ax, label="peso w (vermelho negativo, verde positivo)",
                     orientation="horizontal", fraction=0.04, pad=0.02, shrink=0.8)
        arrows = LineCollection([], colors=INPUT, linewidths=1.5)
        ax.add_collection(arrows)
        dots = ax.scatter(*self.xy.T, s=22, zorder=3)
        ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
        ax.legend(handles=[Line2D([], [], marker="o", ls="", c=c, label=t) for c, t in
                           zip((INPUT, FIRE, SILENT), ("entrada (pista)",) + self.LEGEND)],
                  loc="upper left", bbox_to_anchor=(-0.05, 1.08), fontsize=7, ncol=3)

        Fig.energy_map(ax_map, lab, "trajetória no mapa de energia (★ memória)", ks=[k])
        start = ax_map.scatter([], [], s=60, facecolors="white", edgecolors=COLORS[k], linewidths=2, zorder=4)
        line, = ax_map.plot([], [], c=COLORS[k], lw=2)
        head = ax_map.scatter([], [], s=70, c="white", edgecolors="k", zorder=6)

        side = side_of(self.xy)
        img = ax_img.imshow(self.input_states[0].reshape(side, side), cmap="gray_r", vmin=-1, vmax=1)
        ax_img.set(xticks=[], yticks=[])

        n_in = len(self.input_states) + hold
        is_input = np.isin(np.arange(len(self.xy)), self.inputs)
        paint = lambda mask, on, off: np.where(mask[:, None], to_rgba(on), to_rgba(off))

        def frame(f):
            if f < n_in:
                s = self.input_states[min(f, len(self.input_states) - 1)]
                n = self.lit[min(f, len(self.lit) - 1)]
                arrows.set_segments(np.stack([1.25 * self.xy[self.inputs[:n]], 1.1 * self.xy[self.inputs[:n]]], 1))
                face = paint(s > 0, INPUT, SILENT)
                dots.set_facecolor(face); dots.set_edgecolor(face); dots.set_sizes(np.where(s > 0, 45, 22))
                ax_img.set_title(f"entrada da pista\n{n} de {len(self.inputs)} pixels", fontsize=9, color=INPUT)
            else:
                r = f - n_in
                s = self.states[r]
                on, size, title = self.look(r)
                dots.set_facecolor(paint(on, FIRE, SILENT))
                dots.set_edgecolor(paint(is_input, INPUT, "none"))
                dots.set_linewidths(1.5)
                dots.set_sizes(size)
                start.set_offsets(self.q[0])
                line.set_data(*self.q[: self.frames[r] + 1].T)
                head.set_offsets(self.q[self.frames[r]])
                ax_img.set_title(title, fontsize=9, color="k")
            img.set_data(s.reshape(side, side))
            return dots, arrows, line, head, img

        return fig, animation.FuncAnimation(fig, frame, frames=n_in + len(self.states), interval=1000 / fps)

    def html(self, fps=8, hold=4):
        """A animação como HTML, para mostrar no notebook (display(HTML(...))): vídeo com ffmpeg, JavaScript sem."""
        fig, anim = self.animation(fps, hold)
        html = anim.to_html5_video() if animation.writers.is_available("ffmpeg") else anim.to_jshtml()
        plt.close(fig)
        return html

    def save(self, path, fps=8, hold=4):
        """Salva em mp4 (ou gif, sem ffmpeg); devolve o caminho."""
        fig, anim = self.animation(fps, hold)
        if not animation.writers.is_available("ffmpeg"):
            path = path.with_suffix(".gif")
        anim.save(path, writer="ffmpeg" if path.suffix == ".mp4" else "pillow", fps=fps)
        plt.close(fig)
        return path
