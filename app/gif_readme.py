"""GIF do README: a rede final (Hopfield LIF) em repouso, só com ruído, reativando as memórias sozinha. Copia o desenho
de app/apresentacao.html: o anel de neurônios disparando (centro = inibição global), a imagem recuperada com as barras
de m, e o mapa de energia em 3D (o estado da LIF no mapa da covariância), girando a partir do ângulo inicial do app.

Uso (de final/):  python app/gif_readme.py   →  results/animacoes/readme.gif   (≈ 1 min; o mapa vem de app/dados.json)"""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter      # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import to_rgb                               # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon     # noqa: E402

from analise.notebook.simulacoes import _rede                     # noqa: E402
from evaluator import overlap                                      # noqa: E402

T, SEED, BIN = 4.0, 1, 0.025                  # repouso de 4 s; um quadro por janela de 25 ms
SAIDA = AQUI.parent / "results" / "animacoes" / "readme.gif"
PAGINA, CARTAO, TINTA, MUDO = "#f3f2ee", "#ffffff", "#1f1f1c", "#6b6a64"
FUNDO_N = "#555555"
AZ0, EL = -0.55, 0.62                         # o ângulo inicial do app (VISTA0); gira uma volta no GIF
VIRIDIS = np.array([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
                    [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]]) / 255


def mistura(cor, a):
    """A cor clara da memória (como no app): branco·(1 − a) + cor·a."""
    return tuple(1 - a + a * c for c in to_rgb(cor))


def viridis(t):
    t = np.clip(t, 0, 1) * (len(VIRIDIS) - 1)
    i = np.minimum(len(VIRIDIS) - 2, np.floor(t).astype(int))
    return VIRIDIS[i] + (t - i)[..., None] * (VIRIDIS[i + 1] - VIRIDIS[i])


def cartao(fig, ret, titulo):
    """Um cartão branco com o título em maiúsculas, como no app; devolve o eixo de desenho."""
    x, y, w, h = ret
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                      fc=CARTAO, ec="#e2e0d8", lw=1, zorder=0))
    fig.text(x + 0.012, y + h - 0.035, titulo.upper(), fontsize=10.5, fontweight="bold", color=MUDO, va="top")
    ax = fig.add_axes([x + 0.008, y + 0.01, w - 0.016, h - 0.075])
    ax.set_zorder(1)                                              # por cima do cartão
    return ax


class Mapa:
    """A superfície de energia do app (mesma escala, iluminação e projeção), num eixo em pixels."""

    def __init__(self, M, W, H):
        self.nx, self.ny, self.W, self.H = M["nx"], M["ny"], W, H
        self.xc, self.yc = np.array(M["xc"]), np.array(M["yc"])
        Z = np.array([np.nan if v is None else v for v in M["Z"]]).reshape(self.ny, self.nx)
        todos = [v for Zc in [M["Z"], *M["Zciclos"]] for v in Zc if v is not None]
        lo, hi = min(todos), max(todos)                           # a escala comum do app (c = 1 e os ciclos)
        span = max(self.xc[-1] - self.xc[0], self.yc[-1] - self.yc[0])
        self.X = lambda x: (x - (self.xc[0] + self.xc[-1]) / 2) / span * 2
        self.Y = lambda y: (y - (self.yc[0] + self.yc[-1]) / 2) / span * 2
        self.Hz = lambda v: (v - lo) / (hi - lo) * 0.75
        self.Zf = self._preenche(Z)
        gx, gy = np.meshgrid(self.X(self.xc), self.Y(self.yc))
        V = np.stack([gx, gy, self.Hz(Z)], -1)                    # vértices (ny, nx, 3)
        q = [(j, i) for j in range(self.ny - 1) for i in range(self.nx - 1) if not np.isnan(Z[j:j + 2, i:i + 2]).any()]
        self.quads = np.array([[V[j, i], V[j, i + 1], V[j + 1, i + 1], V[j + 1, i]] for j, i in q])
        ok = ~np.isnan(Z)
        self.pontos = np.concatenate([V[ok], np.c_[V[ok][:, :2], np.full(ok.sum(), 0.8)]])
        u, v = self.quads[:, 2] - self.quads[:, 0], self.quads[:, 3] - self.quads[:, 1]
        nrm = np.cross(u, v)
        luz = np.abs(nrm @ np.array([0.35, -0.45, 0.82])) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)
        self.cores = viridis(self.quads[:, :, 2].mean(1) / 0.75) * (0.55 + 0.45 * luz)[:, None]
        self.escala = min(self._enquadra(AZ0 + a)[0] for a in np.linspace(0, 2 * np.pi, 48))   # sem zoom ao girar

    @staticmethod
    def _preenche(Z):
        Z = Z.copy()
        for _ in range(80):
            if not np.isnan(Z).any():
                break
            P = np.pad(Z, 1, constant_values=np.nan)
            viz = np.stack([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    Z = np.where(np.isnan(Z), np.nanmean(viz, 0), Z)
        return Z

    @staticmethod
    def _base(P, az):
        ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(EL), np.sin(EL)
        X, Y, Zh = P[..., 0], P[..., 1], P[..., 2]
        xr, yr = X * ca - Y * sa, X * sa + Y * ca
        return np.stack([xr, Zh * ce + yr * se, yr * ce - Zh * se], -1)

    def _enquadra(self, az):
        b = self._base(self.pontos, az)
        return min((self.W - 30) / np.ptp(b[:, 0]), (self.H - 40) / np.ptp(b[:, 1])), b

    def projetor(self, az):
        _, b = self._enquadra(az)
        s = self.escala
        cx = self.W / 2 - s * (b[:, 0].min() + b[:, 0].max()) / 2
        cy = self.H / 2 - s * (b[:, 1].min() + b[:, 1].max()) / 2 + 8
        def pr(P):
            q = self._base(np.asarray(P, float), az)
            return np.stack([cx + s * q[..., 0], cy + s * q[..., 1], q[..., 2]], -1)   # eixo y para cima
        return pr

    def altura(self, x, y):
        """A altura (normalizada) no ponto do plano: interpolação bilinear, como alturaEm do app."""
        gx = np.clip((x - self.xc[0]) / (self.xc[-1] - self.xc[0]) * (self.nx - 1), 0, self.nx - 1.001)
        gy = np.clip((y - self.yc[0]) / (self.yc[-1] - self.yc[0]) * (self.ny - 1), 0, self.ny - 1.001)
        i, j = int(gx), int(gy)
        fx, fy, Z = gx - i, gy - j, self.Zf
        v = (1 - fx) * (1 - fy) * Z[j, i] + fx * (1 - fy) * Z[j, i + 1] + (1 - fx) * fy * Z[j + 1, i] + fx * fy * Z[j + 1, i + 1]
        return self.Hz(v)

    def ponto(self, x, y, sobe=0.02):
        return [self.X(x), self.Y(y), self.altura(x, y) + sobe]


def estrela(x, y, r, cor):
    a = -np.pi / 2 + np.arange(10) * np.pi / 5
    rr = np.where(np.arange(10) % 2, r * 0.45, r)
    return Polygon(np.c_[x + rr * np.cos(a), y - rr * np.sin(a)], closed=True, fc=cor, ec="#111", lw=1.2, zorder=5)


def main():
    D = json.loads((AQUI / "dados.json").read_text())
    xi, cores, N, digits = np.array(D["xi"]), D["cores"], D["N"], D["digits"]
    grupo = np.full(N, -1)
    for k, x in enumerate(xi):
        grupo[x > 0] = k

    i, t = _rede("0/1").rest(T, seed=SEED)                       # a rede final, c = 1, ν_ext = 6 Hz
    nb = int(round(T / BIN))
    cont = np.zeros((nb, N), int)
    np.add.at(cont, (np.minimum((t / BIN).astype(int), nb - 1), i), 1)

    fig = plt.figure(figsize=(12.5, 4.6), dpi=80, facecolor=PAGINA)
    fig.text(0.012, 0.955, "Hopfield LIF em repouso, só com ruído: as memórias reativam sozinhas e se alternam",
             fontsize=13, fontweight="bold", color=TINTA, va="center")

    # ---- o anel (como desenhaAnel)
    a_anel = cartao(fig, (0.008, 0.02, 0.28, 0.88), "Rede disparando")
    W = H = 270
    a_anel.set(xlim=(0, W), ylim=(0, H), aspect="equal")
    a_anel.axis("off")
    R, cx, cy = W / 2 - 16, W / 2, H / 2
    ordem = sorted(range(N), key=lambda q: (9 if grupo[q] < 0 else grupo[q], q))
    pos = np.zeros((N, 2))
    for r, q in enumerate(ordem):
        a = -np.pi / 2 + 2 * np.pi * r / N
        pos[q] = cx + R * np.cos(a), cy - R * np.sin(a)
    for k in range(3):
        mem = np.flatnonzero(grupo == k)
        segs = [(pos[a], pos[b]) for x, a in enumerate(mem) for b in mem[x + 1:]]
        a_anel.add_collection(LineCollection(segs, colors=[mistura(cores[k], 0.25)], linewidths=0.6, zorder=1))
    inib = Circle((cx, cy), 10, fc="#f4b6b6", zorder=2)
    a_anel.add_patch(inib)
    a_anel.text(cx, cy, "inibição", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=3)
    bolas = [Circle(pos[q], 3, zorder=4) for q in range(N)]
    for b in bolas:
        a_anel.add_patch(b)
    tempo = a_anel.text(2, 2, "", fontsize=9.5, color=MUDO)

    # ---- a imagem recuperada e as barras (como desenhaRecuperada)
    a_rec = cartao(fig, (0.296, 0.02, 0.24, 0.88), "Imagem recuperada")
    a_rec.set(xlim=(0, 300), ylim=(0, 300), aspect="equal")
    a_rec.axis("off")
    a_rec.add_patch(FancyBboxPatch((6, 160), 130, 130, boxstyle="round,pad=0,rounding_size=4", fc=PAGINA, ec="none", zorder=1))
    img = a_rec.imshow(np.zeros((28, 28, 4)), extent=(6, 136, 160, 290), interpolation="nearest", zorder=2)
    interrog = a_rec.text(71, 225, "?", fontsize=34, fontweight="bold", color="#b9b7ae", ha="center", va="center", zorder=3)
    txt = [a_rec.text(148, y, "", fontsize=s, color=TINTA, va="center", fontweight=w)
           for y, s, w in [(262, 10.5, "normal"), (232, 14, "bold"), (204, 10.5, "normal")]]
    cheias, valores = [], []
    for j in range(3):
        y = 125 - j * 40
        a_rec.text(8, y, str(digits[j]), fontsize=13, fontweight="bold", color=cores[j], va="center")
        a_rec.add_patch(FancyBboxPatch((32, y - 7), 200, 14, boxstyle="round,pad=0,rounding_size=7", fc="#efede7", ec="none"))
        a_rec.plot([182, 182], [y - 10, y + 10], color="#b9b7ae", ls=(0, (3, 2)), lw=1, zorder=3)   # m = 0,5
        c = FancyBboxPatch((132, y - 7), 0, 14, boxstyle="round,pad=0,rounding_size=7", fc=cores[j], ec="none", zorder=2)
        a_rec.add_patch(c)
        cheias.append(c)
        valores.append(a_rec.text(242, y, "", fontsize=12, color=TINTA, va="center"))
    a_rec.text(8, 18, "barras: m de cada memória · tracejado: m = 0,5", fontsize=8.5, color=MUDO)

    # ---- o mapa de energia em 3D (como desenhaMapa), girando
    a_map = cartao(fig, (0.544, 0.02, 0.448, 0.88), "Mapa de energia (estado da LIF no mapa da covariância)")
    MW, MH = 540, 330
    a_map.set(xlim=(0, MW), ylim=(0, MH))
    a_map.axis("off")
    a_map.add_patch(FancyBboxPatch((0, 0), MW, MH, boxstyle="round,pad=0,rounding_size=6", fc=PAGINA, ec="none", zorder=0))
    mapa = Mapa(D["mapas"]["cov"], MW, MH)
    sup = PolyCollection([], linewidths=0.6, zorder=1)
    a_map.add_collection(sup)
    estrelas = np.array(D["mapas"]["cov"]["estrelas"]).reshape(3, 2)
    pcs, off = np.array(D["mapas"]["cov"]["pcs"]).reshape(2, N), np.array(D["mapas"]["cov"]["off"])
    est_patches = []
    trilha = LineCollection([], linewidths=2.5, zorder=6)
    a_map.add_collection(trilha)
    bola = Circle((0, 0), 8, fc="white", ec="#111", lw=2, zorder=7)
    a_map.add_patch(bola)
    a_map.text(8, 8, "embaixo = energia baixa (vale) · ★ memórias · ● estado da rede", fontsize=9.5, color=TINTA,
               bbox=dict(fc=(1, 1, 1, 0.88), ec="none", boxstyle="square,pad=0.35"), zorder=8)
    pts = []

    def quadro(f):
        # anel: disparou na janela atual ou na anterior; a inibição cresce com o total
        agora = cont[f] + (cont[f - 1] if f else 0)
        tot = int(agora.sum())
        for q, b in enumerate(bolas):
            on = agora[q] > 0
            b.set_radius(5.5 if on else 3)
            b.set_facecolor((cores[grupo[q]] if grupo[q] >= 0 else FUNDO_N) if on else
                            (mistura(cores[grupo[q]], 0.35) if grupo[q] >= 0 else "#cfcdc6"))
        inib.set_radius(min(R * 0.45, 10 + np.sqrt(tot) * 4))
        inib.set_facecolor((183 / 255, 28 / 255, 28 / 255, min(0.95, 0.25 + tot / 60)) if tot else "#f4b6b6")
        tempo.set_text(f"t = {f * BIN:.2f} s".replace(".", ","))

        # estado lido como no app (repouso): aceso = ≥ 1 disparo nas últimas 5 janelas (125 ms)
        s = np.where(cont[max(0, f - 4): f + 1].sum(0) > 0, 1.0, -1.0)
        m = np.array([overlap(s, x) for x in xi])
        k = int(np.argmax(m)) if m.max() >= 0.5 else -1
        if k >= 0:
            rgba = np.zeros((28, 28, 4))
            rgba[..., :3] = to_rgb(cores[k])
            im = np.array(D["imgs"][k]).reshape(28, 28)
            rgba[..., 3] = np.where(im < 0.05, 0, im)
            img.set_data(rgba)
            interrog.set_visible(False)
            txt[1].set_text(f"dígito {digits[k]}")
            txt[1].set_color(cores[k])
            txt[2].set_text(f"m = {m[k]:.2f}".replace(".", ","))
        else:
            img.set_data(np.zeros((28, 28, 4)))
            interrog.set_visible(True)
            txt[1].set_text("nenhuma")
            txt[1].set_color(TINTA)
            txt[2].set_text("nenhum m ≥ 0,5")
        txt[0].set_text("Imagem recuperada")
        for j, (c, v) in enumerate(zip(cheias, m)):
            w = abs(v) * 100
            c.set_x(132 if v >= 0 else 132 - w)
            c.set_width(w)
            valores[j].set_text(f"{v:.2f}".replace(".", ","))

        # mapa: a superfície na vista que gira, as estrelas, o rastro e a bola
        pr = mapa.projetor(AZ0 + 2 * np.pi * f / nb)
        P = pr(mapa.quads)
        o = np.argsort(-P[:, :, 2].mean(1))                       # do fundo para a frente
        sup.set_verts(P[o, :, :2])
        sup.set_facecolor(mapa.cores[o])
        sup.set_edgecolor(mapa.cores[o])
        for e in est_patches:
            e.remove()
        est_patches.clear()
        for j, (x, y) in enumerate(estrelas):
            a, b, _ = pr(mapa.ponto(x, y, 0.04))
            est_patches.append(a_map.add_patch(estrela(a, b, 12, cores[j])))
        pts.append((*(off + pcs @ s), k))
        del pts[:-14]
        xy = np.array([pr(mapa.ponto(x, y))[:2] for x, y, _ in pts])
        trilha.set_segments([xy[j - 1:j + 1] for j in range(1, len(xy))])
        trilha.set_color([(1, 1, 1, 0.15 + 0.85 * j / len(xy)) for j in range(1, len(xy))])
        a, b, _ = pr(mapa.ponto(pts[-1][0], pts[-1][1], 0.05))
        bola.center = (a, b)
        bola.set_facecolor(cores[k] if k >= 0 else "white")
        return []

    anim = FuncAnimation(fig, quadro, frames=nb, interval=1000 / 20)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    anim.save(SAIDA, writer=PillowWriter(fps=20), savefig_kwargs={"facecolor": PAGINA})
    print(SAIDA, f"{SAIDA.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
