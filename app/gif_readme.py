"""GIF do README: a rede final (Hopfield LIF) em repouso, só com ruído, reativando as memórias sozinha. Três painéis,
como no app da apresentação: a rede 14×14 disparando, a saída (a imagem da memória que está acesa e o m de cada uma)
e o mapa de energia em 3D (o estado da LIF projetado no mapa da covariância, como em app/apresentacao.html).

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
from matplotlib.colors import LinearSegmentedColormap, to_rgb     # noqa: E402
from scipy.interpolate import RegularGridInterpolator              # noqa: E402

from analise.notebook.simulacoes import _rede                     # noqa: E402
from evaluator import overlap_bins                                 # noqa: E402

T, SEED, BIN, JANELA = 2.0, 1, 0.025, 2      # repouso de 2 s (passa pelas 3 memórias); um quadro a cada 25 ms; aceso = disparou nos últimos 2 bins
SAIDA = AQUI.parent / "results" / "animacoes" / "readme.gif"
FUNDO = "#f3f2ee"


def preenche(Z):
    """As casas sem dados recebem a média das vizinhas (só para a altura do ponto fora da região, como no app)."""
    Z = Z.copy()
    for _ in range(80):
        if not np.isnan(Z).any():
            break
        P = np.pad(Z, 1, constant_values=np.nan)
        viz = np.stack([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
        Z = np.where(np.isnan(Z), np.nanmean(np.where(np.isnan(viz), np.nan, viz), 0), Z)
    return Z


def main():
    D = json.loads((AQUI / "dados.json").read_text())
    xi, cores, N, L = np.array(D["xi"]), D["cores"], D["N"], D["lado"]
    cells = [np.flatnonzero(x > 0) for x in xi]
    grupo = np.full(N, -1)
    for k, c in enumerate(cells):
        grupo[c] = k

    i, t = _rede("0/1").rest(T, seed=SEED)                       # a rede final, c = 1, ν_ext = 6 Hz
    nb = int(round(T / BIN))
    ativo = np.zeros((nb, N), bool)
    ativo[np.minimum((t / BIN).astype(int), nb - 1), i] = True
    m = overlap_bins(i, t, cells, T, BIN, n=N)                    # m de cada memória em cada bin (memórias × bins)

    M = D["mapas"]["cov"]
    xc, yc = np.array(M["xc"]), np.array(M["yc"])
    Z = np.array([np.nan if v is None else v for v in M["Z"]]).reshape(M["ny"], M["nx"])
    lo, hi = np.nanmin(Z), np.nanmax(Z)
    Zn = (Z - lo) / (hi - lo)
    altura = RegularGridInterpolator((yc, xc), preenche(Zn), bounds_error=False, fill_value=None)
    pcs, off = np.array(M["pcs"]).reshape(2, N), np.array(M["off"])
    estrelas = np.array(M["estrelas"]).reshape(3, 2)

    def proj(s):                                                  # s em ±1 → ponto no plano PCA
        x, y = off + pcs @ s
        return x, y, float(altura([[y, x]])[0])

    fig = plt.figure(figsize=(12.5, 4.3), dpi=80, facecolor=FUNDO)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.8, 1.75], height_ratios=[1, 0.32], wspace=0.08, hspace=0.25,
                          left=0.03, right=0.995, top=0.85, bottom=0.1)
    a_rede = fig.add_subplot(gs[:, 0])
    a_img, a_m = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    a_3d = fig.add_subplot(gs[:, 2], projection="3d", facecolor=FUNDO, computed_zorder=False)
    fig.suptitle("Hopfield LIF em repouso, só com ruído: as memórias 1, 5 e 7 reativam sozinhas e se alternam",
                 fontsize=13, fontweight="bold", color="#1f1f1c", y=0.97)

    # rede 14×14
    a_rede.set_title("rede (196 neurônios LIF)", fontsize=11)
    im_rede = a_rede.imshow(np.ones((L, L, 3)), interpolation="nearest")
    a_rede.set_xticks([]), a_rede.set_yticks([])
    for k, c in enumerate(cells):                                 # contorno fino: a que memória cada neurônio pertence
        for q in c:
            a_rede.add_patch(plt.Rectangle((q % L - 0.5, q // L - 0.5), 1, 1, fill=False, ec=cores[k], lw=0.7, alpha=0.6))
    tempo = a_rede.text(0.5, -0.05, "", transform=a_rede.transAxes, ha="center", va="top", fontsize=10)

    # saída: a imagem da memória acesa e o m de cada uma
    a_img.set_title("saída: memória recuperada", fontsize=11)
    im_img = a_img.imshow(np.ones((28, 28, 3)), interpolation="bilinear")
    a_img.set_xticks([]), a_img.set_yticks([])
    nenhuma = a_img.text(14, 14, "nenhuma\n(fundo)", ha="center", va="center", fontsize=11, color="#8a8984")
    barras = a_m.barh(range(3), [0, 0, 0], color=cores, height=0.7)
    a_m.set(xlim=(0, 1), yticks=range(3), yticklabels=[f"m{d}" for d in D["digits"]], facecolor=FUNDO)
    a_m.invert_yaxis()
    a_m.axvline(0.5, color="#555", ls=":", lw=1)
    a_m.tick_params(labelsize=9)
    a_m.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
    for s in ("top", "right"):
        a_m.spines[s].set_visible(False)
    imgs = [np.array(im).reshape(28, 28) for im in D["imgs"]]

    # mapa de energia em 3D
    a_3d.set_title("mapa de energia (estado projetado no mapa da covariância)", fontsize=10.5)
    X, Y = np.meshgrid(xc, yc)
    a_3d.plot_surface(X, Y, np.ma.masked_invalid(Zn), cmap="viridis", rstride=1, cstride=1, linewidth=0,
                      antialiased=False, alpha=0.95, vmin=0, vmax=1, zorder=1)
    for k, (x, y) in enumerate(estrelas):
        a_3d.scatter([x], [y], [float(altura([[y, x]])[0]) + 0.06], marker="*", s=260, color=cores[k],
                     edgecolors="k", linewidths=0.6, depthshade=False, zorder=4)
    a_3d.view_init(elev=32, azim=-52)
    a_3d.set_axis_off()
    ok = ~np.isnan(Zn)
    a_3d.set(xlim=(X[ok].min(), X[ok].max()), ylim=(Y[ok].min(), Y[ok].max()), zlim=(0, 1))
    a_3d.set_box_aspect((1.25, 1.25, 0.8), zoom=1.12)
    trilha, = a_3d.plot([], [], [], color="white", lw=2.2, alpha=0.9, zorder=5)
    bola = a_3d.scatter([0], [0], [0], s=150, color="white", edgecolors="k", linewidths=1.5, depthshade=False, zorder=6)
    pts = []

    def quadro(f):
        a = ativo[max(0, f - JANELA + 1): f + 1].any(0)          # aceso nos últimos 50 ms
        mm = m[:, f]
        k = int(np.argmax(mm)) if mm.max() >= 0.5 else -1

        rgb = np.ones((N, 3)) * np.array(to_rgb("#e9e8e3"))
        for q in np.flatnonzero(a):
            rgb[q] = to_rgb(cores[grupo[q]]) if grupo[q] >= 0 else to_rgb("#555555")
        im_rede.set_data(rgb.reshape(L, L, 3))
        tempo.set_text(f"t = {f * BIN:.2f} s")

        if k >= 0:
            cm = LinearSegmentedColormap.from_list("c", ["#ffffff", cores[k]])
            im_img.set_data(cm(imgs[k])[..., :3])
            nenhuma.set_visible(False)
        else:
            im_img.set_data(np.ones((28, 28, 3)))
            nenhuma.set_visible(True)
        for b, v in zip(barras, mm):
            b.set_width(max(0.0, v))

        pts.append(proj(np.where(a, 1.0, -1.0)))
        del pts[:-10]
        xs, ys, zs = (np.array(v) for v in zip(*pts))
        trilha.set_data_3d(xs, ys, zs + 0.03)
        bola._offsets3d = ([xs[-1]], [ys[-1]], [zs[-1] + 0.05])
        bola.set_facecolor(cores[k] if k >= 0 else "white")
        return []

    anim = FuncAnimation(fig, quadro, frames=nb, interval=1000 / 20)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    anim.save(SAIDA, writer=PillowWriter(fps=20), savefig_kwargs={"facecolor": FUNDO})
    print(SAIDA, f"{SAIDA.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
