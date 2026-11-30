"""As figuras do artigo (paper/artigo_final.tex), exatamente como impressas: o notebook e paper/figuras.py --final
chamam as mesmas funções, então a figura do notebook é a do PDF.

    nb.figura_artigo("h1")                 # uma figura, no tamanho de impressão
    nb.salvar_figuras_artigo()             # grava todas em paper/figs_final/"""
import io
import locale
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.text import Text

from ..graficos import forgetting_recall, forgetting_rest
from .artigo import energy_figure, forgetting_view, noise_view, raster
from .comum import RESULTS

__all__ = ["ARTIGO", "FIGS_ARTIGO", "figura_artigo", "salvar_figuras_artigo", "impressao"]

LONGO = "esquecimento_longo"
FIGS_ARTIGO = Path(__file__).resolve().parents[3] / "paper" / "figs_final"
# nome do PDF → (número no artigo, legenda curta)
ARTIGO = {
    "grade_gkd": (2, "escolha de G, k e d_a (6 Hz, 5 sementes)"),
    "regimes": (3, "regimes do repouso na grade da calibração"),
    "ingredientes": (4, "a rede final e a rede sem cada ingrediente"),
    "h1": (5, "H1 no modelo calibrado: LIF × clássicas"),
    "recordacao_esquecimento": (6, "uma rede de perto, ciclo a ciclo"),
    "esquecimento_m": (7, "recuperação m por ciclo: LIF, ±1 e covariância"),
    "esquecimento_repouso": (8, "R, S e r do repouso por ciclo"),
    "h2": (9, "H2: S e R no repouso inicial (AUC)"),
    "h3": (10, "H3: AUC de S, r e c⁰ e as diferenças"),
}


def _tabela(name, table):
    return pd.read_csv(RESULTS / name / "tables" / f"{table}.csv")


def _virgula(fig):
    """Vírgula decimal nos textos da figura (os números dos eixos usam o locale)."""
    for t in fig.findobj(Text):
        t.set_text(re.sub(r"(\d)\.(\d)", r"\1,\2", t.get_text()))
    return fig


def impressao(fig, w, h, titulos=True, legenda_fora=None, embaixo=0):
    """A figura no tamanho em que é impressa (w × h pol.; a largura do texto é ≈ 6,5 pol.), para a fonte sair no corpo
    real. titulos: True mantém, False tira os títulos dos eixos e o geral, "geral" tira só o geral. legenda_fora: a
    fração da largura que fica para a legenda, que sai do eixo e vai para a direita da figura. Troca "memória d" por
    "dígito d" e "spikes" por "disparos"."""
    fig.set_size_inches(w, h)
    if titulos is not True:
        if titulos is False:
            for ax in fig.axes:
                ax.set_title("")
        if fig._suptitle is not None:
            fig._suptitle.set_text("")
    troca = lambda txt: re.sub(r"memória (\d)", r"dígito \1", txt).replace("spikes", "disparos")
    for t in fig.findobj(Text):
        t.set_text(troca(t.get_text()))
    fig.canvas.draw()                                         # os rótulos das marcas só existem depois de desenhar
    for ax in fig.axes:
        ticks = ax.get_yticklabels()
        if any("memória" in t.get_text() for t in ticks):
            ax.set_yticks(ax.get_yticks(), [troca(t.get_text()) for t in ticks], fontsize=7)
    rect = (0, embaixo, 1, 1)
    if legenda_fora:
        ax = next(a for a in fig.axes if a.get_legend() is not None)
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
        fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1 - legenda_fora, 0.5), frameon=False, fontsize=7)
        rect = (0, 0, 1 - legenda_fora, 1)
    fig.tight_layout(rect=rect)
    return fig


def _ciclos_de_4(fig):
    """Marcas do eixo dos ciclos de 4 em 4 (no tamanho impresso, de 2 em 2 se sobrepõem)."""
    for ax in fig.axes:
        ax.xaxis.set_major_locator(plt.MultipleLocator(4))
    return fig


def _legenda_embaixo(fig):
    """Uma legenda só, embaixo dos dois mapas (dentro dos eixos ela cobre memórias); o × do Hebb é "só a pista acesa"."""
    leg = [ax.get_legend() for ax in fig.axes[:2]]
    handles, labels = leg[0].legend_handles, [t.get_text() for t in leg[0].get_texts()]
    labels = ["fim (Hebb: só a pista acesa)" if l.startswith("fim") else l for l in labels]
    for l in leg:
        l.remove()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    return fig


_FIGURAS = {
    "repouso": lambda: impressao(raster(), 6.5, 2.2, titulos=False),
    "esquecimento_m": lambda: impressao(forgetting_recall(_tabela(LONGO, "test"), _tabela(LONGO, "classica"),
                                                          _tabela("esquecimento_classica_cov_longo", "classica"),
                                                          design=8, simple=True), 5.2, 2.3, legenda_fora=0.28),
    "esquecimento_repouso": lambda: impressao(_ciclos_de_4(forgetting_rest(_tabela(LONGO, "rest"), ("R", "S", "r"),
                                                                           design=8, logy=("r",))),
                                              6.5, 2.1, legenda_fora=0.14),
    "recordacao_esquecimento": lambda: impressao(forgetting_view(esq=LONGO, cycles=(0, 6, 8, 10, 11, 12), m_mean=True),
                                                 6.5, 2.6, titulos="geral"),
    "ruido_111": lambda: impressao(noise_view(legend_out=True, c=1.0), 6.5, 3.5),
    "mapa_energia": lambda: impressao(_legenda_embaixo(energy_figure(lif=False)), 5.2, 2.5, embaixo=0.1),
    "regimes": lambda: impressao(_regimes(), 6.0, 3.0, titulos=False, legenda_fora=0.3),
    "h2": lambda: impressao(_h2(), 6.5, 2.6, titulos=True),
    "h3": lambda: impressao(_h3(), 6.5, 2.6, titulos=True),
    "h1": lambda: impressao(_h1(), 6.5, 2.6, titulos=True),
    "ingredientes": lambda: impressao(_ingredientes(), 6.5, 3.6, titulos=True),
    "grade_gkd": lambda: impressao(_grade_gkd(), 6.5, 2.4, titulos="geral"),
}


def _hipoteses():
    from ..hipoteses import fates
    return _tabela("esquecimento", "rest"), fates(_tabela("esquecimento", "test"))


def _h2():
    from ..graficos import fig_h2
    from ..hipoteses import early_rest, h2
    rest, destino = _hipoteses()
    return fig_h2(early_rest(rest, destino), h2(rest, destino), ("S", "R"))


def _h3():
    from ..graficos import fig_h3
    from ..hipoteses import h3
    rest, destino = _hipoteses()
    return fig_h3(h3(rest, destino, sync=("S",)))


def _h1():
    from .tabelas import fig_h1_c1
    return fig_h1_c1()


def _ingredientes():
    from data import Data
    from utils import load_config, resolve
    from .simulacoes import fig_ingredientes
    d = Data(**load_config(resolve("configs/calibracao.json"))["data"])
    return fig_ingredientes(d.xi, d.digits)


def _grade_gkd():
    from .conceitos import fig_exploracao
    from .simulacoes import exploracao
    return fig_exploracao(exploracao(), escolhido=(360, 0.5, 0.5))


def _regimes():
    from run import pick_calibration
    from .dinamica import fig_regimes
    grade = _tabela("calibracao", "grade")
    nu, c50 = pick_calibration(grade)
    return fig_regimes(grade, nu, c50)


def _estilo():
    """Fonte 8 pt e vírgula decimal nos eixos, só durante a figura (não muda as outras do notebook)."""
    try:
        locale.setlocale(locale.LC_NUMERIC, "pt_BR.utf8")
        usa_locale = True
    except locale.Error:
        print("aviso: locale pt_BR.utf8 ausente; os eixos ficam com ponto decimal")
        usa_locale = False
    return plt.rc_context({"font.size": 8, "axes.formatter.use_locale": usa_locale})


def _desenhar(nome, destino, **kw):
    """Cria a figura `nome` e a grava em `destino` dentro do mesmo estilo: as marcas dos eixos são escolhidas na hora
    de gravar, com o rcParams do momento, então criar e gravar fora do estilo mudaria a figura."""
    with _estilo():
        fig = _virgula(_FIGURAS[nome]())
        fig.savefig(destino, bbox_inches="tight", **kw)
    plt.close(fig)
    return destino


def figura_artigo(nome, dpi=150):
    """A figura `nome` do artigo (ver ARTIGO), renderizada como no PDF (mesmo tamanho, fonte e textos)."""
    from IPython.display import Image
    buf = io.BytesIO()
    _desenhar(nome, buf, format="png", dpi=dpi)
    return Image(buf.getvalue())


def salvar_figuras_artigo(out=FIGS_ARTIGO, nomes=None):
    """Grava as figuras do artigo em `out` (padrão: paper/figs_final/) e devolve os caminhos."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return [_desenhar(nome, out / f"{nome}.pdf") for nome in nomes or ARTIGO]
