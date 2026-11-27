import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from data import Data
from evaluator import Evaluator
from model import Hopfield
from analise.graficos import Animate, LIFPlots, VanillaPlots, memory_versions

REF = json.loads((Path(__file__).with_name("ref_etapa1.json")).read_text())
HALF = dict(cue="half", fraction=0.5, seed=1)


@pytest.fixture(scope="module")
def data():
    return Data()


@pytest.fixture(scope="module")
def ref_data():
    """Um Data com as memórias do notebook original (ref_etapa1.json), para as regressões."""
    d = Data(digits=(0, 1, 2, 3))                                       # as 4 memórias da referência
    d.xi = np.array(REF["xi"], float)
    d.patterns = (d.xi + 1) / 2
    return d


def test_sweep_por_ganho(ref_data):
    """A varredura de G da seção 3.3: uma linha por G, e o G escolhido do notebook (35) dá o m de referência."""
    fig, table = LIFPlots(ref_data, {}, HALF).sweep(gains=(1, 35), reps=1)
    assert list(table.index) == [1, 35]
    assert table.loc[1, "overlap esparso"] == pytest.approx(0.0)
    assert table.loc[35, "overlap esparso"] == pytest.approx(np.mean(REF["m_lif"]), abs=1e-9)


def test_sweep_por_ruido_continua(data):
    """A chamada do run.py (σ varia, G fixo, posicional) continua valendo."""
    fig, table = LIFPlots(data, {}, HALF).sweep((0, 2), 35, 1)
    assert list(table.index) == [0, 2]


def test_animacao_html(data):
    lab = Evaluator(Hopfield(data.xi), data, cue="half", reps=1)
    html = Animate(lab, 0, max_frames=3, input_frames=2).html(hold=0)
    from matplotlib import animation
    assert ("<video" if animation.writers.is_available("ffmpeg") else "<script") in html   # vídeo: ~150 kB, não ~20 MB


def _grade():
    import pandas as pd
    return pd.DataFrame([dict(sigma=s, c=c, seed=0, mem=k, r=1.0, S=0.5, R=0.1 * s, m=c)
                         for s in (2, 4) for c in (0.5, 1.0) for k in range(4)])


def test_calib_maps_marca_ponto():
    from analise.graficos import calib_maps
    fig = calib_maps(_grade(), value=4, c50=0.75)
    ax_m, ax_R = fig.axes[:2]
    assert "m" in ax_m.get_title() and "R" in ax_R.get_title()
    assert any(l.get_label() == "σ escolhido, c = 1" for l in ax_m.collections + ax_m.lines)
    calib_maps(_grade())                                                  # BLOCKED: sem ponto, não quebra


def test_rest_raster_sombreia_eventos(data):
    from analise.graficos import rest_raster
    cells = [np.flatnonzero(x > 0) for x in data.xi]
    i, t = np.repeat(cells[1], 10), np.tile(np.linspace(1.0, 1.1, 10), len(cells[1]))
    fig = rest_raster(i, t, data.xi, T=3.0, events=[(1, 1.0, 1.1)], digits=data.digits)
    assert len(fig.axes[0].patches) == 1                                  # um evento, uma faixa


def test_rest_raster_compartilhados_a_parte():
    """Um neurônio de duas memórias não é desenhado como se fosse só da primeira: tem a sua linha "compartilhado"."""
    from analise.graficos import rest_raster
    xi = -np.ones((2, 6)); xi[0, [0, 1, 2]] = 1; xi[1, [2, 3]] = 1          # neurônio 2 é das duas
    fig = rest_raster(np.array([2]), np.array([0.5]), xi, T=1.0)
    labels = [l.get_text() for l in fig.axes[0].get_yticklabels()]
    assert labels == ["memória 0", "memória 1", "compartilhado", "fundo"]


def test_sweep_por_taxa_externa(data):
    lp = LIFPlots(data, {}, HALF, ext=dict(C=100, J=0.5, rate=0))
    fig, table = lp.sweep(gains=35, rates=(0, 10), reps=1)
    assert list(table.index) == [0, 10] and table.index.name == "taxa externa ν (Hz)"


def test_lifplots_regra_dos_pesos(data):
    from model import hebb01
    np.testing.assert_allclose(LIFPlots(data, {}, HALF, rule="hebb01").W, hebb01(data.xi))
    np.testing.assert_allclose(LIFPlots(data, {}, HALF).W, Hopfield(data.xi).W)


def test_calib_maps_taxa_externa():
    from analise.graficos import calib_maps
    df = _grade().rename(columns={"sigma": "nu_ext"})
    fig = calib_maps(df, 4, 0.75)
    assert fig.axes[0].get_xlabel() == "taxa externa ν (Hz)"
    assert any(l.get_label() == "ν escolhido, c = 1" for l in fig.axes[0].collections)


def cycles_tables():
    """Tabelas sintéticas do protocolo de ciclos: 3 sementes, 3 ciclos, 4 memórias (um c⁰ por memória)."""
    import pandas as pd
    rows = [dict(seed=s, cycle=t, mem=a, digit=a, c0=c0, c=c0 * 0.88 ** t, k=k, m=0.8 - 0.1 * t + 0.01 * s, r=100.0,
                 S=0.9, chi=0.3, R=1.0 / (t + 1), n_ev=3) for s in range(3) for t in range(3) for a, c0 in enumerate((0.7, 0.9, 1.1, 1.3))
            for k in range(2)]
    df = pd.DataFrame(rows)
    return df.drop(columns=["r", "S", "chi", "R", "n_ev"]), df.drop(columns=["k", "m"]).drop_duplicates().assign(rep=0), \
        df.drop(columns=["r", "S", "chi", "R", "n_ev"]).assign(m=0.77)


def test_fig_m_por_ciclo():
    from analise.graficos import forgetting_recall
    test, _, classic = cycles_tables()
    fig = forgetting_recall(test, classic)
    ax = fig.axes[0]
    styles = [l.get_linestyle() for l in ax.get_lines() if l.get_label().startswith(("LIF", "clássica"))]
    assert styles.count("-") == 4 and styles.count("--") == 1         # LIF por c⁰; a clássica numa linha só (m = 0)
    assert "ciclo" in ax.get_xlabel() and ax.get_ylabel()


def test_fig_m_por_ciclo_com_a_classica_com_covariancia():
    from analise.graficos import forgetting_recall
    test, _, classic = cycles_tables()
    fig = forgetting_recall(test, classic, cov=test.assign(m=test.m / 2))
    styles = [l.get_linestyle() for l in fig.axes[0].get_lines() if l.get_label().startswith("clássica, cov")]
    assert len(styles) == test.c0.nunique() and set(styles) == {"-."}


def test_fig_repouso_paineis():
    from analise.graficos import forgetting_rest
    _, rest, _ = cycles_tables()
    fig = forgetting_rest(rest)
    assert len(fig.axes) == 4 and fig.axes[2].get_subplotspec().rowspan.start == 1   # grade 2 × 2
    assert [ax.get_ylabel().split()[0] for ax in fig.axes] == ["R", "S", "χ", "r"]
    assert all(len(ax.get_ylabel()) <= 20 for ax in fig.axes) and not fig._suptitle
    assert fig.axes[1].get_ylim() == (0, 1.05)                         # S inteiro: 0 a 1,05
    assert all(len(ax.get_lines()) >= 4 for ax in fig.axes)


# ------------------------------------------------------------------ visualizações das reativações (visualizacoes.ipynb)
def synthetic():
    """4 memórias em 196 neurônios (0 e 1 dividem 10 pixels; 2 e 3 dividem 4), T = 0,5 s; a memória 1 inteira dispara
    a cada 5 ms em [0,1; 0,3) s."""
    xi = -np.ones((4, 196))
    for k, (a, b) in enumerate(((0, 50), (40, 90), (100, 150), (146, 196))):
        xi[k, a:b] = 1
    cells = np.arange(40, 90)
    times = np.arange(0.1, 0.3, 0.005)
    i, t = np.repeat(cells, len(times)), np.tile(times, len(cells))
    return xi, (0, 1, 2, 3), i, t, [(1, 0.1, 0.3)], np.flatnonzero((xi > 0).sum(0) > 1)


def fake_tests(xi, complete):
    """Um teste com pista por memória (formato do cycle_test): a metade de cima presa dispara sempre; o resto da
    memória dispara em [0,1; 0,3) s se complete[k]."""
    out = []
    for k, x in enumerate(xi):
        cells = np.flatnonzero(x > 0)
        clamp = cells[: len(cells) // 2]
        fired = cells if complete[k] else clamp
        times = np.arange(0.0, 0.3, 0.005)
        i = np.repeat(fired, len(times))
        t = np.tile(times, len(fired)) + np.where(np.isin(i, clamp), 0, 0.1) * (np.tile(times, len(fired)) < 0.1)
        state = np.where(np.isin(np.arange(xi.shape[1]), fired), 1, -1)
        out.append(dict(i=i, t=t, xi=x, clamp=clamp, state=state))
    return out


def test_forgetting_grid_uma_coluna_por_ciclo():
    from analise.graficos import forgetting_grid
    xi, digits, *_ = synthetic()
    by_cycle = {0: fake_tests(xi, [True] * 4), 8: fake_tests(xi, [True, False, False, True])}
    fig = forgetting_grid(by_cycle, digits)
    assert len(fig.axes) == 4 * 2
    assert fig.axes[0].get_title() == "ciclo 0\nm = 1.00" and fig.axes[3].get_title() == "m = 0.00"


def test_rest_raster_mostra_uma_amostra_do_fundo():
    from analise.graficos import rest_raster
    xi, digits, i, t, ev, _ = synthetic()
    n_mem = int((xi > 0).any(0).sum())
    ax = rest_raster(i, t, xi, 0.5, ev, digits, bg=10).axes[0]
    assert ax.get_ylim() == (n_mem + 10, -1)
    assert "fundo (10 de" in [lab.get_text() for lab in ax.get_yticklabels()][-1]


def test_noise_test_fig_lif_e_classica():
    from analise.graficos import noise_test_fig
    m_lif = np.zeros((3, 120)); m_lif[1, 10:20] = 0.9
    m_cls = np.full((3, 30), 0.3)
    fig = noise_test_fig(m_lif, [(1, 0.25, 0.5)], 0.025, [("clássica ±1", m_cls, [], 0.5),
                                                           ("clássica com covariância", m_cls, [], 0.02)], (1, 5, 7))
    assert len(fig.axes) == 3
    assert "LIF" in fig.axes[0].get_title() and "1 reativação" in fig.axes[0].get_title()
    assert "±1" in fig.axes[1].get_title() and "σ = 0.5" in fig.axes[1].get_title()
    assert "covariância" in fig.axes[2].get_title() and fig.axes[2].get_xlabel() == "varredura"


def test_preview_mostra_as_memorias_com_outro_borrao_e_limiar(data):
    from analise.graficos import DataPlots
    fig = DataPlots(data).preview(blur=0.7, threshold=0.3)
    n = data.reencode(0.7, 0.3).patterns.sum(1).astype(int)
    assert [ax.get_title() for ax in fig.axes[6:9]] == [f"{k} px" for k in n]
    assert "borrão σ = 0.7" in fig.axes[3].get_ylabel()


def test_on_map_desenha_uma_trajetoria_por_memoria_no_eixo_dado(data):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    VanillaPlots(Evaluator(Hopfield(data.xi), data, reps=1, **HALF)).on_map(ax, "Hebb ±1")
    assert len(ax.lines) == 3 and ax.get_title() == "Hebb ±1"
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("CP1", "CP2")


def test_memory_versions_uma_coluna_por_versao_e_uma_linha_por_digito(data):
    fig = memory_versions({"a": data, "b": data})
    assert len(fig.axes) == 6
    assert [ax.get_title() for ax in fig.axes[:2]] == ["a", "b"]
    assert fig.axes[0].get_ylabel() == "1"


def test_voltage_e_raster_simples_sem_sigma(data):
    lp = LIFPlots(data, {}, HALF)
    ax = lp.voltage(sigmas=0, gains=35, simples=True).axes[0]
    assert "σ" not in ax.get_title() and len(ax.lines) == 3 + 2            # só as 3 médias, limiar e reset
    assert lp.raster(sigmas=0, gains=35, simples=True).axes[0].get_title() == "G = 35"
