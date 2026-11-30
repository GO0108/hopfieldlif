import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from analise import notebook as nb
from analise.notebook import comum
from data import Data


@pytest.fixture(scope="module")
def data():
    return Data()


def test_cache_de_tabela_e_de_spikes_roda_uma_vez(tmp_path):
    calls = []
    make = lambda: calls.append(1) or pd.DataFrame({"a": [1, 2]})
    for _ in range(2):
        df = nb.cached_frame(tmp_path / "t.csv", make)
    assert len(calls) == 1 and df.a.tolist() == [1, 2]
    spikes = lambda: calls.append(1) or (np.array([0, 3]), np.array([0.1, 0.2]))
    for _ in range(2):
        i, t = nb.cached_spikes(tmp_path / "s.npz", spikes)
    assert len(calls) == 2 and i.tolist() == [0, 3] and t.tolist() == [0.1, 0.2]


def test_gif_aparece_por_link_e_nao_dentro_do_notebook(tmp_path):
    html = nb.show_gif(nb.ANIM / "x.gif").data
    assert 'src="results/animacoes/x.gif"' in html and "base64" not in html


def test_sincronia_s_satura_e_chi_separa():
    fig, (s_ind, chi_ind), (s_sin, chi_sin) = nb.fig_sincronia()
    assert s_ind > 0.5 and s_sin > 0.5                                    # S alto nos dois
    assert chi_sin > 2 * chi_ind                                          # χ separa


def test_evento_marca_o_trecho_acima_de_05(data):
    cells = [np.flatnonzero(x > 0) for x in data.xi]
    i = np.concatenate([cells[1]] * 6)
    t = np.repeat(np.arange(6) * 0.025 + 0.2, len(cells[1]))
    fig = nb.fig_evento(i, t, data.xi, data.digits, 0.5)
    assert len(fig.axes[0].patches) == 1                                  # um evento sombreado


def test_alternancia_conta_eventos_e_memorias_por_repouso():
    rest = pd.DataFrame(dict(seed=[1] * 6, cycle=[0] * 6, rep=[0, 0, 0, 1, 1, 1], mem=[0, 1, 2] * 2,
                             n_ev=[2, 1, 0, 0, 0, 0]))
    out = nb.alternancia(rest)
    assert out == dict(repousos_com_evento=1, eventos=3.0, memorias=2.0, duas_ou_mais=1.0)


def test_tabelas_do_artigo():
    sintese, chi = nb.tabela_sintese(), nb.tabela_chi(n_boot=200)
    assert len(sintese) == 7 and sintese.columns.tolist() == ["efeito", "IC 95%", "veredicto"]
    assert not sintese.index.str.contains("χ").any() and len(chi) == 4 and chi.index.str.contains("χ").all()


def test_figura_da_varredura_de_ganho_marca_a_janela():
    table = pd.DataFrame({"G": [1, 35, 60], "m": [0.0, 0.67, 0.4], "fundo aceso": [0.0, 0.0, 0.67]})
    ax = nb.fig_varredura_ganho(table, escolhido=35).axes[0]
    assert len(ax.lines) >= 2 and len(ax.patches) == 1                    # m, fundo e a janela sombreada


def test_gif_so_e_gerado_se_nao_existe(tmp_path, monkeypatch):
    monkeypatch.setattr(comum, "ROOT", tmp_path)
    calls = []
    make = lambda p: calls.append(p) or p.write_bytes(b"GIF")
    for _ in range(2):
        html = nb.gif(tmp_path / "a.gif", make).data
    assert len(calls) == 1 and 'src="a.gif"' in html


def test_figuras_dos_conceitos(data):
    assert sum(1 for ax in nb.fig_pesos_circulo(data.xi).axes if ax.collections) == 3
    fig = nb.fig_ciclos(0.292, 0.88, (0.7, 1.0, 1.3), 9, data.xi)
    assert len(fig.axes[0].lines) == 4 and fig.axes[1].images
    assert "sem ruído" in nb.VARIANTES


def test_rede_final_dispara_e_guarda_nu_e_k():
    rede = nb.rede_final()
    assert len(rede["i"]) > 0 and (rede["i"] < 196).all()
    assert float(rede["k"]) > 0 and float(rede["nu"]) > 0
    assert len(nb.fig_rede(Data().xi, rede).axes) == 1


def test_exploracao_um_painel_por_adaptacao_com_estrela():
    df = pd.DataFrame([dict(k=k, G=G, adapt=a, n_mem=(G + int(4 * k)) % 4) for k in (0.25, 0.5) for G in (300, 360)
                       for a in (0.5, 1.0)])
    fig = nb.fig_exploracao(df, escolhido=(360, 0.5, 0.5))
    assert sum(1 for ax in fig.axes if ax.images) == 2
    assert sum(1 for ax in fig.axes for l in ax.lines if l.get_marker() == "*") == 1


def test_animacoes_gravam_gif(tmp_path, data):
    rede = dict(i=np.flatnonzero(data.xi[1] > 0), t=np.full((data.xi[1] > 0).sum(), 0.03), k=0.5, nu=6)
    assert nb.gif_rede_repouso(rede, data.xi, data.digits, 0.1, tmp_path / "rede.gif").stat().st_size > 0
    assert nb.gif_sincronia(tmp_path / "sinc.gif", frames=5).stat().st_size > 0
    assert nb.gif_h1(tmp_path / "h1.gif", frames=5).stat().st_size > 0



def test_adaptacao_cansa_o_neuronio():
    """Com d_a > 0, A cresce a cada disparo e o neurônio dispara menos no fim do que no começo; com d_a = 0, não."""
    t, u, A, spikes = nb.adaptacao_trace(d_a=0.5)
    first, last = (spikes < 100).sum(), (spikes >= 200).sum()
    assert A.max() > 1 and last < first
    t, u, A, spikes = nb.adaptacao_trace(d_a=0.0)
    assert A.max() == 0 and abs((spikes < 100).sum() - (spikes >= 200).sum()) <= 1
    assert len(nb.fig_adaptacao().axes) == 2


def test_figura_da_calibracao():
    grade = pd.DataFrame([dict(nu_ext=8, c=c, rep=r, mem=k, m=min(1, c), R=max(0, c - 0.5))
                          for c in (0.2, 0.3, 0.5, 1.0) for r in range(2) for k in range(3)])
    ax = nb.fig_c50(grade, 8, 0.3).axes[0]
    assert any(np.allclose(l.get_xdata(), 0.3) for l in ax.lines)       # a linha de c₅₀


def test_numero_sem_zero_negativo():
    assert nb.num(-0.001) == "0,00" and nb.num(-0.06) == "−0,06" and nb.num(0.5) == "0,50"


def test_animacoes_do_esquecimento_e_da_reativacao(tmp_path, data):
    N = data.xi.shape[1]
    on = np.tile(data.xi > 0, (3, 1, 1))                                 # 3 ciclos × 3 memórias × N
    clamp = np.zeros_like(on); clamp[:, :, :3] = True
    esq = dict(cycles=np.arange(3), states=on, clamps=clamp, c=np.array([[1.0, 0.8, 0.6]] * 3).T * 0.9 ** np.arange(3),
               c50=0.3, G=360, k=0.5, T=0.1, spk_cycle=np.array([0, 1]), spk_mem=np.array([1, 1]),
               spk_i=np.flatnonzero(data.xi[1] > 0)[:2], spk_t=np.array([0.01, 0.06]))
    assert nb.gif_esquecimento(esq, data.xi, data.digits, tmp_path / "esq.gif").stat().st_size > 0
    cells = np.flatnonzero(data.xi[1] > 0)
    rep = {0: (np.repeat(cells, 4), np.tile([0.01, 0.03, 0.05, 0.07], len(cells))), 8: (np.array([], int), np.array([]))}
    assert nb.gif_reativacao(rep, data.xi, data.digits, 0.1, tmp_path / "rea.gif", c={0: 1.0, 8: 0.4}).stat().st_size > 0


def test_figuras_novas_do_notebook(data):
    fig = nb.fig_pesos_matriz(data.xi)
    assert sum(1 for ax in fig.axes if ax.images) == 3
    assert len(nb.fig_adaptacao(so_potencial=True).axes) == 1
    ax = nb.fig_h1().axes[0]
    assert len(ax.patches) == 6                                            # LIF e clássica nos três testes


def test_versoes_das_memorias_e_mapa_de_energia():
    datas = nb.version_datas()
    assert len(datas) == 7 and datas["≥ 0,5\n(principal)"].patterns.sum(1).astype(int).tolist() == [11, 16, 15]
    fig = nb.energy_figure(reps=1)
    assert len(fig.axes) >= 3


def test_explore_uma_linha_por_combinacao_com_eventos_por_memoria():
    from utils import load_config, resolve
    df = nb.explore(load_config(resolve("configs/calibracao.json")), gains=(360,), ks=(0.5,), adapts=(0.5,),
                      rates=(8,), rest_s=0.5, workers=1)
    assert len(df) == 1 and len(df.eventos.iloc[0]) == 3 and 0 <= df.n_mem.iloc[0] <= 3



def test_energia_das_assembleias_vale_barreira_e_figuras(data):
    assert nb.delta() == 2.0
    a = np.linspace(0, 1, 101)[:, None]
    tem_vale = lambda c, A=0: np.diff(nb.energia(a, [11], [c], A=[A]))[-1] < 0
    c_star = float(nb.c_estrela(11))
    assert tem_vale(1.0) and not tem_vale(0.2) and 0.2 < c_star < 1.0
    assert tem_vale(c_star + 0.01) and not tem_vale(c_star - 0.01)
    assert not tem_vale(1.0, A=30)                                            # a adaptação desfaz o vale
    i = np.flatnonzero(data.xi[1] > 0)
    _, a_, A = nb.atividade(i, np.full(len(i), 0.01), data.xi, 0.1)
    assert a_[1, 0] == 1 and A[1, 0] > 0 and A[0].max() == 0
    rede = (i, np.full(len(i), 0.01))
    assert len(nb.fig_energia_2d(data.xi, data.digits, ks=(0, 0.5)).axes) == 4      # 2 mapas + 2 barras de cor
    assert len(nb.fig_plano_fase({"a": (*rede, 0.5)}, data.xi, data.digits, T=0.1).axes) == 1
    assert len(nb.fig_energia_1d(11, cs=(1.0, 0.3)).axes) == 1



@pytest.mark.skipif(not (comum.RESULTS / "esquecimento" / "tables" / "test.csv").exists(), reason="sem o esquecimento")
def test_tabela_gamma_reproduz_o_esquecimento_do_artigo():
    """A linha γ = 0,90 é o esquecimento do artigo: c⁰ 0,65–1,21 e 0/12, 9/12, 12/12 lembradas; a figura tem um painel
    por γ rodado."""
    t = nb.tabela_gamma({0.90: "esquecimento"})
    row = t.loc[0.90]
    assert (row["c⁰ fraca"], row["c⁰ forte"]) == (0.65, 1.21)
    assert row["lembradas (0,7 · 1 · 1,3)"] == "0/12 · 9/12 · 12/12"
    assert len(nb.fig_gamma({0.90: "esquecimento"}).axes) == 1
