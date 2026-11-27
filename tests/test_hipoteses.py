import numpy as np
import pandas as pd
import pytest


def make_test(m0, m_final, seeds=(0, 1, 2, 3), last=2):
    """Tabela de teste sintética: m0 no ciclo 0, m_final no último; m0 e m_final por memória (listas), c⁰ = 1 + mem."""
    rows = []
    for s in seeds:
        for a, (a0, af) in enumerate(zip(m0, m_final)):
            for cycle in range(last + 1):
                m = a0 if cycle == 0 else af if cycle == last else (a0 + af) / 2
                rows += [dict(seed=s, cycle=cycle, k=k, mem=a, digit=a, c0=1.0 + a, c=1.0, m=m + d) for k, d in enumerate((-0.01, 0.01))]
    return pd.DataFrame(rows)


def make_rest(test, **cols):
    """Repouso sintético: uma linha por (seed, cycle, mem), com colunas dadas por função de (seed, mem)."""
    base = test.groupby(["seed", "cycle", "mem"]).agg(digit=("digit", "first"), c0=("c0", "first")).reset_index()
    for name, f in cols.items():
        base[name] = [f(s, a) for s, a in zip(base.seed, base.mem)]
    return base.assign(rep=0)


def test_fates_exclui_m0_baixo():
    from analise.hipoteses import fates
    f = fates(make_test(m0=[0.8, 0.3, 0.9], m_final=[0.6, 0.9, 0.2]))
    assert set(f.mem) == {0, 2} and f.attrs["excluidas"] == 4            # memória 1 (m0 = 0,3) fora, nas 4 sementes
    assert set(f.columns) >= {"seed", "mem", "c0", "m0", "m_final", "lembrada"}
    assert f.set_index(["seed", "mem"]).loc[(0, 0), "m_final"] == pytest.approx(0.6)   # média dos testes do último ciclo
    assert f.groupby("mem").lembrada.all().tolist() == [True, False]


def test_auc_separacao_perfeita():
    from analise.hipoteses import auc, h2
    assert auc([2, 3], [0, 1]) == 1 and auc([0, 1], [2, 3]) == 0 and auc([1, 1], [1, 1]) == 0.5
    test = make_test(m0=[0.8] * 4, m_final=[0.9, 0.2, 0.8, 0.1])     # lembradas: memórias 0 e 2
    rest = make_rest(test, S=lambda s, a: 0.9 if a in (0, 2) else 0.1, R=lambda s, a: 0.5, chi=lambda s, a: 0.3,
                      r=lambda s, a: 10.0)
    from analise.hipoteses import fates
    out = h2(rest, fates(test))
    assert out.loc["S", ["auc", "lo", "hi"]].tolist() == [1, 1, 1]       # separa sempre, em toda reamostragem
    assert out.loc["R", "auc"] == 0.5                                    # R igual em todas: não separa


def test_h3_auc_de_s_alem_de_r():
    from analise.hipoteses import fates, h3
    test = make_test(m0=[0.8] * 4, m_final=[0.9, 0.2, 0.8, 0.1], seeds=range(8))
    rng = np.random.default_rng(0)
    noise = {(s, a): rng.normal() for s in range(8) for a in range(4)}
    rest = make_rest(test, S=lambda s, a: (1.0 if a in (0, 2) else 0.0) + 0.1 * noise[s, a],
                      chi=lambda s, a: 0.5, R=lambda s, a: 0.0, r=lambda s, a: noise[s, a])
    out = h3(rest, fates(test))
    assert out["auc"].loc["S", "auc"] == 1
    d = out["diff"].loc["S − r"]
    assert d.lo > 0                                                      # S separa além da taxa (que é ruído)
    assert set(out["diff"].index) >= {"S − r", "S − c⁰", "χ − r", "χ − c⁰"}
    assert -1 <= out["corr"]["S, c⁰"] <= 1
    so_s = h3(rest, fates(test), sync=("S",))                             # só S: nada de χ
    assert set(so_s["diff"].index) == {"S − r", "S − c⁰"} and "χ" not in so_s["auc"].index


def make_noise(converge, seeds=(0, 1, 2, 3), sigmas=(0.0, 1.0), trials=4):
    """Tabela sintética do teste de ruído da clássica: convergiu = converge(seed, sigma, trial)."""
    return pd.DataFrame([dict(seed=s, sigma=g, trial=k, convergiu=bool(converge(s, g, k)))
                         for s in seeds for g in sigmas for k in range(trials)])


def test_h1_reativacao_lif_contra_classica():
    """H1: fração dos testes de ruído (sem pista) que convergem para uma memória; na LIF, os repousos dos ciclos
    iniciais com evento; na clássica, o σ em que ela mais converge, por rede."""
    from analise.hipoteses import h1
    rest = make_rest(make_test(m0=[0.8] * 4, m_final=[0.2] * 4), n_ev=lambda s, a: 1 if a == 0 else 0)
    noise = make_noise(lambda s, g, k: s == 0 and g == 1.0 and k == 0)
    out = h1(rest, noise)
    assert out["lif"]["mean"] == 1                                       # todo repouso tem um evento (da memória 0)
    assert out["classica"]["mean"] == pytest.approx(0.25 / 4)            # só a rede 0, em 1 de 4 sorteios
    assert out["diff"]["mean"] == pytest.approx(1 - 0.25 / 4) and out["diff"]["lo"] > 0
    assert out["por_sigma"].to_dict() == pytest.approx({0.0: 0.0, 1.0: 0.25 / 4})


def analysis_inputs():
    from analise.hipoteses import early_rest, fates, h1, h2, h3
    test = make_test(m0=[0.8] * 4, m_final=[0.9, 0.2, 0.8, 0.1])
    rest = make_rest(test, S=lambda s, a: 0.9 + 0.01 * a, chi=lambda s, a: 0.3 * s, R=lambda s, a: a / 4, r=lambda s, a: 10.0 + s)
    f = fates(test)
    return h1(rest.assign(n_ev=1), make_noise(lambda s, g, k: False)), early_rest(rest, f), h2(rest, f), h3(rest, f)


def test_figuras_h1_h2_h3():
    from analise.graficos import fig_h1, fig_h2, fig_h3
    o1, e, o2, o3 = analysis_inputs()
    f1 = fig_h1(o1)
    assert len(f1.axes) == 1 and f1.axes[0].get_ylim()[1] >= 1
    f2 = fig_h2(e, o2)
    assert len(f2.axes) == 3 and all("AUC" in ax.get_title() for ax in f2.axes)
    f3 = fig_h3(o3)
    assert len(f3.axes) == 2 and "corr" in f3._suptitle.get_text()


def strat_tables(seeds=range(12), seed=0):
    """Destinos e repouso sintéticos: 6 memórias por rede, 2 por nível de c⁰ (0,5; 1; 1,5). Lembradas: a 2ª de cada
    nível e as duas do nível mais forte (a força prevê o destino). Colunas do repouso: forca = c⁰ (constante no nível),
    dentro = lembrada (separa dentro do nível), ruido = sorteio."""
    rng = np.random.default_rng(seed)
    fate, rest = [], []
    for s in seeds:
        for a in range(6):
            level, kept = a // 2, a % 2 == 1 or a // 2 == 2
            fate.append(dict(seed=s, mem=a, digit=a, c0=0.5 + 0.5 * level, m0=1.0, m_final=float(kept), lembrada=kept))
            rest.append(dict(seed=s, cycle=0, mem=a, S=0.5 + 0.5 * level, chi=float(kept) + 0.1 * rng.standard_normal(),
                             R=rng.standard_normal(), r=rng.standard_normal()))
    return pd.DataFrame(rest), pd.DataFrame(fate)


def test_h2_dentro_de_cada_c0_tira_a_forca():
    from analise.hipoteses import h2_strat
    rest, fate = strat_tables()
    out = h2_strat(rest, fate)
    assert out.loc["S", "auc"] == pytest.approx(0.5)                   # S = c⁰: separa no geral, não dentro do nível
    assert out.loc["χ", "auc"] == pytest.approx(1.0) and out.loc["χ", "lo"] > 0.9
    assert set(out.columns) >= {"auc", "lo", "hi"}


def test_h3_regressao_coeficiente_so_de_quem_prevê_o_destino():
    from analise.hipoteses import h3_logit
    rest, fate = strat_tables(seeds=range(20))
    out = h3_logit(rest, fate, preds=("R", "chi"), n_boot=300)
    assert out.loc["χ", "coef"] > 0 and out.loc["χ", "lo"] > 0
    assert out.loc["R", "lo"] < 0 < out.loc["R", "hi"]
