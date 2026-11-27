import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils import DEFAULT_CONFIG, load_config, resolve

P = len(load_config(DEFAULT_CONFIG)["data"]["digits"])                # memórias do Data padrão
FACTORS = [0.7, 0.9, 1.1, 1.3][:P] if P == 4 else list(np.linspace(0.7, 1.3, P).round(2))   # um fator por memória


def grid(rows):
    """Tabela sintética da calibração: (sigma, c, R, m) repetidos em 4 linhas (sementes × memórias)."""
    return pd.DataFrame([dict(sigma=s, c=c, seed=j, mem=0, r=1.0, S=0.5, R=R, m=m)
                         for s, c, R, m in rows for j in range(4)])


def test_pick_calibration_sem_ruido_que_sirva():
    from run import pick_calibration
    with pytest.raises(ValueError):                                     # sem reativação / reativa, mas não completa
        pick_calibration(grid([(2, 1.0, 0.0, 0.9), (4, 1.0, 0.3, 0.4)]))


def test_c50_interpola():
    from run import c50
    df = grid([(6, 0.4, 0.1, 0.1), (6, 0.6, 0.1, 0.3), (6, 0.8, 0.1, 0.7), (6, 1.0, 0.1, 0.9), (4, 0.6, 0, 0.9)])
    assert c50(df, 6) == pytest.approx(0.7)                 # m = 0,5 entre 0,6 (0,3) e 0,8 (0,7)
    with pytest.raises(ValueError):
        c50(df, 4)                                          # já ≥ 0,5 no menor c: c₅₀ fora da grade
    with pytest.raises(ValueError):
        c50(grid([(6, 0.4, 0, 0.1), (6, 1.0, 0, 0.2)]), 6)  # nunca chega a 0,5


def lif_m(**kw):
    """O m de cada memória num teste com pista parcial na LIF da Etapa 1 (σ = 0, determinística), com o Data padrão."""
    from data import Data
    from evaluator import Evaluator, overlap
    from model import HopfieldLIF
    xi = Data(**load_config(DEFAULT_CONFIG)["data"]).xi
    net = HopfieldLIF.from_patterns(xi, **kw)
    return [overlap(net.test(*Evaluator.half(x), sigma=0, seed=0), x, Evaluator.half(x)[1]) for x in xi]


def test_calibrate_sigma_minimo(tmp_path):
    from run import calibrate_noise
    cfg = load_config(DEFAULT_CONFIG)
    cfg["lif"].update(gain=35, adapt=0)
    cfg["calib"] = dict(sigmas=[0, 6], cs=[1.0], reps=1, rest_s=0.3, chunk=2, workers=1)
    out = calibrate_noise(cfg)["grade"]
    assert set(out.columns) >= {"sigma", "c", "seed", "mem", "r", "S", "R", "m", "seed_rest", "seed_test"}
    assert len(out) == 2 * 1 * 1 * P                                     # σ × c × sementes × memórias
    quiet = out[out.sigma == 0]
    assert (quiet.r == 0).all() and (quiet.S == 0).all() and (quiet.R == 0).all()   # σ = 0, sem pista: silêncio, 0 e não NaN
    assert out.notna().all().all()
    np.testing.assert_allclose(quiet.sort_values("mem").m, lif_m(gain=35), atol=1e-9)   # σ = 0: o m da Etapa 1


def test_importar_run_nao_troca_backend():
    """O notebook importa do run.py: o import não pode trocar o backend (só a linha de comando usa Agg)."""
    import subprocess
    import sys
    code = "import matplotlib; matplotlib.use('svg'); import run; print(matplotlib.get_backend())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert out.stdout.strip().splitlines()[-1] == "svg", out.stderr[-500:]


def test_pick_calibration_coluna():
    from run import c50, pick_calibration
    df = grid([(2, 1.0, 0.0, 0.9), (4, 1.0, 0.3, 0.4), (6, 1.0, 0.3, 0.8), (6, 0.5, 0.0, 0.2)]).rename(columns={"sigma": "nu_ext"})
    assert c50(df, 6, "nu_ext") == pytest.approx(0.5 + 0.3 / 0.6 * 0.5)
    assert pick_calibration(df, "nu_ext") == (6, pytest.approx(0.75))


def test_calibrate_noise_poisson_minimo():
    from run import calibrate_noise
    cfg = load_config(DEFAULT_CONFIG)
    cfg["lif"].update(gain=35, adapt=0)
    cfg["lif"]["w_glob"] = 0.5
    cfg["ext"] = dict(C=100, J=0.5, rate=0)
    cfg["calib"] = dict(noise="nu_ext", values=[0, 20], cs=[1.0], reps=1, rest_s=0.3, chunk=4, workers=1)
    out = calibrate_noise(cfg)["grade"]
    assert set(out.columns) >= {"nu_ext", "c", "seed", "mem", "r", "S", "R", "m"} and "sigma" not in out
    assert len(out) == 2 * P and out.notna().all().all()
    quiet = out[out.nu_ext == 0]
    assert (quiet.r == 0).all() and (quiet.S == 0).all() and (quiet.R == 0).all()
    assert (out[out.nu_ext == 20].r > 0).any()


# ------------------------------------------------------------------------------------ T5: protocolo de ciclos
def cycles_cfg(**cycles):
    """A rede da calibração (configs/calibracao.json) com um desenho de ciclos mínimo; ν e c₅₀ dados à mão."""
    from utils import ROOT, deep_update
    cfg = deep_update(load_config(DEFAULT_CONFIG), json.loads((ROOT / "configs" / "calibracao.json").read_text()))
    cfg.pop("calib")
    cfg["cycles"] = {**dict(noise="nu_ext", value=6, c50=0.386, seeds=[100], factors=FACTORS, gamma=0.88,
                            n=2, rests=1, rest_s=0.3, tests=1, tests_last=2, workers=1), **cycles}
    return cfg


def test_c_decai():
    from run import c0_plan, run_cycles
    cfg = cycles_cfg()
    plan = c0_plan(cfg)
    assert np.allclose(plan.c0, 0.386 / 0.88 ** (2 - 1) * plan.factor)   # c⁰ = c₅₀/γ^(n−1) × fator
    out = run_cycles(cfg)
    for df in out.values():
        assert np.allclose(df.c, df.c0 * 0.88 ** df.cycle)


def test_tabelas_completas():
    from run import run_cycles
    out = run_cycles(cycles_cfg())
    rest, test = out["rest"], out["test"]
    assert set(rest.columns) >= {"seed", "cycle", "rep", "mem", "digit", "c0", "c", "r", "S", "chi", "n_ev", "R"}
    assert set(test.columns) >= {"seed", "cycle", "k", "mem", "digit", "c0", "c", "m"}
    assert len(rest) == 1 * 2 * 1 * P                                   # sementes × ciclos × repousos × memórias
    assert len(test) == (1 + 2) * P                                     # (testes + testes do último) × memórias
    assert sorted(test.groupby("cycle").k.nunique()) == [1, 2]          # 2 testes só no último ciclo
    assert rest.notna().all().all() and test.notna().all().all()
    assert np.allclose(rest.R, rest.n_ev / 0.3)
    assert rest.groupby(["mem"]).c0.nunique().eq(1).all()               # cada memória com o seu c⁰ em todos os ciclos


def test_classica_constante():
    from run import run_classic
    out = run_classic(cycles_cfg(n=3, tests=2, tests_last=2))["test"]
    assert set(out.columns) >= {"seed", "cycle", "k", "mem", "digit", "c0", "c", "m"}
    assert len(out) == 3 * 2 * P
    assert out.c.nunique() == 3 * P                                     # c muda a cada ciclo ...
    assert out.groupby(["seed", "k", "mem"]).m.nunique().eq(1).all()    # ... e o m da clássica não


def test_plano_redes_distintas():
    from run import c0_plan
    plan = c0_plan(cycles_cfg(seeds=list(range(100, 100 + 4 * P)), n=9))
    per_seed = plan.sort_values("mem").groupby("seed").factor.apply(tuple)
    assert per_seed.nunique() == 2 * P                                  # as 2P atribuições dígito × c⁰ distintas
    assert all(sorted(f) == FACTORS for f in per_seed)                  # cada rede tem todos os fatores
    assert plan.groupby(["digit", "factor"]).size().eq(4).all()         # cada (dígito, fator) em 4 das 4P redes
    assert np.allclose(plan.c0, 0.386 / 0.88 ** 8 * plan.factor)


def test_ciclos_leem_a_calibracao():
    """Sem value/c50, o ν e o c₅₀ vêm da calibração gravada (results/calibracao); com outra rede, erro."""
    from run import cycle_params, pick_calibration
    from utils import resolve
    cfg = cycles_cfg(calibration="calibracao")
    grade = resolve(cfg["output"]["results_dir"]) / "calibracao" / "tables" / "grade.csv"
    if not grade.exists():
        pytest.skip("sem a calibração rodada")
    for key in ("noise", "value", "c50"):
        cfg["cycles"].pop(key)
    out = cycle_params(cfg)
    value, c_50 = pick_calibration(pd.read_csv(grade))
    assert out["cycles"]["noise"] == "nu_ext" and out["cycles"]["value"] == value
    assert out["cycles"]["c50"] == pytest.approx(c_50)
    assert "c50" not in cfg["cycles"]                                   # não muda a config de entrada
    cfg["lif"]["gain"] = 60
    with pytest.raises(ValueError):
        cycle_params(cfg)


ESQ_REST = Path(__file__).resolve().parents[1] / load_config(DEFAULT_CONFIG)["output"]["results_dir"] / "esquecimento" / "tables" / "rest.csv"


@pytest.mark.skipif(not ESQ_REST.exists(), reason="sem o esquecimento rodado")
def test_cycle_rest_reproduz_tabela():
    """O repouso refeito (semente 101, ciclo 0) dá os mesmos eventos por memória que o rest.csv."""
    from data import Data
    from evaluator import reactivations
    from run import cycle_rest
    from utils import resolve
    cfg = load_config(resolve("configs/esquecimento.json"))
    i, t = cycle_rest(cfg, 101, 0)
    xi = Data(**cfg["data"]).xi
    ev = reactivations(i, t, [np.flatnonzero(x > 0) for x in xi], 3.0, n=xi.shape[1],
                       **{k: cfg["metrics"][k] for k in ("bin", "thr", "min_bins", "margin")})
    rest = pd.read_csv(ESQ_REST)
    assert list(ev) == rest.query("seed == 101 and cycle == 0").sort_values("mem").n_ev.tolist()


def test_pick_calibration_pula_c50_fora_da_grade():
    from run import pick_calibration
    df = grid([(6, 0.2, 0.0, 0.8), (6, 1.0, 0.2, 0.8),                        # serve, mas m ≥ 0,5 já em c = 0,2
               (8, 0.2, 0.0, 0.4), (8, 0.4, 0.0, 0.6), (8, 1.0, 0.5, 0.8),    # c₅₀ = 0,3
               (10, 0.2, 0.0, 0.1), (10, 1.0, 0.5, 0.8)])
    v, c = pick_calibration(df)
    assert v == 8 and c == pytest.approx(0.3)
    with pytest.raises(ValueError):
        pick_calibration(grid([(6, 0.2, 0.0, 0.8), (6, 1.0, 0.2, 0.8)]))


ESQ_TEST = ESQ_REST.with_name("test.csv")


@pytest.mark.skipif(not ESQ_TEST.exists(), reason="sem o esquecimento rodado")
def test_cycle_test_reproduz_tabela():
    """O teste com pista refeito (semente 101, ciclos 0 e 8, 1ª pista) dá o mesmo m de cada memória que o test.csv."""
    from evaluator import overlap
    from run import cycle_test
    from utils import resolve
    cfg = load_config(resolve("configs/esquecimento.json"))
    test = pd.read_csv(ESQ_TEST)
    for cycle in (0, 8):
        out = cycle_test(cfg, 101, cycle)
        ref = test.query("seed == 101 and cycle == @cycle and k == 0").sort_values("mem").m.to_numpy()
        np.testing.assert_allclose([overlap(o["state"], o["xi"], o["clamp"]) for o in out], ref, atol=1e-12)
        assert all(len(o["i"]) == len(o["t"]) and (o["t"] >= 0).all() for o in out)


def test_ruido_classica_tabela():
    """O teste de ruído da clássica nas redes e forças iniciais (c⁰) do esquecimento: uma linha por (rede, σ, sorteio)."""
    from run import classic_noise
    cfg = cycles_cfg(seeds=[100, 101], n=2)
    cfg["noise_test"] = dict(sigmas=[0.0, 1.0], trials=2, sweeps=5, min_sweeps=3, workers=1)
    out = classic_noise(cfg)["ruido"]
    assert len(out) == 2 * 2 * 2
    assert set(out.columns) >= {"seed", "sigma", "trial", "convergiu", "mem", "m_max", "seed_noise"}
    assert out.equals(classic_noise(cfg)["ruido"])                     # reprodutível
    assert (out[out.sigma == 0].m_max <= 0.5).all()                    # sem ruído, o repouso fica longe das memórias


def test_importar_analise_nao_troca_backend():
    """O TrabalhoFinal importa o nb.py: o import não pode trocar o backend (as figuras sumiriam)."""
    import subprocess
    import sys
    code = "import matplotlib; matplotlib.use('svg'); import analise.notebook; print(matplotlib.get_backend())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert out.stdout.strip().splitlines()[-1] == "svg", out.stderr[-500:]


def test_classica_com_covariancia_esquece_nos_ciclos():
    """vanilla.rule = "cov": a clássica com covariância nas mesmas redes, forças e pistas; com c caindo, m cai."""
    from run import run_classic
    cfg = cycles_cfg(n=9, tests=1, tests_last=1)
    cfg["vanilla"] = {**cfg.get("vanilla", {}), "rule": "cov"}
    out = run_classic(cfg)["test"]
    m = out.groupby("cycle").m.mean()
    assert m.iloc[0] > 0.9 and m.iloc[-1] < m.iloc[0]


def test_classica_so_nos_ciclos_de_outro_experimento():
    """protocolo classic_cycles: a clássica (vanilla.rule) nas redes, forças e pistas do esquecimento `from`, sem
    rodar a LIF: as mesmas (rede, ciclo, teste, memória) da tabela da clássica salva."""
    from run import PROTOCOLS
    out = PROTOCOLS["classic_cycles"][0]({"classic_test": {"from": "esquecimento"},
                                          "vanilla": {"rule": "cov", "max_sweeps": 20}})["classica"]
    saved = pd.read_csv(resolve("results/esquecimento/tables/classica.csv"))
    key = ["seed", "cycle", "k", "mem"]
    assert out[key].equals(saved[key])


def test_ruido_classica_com_covariancia():
    """vanilla.rule no teste de ruído: com σ = 0,05, o ruído acende neurônios na covariância (campos ≈ 0,05), mas não
    tira Hebb ±1 de tudo apagado (campo do fundo ≈ −2,6)."""
    from run import classic_noise
    m_max = {}
    for rule in ("hebb", "cov"):
        cfg = cycles_cfg(seeds=[100], n=2)
        cfg["vanilla"] = {**cfg.get("vanilla", {}), "rule": rule}
        cfg["noise_test"] = dict(sigmas=[0.05], trials=1, sweeps=5, min_sweeps=3, workers=1)
        m_max[rule] = classic_noise(cfg)["ruido"].m_max.iloc[0]
    assert m_max["hebb"] == 0 and m_max["cov"] != 0


def test_ruido_poisson_na_classica():
    """noise="poisson": chutes σ·n/√λ ≥ 0, reprodutível e diferente do gaussiano; o gaussiano segue igual ao padrão."""
    from data import Data
    from model import Hopfield
    net = Hopfield(Data(**load_config(DEFAULT_CONFIG)["data"]).xi)
    g = net.noise_rest(4, 0.5, seed=1)
    assert (g == net.noise_rest(4, 0.5, seed=1, noise="gauss")).all()
    p = net.noise_rest(4, 0.5, seed=1, noise="poisson")
    assert (p == net.noise_rest(4, 0.5, seed=1, noise="poisson")).all() and not (p == g).all()
    assert (net.noise_rest(3, 0.0, seed=1, noise="poisson") == -1).all()      # σ = 0: nada acende


def test_lif_noise_tabela(monkeypatch):
    """protocolo lif_noise: uma linha por (rede, ruído, nível, repouso); sem ruído, silêncio."""
    import run
    if not (resolve("results/calibracao/tables/grade.csv")).exists():
        pytest.skip("sem a calibração rodada")
    plan = run.c0_plan
    monkeypatch.setattr(run, "c0_plan", lambda *a, **k: plan(*a, **k).query("seed == 100"))
    cfg = {"lif_noise": dict(**{"from": "esquecimento"}, gauss=[0, 4], poisson=[0], rests=2, rest_s=0.3, workers=1)}
    out = run.lif_noise(cfg)["ruido"]
    assert len(out) == 3 * 2 and set(out.ruido) == {"gauss", "poisson"}
    assert (out[out.nivel == 0].taxa == 0).all() and (out[out.nivel == 0].n_ev == 0).all()

