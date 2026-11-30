"""Figuras do artigo que simulam na hora (Fig. 1, 4, 5 e 7) e as memórias das outras versões."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import Data
from evaluator import Evaluator, event_times, overlap, overlap_bins, pattern_events
from model import Hopfield, HopfieldCov, HopfieldLIF
from run import cycle_rest, cycle_test, noise_of, pick_calibration
from utils import DEFAULT_CONFIG, load_config, resolve, seed_of

from ..graficos.classica import VanillaPlots
from ..graficos.lif import LIFLabPlots
from ..graficos.resultados import forgetting_grid, noise_test_fig, rest_raster
from .comum import RESULTS


CALIB, ESQ = "calibracao", "esquecimento"


def raster(name=CALIB, value=None, c=1.0):
    """Fig. 1: um repouso de 3 s da rede da calibração `name`, com ruído `value` (padrão: o escolhido) e força c."""
    grade = pd.read_csv(RESULTS / name / "tables" / "grade.csv")
    col = noise_of(grade)
    value = float(pick_calibration(grade)[0]) if value is None else value
    cfg, exp = load_config(DEFAULT_CONFIG), load_config(resolve(f"configs/{name}.json"))
    data = Data(**exp["data"])
    LIF = {k: v for k, v in cfg["lif"].items() if k not in ("sigma", "gain")}
    L = exp["lif"]
    ev = {k: exp["metrics"][k] for k in ("bin", "thr", "min_bins", "margin")}
    cells = [np.flatnonzero(x > 0) for x in data.xi]
    net = HopfieldLIF.from_patterns(data.xi, c=c, gain=L["gain"], rule=L.get("rule", "hebb"), ext=exp.get("ext"),
                                    w_glob=L.get("w_glob", 0), **{**LIF, "adapt": L["adapt"]})
    i, t = net.rest(3.0, seed=seed_of("figura", name, value), **({"rate": value} if col == "nu_ext" else {"sigma": value}))
    fig = rest_raster(i, t, data.xi, 3.0, event_times(i, t, cells, 3.0, n=data.xi.shape[1], **ev), data.digits)
    noise = f"ν_ext = {value:g} Hz" if col == "nu_ext" else f"σ = {value:g} mV"
    fig.axes[0].set_title(f"{noise}, c = {c:g}: " + fig.axes[0].get_title())
    return fig


def _network(seed, esq):
    cfg = load_config(resolve(f"configs/{esq}.json"))
    data = Data(**cfg["data"])
    return cfg, data, [np.flatnonzero(x > 0) for x in data.xi], {k: cfg["metrics"][k] for k in ("bin", "thr", "min_bins", "margin")}


def forgetting_view(seed=101, esq=ESQ, cycles=(0, 2, 4, 6, 8), m_mean=False):
    """Fig. 4: o estado lido no teste com pista de cada memória nos `cycles` da rede `seed` (a 1ª pista); com m_mean,
    o m escrito é a média dos testes do ciclo (tabela test de `esq`)."""
    cfg, data, _, _ = _network(seed, esq)
    means = None
    if m_mean:
        t = pd.read_csv(RESULTS / esq / "tables" / "test.csv").query("seed == @seed")
        means = t.groupby(["cycle", "mem"]).m.mean().to_dict()
    return forgetting_grid({c: cycle_test(cfg, seed, c) for c in cycles}, data.digits, m_mean=means)


def noise_view(seed=101, sweeps=120, esq=ESQ, legend_out=False, c=None):
    """Fig. 5: o teste de H1 só com ruído: o repouso da LIF com a sua entrada Poisson e o 1º sorteio de cada clássica
    (±1 e covariância) com ruído gaussiano no σ mais favorável a ela. Com `c` (H1 no modelo calibrado), todas as
    forças = c e a LIF é o repouso da rede final (Fig. 1); sem `c`, as forças do ciclo 0 da rede `seed` do esquecimento."""
    from .tabelas import sigma_favoravel
    cfg, data, cells, ev = _network(seed, esq)
    T = cfg["cycles"]["rest_s"]
    if c is None:
        i, t = cycle_rest(cfg, seed, 0)
        forcas = pd.read_csv(RESULTS / esq / "tables" / "rest.csv").query("seed == @seed and cycle == 0").sort_values("mem").c0.to_numpy()
    else:
        from .simulacoes import rede_final
        rede = rede_final()
        i, t, forcas = rede["i"], rede["t"], np.full(len(data.xi), float(c))
    classicas = []
    for name, Net in (("clássica ±1", Hopfield), ("clássica com covariância", HopfieldCov)):
        sigma = sigma_favoravel(name, c1=c is not None)
        net = Net(data.xi)
        net.set_strength(forcas)
        states = net.noise_rest(sweeps, sigma, seed_of("ruido_classica", seed, sigma, 0))
        m_cls = np.array([[overlap(s, x) for s in states] for x in data.xi])
        classicas.append((name, m_cls, pattern_events(m_cls, ev["thr"], 3), sigma))
    return noise_test_fig(overlap_bins(i, t, cells, T, ev["bin"], n=data.xi.shape[1]),
                          event_times(i, t, cells, T, n=data.xi.shape[1], **ev), ev["bin"], classicas, data.digits,
                          legend_out=legend_out)


VERSOES = {"≥ 0,3": dict(threshold=0.3), "≥ 0,4": dict(threshold=0.4), "≥ 0,5\n(principal)": {},
           "≥ 0,6": dict(threshold=0.6), "≥ 0,7": dict(threshold=0.7), "28×28\n> 0": dict(res=28, threshold=None),
           "28×28\ngaussiano": dict(res=28, threshold=0.5, blur=0.7, disjoint=False)}


def version_datas():
    """As memórias de cada versão (o `data` do default.json com as mudanças de VERSOES), pelo rótulo curto."""
    base = load_config(DEFAULT_CONFIG)["data"]
    return {label: Data(**{**base, **kw}) for label, kw in VERSOES.items()}


def _mapa_cov(reps=10):
    """O Evaluator da clássica com covariância, pista de metade (o mapa de energia de referência), e os dados."""
    cfg = load_config(DEFAULT_CONFIG)
    half = dict(cue="half", fraction=cfg["cue"]["fraction"], seed=cfg["cue"]["seed"])
    data = Data(**cfg["data"])
    return Evaluator(HopfieldCov(data.xi), data, reps=reps, **half), data, half


def energy_figure(window=25, reps=10, lif=True):
    """O mapa de energia da clássica (pista de metade) com Hebb ±1 e com a covariância, e a LIF final (pesos 0/1,
    inibição global, Poisson e adaptação; lida em janelas de window × 4 ms) sobre o mapa da covariância. lif=False:
    só as duas clássicas, com o estado "tudo apagado" marcado (◆) e o fim como "só a pista acesa"."""
    from .simulacoes import _rede
    cov, data, half = _mapa_cov(reps)
    fig, axes = plt.subplots(1, 3 if lif else 2, figsize=(18, 5) if lif else (12, 5))
    kw = {} if lif else dict(apagado=True)
    VanillaPlots(Evaluator(Hopfield(data.xi), data, reps=reps, **half)).on_map(
        axes[0], "Hebb ±1", **({} if lif else dict(kw, fim="fim (só a pista acesa)")))
    VanillaPlots(cov).on_map(axes[1], "covariância", **kw)
    if not lif:
        fig.tight_layout()
        return fig
    lif = Evaluator(_rede("0/1"), data, reps=max(1, reps // 2), **half)
    lif.energy = cov.energy
    LIFLabPlots(lif, ref=cov, window=window).on_map(axes[2], "LIF final: estado binarizado na energia da covariância\n(ilustração; a LIF não tem energia própria)")
    fig.tight_layout()
    return fig
