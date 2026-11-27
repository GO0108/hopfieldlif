"""Simulações curtas que o notebook mostra (guardadas em results/guia/): rede final, repousos sem cada
ingrediente, varreduras de G, G·k·d_a, testes e repousos de uma rede do esquecimento."""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import Data
from evaluator import rate, reactivations
from model import HopfieldLIF, LIFBatch, WEIGHTS as RULES
from run import c0_plan, cycle_params, cycle_rest, cycle_test
from utils import load_config, pmap, resolve

from ..graficos.lif import LIFPlots
from .comum import CACHE, cached_frame, cached_spikes


VARIANTES = {"0/1": {}, "±1": dict(rule="hebb", gain=35), "sem inibição": dict(w_glob=0),
             "sem adaptação": dict(adapt=0), "sem ruído": dict(rate=0)}


def rede_final(T=3.0, seed=1):
    """Um repouso de T s da rede final (a variante "0/1"): os disparos (i, t), o ν_ext e o k da inibição global.
    Guardado em results/guia/ (roda uma vez)."""
    path = CACHE / "rede_final.npz"
    if not path.exists():
        net = _rede("0/1")
        i, t = net.rest(T, seed=seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, i=i, t=t, nu=_nu(), k=net.w_glob)
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def repouso(variante, T=3.0, seed=1):
    """Um repouso de T s da rede do piloto (a calibração, no ν escolhido, c = 1), com uma mudança
    (VARIANTES): os spikes de E (i, t). Guardado em results/guia/ (roda uma vez)."""
    slug = variante.replace("/", "_").replace("±", "pm").replace(" ", "_")
    return cached_spikes(CACHE / f"repouso_{slug}.npz", lambda: _simula_repouso(variante, T, seed))


def _nu():
    """O ν_ext (Hz) escolhido na calibração."""
    from run import pick_calibration
    return float(pick_calibration(pd.read_csv(resolve("results") / "calibracao" / "tables" / "grade.csv"))[0])


def _rede(variante):
    """A rede do piloto (a calibração, no ν escolhido, c = 1) com a mudança de VARIANTES."""
    cfg = load_config(resolve("configs/calibracao.json"))
    data, L = Data(**cfg["data"]), cfg["lif"]
    lif = {k: v for k, v in cfg["lif"].items() if k not in ("sigma", "gain", "adapt", "rule", "w_glob")}
    p = {**dict(rule=L["rule"], gain=L["gain"], adapt=L["adapt"], rate=_nu(), w_glob=L["w_glob"]), **VARIANTES[variante]}
    return HopfieldLIF.from_patterns(data.xi, rule=p["rule"], gain=p["gain"], ext={**cfg["ext"], "rate": p["rate"]},
                                     adapt=p["adapt"], w_glob=p["w_glob"], **lif)


def _simula_repouso(variante, T, seed):
    return _rede(variante).rest(T, seed=seed)


GAINS = (1, 5, 10, 15, 20, 22, 25, 30, 35, 40, 50, 60)


def varredura_ganho():
    """A LIF com os pesos ±1 da clássica e ganho G (Etapa 1, passo 3), pista parcial: m e fundo aceso por G.
    Guardada em results/guia/ (roda uma vez)."""
    def make():
        from ..graficos.lif import LIFPlots
        cfg = load_config(resolve("configs/default.json"))
        lif = {k: v for k, v in cfg["lif"].items() if k not in ("sigma", "gain")}
        half = dict(cue="half", fraction=cfg["cue"]["fraction"], seed=cfg["cue"]["seed"])
        t = LIFPlots(Data(**cfg["data"]), lif, half).sweep(gains=GAINS, reps=1)[1]
        plt.close("all")
        return pd.DataFrame({"G": t.index, "m": t["overlap esparso"].values, "fundo aceso": t["fundo aceso"].values})
    return cached_frame(CACHE / "varredura_ganho.csv", make)


def esquecimento_rede(seed=101):
    """Os testes com pista da rede `seed` em todos os ciclos do esquecimento (a 1ª pista de cada memória), refeitos
    com as sementes salvas: estados lidos, presos, disparos de E (spk_*: ciclo, memória testada, neurônio, t), as
    forças c (memórias × ciclos), c₅₀, G e a duração T do teste. Guardado em results/guia/."""
    path = CACHE / f"esquecimento_testes_{seed}.npz"
    if not path.exists():
        from run import cycle_test
        cfg = cycle_params(load_config(resolve("configs/esquecimento.json")))
        Y, data = cfg["cycles"], Data(**cfg["data"])
        c0 = c0_plan(cfg, data.digits).query("seed == @seed").sort_values("mem").c0.to_numpy()
        cycles = np.arange(Y["n"])
        tests = [cycle_test(cfg, seed, k) for k in cycles]
        clamps = np.zeros((len(cycles), len(c0), data.xi.shape[1]), bool)
        for j, tt in enumerate(tests):
            for k, x in enumerate(tt):
                clamps[j, k, x["clamp"]] = True
        path.parent.mkdir(parents=True, exist_ok=True)
        spk = [(j, k, x["i"], x["t"]) for j, tt in enumerate(tests) for k, x in enumerate(tt)]
        np.savez(path, cycles=cycles, states=np.array([[np.asarray(x["state"]) > 0 for x in tt] for tt in tests]),
                 clamps=clamps, c=c0[:, None] * Y["gamma"] ** cycles, c50=Y["c50"], G=cfg["lif"]["gain"],
                 k=cfg["lif"].get("w_glob", 0),
                 T=cfg["lif"]["T"],
                 spk_cycle=np.concatenate([np.full(len(i), j) for j, _, i, _ in spk]),
                 spk_mem=np.concatenate([np.full(len(i), k) for _, k, i, _ in spk]),
                 spk_i=np.concatenate([i for *_, i, _ in spk]), spk_t=np.concatenate([t for *_, t in spk]))
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def repousos_rede(seed=101, cycles=(0, 4, 8)):
    """Os repousos de 3 s da rede `seed` nos ciclos `cycles` ({ciclo: (i, t)}), refeitos com as sementes salvas, e a
    força média em cada ciclo ({ciclo: c}). Guardado em results/guia/."""
    from run import cycle_rest
    cfg = cycle_params(load_config(resolve("configs/esquecimento.json")))
    Y = cfg["cycles"]
    c0 = c0_plan(cfg).query("seed == @seed").c0.to_numpy()
    rests = {k: cached_spikes(CACHE / f"repouso_{seed}_ciclo_{k}.npz", lambda k=k: cycle_rest(cfg, seed, k)) for k in cycles}
    return rests, {k: float(c0.mean() * Y["gamma"] ** k) for k in cycles}


def exploracao():
    """A exploração do repouso que escolheu G, k e d_a (Etapa 1, passo 6): eventos por memória em 3 s, ν = 8 Hz."""
    return explore(load_config(resolve("configs/calibracao.json")), gains=(240, 300, 360, 450),
                   ks=(0.25, 0.35, 0.5, 0.7, 1.0), adapts=(0.25, 0.5, 1.0), rates=(8,))


def _job(cfg, combos, kg, nu, rest_s):
    data = Data(**cfg["data"])
    cells = [np.flatnonzero(x > 0) for x in data.xi]
    bg = np.flatnonzero((data.xi < 0).all(0))
    b = LIFBatch([RULES[cfg["lif"].get("rule", "hebb")](data.xi)] * len(combos), gain=[G for G, _ in combos],
                 adapt=[a for _, a in combos], ext=cfg["ext"], w_glob=kg)
    k, n, t = b.rest(rest_s, seed=7, rate=nu)
    rows = []
    for q, (G, a) in enumerate(combos):
        i, tt = n[k == q], t[k == q]
        ev = reactivations(i, tt, cells, rest_s, n=b.N)
        rows.append(dict(k=kg, nu=nu, G=G, adapt=a, fundo=np.isin(i, bg).sum() / len(bg) / rest_s,
                         taxa=[round(rate(i, tt, c, rest_s), 1) for c in cells], eventos=ev.tolist(),
                         n_mem=int((ev > 0).sum())))
    return rows


def explore(cfg, gains, ks, adapts, rates, rest_s=3.0, workers=3):
    """Um repouso de rest_s s (c = 1) para cada combinação de G, k (inibição global), d_a e ν: uma linha por
    combinação, com a taxa do fundo e de cada memória (spikes/s), os eventos por memória e quantas memórias tiveram
    evento. Um lote (G × d_a) por par (k, ν)."""
    combos = list(itertools.product(gains, adapts))
    jobs = [(_job, (cfg, combos, kg, nu, rest_s)) for kg in ks for nu in rates]
    return pd.DataFrame(sum(pmap(jobs, workers), []))


def ablacoes(seeds=(1, 2, 3, 4, 5), T=3.0):
    """A Tab. 1 com números: um repouso de T s (c = 1) da rede final e de cada variante sem um ingrediente
    (VARIANTES), em várias sementes: eventos e memórias distintas com evento, e a taxa (disparos/s) das memórias e do
    fundo. Uma linha por (variante, semente). Guardado em results/guia/."""
    from evaluator import reactivations
    def make():
        cfg = load_config(resolve("configs/calibracao.json"))
        data = Data(**cfg["data"])
        cells = [np.flatnonzero(x > 0) for x in data.xi]
        bg = np.flatnonzero((data.xi < 0).all(0))
        rows = []
        for v in VARIANTES:
            net = _rede(v)
            for s in seeds:
                i, t = net.rest(T, seed=s)
                ev = reactivations(i, t, cells, T, n=data.xi.shape[1])
                rows.append(dict(variante=v, seed=s, eventos=int(ev.sum()), memorias=int((ev > 0).sum()),
                                 taxa_memorias=np.isin(i, np.concatenate(cells)).sum() / (sum(map(len, cells)) * T),
                                 taxa_fundo=np.isin(i, bg).sum() / (len(bg) * T)))
        return pd.DataFrame(rows)
    return cached_frame(CACHE / "ablacoes.csv", make)


def tabela_ablacoes():
    """A Tab. 1 com números: média de `ablacoes` por variante (5 sementes)."""
    t = ablacoes().groupby("variante", sort=False)[["eventos", "memorias", "taxa_memorias", "taxa_fundo"]].mean().round(1)
    return t.rename(columns={"memorias": "memórias com evento", "taxa_memorias": "disparos/s (memórias)",
                             "taxa_fundo": "disparos/s (fundo)"})
