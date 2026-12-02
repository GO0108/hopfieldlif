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
from ..graficos.resultados import rest_raster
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


def repouso_adaptacao(d_a, T=3.0, seed=1):
    """Um repouso de T s da rede final com a adaptação d_a (mV) no lugar da escolhida (0,5): os spikes de E (i, t).
    Guardado em results/guia/ (roda uma vez)."""
    VARIANTES[f"d_a = {d_a:g}"] = dict(adapt=d_a)
    return cached_spikes(CACHE / f"repouso_da_{d_a:g}.npz", lambda: _simula_repouso(f"d_a = {d_a:g}", T, seed))


DAS = (0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def tabela_adaptacao(das=DAS, seeds=range(1, 6), T=3.0):
    """A rede final com outros d_a: por d_a, a média em `seeds` repousos de T s dos eventos, das memórias distintas
    com evento, da duração média de um evento, da fração do repouso na memória mais longa e da taxa das memórias.
    Guardada em results/guia/ (roda uma vez)."""
    from evaluator import event_times
    def make():
        cfg = load_config(resolve("configs/calibracao.json"))
        xi = Data(**cfg["data"]).xi
        cells = [np.flatnonzero(x > 0) for x in xi]
        rows = []
        for d in das:
            VARIANTES[f"d_a = {d:g}"] = dict(adapt=d)
            net = _rede(f"d_a = {d:g}")
            for s in seeds:
                i, t = net.rest(T, seed=s)
                ev = event_times(i, t, cells, T, n=xi.shape[1])
                dur = [b - a for _, a, b in ev]
                por_mem = [sum(b - a for k, a, b in ev if k == m) for m in range(len(xi))]
                rows.append(dict(d_a=d, seed=s, eventos=len(ev), memorias=len({k for k, _, _ in ev}),
                                 duracao_ms=1000 * np.mean(dur) if dur else np.nan, mais_longa=max(por_mem) / T,
                                 taxa=np.isin(i, np.concatenate(cells)).sum() / len(np.concatenate(cells)) / T))
        return pd.DataFrame(rows)
    df = cached_frame(CACHE / "adaptacao.csv", make)
    out = df.groupby("d_a").agg(eventos=("eventos", "mean"), memorias=("memorias", "mean"),
                                duracao_ms=("duracao_ms", "mean"), mais_longa=("mais_longa", "mean"),
                                taxa=("taxa", "mean"))
    out.columns = ["eventos / 3 s", "memórias distintas", "duração do evento (ms)",
                   "fração do repouso na memória dominante", "taxa das memórias (disparos/s)"]
    return out.round(2)


ATRASOS = (0, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)


def tabela_atraso(atrasos=ATRASOS, seeds=range(1, 6), T=3.0):
    """A rede final com outros atrasos sinápticos d (ms): por d, a média em `seeds` repousos de T s dos eventos, das
    memórias distintas com evento, da fração do repouso na memória mais longa, das taxas das memórias e do fundo, e o
    m médio de um teste com pista (metade de cima) por memória. Guardada em results/guia/ (roda uma vez)."""
    from evaluator import Evaluator, event_times, overlap
    def make():
        cfg = load_config(resolve("configs/calibracao.json"))
        xi = Data(**cfg["data"]).xi
        cells = [np.flatnonzero(x > 0) for x in xi]
        mem, bg = np.concatenate(cells), np.flatnonzero((xi < 0).all(0))
        rows = []
        for d in atrasos:
            VARIANTES[f"d = {d:g} ms"] = dict(delay=d)
            net = _rede(f"d = {d:g} ms")
            for s in seeds:
                i, t = net.rest(T, seed=s)
                ev = event_times(i, t, cells, T, n=xi.shape[1])
                por_mem = [sum(b - a for k, a, b in ev if k == m) for m in range(len(xi))]
                m = [overlap(net.test(cue, clamp, seed=s), x, clamp)
                     for x in xi for cue, clamp in [Evaluator.half(x)]]
                rows.append(dict(d=d, seed=s, eventos=len(ev), memorias=len({k for k, _, _ in ev}),
                                 mais_longa=max(por_mem) / T, taxa=np.isin(i, mem).sum() / len(mem) / T,
                                 fundo=np.isin(i, bg).sum() / len(bg) / T, m=np.mean(m)))
        return pd.DataFrame(rows)
    df = cached_frame(CACHE / "atraso.csv", make)
    out = df.groupby("d").agg(eventos=("eventos", "mean"), memorias=("memorias", "mean"),
                              mais_longa=("mais_longa", "mean"), taxa=("taxa", "mean"), fundo=("fundo", "mean"),
                              m=("m", "mean"))
    out.index.name = "atraso d (ms)"
    out.columns = ["eventos / 3 s", "memórias distintas", "fração do repouso na memória dominante",
                   "taxa das memórias (disparos/s)", "taxa do fundo (disparos/s)", "m com pista"]
    return out.round(2)


FASE_C = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0)


def grade_fase(cs=FASE_C, das=DAS, seeds=range(1, 6), T=3.0):
    """A rede final (ν escolhido) na grade força c (as três memórias iguais) × adaptação d_a: por repouso de T s, os
    eventos, as memórias distintas com evento, a duração mediana de um evento e a taxa de uma memória acesa (disparos
    por neurônio por segundo dentro dos seus eventos). Guardada em results/guia/ (≈ 15 min, roda uma vez)."""
    from evaluator import event_times
    def make():
        cfg = load_config(resolve("configs/calibracao.json"))
        xi = Data(**cfg["data"]).xi
        cells = [np.flatnonzero(x > 0) for x in xi]
        rows = []
        for d in das:
            VARIANTES[f"d_a = {d:g}"] = dict(adapt=d)
            net = _rede(f"d_a = {d:g}")
            for c in cs:
                net.set_strength(c)
                for s in seeds:
                    i, t = net.rest(T, seed=s)
                    ev = event_times(i, t, cells, T, n=xi.shape[1])
                    dur = [b - a for _, a, b in ev]
                    r_on = [np.isin(i[(t >= a) & (t < b)], cells[k]).sum() / len(cells[k]) / (b - a) for k, a, b in ev]
                    rows.append(dict(c=c, d_a=d, seed=s, eventos=len(ev), memorias=len({k for k, _, _ in ev}),
                                     duracao_ms=1000 * np.median(dur) if dur else np.nan,
                                     r_on=np.mean(r_on) if r_on else np.nan))
        return pd.DataFrame(rows)
    return cached_frame(CACHE / "grade_fase.csv", make)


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
    lif.update({k: v for k, v in VARIANTES[variante].items()
                if k not in ("rule", "gain", "adapt", "rate", "w_glob")})                # outros parâmetros (ex.: o atraso d)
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


def exploracao(seeds=(1, 2, 3, 4, 5)):
    """A exploração do repouso que escolheu G, k e d_a (Etapa 1, passo 7): eventos por memória em 3 s, no ν da
    calibração (6 Hz), uma linha por (combinação, semente). Guardada em results/guia/ (roda uma vez, ≈ 2 min)."""
    return cached_frame(CACHE / "exploracao_6hz.csv", lambda: explore(
        load_config(resolve("configs/calibracao.json")), gains=(240, 300, 360, 450), ks=(0.25, 0.35, 0.5, 0.7, 1.0),
        adapts=(0.25, 0.5, 1.0), rates=(_nu(),), seeds=seeds))


def _job(cfg, combos, kg, nu, rest_s, seed=7):
    data = Data(**cfg["data"])
    cells = [np.flatnonzero(x > 0) for x in data.xi]
    bg = np.flatnonzero((data.xi < 0).all(0))
    b = LIFBatch([RULES[cfg["lif"].get("rule", "hebb")](data.xi)] * len(combos), gain=[G for G, _ in combos],
                 adapt=[a for _, a in combos], ext=cfg["ext"], w_glob=kg)
    k, n, t = b.rest(rest_s, seed=seed, rate=nu)
    rows = []
    for q, (G, a) in enumerate(combos):
        i, tt = n[k == q], t[k == q]
        ev = reactivations(i, tt, cells, rest_s, n=b.N)
        rows.append(dict(k=kg, nu=nu, seed=seed, G=G, adapt=a, fundo=np.isin(i, bg).sum() / len(bg) / rest_s,
                         taxa=[round(rate(i, tt, c, rest_s), 1) for c in cells], eventos=ev.tolist(),
                         n_mem=int((ev > 0).sum())))
    return rows


def explore(cfg, gains, ks, adapts, rates, rest_s=3.0, workers=2, seeds=(7,)):
    """Um repouso de rest_s s (c = 1) para cada combinação de G, k (inibição global), d_a e ν: uma linha por
    combinação, com a taxa do fundo e de cada memória (spikes/s), os eventos por memória e quantas memórias tiveram
    evento. Um lote (G × d_a) por (k, ν, semente)."""
    combos = list(itertools.product(gains, adapts))
    jobs = [(_job, (cfg, combos, kg, nu, rest_s, s)) for kg in ks for nu in rates for s in seeds]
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


INGREDIENTES = (("0/1", "rede final"), ("sem ruído", "sem ruído"), ("±1", "sem lei de Dale (pesos ±1)"),
                ("sem inibição", "sem inibição"), ("sem adaptação", "sem adaptação"))


def fig_ingredientes(xi, digits, T=3.0, bg=40):
    """A rede final e a rede final sem cada ingrediente (repousos de T s sem pista, os das seções 3.3–3.7; faixas: os
    eventos), em 2 × 3 (o 6º painel fica vazio)."""
    from evaluator import event_times
    cells = [np.flatnonzero(x > 0) for x in xi]
    fig, axs = plt.subplots(2, 3, figsize=(13, 5.6))
    letras = "abcdef"
    for q, (ax, (variante, titulo)) in enumerate(zip(axs.flat, INGREDIENTES)):
        i, t = repouso(variante, T)
        ev = event_times(i, t, cells, T, n=xi.shape[1])
        rest_raster(i, t, xi, T, ev, digits, bg=bg, ax=ax)
        ax.set_title("")
        ax.set_title(f"({letras[q]}) {titulo}", loc="left", fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_yticks(ax.get_yticks(), [lb.get_text().split(" (")[0] for lb in ax.get_yticklabels()])
        if q % 3:
            ax.set_yticklabels([])
        if q < 3:
            ax.set_xlabel("")
    axs.flat[5].axis("off")
    fig.tight_layout()
    return fig


ENTRADAS = ((100, 0.5), (1000, 0.05), (1000, 0.1))          # (C, J_ext mV): a nossa, a mesma C·J com 1000 fontes, Brunel
MEDIAS = (3, 4, 5, 6, 7, 8, 9, 10)                           # mV: C·J_ext·τ_m·ν_ext


def tabela_entrada(entradas=ENTRADAS, medias=MEDIAS, seeds=(1, 2, 3), T=3.0):
    """A rede final (c = 1) com outras entradas Poisson (C fontes de J_ext mV), com ν_ext escolhido para dar cada média
    de entrada `medias` (mV): por (C, J_ext, média), a média em `seeds` repousos de T s dos eventos, das memórias com
    evento e das taxas. Guardada em results/guia/ (roda uma vez, ≈ 2 min)."""
    from evaluator import event_times
    def make():
        cfg = load_config(resolve("configs/calibracao.json"))
        xi, L = Data(**cfg["data"]).xi, cfg["lif"]
        cells = [np.flatnonzero(x > 0) for x in xi]
        mem = np.concatenate(cells)
        bg = np.setdiff1d(np.arange(xi.shape[1]), mem)
        rows = []
        for C, J in entradas:
            for mu in medias:
                nu = mu / (C * J * 0.02)
                net = HopfieldLIF.from_patterns(xi, rule=L["rule"], gain=L["gain"], adapt=L["adapt"], w_glob=L["w_glob"],
                                                ext=dict(C=C, J=J, rate=nu))
                for s in seeds:
                    i, t = net.rest(T, seed=s)
                    i = np.asarray(i)
                    ev = event_times(i, t, cells, T, n=xi.shape[1])
                    rows.append(dict(C=C, J=J, media=mu, nu=nu, sigma=J * np.sqrt(C * nu * 0.02 / 2), seed=s,
                                     eventos=len(ev), memorias=len({k for k, _, _ in ev}),
                                     r_mem=np.isin(i, mem).sum() / len(mem) / T, r_fundo=np.isin(i, bg).sum() / len(bg) / T))
        return pd.DataFrame(rows)
    return cached_frame(CACHE / "entrada_poisson.csv", make)
