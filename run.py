"""Roda um experimento:  python run.py configs/<experimento>.json [--recompute]

O config entra por cima de configs/default.json; o protocolo grava as tabelas em results/<name>/tables/ (cache)."""
import argparse
import json
import time
from itertools import product

import numpy as np
import pandas as pd
from brian2 import mV

from data import Data
from evaluator import Evaluator, chi, overlap, pattern_events, rate, reactivations, sync
from model import WEIGHTS, Hopfield, HopfieldCov, LIFBatch
from utils import load_config, pmap, resolve, same_config, seed_of, to_builtin


def run_or_load(exp, cfg, fn, recompute=False):
    """Roda fn(cfg) → {nome: DataFrame} só uma vez: grava results/<exp>/tables/<nome>.csv e, por último, config.json.
    Mesma config salva → lê as tabelas. Config diferente → ValueError, a menos que recompute. exp: nome ou caminho."""
    folder = resolve(cfg["output"]["results_dir"]) / exp
    tables, saved = folder / "tables", folder / "config.json"
    if saved.exists() and not recompute:
        if not same_config(json.loads(saved.read_text()), cfg):
            raise ValueError(f"{folder}: a config mudou desde a rodada salva; use --recompute ou outro nome")
        return {p.stem: pd.read_csv(p) for p in sorted(tables.glob("*.csv"))}
    saved.unlink(missing_ok=True)                                       # sem config.json = rodada incompleta
    for p in tables.glob("*.csv") if tables.is_dir() else ():
        p.unlink()
    out = fn(cfg)
    tables.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(tables / f"{name}.csv", index=False)
    saved.write_text(json.dumps(to_builtin(cfg), indent=2, ensure_ascii=False))
    return {name: pd.read_csv(tables / f"{name}.csv") for name in out}


EVENT_KW = ("bin", "thr", "min_bins", "margin")


def lif_kw(cfg):
    """Os parâmetros da LIF do config para o LIFBatch, menos σ, G, adaptação e regra dos pesos (passados à parte)."""
    return {k: v for k, v in cfg["lif"].items() if k not in ("reps", "sigma", "gain", "adapt", "rule")}


def rest_metrics(neuron, t, T, cells, n, M):
    """r, S, χ e R de cada memória num repouso de T s (spikes de uma cópia); χ em bins de Δ = metrics.delta."""
    events = reactivations(neuron, t, cells, T, n=n, **{k: M[k] for k in EVENT_KW})
    return [dict(r=rate(neuron, t, c, T), S=sync(neuron, t, c, M["delta"]), chi=chi(neuron, t, c, T, M["delta"]), n_ev=e,
                 R=e / T) for c, e in zip(cells, events)]


def calib_chunk(xi, digits, copies, cfg, j, col="sigma"):
    """Um pedaço do lote da calibração, cópia q = (ruído, c, réplica): um repouso e um teste com pista parcial por
    memória. col = "sigma" (σ branco, um por cópia) ou "nu_ext" (taxa Poisson externa, a mesma no pedaço)."""
    C, M = cfg["calib"], cfg["metrics"]
    cells = [np.flatnonzero(x > 0) for x in xi]
    weights = WEIGHTS[cfg["lif"].get("rule", "hebb")]
    sigma, rate = ([v for v, _, _ in copies], None) if col == "sigma" else (0, copies[0][0])
    b = LIFBatch([weights(xi, c) for _, c, _ in copies], gain=cfg["lif"]["gain"], sigma=sigma,
                 adapt=cfg["lif"]["adapt"], ext=cfg.get("ext"), **lif_kw(cfg))
    s_rest = seed_of("calib", "rest", j)
    k, n, t = b.rest(C["rest_s"], s_rest, rate=rate)
    rest = [rest_metrics(n[k == q], t[k == q], C["rest_s"], cells, b.N, M) for q in range(b.K)]
    rows = []
    for a, x in enumerate(xi):
        cue, clamp = Evaluator.half(x, cfg["cue"]["fraction"])
        s_test = seed_of("calib", "test", j, a)
        states = b.states(*b.test(np.tile(cue, (b.K, 1)), [clamp] * b.K, s_test, rate=rate))
        rows += [{col: v, "c": c, "seed": rep, "mem": digits[a], **rest[q][a], "m": overlap(states[q], x, clamp),
                  "seed_rest": s_rest, "seed_test": s_test} for q, (v, c, rep) in enumerate(copies)]
    return rows


def calibrate_noise(cfg):
    """Grade ruído × c (força igual em todas as memórias) × réplicas, com o G fixo: por memória, r, S e R num repouso de
    calib.rest_s s e o m de um teste com pista parcial. O ruído é calib.noise ("sigma", padrão, com os valores em
    calib.sigmas; ou "nu_ext", taxa Poisson externa em Hz, com os valores em calib.values). Cópias em lotes de
    calib.chunk (com ν, um ν por lote), em calib.workers processos."""
    C, data = cfg["calib"], Data(**cfg["data"])
    col = C.get("noise", "sigma")
    values = C["values"] if "values" in C else C["sigmas"]
    copies = list(product(values, C["cs"], range(C["reps"])))
    groups = [copies] if col == "sigma" else [[cp for cp in copies if cp[0] == v] for v in values]
    chunks = [g[a:a + C["chunk"]] for g in groups for a in range(0, len(g), C["chunk"])]
    jobs = [(calib_chunk, (data.xi, data.digits, ch, cfg, j, col)) for j, ch in enumerate(chunks)]
    return {"grade": pd.DataFrame(sum(pmap(jobs, C["workers"]), []))}


def noise_of(df):
    """A coluna do ruído de uma grade: "nu_ext" ou "sigma"."""
    return "nu_ext" if "nu_ext" in df else "sigma"


def c50(df, value, col=None):
    """A força c em que a mediana de m cruza 0,5 subindo (interpolação linear), no ruído `value`."""
    col = col or noise_of(df)
    med = df[np.isclose(df[col], value)].groupby("c")["m"].median().sort_index()
    c, m = med.index.to_numpy(float), med.to_numpy()
    if m[0] >= 0.5 or not (m >= 0.5).any():
        raise ValueError(f"c₅₀ fora da grade em {col} = {value:g}: m mediano {dict(zip(c, m.round(2)))}")
    j = int(np.argmax(m >= 0.5))
    return float(c[j - 1] + (0.5 - m[j - 1]) * (c[j] - c[j - 1]) / (m[j] - m[j - 1]))


def pick_calibration(df, col=None):
    """(ruído, c₅₀): o menor ruído com mediana de R > 0 e de m ≥ 0,5 em c = 1 e cujo c₅₀ cai dentro da grade de c (nos ruídos baixos a
    memória pode completar já no menor c, sem c₅₀; esses são pulados). ValueError se nenhum."""
    col = col or noise_of(df)
    med = df[np.isclose(df.c, 1)].groupby(col)[["R", "m"]].median()
    for v in med[(med.R > 0) & (med.m >= 0.5)].index.sort_values():
        try:
            return v, c50(df, v, col)
        except ValueError:
            continue
    raise ValueError(f"nenhum {col} com R > 0 e m ≥ 0,5 em c = 1 e c₅₀ dentro da grade:\n{med.round(3)}")


def report_calibration(tables):
    """O ruído escolhido e o c₅₀, ou BLOCKED com as medianas da grade."""
    df = tables["grade"]
    col = noise_of(df)
    unit = "Hz" if col == "nu_ext" else "mV"
    med = df.groupby([col, "c"])[["r", "S", "R", "m"]].median().round(3)
    try:
        v, c = pick_calibration(df, col)
        return f"{col} escolhido = {v:g} {unit}   c₅₀ = {c:.3f}"
    except ValueError as e:
        return f"BLOCKED: {e}\nmedianas por ({col}, c):\n{med.to_string()}"


# ------------------------------------------------------------------------------- Etapa 2: ciclos (esquecimento)
def cycle_params(cfg):
    """A config com cycles.noise, value (ν ou σ) e c50 preenchidos pela calibração results/<cycles.calibration>/, se
    faltarem. A rede (lif, ext) tem de ser a da calibração. Devolve uma cópia."""
    Y = cfg["cycles"]
    if all(k in Y for k in ("noise", "value", "c50")):
        return cfg
    folder = resolve(cfg["output"]["results_dir"]) / Y["calibration"]
    saved = json.loads((folder / "config.json").read_text())
    for key in ("lif", "ext"):
        if not same_config(saved.get(key), cfg.get(key)):
            raise ValueError(f"cycles: {key} difere da calibração {Y['calibration']}")
    df = pd.read_csv(folder / "tables" / "grade.csv")
    col = noise_of(df)
    v, c = pick_calibration(df, col)
    cfg = json.loads(json.dumps(to_builtin(cfg)))
    cfg["cycles"].update(noise=col, value=float(v), c50=c)
    return cfg


def latin_rows(P):
    """2P permutações distintas de 0 … P − 1: as linhas de dois quadrados latinos cíclicos, (i + j) e (i − j) mod P."""
    return [[(i + s * j) % P for j in range(P)] for s in (1, -1) for i in range(P)]


def c0_plan(cfg, digits=None):
    """A força inicial de cada memória em cada rede (semente): os fatores de cycles.factors distribuídos pelos dígitos
    em quadrado latino, c⁰ = c₅₀/γ^(n−1) × fator (no último ciclo, c = c₅₀ × fator). Colunas seed, mem, digit, factor, c0."""
    Y = cfg["cycles"]
    digits = cfg["data"]["digits"] if digits is None else digits
    F, rows = Y["factors"], latin_rows(len(Y["factors"]))
    assert len(F) == len(digits), "um fator por memória"
    scale = Y["c50"] / Y["gamma"] ** design_cycle(Y)
    return pd.DataFrame([dict(seed=s, mem=a, digit=d, factor=F[rows[q % len(rows)][a]], c0=scale * F[rows[q % len(rows)][a]])
                         for q, s in enumerate(Y["seeds"]) for a, d in enumerate(digits)])


def design_cycle(Y):
    """O ciclo em que c = c₅₀ × fator (o da avaliação): cycles.design, ou o último (n − 1). Com design < n − 1, os ciclos
    seguintes só estendem o esquecimento, com as mesmas forças e sementes dos ciclos 0 … design."""
    return Y.get("design", Y["n"] - 1)


def n_tests(Y, cycle):
    """Testes por memória no ciclo: tests_last no ciclo da avaliação, tests nos outros."""
    return Y["tests_last"] if cycle == design_cycle(Y) else Y["tests"]


def rest_batch(xi, c0, cfg, s):
    """O lote dos repousos do esquecimento (cycles.rests cópias) da rede s, com as forças c0."""
    kw = dict(gain=cfg["lif"]["gain"], adapt=cfg["lif"]["adapt"], ext=cfg.get("ext"), **lif_kw(cfg))
    return LIFBatch([WEIGHTS[cfg["lif"].get("rule", "hebb")](xi, c0)] * cfg["cycles"]["rests"], **kw)


def test_batch(xi, c0, cfg, s):
    """O lote dos testes com pista do esquecimento da rede s: uma cópia por (pista k, memória a), na ordem `pairs`, com
    as pistas (metade de cima, presa) e os neurônios presos de cada cópia."""
    Y = cfg["cycles"]
    kmax = max(Y["tests"], Y["tests_last"])
    kw = dict(gain=cfg["lif"]["gain"], adapt=cfg["lif"]["adapt"], ext=cfg.get("ext"), **lif_kw(cfg))
    pairs = [(k, a) for k in range(kmax) for a in range(len(xi))]
    cues, clamps = zip(*[Evaluator.half(xi[a], cfg["cue"]["fraction"]) for _, a in pairs])
    return LIFBatch([WEIGHTS[cfg["lif"].get("rule", "hebb")](xi, c0)] * len(pairs), **kw), pairs, cues, clamps


def cycle_test(cfg, seed, cycle):
    """Refaz os testes com pista do ciclo `cycle` da rede `seed` (mesmo lote, força e semente do cycles_seed). Para
    cada memória, a 1ª pista (k = 0): os spikes de E (i, t), a memória xi, os neurônios presos e o estado lido."""
    cfg = cycle_params(cfg)
    Y, data = cfg["cycles"], Data(**cfg["data"])
    c0 = c0_plan(cfg, data.digits).query("seed == @seed").sort_values("mem").c0.to_numpy()
    b, pairs, cues, clamps = test_batch(data.xi, c0, cfg, seed)
    b.set_weights([WEIGHTS[cfg["lif"].get("rule", "hebb")](data.xi, c0 * Y["gamma"] ** cycle)] * b.K)
    noise = {"rate" if Y["noise"] == "nu_ext" else "sigma": Y["value"]}
    copy, n, t = b.test(np.array(cues), clamps, seed_of("ciclos", "test", seed, cycle), **noise)
    states = b.states(copy, n, t)
    return [dict(i=n[copy == q], t=t[copy == q], xi=data.xi[a], clamp=clamps[q], state=states[q])
            for q, (k, a) in enumerate(pairs) if k == 0]


def cycle_rest(cfg, seed, cycle):
    """Refaz o repouso `cycle` da rede `seed` do esquecimento (mesma rede, força e semente do cycles_seed): os
    spikes de E (neurônio, t) da cópia 0."""
    cfg = cycle_params(cfg)
    Y, data = cfg["cycles"], Data(**cfg["data"])
    c0 = c0_plan(cfg, data.digits).query("seed == @seed").sort_values("mem").c0.to_numpy()
    b = rest_batch(data.xi, c0, cfg, seed)
    b.set_weights([WEIGHTS[cfg["lif"].get("rule", "hebb")](data.xi, c0 * Y["gamma"] ** cycle)] * b.K)
    noise = {"rate" if Y["noise"] == "nu_ext" else "sigma": Y["value"]}
    k, n, t = b.rest(Y["rest_s"], seed_of("ciclos", "rest", seed, cycle), **noise)
    return n[k == 0], t[k == 0]


def cycles_seed(xi, plan, cfg):
    """Uma rede (semente) por todos os ciclos. Em cada ciclo: força c = c⁰·γ^ciclo, `rests` repousos (r, S, R por
    memória) e os testes com pista parcial de cada memória (m). O ruído é cycles.noise = cycles.value na chamada."""
    Y, Mt = cfg["cycles"], cfg["metrics"]
    s, P = int(plan.seed.iloc[0]), len(xi)
    c0, digits = plan.c0.to_numpy(), plan.digit.to_numpy()
    weights, cells = WEIGHTS[cfg["lif"].get("rule", "hebb")], [np.flatnonzero(x > 0) for x in xi]
    noise = {"rate" if Y["noise"] == "nu_ext" else "sigma": Y["value"]}
    rest_b = rest_batch(xi, c0, cfg, s)
    test_b, pairs, cues, clamps = test_batch(xi, c0, cfg, s)
    rest, test = [], []
    for cycle in range(Y["n"]):
        c = c0 * Y["gamma"] ** cycle
        W = weights(xi, c)
        base = lambda a: dict(seed=s, cycle=cycle, mem=a, digit=digits[a], c0=c0[a], c=c[a])
        rest_b.set_weights([W] * rest_b.K)
        sr = seed_of("ciclos", "rest", s, cycle)
        kk, nn, tt = rest_b.rest(Y["rest_s"], sr, **noise)
        for rep in range(rest_b.K):
            ms = rest_metrics(nn[kk == rep], tt[kk == rep], Y["rest_s"], cells, rest_b.N, Mt)
            rest += [{**base(a), "rep": rep, **ms[a], "seed_rest": sr} for a in range(P)]
        test_b.set_weights([W] * test_b.K)
        st = seed_of("ciclos", "test", s, cycle)
        states = test_b.states(*test_b.test(np.array(cues), clamps, st, **noise))
        test += [{**base(a), "k": k, "m": overlap(states[q], xi[a], clamps[q]), "seed_test": st}
                 for q, (k, a) in enumerate(pairs) if k < n_tests(Y, cycle)]
    return rest, test


def run_cycles(cfg):
    """O esquecimento na LIF: cada semente de cycles.seeds é uma rede (c⁰ do c0_plan; a semente sorteia o ruído e a ordem das forças),
    em cycles.workers processos. Tabelas rest (seed, cycle, rep, mem, digit, c0, c, r, S, chi, n_ev, R) e test (seed, cycle,
    k, mem, digit, c0, c, m), com a semente de cada simulação."""
    cfg = cycle_params(cfg)
    data = Data(**cfg["data"])
    plan = c0_plan(cfg, data.digits)
    jobs = [(cycles_seed, (data.xi, p.sort_values("mem"), cfg)) for _, p in plan.groupby("seed", sort=False)]
    out = pmap(jobs, cfg["cycles"]["workers"])
    return {"rest": pd.DataFrame(sum((r for r, _ in out), [])), "test": pd.DataFrame(sum((t for _, t in out), []))}


def run_classic(cfg):
    """A clássica nas mesmas redes, forças e pistas da LIF (sem repouso). A semente da ordem de atualização é
    (semente, k, memória), sem o ciclo: entre ciclos só muda c."""
    cfg = cycle_params(cfg)
    Y, data = cfg["cycles"], Data(**cfg["data"])
    net, rows = classic_net(cfg)(data.xi, max_sweeps=cfg["vanilla"]["max_sweeps"]), []
    for s, p in c0_plan(cfg, data.digits).groupby("seed", sort=False):
        p = p.sort_values("mem")
        for cycle in range(Y["n"]):
            c = p.c0.to_numpy() * Y["gamma"] ** cycle
            net.set_strength(c)
            for k in range(n_tests(Y, cycle)):
                for a, x in enumerate(data.xi):
                    cue, clamp = Evaluator.half(x, cfg["cue"]["fraction"])
                    st = seed_of("classica", s, k, a)
                    rows.append(dict(seed=s, cycle=cycle, k=k, mem=a, digit=data.digits[a], c0=p.c0.iloc[a], c=c[a],
                                     m=overlap(net.recall(cue, seed=st, clamp=clamp), x, clamp), seed_test=st))
    return {"test": pd.DataFrame(rows)}


def classic_net(cfg):
    """A clássica da config: vanilla.rule "hebb" (±1, o padrão) ou "cov" (covariância com limiar)."""
    return {"hebb": Hopfield, "cov": HopfieldCov}[cfg.get("vanilla", {}).get("rule", "hebb")]


def _noise_seed(args):
    """O teste de ruído da clássica (Net) numa rede (semente s) com as forças c0: uma linha por (σ, sorteio)."""
    xi, s, c0, N, thr, Net = args
    net, rows = Net(xi), []
    net.set_strength(c0)
    kind = dict(noise=N.get("noise", "gauss"), lam=N.get("lam", 1.0))
    for sigma in N["sigmas"]:
        for trial in range(N["trials"]):
            st = seed_of("ruido_classica", s, sigma, trial)
            states = net.noise_rest(N["sweeps"], sigma, st, **kind)
            m = np.array([[overlap(state, x) for state in states] for x in xi])
            ev = pattern_events(m, thr, N["min_sweeps"])
            rows.append(dict(seed=s, sigma=sigma, trial=trial, convergiu=bool(ev), mem=ev[0][0] if ev else -1,
                             m_max=float(m.max()), seed_noise=st))
    return rows


NIVEIS = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]    # a grade relativa de ruído, a mesma nas três redes


def escala_classica(Net, xi):
    """A escala do ruído de uma clássica: o |campo| mediano dos neurônios com tudo apagado (c = 1), quanto o ruído
    precisa empurrar para um neurônio virar. Ruído relativo r = σ / escala."""
    net, s = Net(xi), -np.ones(xi.shape[1])
    return float(np.median(np.abs([net.field(i, s) for i in range(len(s))])))


def escala_lif(cfg):
    """A escala do ruído da LIF: a distância do repouso ao limiar (mV); e quantos mV de média a entrada Poisson dá por
    Hz (C·J·τ). Ruído relativo r = σ / distância (gaussiano) ou C·J·τ·ν / distância (Poisson)."""
    L, E = cfg["lif"], cfg["ext"]
    return float(L["threshold"] - L["mu"]), float(E["C"] * E["J"] * L["tau"] / 1000)


def _forcas(p, n, c=None):
    """As forças de uma rede no teste de H1: as iniciais (c⁰) do esquecimento ou, com `c`, todas iguais a c."""
    return np.full(n, float(c)) if c is not None else p.sort_values("mem").c0.to_numpy()


def classic_noise(cfg):
    """H1 na clássica: as redes e forças iniciais (c⁰) do esquecimento (noise_test.from, ou os ciclos da própria config;
    com noise_test.c, todas as forças = c),
    sem pista, só com ruído sináptico: por rede, σ e sorteio, a clássica parte do repouso (tudo em −1) por `sweeps`
    varreduras (Hopfield.noise_rest) e converge se alguma memória tem m ≥ thr, a maior, por ≥ min_sweeps varreduras."""
    N = dict(cfg["noise_test"])
    src = cycle_params(load_config(resolve(f"configs/{N['from']}.json")) if "from" in N else cfg)
    data = Data(**src["data"])
    scale = escala_classica(classic_net(cfg), data.xi)
    if "niveis" in N:                                                   # a grade relativa: σ = r × escala
        N["sigmas"] = [r * scale for r in N["niveis"]]
    jobs = [(_noise_seed, ((data.xi, s, _forcas(p, len(data.xi), N.get("c")), N, src["metrics"]["thr"], classic_net(cfg)),))
            for s, p in c0_plan(src, data.digits).groupby("seed", sort=False)]
    df = pd.DataFrame(sum(pmap(jobs, N.get("workers", 1)), []))
    return {"ruido": df.assign(rel=(df.sigma / scale).round(4), c=N.get("c", np.nan))}


def _lif_noise_seed(args):
    """Os repousos da LIF numa rede (semente s, forças c0) com cada tipo de ruído e nível: uma linha por repouso."""
    xi, s, c0, L, cfg = args
    b, cells, N = rest_batch(xi, c0, cfg, s), [np.flatnonzero(x > 0) for x in xi], xi.shape[1]
    rows = []
    E, ns0 = cfg["ext"], dict(b.ns)
    for kind, values in (("gauss", L.get("gauss", [])), ("poisson", L.get("poisson", [])),
                         ("difusao", L.get("difusao", []))):
        for v in values:
            st = seed_of("ruido_lif", s, kind, v)
            if kind == "difusao":       # gaussiano com a média e a variância da Poisson a ν = v: μ + CJτν, σ = J√(Cντ)
                tau_s = cfg["lif"]["tau"] / 1000
                b.ns = {**ns0, "mu": ns0["mu"] + E["C"] * E["J"] * tau_s * v * mV}
                kw = dict(sigma=E["J"] * np.sqrt(E["C"] * v * tau_s), rate=0)
            else:
                kw = dict(sigma=v, rate=0) if kind == "gauss" else dict(sigma=0, rate=v)
            k, n, t = b.rest(L["rest_s"], st, **kw)
            b.ns = dict(ns0)
            for rep in range(b.K):
                ev = reactivations(n[k == rep], t[k == rep], cells, L["rest_s"], n=N,
                                   **{key: cfg["metrics"][key] for key in EVENT_KW})
                rows.append(dict(seed=s, ruido=kind, nivel=v, rep=rep, n_ev=int(ev.sum()), memorias=int((ev > 0).sum()),
                                 convergiu=bool(ev.sum()), taxa=(k == rep).sum() / (N * L["rest_s"]), seed_noise=st))
    return rows


def lif_noise(cfg):
    """H1 na LIF com cada tipo de ruído: as redes e forças iniciais (c⁰) do esquecimento lif_noise.from (com
    lif_noise.c, todas as forças = c), sem pista, em
    repousos de rest_s s com só ruído gaussiano (σ em mV, ν_ext = 0; lif_noise.gauss) ou só a entrada Poisson (ν_ext em
    Hz, σ = 0; lif_noise.poisson). Converge se o repouso tem ≥ 1 evento de reativação (como no h1)."""
    L = dict(cfg["lif_noise"])
    src = cycle_params(load_config(resolve(f"configs/{L['from']}.json")))
    src["cycles"]["rests"] = L["rests"]
    data = Data(**src["data"])
    gap, per_hz = escala_lif(src)
    if "niveis" in L:                                                   # a grade relativa: σ = r·gap, ν = r·gap/(C·J·τ)
        ruidos = L.get("ruidos", ["gauss", "poisson"])
        L["gauss"] = [r * gap for r in L["niveis"]] if "gauss" in ruidos else []
        L["poisson"] = [round(r * gap / per_hz, 6) for r in L["niveis"]] if "poisson" in ruidos else []
        L["difusao"] = [round(r * gap / per_hz, 6) for r in L["niveis"]] if "difusao" in ruidos else []
    jobs = [(_lif_noise_seed, ((data.xi, s, _forcas(p, len(data.xi), L.get("c")), L, src),))
            for s, p in c0_plan(src, data.digits).groupby("seed", sort=False)]
    df = pd.DataFrame(sum(pmap(jobs, L.get("workers", 1)), []))
    rel = np.where(df.ruido == "gauss", df.nivel / gap, df.nivel * per_hz / gap)
    return {"ruido": df.assign(rel=np.round(rel, 4), c=L.get("c", np.nan))}


def report_lif_noise(tables):
    df = tables["ruido"]
    return "LIF, fração dos repousos com evento por ruído e nível:\n" + \
        df.groupby(["ruido", "nivel"]).convergiu.mean().round(3).to_string()


def report_noise(tables):
    """A fração dos sorteios em que a clássica convergiu para uma memória, por σ."""
    df = tables["ruido"]
    return "clássica com ruído, fração que converge por σ: " + str(df.groupby("sigma").convergiu.mean().round(3).to_dict())


def classic_cycles(cfg):
    """Só a clássica (vanilla.rule) nas redes, forças e pistas do esquecimento classic_test.from, sem rodar a LIF."""
    src = load_config(resolve(f"configs/{cfg['classic_test']['from']}.json"))
    src["vanilla"] = {**src.get("vanilla", {}), **cfg.get("vanilla", {})}
    return {"classica": run_classic(src)["test"]}


def report_classic_cycles(tables):
    return "m médio da clássica por ciclo: " + str(tables["classica"].groupby("cycle").m.mean().round(3).to_dict())


def forgetting(cfg):
    """O experimento de ciclos: a LIF (rest, test) e a clássica (classica)."""
    return {**run_cycles(cfg), "classica": run_classic(cfg)["test"]}


def report_cycles(tables):
    """m médio por ciclo (LIF e clássica), R médio e fração de (rede, memória) com evento."""
    rest, test, cl = tables["rest"], tables["test"], tables["classica"]
    t = pd.DataFrame({"m LIF": test.groupby("cycle").m.mean(), "m clássica": cl.groupby("cycle").m.mean(),
                      "R (1/s)": rest.groupby("cycle").R.mean(), "com evento": rest.groupby("cycle").n_ev.apply(lambda x: (x > 0).mean())})
    return t.round(3).to_string()


PROTOCOLS = {"calibrate_noise": (calibrate_noise, report_calibration), "cycles": (forgetting, report_cycles),
             "classic_noise": (classic_noise, report_noise), "classic_cycles": (classic_cycles, report_classic_cycles),
             "lif_noise": (lif_noise, report_lif_noise)}


def main():
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="arquivo JSON do experimento")
    parser.add_argument("--recompute", action="store_true", help="roda de novo mesmo com resultado salvo")
    args = parser.parse_args()
    cfg = load_config(args.config)
    fn, report = PROTOCOLS[cfg["protocol"]]
    cfg = cycle_params(cfg) if "cycles" in cfg else cfg                 # ν e c₅₀ da calibração entram na config salva
    t0 = time.time()
    tables = run_or_load(cfg["name"], cfg, fn, args.recompute)
    text = f"{cfg['name']} ({cfg['protocol']}), {time.time() - t0:.0f} s\n{report(tables)}\n"
    print(text)
    with open(resolve(cfg["output"]["results_dir"]) / cfg["name"] / "log.txt", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M ") + text)


if __name__ == "__main__":
    main()
