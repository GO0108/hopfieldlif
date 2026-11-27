"""Tabelas e figuras de H1–H3 a partir de results/: m da clássica, H1, alternância, síntese (Tab. 2)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import Data
from evaluator import event_times, overlap, overlap_bins, pattern_events
from model import Hopfield, HopfieldCov
from run import c0_plan, cycle_params
from utils import load_config, resolve, seed_boot, seed_of

from ..graficos.base import COLORS
from ..hipoteses import fates, h1, h2, h2_strat, h3, h3_logit
from .comum import CACHE, cached_frame, DARK, GRAY, num, RESULTS


def tabela_m(lab):
    """O m do artigo (sem os presos) e a fração de recuperações exatas, por memória."""
    return lab.table()[["overlap esparso", "exatas (fração)"]].rename(
        columns={"overlap esparso": "m", "exatas (fração)": "exatas"}).round(2)


def _tables():
    T = lambda name, table: pd.read_csv(RESULTS / name / "tables" / f"{table}.csv")
    return T("esquecimento", "rest"), T("esquecimento", "test"), T


H1_TESTS = {"clássica ±1, 30 varreduras": "reativacao_classica", "clássica ±1, 120 varreduras": "reativacao_classica_120",
            "clássica com covariância": "reativacao_classica_cov"}


def fig_h1():
    """H1 em barras: a fração dos testes só com ruído que convergem para uma memória, LIF × cada clássica, com IC 95%
    a partir de analyze.h1)."""
    rest, _, T = _tables()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(H1_TESTS))
    for j, label in enumerate(H1_TESTS):
        o = h1(rest, T(H1_TESTS[label], "ruido"))
        for dx, key, color, name in ((-0.2, "lif", COLORS[1], "LIF"), (0.2, "classica", GRAY, "clássica")):
            v = o[key]
            ax.bar(j + dx, v["mean"], 0.4, color=color, edgecolor="k", lw=0.5, label=name if j == 0 else None)
            ax.errorbar(j + dx, v["mean"], [[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], c="k", capsize=3)
        d = o["diff"]
        ax.text(j, 1.04, f"LIF − clássica = {num(d['mean'])} [{num(d['lo'])}; {num(d['hi'])}]", ha="center", fontsize=8)
    ax.set_xticks(x, list(H1_TESTS), fontsize=9)
    ax.set(ylim=(0, 1.12), ylabel="fração que converge")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def repouso_por_ciclo(rest, cycles=(0, 8), cols=("S", "r", "R")):
    """A pergunta central: as medidas `cols` (S, r e R; χ no apêndice) médias de cada memória no repouso, por força
    inicial c⁰, nos ciclos `cycles`."""
    t = rest[rest.cycle.isin(cycles)].groupby(["c0", "cycle"])[list(cols)].mean().round(2)
    t.index = t.index.set_levels([[num(c) for c in t.index.levels[0]], t.index.levels[1]])
    return t.rename(columns={"chi": "χ", "r": "r (disparos/s)", "R": "R (eventos/s)"}).rename_axis(["c⁰", "ciclo"])


def alternancia(rest, early=(0, 1, 2)):
    """Nos repousos da LIF com algum evento (ciclos `early`): eventos e memórias distintas por repouso, e a fração que
    passa por duas memórias ou mais."""
    g = rest[rest.cycle.isin(early)].groupby(["seed", "cycle", "rep"])
    per = pd.DataFrame({"eventos": g.n_ev.sum(), "memorias": g.n_ev.apply(lambda x: (x > 0).sum())})
    per = per[per.eventos > 0]
    return dict(repousos_com_evento=len(per), eventos=round(float(per.eventos.mean()), 2),
                memorias=round(float(per.memorias.mean()), 2), duas_ou_mais=round(float((per.memorias >= 2).mean()), 2))


H1_CLASSICAS = {"clássica ±1": "reativacao_classica_120", "clássica com covariância": "reativacao_classica_cov"}


def sigma_favoravel(net="clássica com covariância"):
    """O σ do ruído gaussiano mais favorável a uma clássica no teste de H1 (o de maior fração média que converge, na
    grade relativa comum)."""
    df = pd.read_csv(RESULTS / H1_CLASSICAS[net] / "tables" / "ruido.csv")
    return float(df.groupby("sigma").convergiu.mean().idxmax())


def alternancia_cov(sigma=None, sweeps=120, n_seeds=6, trials=5):
    """O mesmo para a clássica com covariância só com ruído (forças c⁰ das primeiras redes): eventos e memórias
    distintas por teste."""
    sigma = sigma_favoravel() if sigma is None else sigma
    cfg = cycle_params(load_config(resolve("configs/esquecimento.json")))
    data = Data(**cfg["data"])
    ev = []
    for s, p in list(c0_plan(cfg, data.digits).groupby("seed"))[:n_seeds]:
        net = HopfieldCov(data.xi)
        net.set_strength(p.sort_values("mem").c0.to_numpy())
        for trial in range(trials):
            states = net.noise_rest(sweeps, sigma, seed_of("alternancia", s, trial))
            e = pattern_events(np.array([[overlap(x_, x) for x_ in states] for x in data.xi]), 0.5, 3)
            ev.append((len(e), len({k for k, _, _ in e})))
    ev = np.array(ev)
    return dict(eventos=round(float(ev[:, 0].mean()), 2), memorias=round(float(ev[:, 1].mean()), 2))


def fig_varredura_ruido():
    """A varredura de ruído de H1 na grade relativa comum (r = ruído ÷ escala da rede), cada rede com o seu ruído: a
    LIF com a sua entrada Poisson (r = C·J·τ·ν ÷ 8 mV), as clássicas com gaussiano no campo (r = σ ÷ |h| mediano com
    tudo apagado). A fração dos testes que chega a uma memória em cada nível; ○ = o nível usado (na LIF, o ν da
    calibração; nas clássicas, o σ mais favorável)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    lif = pd.read_csv(RESULTS / "ruido_tipos_lif" / "tables" / "ruido.csv").query("ruido == 'poisson'")
    y = lif.groupby("rel").convergiu.mean()
    ax.plot(y.index, y.values, "o-", color=COLORS[0], ms=4, label="LIF (entrada Poisson, ν)")
    ax.plot(0.75, y.loc[0.75], "o", ms=13, mfc="none", mec=COLORS[0], mew=2)
    for c, (net, name) in enumerate(H1_CLASSICAS.items(), start=1):
        df = pd.read_csv(RESULTS / name / "tables" / "ruido.csv")
        y = df.groupby("rel").convergiu.mean()
        ax.plot(y.index, y.values, "o-", color=COLORS[c], ms=4, label=f"{net} (gaussiano, σ)")
        r = df.loc[df.sigma == sigma_favoravel(net), "rel"].iloc[0]
        ax.plot(r, y.loc[r], "o", ms=13, mfc="none", mec=COLORS[c], mew=2)
    ax.axvspan(1, 3.2, color="gray", alpha=0.12, lw=0)
    ax.text(1.7, 0.5, "LIF: média da entrada\nacima do limiar", ha="center", fontsize=8, color="gray")
    ax.set(xlabel="r: clássicas, σ ÷ |h|; LIF, média da entrada (CJτν) ÷ 8 mV", ylabel="fração que chega a uma memória",
           xscale="symlog",
           ylim=(-0.03, 1.08), xticks=[0, 0.1, 0.25, 0.5, 1, 2, 3], xticklabels=["0", "0,1", "0,25", "0,5", "1", "2", "3"],
           title="H1: a varredura (○ = o nível usado)")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    return fig


def _alternancia_cov_por_rede(sigma=None, sweeps=120, trials=5):
    """A clássica com covariância só com ruído, nas 12 redes (forças c⁰), no σ mais favorável a ela: memórias
    distintas em cada teste com evento."""
    sigma = sigma_favoravel() if sigma is None else sigma
    cfg = cycle_params(load_config(resolve("configs/esquecimento.json")))
    data, rows = Data(**cfg["data"]), []
    for s, p in c0_plan(cfg, data.digits).groupby("seed"):
        net = HopfieldCov(data.xi)
        net.set_strength(p.sort_values("mem").c0.to_numpy())
        for trial in range(trials):
            states = net.noise_rest(sweeps, sigma, seed_of("alternancia", s, trial))
            e = pattern_events(np.array([[overlap(x_, x) for x_ in states] for x in data.xi]), 0.5, 3)
            if e:
                rows.append(dict(seed=s, trial=trial, memorias=len({k for k, _, _ in e})))
    return pd.DataFrame(rows)


def alternancia_ic(rest, early=(0, 1, 2)):
    """Memórias distintas por repouso (teste) com evento, LIF × clássica com covariância, e a diferença: média e IC de
    95% por bootstrap das 12 redes."""
    g = rest[rest.cycle.isin(early)].groupby(["seed", "cycle", "rep"])
    per = pd.DataFrame({"eventos": g.n_ev.sum(), "memorias": g.n_ev.apply(lambda x: (x > 0).sum())})
    lif = per[per.eventos > 0].groupby("seed").memorias.mean()
    cov = cached_frame(CACHE / "alternancia_cov.csv", _alternancia_cov_por_rede).groupby("seed").memorias.mean()
    df = pd.DataFrame({"lif": lif, "cov": cov}).assign(diff=lambda d: d.lif - d["cov"], g=0).reset_index()
    return {k: seed_boot(df, "g", k).iloc[0].to_dict() for k in ("lif", "cov", "diff")}


def tabela_sintese():
    """A Tab. 2 do artigo (só S): H1 contra as duas clássicas (120 varreduras), a alternância, H2 no geral e na mesma
    força, as referências e H3 (diferenças de AUC)."""
    rest, test, T = _tables()
    fate = fates(test)
    yes = lambda lo, null, a="apoiada", b="não apoiada": a if lo > null else b
    ci = lambda v: f"[{num(v['lo'])}; {num(v['hi'])}]"
    rows = []
    o1 = {label: h1(rest, T(H1_TESTS[label], "ruido")) for label in ("clássica ±1, 120 varreduras", "clássica com covariância")}
    from scipy.stats import beta
    g = rest[rest.cycle.isin((0, 1, 2))].groupby(["seed", "cycle", "rep"]).n_ev.sum().gt(0)
    k, n = int(g.sum()), len(g)                                 # IC exato de Clopper–Pearson (o bootstrap colapsa em 36/36)
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    rows.append(("H1: repousos da LIF com reativação", f"{k} de {n}", f"[{num(lo)}; {num(hi)}]",
                 "observada" if lo > 0 else "não observada"))
    rows.append(("Referência: convergem, clássica ±1 / covariância",
                 " / ".join(num(o["classica"]["mean"]) for o in o1.values()), "—", "—"))
    alt = alternancia_ic(rest)
    rows.append((f"Alternância: memórias por repouso, LIF − covariância ({num(alt['lif']['mean'])} − {num(alt['cov']['mean'])})",
                 num(alt["diff"]["mean"]), ci(alt["diff"]), yes(alt["diff"]["lo"], 0, "exploratória", "não observada")))
    a = h2(rest, fate).loc[["S", "R"]]
    rows.append(("H2: AUC(S) / AUC(R)", " / ".join(num(v) for v in a.auc),
                 " / ".join(f"[{num(lo)}; {num(hi)}]" for lo, hi in zip(a.lo, a.hi)), yes(a.lo.min(), 0.5)))
    st = h2_strat(rest, fate).loc[["S", "R"]]                                  # só f = 1 tem os dois destinos (9 × 3)
    rows.append(("H2, mesmo c⁰: AUC(S) / AUC(R)", " / ".join(num(v) for v in st.auc),
                 " / ".join(f"[{num(lo)}; {num(hi)}]" for lo, hi in zip(st.lo, st.hi)),
                 "indicativa" if st.lo.min() > 0.5 else "não apoiada"))
    o3 = h3(rest, fate, sync=("S",))
    rows.append(("Referência: AUC(r) / AUC(c⁰)", f"{num(o3['auc'].auc['r'])} / {num(o3['auc'].auc['c⁰'])}", "—", "—"))
    d = o3["diff"].loc[["S − r", "S − c⁰"]]
    rows.append(("H3: AUC(S) − AUC(r) / − AUC(c⁰)", " / ".join(num(v) for v in d.est),
                 " / ".join(f"[{num(lo)}; {num(hi)}]" for lo, hi in zip(d.lo, d.hi)), yes(d.lo.max(), 0)))
    return pd.DataFrame(rows, columns=["teste", "efeito", "IC 95%", "veredicto"]).set_index("teste")


def tabela_chi(n_boot=2000):
    """O apêndice do artigo: H2 e H3 com a sincronia χ (que não depende da taxa) e a regressão logística."""
    rest, test, _ = _tables()
    fate = fates(test)
    yes = lambda lo, null: "apoiada" if lo > null else "não apoiada"
    rows = []
    v = h2(rest, fate).loc["χ"]
    rows.append(("H2: AUC(χ)", num(v.auc), f"[{num(v.lo)}; {num(v.hi)}]", yes(v.lo, 0.5)))
    v = h2_strat(rest, fate).loc["χ"]
    rows.append(("H2, mesmo c⁰: AUC(χ)", num(v.auc), f"[{num(v.lo)}; {num(v.hi)}]", "indicativa" if v.lo > 0.5 else "não apoiada"))
    d = h3(rest, fate, sync=("chi",))["diff"].loc[["χ − r", "χ − c⁰"]]
    rows.append(("H3: AUC(χ) − AUC(r) / − AUC(c⁰)", " / ".join(num(v) for v in d.est),
                 " / ".join(f"[{num(lo)}; {num(hi)}]" for lo, hi in zip(d.lo, d.hi)), yes(d.lo.max(), 0)))
    lg = {lam: h3_logit(rest, fate, preds=("c0", "r", "chi"), lam=lam, n_boot=n_boot).loc["χ"] for lam in (1.0, 0.1)}
    rows.append(("H3: coef. de χ (c⁰, r), λ = 1 / 0,1", f"{num(lg[1.0].coef)} / {num(lg[0.1].coef)}",
                 f"[{num(lg[1.0].lo)}; {num(lg[1.0].hi)}] / [{num(lg[0.1].lo)}; {num(lg[0.1].hi)}]",
                 "inconclusiva" if (lg[1.0].lo > 0) != (lg[0.1].lo > 0) else yes(lg[1.0].lo, 0)))
    return pd.DataFrame(rows, columns=["teste", "efeito", "IC 95%", "veredicto"]).set_index("teste")


VERSOES_TAGS = {"_l03": "14×14, ≥ 0,3", "_l04": "14×14, ≥ 0,4", "": "14×14, ≥ 0,5 (principal)", "_l06": "14×14, ≥ 0,6",
                "_l07": "14×14, ≥ 0,7", "_28": "28×28, > 0", "_28g": "28×28, gaussiano, com compartilhados"}


def versao_linha(tag):
    """Os resultados de uma versão das memórias (experimentos calibracao, esquecimento, reativacao_classica e
    ruido_ganho_fixo com o sufixo `tag`, configs em configs/versoes/): tamanho das memórias, ν, c₅₀, m do ciclo 0 ao 8, H1–H3 e a linha de base."""
    from run import pick_calibration
    T = lambda name, table: pd.read_csv(RESULTS / f"{name}{tag}" / "tables" / f"{table}.csv")
    rest, test = T("esquecimento", "rest"), T("esquecimento", "test")
    fate = fates(test)
    a, b, c = h1(rest, T("reativacao_classica", "ruido")), h2(rest, fate), h3(rest, fate)
    nu, c_50 = pick_calibration(T("calibracao", "grade"))
    try:
        pick_calibration(T("ruido_ganho_fixo", "grade"))
        baseline = "passa"
    except ValueError:
        baseline = "BLOCKED"
    m = test.groupby("cycle").m.mean()
    d = a["diff"]
    data = Data(**load_config(resolve(f"configs/{'versoes/' if tag else ''}esquecimento{tag}.json"))["data"])
    return {"versão": VERSOES_TAGS[tag], "memórias (px)": "/".join(map(str, data.patterns.sum(1).astype(int))),
            "ν (Hz)": nu, "c₅₀": round(c_50, 3), "m ciclo 0 → 8": f"{m.iloc[0]:.2f} → {m.iloc[-1]:.2f}",
            "H1 LIF": round(a["lif"]["mean"], 2), "H1 clássica": round(a["classica"]["mean"], 2),
            "H1 LIF − clássica": f"{d['mean']:+.2f} [{d['lo']:.2f}; {d['hi']:.2f}]",
            **{f"AUC {k}": round(v, 2) for k, v in b.auc.items()},
            "H3": ", ".join(k for k, v in c["diff"].iterrows() if v.lo > 0) or "não", "linha de base ±1": baseline}


def versoes():
    """A Tab. 3: uma linha por versão das memórias (results/dados/versoes.csv)."""
    return pd.DataFrame([versao_linha(t) for t in VERSOES_TAGS])


def _trio(trio, rule, reps=10, noise=0.1, n_cand=500, steps=5000):
    """Um trio de dígitos com a regra `rule` ("hebb" ±1 ou "cov"): quantas memórias são pontos fixos, e a fração das
    pistas com `noise` dos pixels trocados que terminam na própria memória (m ≥ 0,5 e a maior) ou em tudo apagado."""
    from copy import copy
    from evaluator import Evaluator
    data = copy(Data())
    data.digits = tuple(trio)
    data.idx = data.pick_least_overlapping(n_cand=n_cand, steps=steps)
    data.imgs = data.X[data.idx]
    data.encode()
    net, xi = {"hebb": Hopfield, "cov": HopfieldCov}[rule](data.xi), data.xi
    fixed = sum(all((net.field(i, x) >= 0) == (x[i] > 0) for i in range(len(x))) for x in xi)
    lab = Evaluator(net, data, cue="noise", noise=noise, reps=reps)
    on, mem = lab.out > 0, xi > 0
    m = (on[:, None] & mem).sum(2) / mem.sum(1) - (on[:, None] & ~mem).sum(2) / (~mem).sum(1)
    own = (m.argmax(1) == lab.who) & (m[np.arange(len(m)), lab.who] >= 0.5)
    return {"trio": "".join(map(str, trio)), "regra": rule,
            "memórias (px)": "/".join(map(str, data.patterns.sum(1).astype(int))), "memórias fixas": int(fixed),
            "própria memória": own.mean(), "tudo apagado": (~on).all(1).mean()}


def trios(workers=8):
    """Os 120 trios de dígitos com Hebb ±1 e com a covariância (results/dados/trios.csv)."""
    from itertools import combinations
    from utils import pmap
    jobs = [(_trio, (t, r)) for r in ("hebb", "cov") for t in combinations(range(10), 3)]
    return pd.DataFrame(pmap(jobs, workers))
