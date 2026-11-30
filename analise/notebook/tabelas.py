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


H1_C1 = {"clássica ±1": "h1_classica_c1", "clássica com covariância": "h1_classica_cov_c1"}   # H1 no modelo (c = 1)


def sigma_favoravel(net="clássica com covariância", c1=False):
    """O σ do ruído gaussiano mais favorável a uma clássica no teste de H1 (o de maior fração média que converge, na
    grade relativa comum); c1: no teste com todas as forças = 1 (H1 no modelo calibrado)."""
    df = pd.read_csv(RESULTS / (H1_C1 if c1 else H1_CLASSICAS)[net] / "tables" / "ruido.csv")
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


def tabela_ruido_cov(c1=True):
    """Por que o ruído não faz a clássica com covariância alternar: por σ, a fração dos testes que chega a uma memória,
    o m médio e qual memória (1, 5, 7); e, só com ruído no σ favorável, quantas memórias distintas cada teste visita.
    c1: forças todas = 1 (H1 no artigo); senão, as forças c⁰ das redes do esquecimento."""
    df = pd.read_csv(RESULTS / (H1_C1 if c1 else H1_CLASSICAS)["clássica com covariância"] / "tables" / "ruido.csv")
    g = df.groupby("sigma")
    t = pd.DataFrame({"chega a uma memória": g.convergiu.mean(), "m": g.m_max.mean()})
    for k, d in enumerate((1, 5, 7)):
        t[f"vai ao {d}"] = g.mem.apply(lambda x, k=k: (x == k).mean())
    t = t.round(2)
    t.index = [f"{v:.4f}".replace(".", ",") + (" ← favorável" if np.isclose(v, sigma_favoravel(c1=c1)) else "") for v in t.index]
    t.index.name = "σ"
    alt = cached_frame(CACHE / ("alternancia_cov_c1.csv" if c1 else "alternancia_cov.csv"),
                       (lambda: _alternancia_cov_por_rede(c=1.0)) if c1 else _alternancia_cov_por_rede).memorias
    visitas = {f"{k} memória(s)": int((alt == k).sum()) for k in sorted(alt.unique())}
    return t, dict(testes=len(alt), **visitas)


def _alternancia_cov_por_rede(sigma=None, sweeps=120, trials=5, c=None):
    """A clássica com covariância só com ruído, nas 12 redes (forças c⁰, ou todas = c), no σ mais favorável a ela:
    memórias distintas em cada teste com evento."""
    sigma = sigma_favoravel(c1=c is not None) if sigma is None else sigma
    cfg = cycle_params(load_config(resolve("configs/esquecimento.json")))
    data, rows = Data(**cfg["data"]), []
    for s, p in c0_plan(cfg, data.digits).groupby("seed"):
        net = HopfieldCov(data.xi)
        net.set_strength(np.full(len(data.xi), c) if c is not None else p.sort_values("mem").c0.to_numpy())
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


def _clopper(k, n):
    """IC exato de 95% (Clopper–Pearson) de k sucessos em n."""
    from scipy.stats import beta
    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0), (beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def tabela_h1(nu=6):
    """H1 no modelo calibrado (c = 1, sem o esquecimento): repousos de 3 s só com ruído (h1_lif_c1) com ≥ 1 evento
    (IC exato), por entrada (Poisson a 4/6/8 Hz e gaussiana de mesma média e variância a 6 Hz), memórias distintas
    nos repousos com evento, e as clássicas (c = 1) no σ mais favorável a cada uma."""
    d = pd.read_csv(RESULTS / "h1_lif_c1" / "tables" / "ruido.csv")
    rows = []
    for (kind, v), g in d.groupby(["ruido", "nivel"]):
        k, n = int(g.convergiu.sum()), len(g)
        lo, hi = _clopper(k, n)
        nome = f"LIF, Poisson {v:g} Hz" if kind == "poisson" else f"LIF, gaussiano (média e variância da Poisson a {v:g} Hz)"
        rows.append((nome, f"{k} de {n}", f"[{num(lo)}; {num(hi)}]", num(g[g.convergiu].memorias.mean()) if k else "—"))
    for name, exp in H1_C1.items():
        c = pd.read_csv(RESULTS / exp / "tables" / "ruido.csv")
        best = c.groupby("sigma").convergiu.mean()
        g = c[c.sigma == best.idxmax()]
        k, n = int(g.convergiu.sum()), len(g)
        lo, hi = _clopper(k, n)
        memorias = "—"
        if name == "clássica com covariância":
            memorias = num(cached_frame(CACHE / "alternancia_cov_c1.csv",
                                        lambda: _alternancia_cov_por_rede(c=1.0)).memorias.mean())
        rows.append((f"{name} (σ/|h| = {num(g.rel.iloc[0])})", f"{k} de {n}", f"[{num(lo)}; {num(hi)}]", memorias))
    return pd.DataFrame(rows, columns=["teste (c = 1, sem pista)", "com evento", "IC 95% (exato)",
                                       "memórias por repouso com evento"]).set_index("teste (c = 1, sem pista)")


def tabela_sintese():
    """A Tab. 2 do artigo (só S): H1 contra as duas clássicas (120 varreduras), a alternância, H2 no geral e na mesma
    força, as referências e H3 (diferenças de AUC)."""
    rest, test, T = _tables()
    fate = fates(test)
    yes = lambda lo, null, a="apoiada", b="não apoiada": a if lo > null else b
    ci = lambda v: f"[{num(v['lo'])}; {num(v['hi'])}]"
    rows = []
    d = pd.read_csv(RESULTS / "h1_lif_c1" / "tables" / "ruido.csv").query("ruido == 'poisson' and nivel == 6")
    k, n = int(d.convergiu.sum()), len(d)                       # H1 no modelo calibrado (c = 1, 6 Hz); IC exato
    lo, hi = _clopper(k, n)
    rows.append(("H1: repousos da LIF com reativação (c = 1)", f"{k} de {n}", f"[{num(lo)}; {num(hi)}]",
                 "observada" if lo > 0 else "não observada"))
    conv = [pd.read_csv(RESULTS / e / "tables" / "ruido.csv").groupby("sigma").convergiu.mean().max() for e in H1_C1.values()]
    rows.append(("Referência: convergem, clássica ±1 / covariância (c = 1)", " / ".join(num(v) for v in conv), "—", "—"))
    lif = d[d.convergiu].groupby("seed").memorias.mean()
    cov = cached_frame(CACHE / "alternancia_cov_c1.csv", lambda: _alternancia_cov_por_rede(c=1.0)).groupby("seed").memorias.mean()
    alt = pd.DataFrame({"lif": lif, "cov": cov}).assign(diff=lambda x: x.lif - x["cov"], g=0).reset_index()
    alt = {key: seed_boot(alt, "g", key).iloc[0].to_dict() for key in ("lif", "cov", "diff")}
    rows.append((f"Alternância: memórias por repouso, LIF − covariância ({num(alt['lif']['mean'])} − {num(alt['cov']['mean'])})",
                 num(alt["diff"]["mean"]), ci(alt["diff"]), yes(alt["diff"]["lo"], 0, "exploratória", "não observada")))
    a = h2(rest, fate).loc[["S", "R"]]
    rows.append(("H2: AUC(S) / AUC(R)", " / ".join(num(v) for v in a.auc),
                 " / ".join(f"[{num(lo)}; {num(hi)}]" for lo, hi in zip(a.lo, a.hi)), yes(a.lo.min(), 0.5)))
    st = h2_strat(rest, fate).loc[["S", "R"]]                                  # só f = 1 tem os dois destinos (9 × 3)
    rows.append(("H2, mesmo c⁰: AUC(S) / AUC(R)", " / ".join(num(v) for v in st.auc),
                 " / ".join(f"[{num(lo)}; {num(hi)}]" for lo, hi in zip(st.lo, st.hi)),
                 " / ".join("indicativa" if lo > 0.5 else "não" for lo in st.lo)))      # por medida, como no artigo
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


GAMMAS = {g: "esquecimento" if g == 0.90 else f"esquecimento_g{round(100 * g):03d}"
          for g in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)}      # γ → experimento (0,90 é o do artigo)
FATORES = (0.7, 1.0, 1.3)


def _gamma_tables(gammas=None):
    """(γ, rest, test) de cada experimento de GAMMAS já rodado, em ordem de γ."""
    T = lambda name, table: pd.read_csv(RESULTS / name / "tables" / f"{table}.csv")
    return [(g, T(n, "rest"), T(n, "test")) for g, n in sorted((gammas or GAMMAS).items())
            if (RESULTS / n / "tables" / "test.csv").exists()]


def _fator(df):
    """A coluna f (0,7 / 1 / 1,3) pela ordem de c⁰ (três níveis por experimento)."""
    levels = np.sort(df.c0.unique())
    return df.c0.map(dict(zip(levels, FATORES)))


def tabela_gamma(gammas=None):
    """Por que γ = 0,90: uma linha por γ (mesmo desenho, c₈ = c₅₀·f em todos). c⁰ da fraca e da forte; memórias que nem
    no ciclo 0 são lembradas (excluídas); lembradas no ciclo 8 por f; ciclo em que o m da fraca cai abaixo de 0,5;
    repousos com evento no ciclo 0; alternância nos ciclos 0–2 (memórias por repouso com evento, fração com ≥ 2);
    AUC de R e S para lembrada × esquecida (H2)."""
    rows = []
    for g, rest, test in _gamma_tables(gammas):
        test, rest = test.assign(f=_fator(test)), rest.assign(f=_fator(rest))
        fa = fates(test).assign(f=lambda d: _fator(d))
        mf = test[test.f == FATORES[0]].groupby("cycle").m.mean()
        below = mf.index[mf < 0.5]
        alt = alternancia(rest)
        total = test.groupby(["seed", "mem"]).f.first().value_counts()          # memórias por f (com as excluídas)
        auc_ = h2(rest, fa)["auc"] if fa.lembrada.nunique() == 2 else pd.Series(dtype=float)
        rows.append({"γ": g, "queda em 8 ciclos": round(g ** 8, 2),
                     "c⁰ fraca": round(test.c0.min(), 2), "c⁰ forte": round(test.c0.max(), 2),
                     "excluídas": fa.attrs["excluidas"],
                     "lembradas (0,7 · 1 · 1,3)": " · ".join(f"{int(fa[fa.f == f].lembrada.sum())}/{total[f]}" for f in FATORES),
                     "fraca esquece no ciclo": int(below[0]) if len(below) else None,
                     "com evento (ciclo 0)": round(float((rest[rest.cycle == 0].n_ev > 0).mean()), 2),
                     "memórias/repouso": alt["memorias"], "≥ 2 memórias": alt["duas_ou_mais"],
                     "AUC R": round(float(auc_.get("R", np.nan)), 2), "AUC S": round(float(auc_.get("S", np.nan)), 2)})
    return pd.DataFrame(rows).set_index("γ")


def fig_gamma(gammas=None):
    """Um painel por γ: m no teste com pista (cheio) e a fração dos repousos com evento da memória (tracejado), por
    ciclo e f, média das redes. A linha de 0,5 é o critério de lembrada."""
    from ..graficos.resultados import LEVELS
    data = _gamma_tables(gammas)
    fig, axes = plt.subplots(1, len(data), figsize=(3.0 * len(data), 3.4), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (g, rest, test) in zip(axes, data):
        test, rest = test.assign(f=_fator(test)), rest.assign(f=_fator(rest), ev=lambda d: d.n_ev > 0)
        for j, f in enumerate(FATORES):
            m, ev = test[test.f == f].groupby("cycle").m.mean(), rest[rest.f == f].groupby("cycle").ev.mean()
            ax.plot(m.index, m.values, "-o", ms=3, color=LEVELS[j])
            ax.plot(ev.index, ev.values, "--", color=LEVELS[j])
        ax.axhline(0.5, color="gray", lw=0.8, ls=":")
        c0 = np.sort(test.c0.unique())
        ax.set(title=f"γ = {num(g)}\nc⁰ = {num(round(c0[0], 2))} … {num(round(c0[-1], 2))}", xlabel="ciclo",
               ylim=(-0.05, 1.05))
    axes[0].set_ylabel("m (cheio) · repousos com evento (tracejado)")
    for j, f in enumerate(FATORES):
        axes[-1].plot([], [], "-", color=LEVELS[j], label=f"f = {num(f)}")
    axes[-1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    return fig


TIPOS_RUIDO = {"poisson": "Poisson (atual)", "difusao": "gaussiano com a média e a variância da Poisson",
               "gauss": "gaussiano de média 0"}


def _tipos_ruido():
    """Os repousos de `ruido_tipos_lif_justo` com a média da entrada (mV), a flutuação livre da membrana σ_V (mV) e
    z = (8 mV − média) / σ_V, a distância ao limiar em desvios. Poisson e difusão (nível = ν em Hz): média C·J·τ·ν
    = ν mV e σ_V = J·√(Cντ/2) = 0,5·√ν mV; gaussiano (nível = σ em mV): média 0 e σ_V = σ/√2."""
    df = pd.read_csv(RESULTS / "ruido_tipos_lif_justo" / "tables" / "ruido.csv")
    pois = df.ruido != "gauss"
    df["media"] = np.where(pois, df.nivel, 0.0)
    df["sigma_v"] = np.where(pois, 0.5 * np.sqrt(df.nivel), df.nivel / np.sqrt(2))
    with np.errstate(divide="ignore"):
        df["z"] = (8.0 - df.media) / df.sigma_v
    df["eventos_s"] = df.n_ev / 3.0
    df["duas"] = df.memorias >= 2
    return df


def tabela_tipos_ruido():
    """Poisson × gaussiano pareado (mesma média e variância) × gaussiano de média 0, em pontos escolhidos: média e IC
    de 95% por bootstrap das 12 redes da fração dos repousos com evento, memórias distintas por repouso, fração com
    ≥ 2 memórias e eventos/s."""
    df = _tipos_ruido()
    pontos = [("poisson", 4), ("difusao", 4), ("poisson", 6), ("difusao", 6), ("gauss", 4), ("gauss", 6), ("gauss", 8)]
    rows = []
    for kind, v in pontos:
        d = df[(df.ruido == kind) & np.isclose(df.nivel, v)].assign(g=0)
        row = {"ruído": TIPOS_RUIDO[kind], "nível": f"{num(v)} {'mV' if kind == 'gauss' else 'Hz'}",
               "média (mV)": round(float(d.media.iloc[0]), 1), "σ_V (mV)": round(float(d.sigma_v.iloc[0]), 2),
               "z": round(float(d.z.iloc[0]), 2)}
        for col, name in (("convergiu", "com evento"), ("memorias", "memórias/repouso"), ("duas", "≥ 2 memórias"),
                          ("eventos_s", "eventos/s")):
            b = seed_boot(d.assign(**{col: d[col].astype(float)}), "g", col).iloc[0]
            row[name] = f"{num(round(b['mean'], 2))} [{num(round(b.lo, 2))}; {num(round(b.hi, 2))}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index(["ruído", "nível"])


def fig_tipos_ruido():
    """A LIF só com ruído, por tipo, contra z (distância ao limiar em desvios; à esquerda, mais ruído): fração dos
    repousos com evento e memórias distintas por repouso (média das 12 redes × 4 repousos). ○ = 6 Hz, o ν da rede."""
    df = _tipos_ruido()
    df = df[np.isfinite(df.z)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for c, (kind, label) in enumerate(TIPOS_RUIDO.items()):
        g = df[df.ruido == kind].groupby("z")[["convergiu", "memorias"]].mean()
        style = dict(color=COLORS[c], ms=4, label=label, ls="--" if kind == "difusao" else "-")
        for ax, col in zip(axes, ("convergiu", "memorias")):
            ax.plot(g.index, g[col], "o", **style)
            if kind == "poisson":
                z6 = float(df[(df.ruido == "poisson") & np.isclose(df.nivel, 6)].z.iloc[0])
                ax.plot(z6, g.loc[z6, col], "o", ms=13, mfc="none", mec=COLORS[c], mew=2)
    for ax, lab in zip(axes, ("fração dos repousos com evento", "memórias distintas por repouso")):
        ax.axvline(0, color="gray", lw=0.8, ls=":")
        ax.set(xlabel="z = (8 mV − média) ÷ σ_V  (← mais ruído)", ylabel=lab, xlim=(-7, 17))
    axes[0].text(-3.5, 0.5, "média acima\ndo limiar", ha="center", fontsize=8, color="gray")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("LIF só com ruído: o tipo de ruído (○ = 6 Hz, o da rede)", fontsize=10)
    fig.tight_layout()
    return fig


def fig_h1_c1():
    """H1 no modelo calibrado, em duas barras por teste: (a) a fração dos testes só com ruído com ≥ 1 evento (IC exato)
    e (b) quantas memórias distintas aparecem nos testes com evento. LIF com c = 1 a 6 Hz, com a sua entrada Poisson e
    com ruído gaussiano de mesma média e variância; clássicas (c = 1) no σ mais favorável a cada uma."""
    d = pd.read_csv(RESULTS / "h1_lif_c1" / "tables" / "ruido.csv")
    grupos = [("LIF\nPoisson", d.query("ruido == 'poisson' and nivel == 6"), "#41ab5d"),
              ("LIF\ngaussiano", d.query("ruido == 'difusao' and nivel == 6"), "#a1d99b")]
    for name, exp in H1_C1.items():
        c = pd.read_csv(RESULTS / exp / "tables" / "ruido.csv")
        nome = "covariância" if "covariância" in name else "±1"
        grupos.append((nome, c[c.sigma == c.groupby("sigma").convergiu.mean().idxmax()],
                       DARK if nome == "covariância" else GRAY))
    cov_mem = cached_frame(CACHE / "alternancia_cov_c1.csv", lambda: _alternancia_cov_por_rede(c=1.0)).memorias
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    for x, (nome, g, cor) in enumerate(grupos):
        k, n = int(g.convergiu.sum()), len(g)
        lo, hi = _clopper(k, n)
        p = k / n
        a.bar(x, p, color=cor, yerr=[[p - lo], [hi - p]], capsize=3)
        a.text(x, hi + 0.03, f"{k}/{n}", ha="center", fontsize=7)
        mem = g[g.convergiu].memorias if "memorias" in g else (cov_mem if nome == "covariância" else pd.Series(dtype=float))
        if len(mem):
            b.bar(x, mem.mean(), color=cor)
            b.text(x, mem.mean() + 0.06, num(mem.mean()), ha="center", fontsize=7)
        else:
            b.text(x, 0.08, "sem\nevento", ha="center", fontsize=7, color=DARK)
    nomes = [n_.replace("covariância", "cova-\nriância") for n_, _, _ in grupos]
    for ax in (a, b):
        ax.axvline(1.5, color="0.6", lw=0.8, ls=":")
        ax.set_xticks(range(len(nomes)), nomes, fontsize=7)
    a.set(ylim=(0, 1.15), ylabel="fração dos testes", title="(a) reativa alguma memória?")
    b.set(ylim=(0, 3.4), yticks=[0, 1, 2, 3], ylabel="memórias por teste com evento", title="(b) passa por quantas?")
    fig.tight_layout()
    return fig
