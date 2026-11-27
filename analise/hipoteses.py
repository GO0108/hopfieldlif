"""H1–H3: destino de cada memória, bootstrap por semente e AUC."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from utils import seed_boot


EARLY = (0, 1, 2)                                                       # ciclos iniciais do repouso (H2, H3)


def fates(test, thr=0.5):
    """O destino de cada (semente, memória): c⁰, m0 (média dos testes do ciclo 0), m_final (do último ciclo) e lembrada
    (m_final ≥ thr). As memórias com m0 < thr (não lembradas nem no começo) saem; a contagem fica em .attrs["excluidas"]."""
    key, last = ["seed", "mem"], test.cycle.max()
    g = test.groupby(key)
    df = pd.DataFrame({"digit": g.digit.first(), "c0": g.c0.first(),
                       "m0": test[test.cycle == 0].groupby(key).m.mean(),
                       "m_final": test[test.cycle == last].groupby(key).m.mean()}).reset_index()
    df["lembrada"] = df.m_final >= thr
    keep = df.m0 >= thr
    out = df[keep].reset_index(drop=True)
    out.attrs["excluidas"] = int((~keep).sum())
    return out


def auc(pos, neg):
    """AUC = P(valor de uma lembrada > o de uma esquecida), empates valem ½. NaN se faltar um dos grupos."""
    pos, neg = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def boot(df, stat, n_boot=2000, ci=95, seed=0):
    """stat(df) e o IC percentil de `ci`% reamostrando sementes com reposição (reamostras em que stat dá NaN saem).
    stat pode devolver um vetor: est, lo e hi vêm então como vetores."""
    rows = list(df.groupby("seed").indices.values())
    rng = np.random.default_rng(seed)
    vals = np.array([stat(df.iloc[np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])])
                     for _ in range(n_boot)], float)
    keep = ~np.isnan(vals.reshape(n_boot, -1)).any(1)
    lo, hi = np.percentile(vals[keep], [(100 - ci) / 2, 100 - (100 - ci) / 2], axis=0)
    scalar = vals.ndim == 1
    return dict(est=stat(df), lo=float(lo) if scalar else lo, hi=float(hi) if scalar else hi)


def early_rest(rest, fates_df, early=EARLY):
    """Média de S, χ, R e r de cada (semente, memória) nos ciclos iniciais, junto do destino (só as incluídas)."""
    cols = [c for c in ("S", "chi", "R", "r") if c in rest]
    e = rest[rest.cycle.isin(early)].groupby(["seed", "mem"])[cols].mean().reset_index()
    return fates_df.merge(e, on=["seed", "mem"])


def _auc_of(col):
    """stat do bootstrap: a AUC da coluna `col` entre lembradas e esquecidas (em numpy: roda milhares de vezes)."""
    def stat(d):
        y, ok = d[col].to_numpy(float), d["lembrada"].to_numpy(bool)
        return auc(y[ok], y[~ok])
    return stat


def h1(rest, noise_cls, early=EARLY):
    """H1 (reativação): a fração dos testes só com ruído sináptico (sem pista) que convergem para alguma memória, por
    rede. Na LIF, os repousos dos ciclos iniciais (`early`) com ≥ 1 evento; na clássica, os sorteios do teste de ruído
    no σ em que ela mais converge (o mais favorável a ela). Média por rede, IC por bootstrap de sementes, a diferença
    LIF − clássica e a fração da clássica em cada σ."""
    r = rest[rest.cycle.isin(early)].groupby(["seed", "cycle", "rep"]).n_ev.sum().gt(0).groupby("seed").mean()
    by_sigma = noise_cls.groupby(["seed", "sigma"]).convergiu.mean()
    cls = by_sigma.groupby("seed").max()
    per_seed = pd.DataFrame({"lif": r, "classica": cls}).assign(diff=lambda d: d.lif - d.classica, g=0).reset_index()
    out = {k: seed_boot(per_seed, "g", k).iloc[0].to_dict() for k in ("lif", "classica", "diff")}
    out["por_sigma"] = by_sigma.groupby("sigma").mean()
    return out


def h2(rest, fates_df, early=EARLY):
    """H2: AUC de S, χ e R (média dos ciclos iniciais) para separar lembradas de esquecidas, com IC por sementes."""
    e = early_rest(rest, fates_df, early)
    rows = {col: boot(e, _auc_of(col)) for col in ("S", "chi", "R") if col in e}
    return pd.DataFrame(rows).T.rename(columns={"est": "auc"}).rename(index={"chi": "χ"})


NAMES = {"S": "S", "chi": "χ", "R": "R", "r": "r", "c0": "c⁰"}


def _strat_auc(col):
    """stat do bootstrap: a AUC de `col` só entre lembradas e esquecidas do mesmo c⁰ (os pares de cada nível somados)."""
    def stat(d):
        y, ok, level = d[col].to_numpy(float), d["lembrada"].to_numpy(bool), d["c0"].to_numpy(float)
        num = den = 0.0
        for v in np.unique(level):
            at = level == v
            n = (ok & at).sum() * (~ok & at).sum()
            if n:
                num, den = num + auc(y[ok & at], y[~ok & at]) * n, den + n
        return num / den if den else np.nan
    return stat


def h2_strat(rest, fates_df, early=EARLY):
    """H2 sem a força: AUC de S, χ, R e r dentro de cada nível de c⁰ (o destino segue c⁰, e o repouso também), com IC
    por sementes."""
    e = early_rest(rest, fates_df, early)
    rows = {NAMES[col]: boot(e, _strat_auc(col)) for col in ("S", "chi", "R", "r") if col in e}
    return pd.DataFrame(rows).T.rename(columns={"est": "auc"})


def logit(X, y, lam=1.0):
    """Regressão logística com penalidade L2 λ nos coeficientes (não no intercepto; segura a separação perfeita, comum
    com poucas memórias): devolve [intercepto, coeficientes]."""
    X1 = np.c_[np.ones(len(X)), X]
    def f(w):
        z = X1 @ w
        return (np.sum(np.logaddexp(0, z) - y * z) + lam / 2 * w[1:] @ w[1:],
                X1.T @ (expit(z) - y) + lam * np.r_[0, w[1:]])
    return minimize(f, np.zeros(X1.shape[1]), jac=True, method="L-BFGS-B").x


def h3_logit(rest, fates_df, early=EARLY, preds=("c0", "r", "chi"), lam=1.0, n_boot=2000):
    """H3 por regressão: lembrada ~ preds (padronizados na amostra toda), L2 = lam. O coeficiente de cada preditor,
    com IC por sementes: a sincronia prevê o destino além dos outros preditores se o IC do coeficiente dela fica
    acima de 0."""
    e = early_rest(rest, fates_df, early)
    z = [f"z_{p}" for p in preds]
    e[z] = ((e[list(preds)] - e[list(preds)].mean()) / e[list(preds)].std()).to_numpy()
    b = boot(e, lambda d: logit(d[z].to_numpy(float), d.lembrada.to_numpy(float), lam)[1:], n_boot=n_boot)
    return pd.DataFrame({"coef": b["est"], "lo": b["lo"], "hi": b["hi"]}, index=[NAMES[p] for p in preds])


def h3(rest, fates_df, early=EARLY, sync=("S", "chi")):
    """H3 (D7): AUC das medidas de sincronia `sync` (S e/ou χ), de r e de c⁰; IC das diferenças AUC(sincronia) − AUC(r) e − AUC(c⁰), na mesma reamostragem de
    sementes; e corr(S, c⁰), corr(χ, c⁰) (a sincronia pode só repetir a força inicial)."""
    e = early_rest(rest, fates_df, early)
    names = {"S": "S", "chi": "χ", "r": "r", "c0": "c⁰"}
    preds = [p for p in names if p in e and (p in sync or p in ("r", "c0"))]
    a = pd.DataFrame({names[p]: boot(e, _auc_of(p)) for p in preds}).T.rename(columns={"est": "auc"})
    diff = {f"{names[x]} − {names[y]}": boot(e, lambda d, x=x, y=y: _auc_of(x)(d) - _auc_of(y)(d))
            for x in sync if x in e for y in ("r", "c0")}
    corr = {f"{names[x]}, c⁰": float(e[x].corr(e.c0)) for x in sync if x in e}
    return {"auc": a, "diff": pd.DataFrame(diff).T, "corr": corr, "n": dict(lembradas=int(e.lembrada.sum()),
                                                                           esquecidas=int((~e.lembrada).sum()))}


