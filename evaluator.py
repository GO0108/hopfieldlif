"""As métricas do .tex (r, S, R, m) sobre spikes (i, t) e estados; e o Evaluator: monta as pistas, recupera e mede
overlap m, overlap esparso, exatas, fração acesa e o mapa de energia."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def _of(i, t, cells):
    """Os spikes (i, t) dos neurônios de `cells`."""
    i, t = np.asarray(i, int), np.asarray(t, float)
    keep = np.isin(i, cells)
    return i[keep], t[keep]


def rate(i, t, cells, T):
    """Taxa r = n_spikes / (N_mem · T), em spikes/s por neurônio da memória."""
    return len(_of(i, t, cells)[0]) / (len(cells) * T)


def sync(i, t, cells, delta=0.010):
    """Sincronia S = n_coinc / n_spikes: um spike é coincidente se outro neurônio da memória disparou a ≤ delta s dele.
    Sem spikes, 0."""
    i, t = _of(i, t, cells)
    if len(t) == 0:
        return 0.0
    order = np.argsort(t, kind="stable")
    i, t = i[order], t[order]
    lo = np.searchsorted(t, t - delta - 1e-12, "left")
    hi = np.searchsorted(t, t + delta + 1e-12, "right")
    coinc = [np.any(i[a:b] != n) for n, a, b in zip(i, lo, hi)]
    return float(np.mean(coinc))


def chi(i, t, cells, T, bin=0.010):
    """Sincronia χ (Golomb 2007) da memória: √(Var_t da contagem média por neurônio / média das Var_t individuais), em
    bins de `bin` s. ≈ 1/√N_mem com neurônios independentes e 1 com todos juntos, qualquer que seja a taxa (o S do .tex
    satura com a taxa). Sem spikes, 0."""
    i, t = _of(i, t, cells)
    nb = int(round(T / bin))
    x = np.zeros((nb, len(cells)))
    np.add.at(x, (np.minimum((t / bin).astype(int), nb - 1), np.searchsorted(np.sort(cells), i)), 1)
    single = x.var(0).mean()
    return float(np.sqrt(x.mean(1).var() / single)) if single > 0 else 0.0


def overlap(state, xi, clamp=None):
    """Recuperação m = fração acesa dentro da memória − fração acesa fora, sem os presos. state e xi em ±1 ou 0/1."""
    on, mem = np.asarray(state) > 0, np.asarray(xi) > 0
    free = np.ones(len(mem), bool)
    if clamp is not None:
        free[np.asarray(clamp, int)] = False
    return float(on[free & mem].mean() - on[free & ~mem].mean())


def _runs(mask, min_bins):
    """Sequências máximas de True com pelo menos min_bins bins, como (início, fim) com fim exclusivo."""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return [(a, b) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if b - a >= min_bins]


def pattern_events(m, thr=0.5, min_len=3, margin=0.0):
    """Convergências para um padrão num traço de m (memórias × passos): a memória k com m_k ≥ thr e maior que todas as
    outras por mais de `margin`, por ≥ min_len passos seguidos. Uma tupla (memória, início, fim exclusivo) por
    sequência máxima, em ordem de início."""
    m = np.asarray(m, float)
    events = []
    for k in range(len(m)):
        other = np.delete(m, k, 0).max(0) if len(m) > 1 else np.full(m.shape[1], -np.inf)
        events += [(k, a, b) for a, b in _runs((m[k] >= thr) & (m[k] - other > margin), min_len)]
    return sorted(events, key=lambda e: e[1])


def overlap_bins(i, t, cells_list, T, bin=0.025, n=None):
    """m_k em cada bin de `bin` s (neurônio aceso = disparou no bin), memórias × bins."""
    i, t = np.asarray(i, int), np.asarray(t, float)
    if n is None:
        n = int(max(max(np.max(c) for c in cells_list), np.max(i, initial=0))) + 1
    nb = int(round(T / bin))
    active = np.zeros((nb, n), bool)
    keep = (t >= 0) & (t < T)
    active[np.minimum((t[keep] / bin).astype(int), nb - 1), i[keep]] = True
    inside = [np.isin(np.arange(n), c) for c in cells_list]
    return np.array([active[:, mem].mean(1) - active[:, ~mem].mean(1) for mem in inside])


def reactivations(i, t, cells_list, T, bin=0.025, thr=0.5, min_bins=3, margin=0.0, n=None):
    """Eventos de reativação por memória (R = eventos / T): a rede vai sozinha ao padrão k, com m_k ≥ thr e m_k maior
    que todas as outras por mais de `margin`, por ≥ min_bins bins seguidos (3 × 25 ms = 75 ms). Um evento por
    sequência máxima de bins. n = nº de neurônios (padrão: o maior índice, mais 1)."""
    out = np.zeros(len(cells_list), int)
    for k, _, _ in event_times(i, t, cells_list, T, bin, thr, min_bins, margin, n):
        out[k] += 1
    return out


def event_times(i, t, cells_list, T, bin=0.025, thr=0.5, min_bins=3, margin=0.0, n=None):
    """Os eventos de `reactivations`, um por tupla (memória, início s, fim s)."""
    m = overlap_bins(i, t, cells_list, T, bin, n)
    return [(k, a * bin, min(b * bin, T)) for k, a, b in pattern_events(m, thr, min_bins, margin)]


class Evaluator:
    """Recupera `reps` pistas de cada memória numa rede (Hopfield ou HopfieldLIF) e mede o resultado.
    cue="half": pista parcial, a fração `fraction` de cima dos +1 da memória acesa e presa, o resto em −1.
    cue="noise": a memória com `noise` dos pixels trocados, nada preso."""

    def __init__(self, net, data, cue="half", noise=0.1, fraction=0.5, reps=20, seed=1):
        rng = np.random.default_rng(seed)
        self.net, self.data, self.xi, self.reps = net, data, data.xi, reps
        self.target = np.repeat(data.xi, reps, 0)
        self.who = np.repeat(np.arange(len(data.xi)), reps)
        if cue == "noise":
            self.cues = np.where(rng.random(self.target.shape) < noise, -self.target, self.target)
            self.clamp = [np.array([], int)] * len(self.target)
        elif cue == "half":
            cues, clamp = zip(*(self.half(t, fraction) for t in self.target))
            self.cues, self.clamp = np.array(cues), list(clamp)
        else:
            raise ValueError(f"pista desconhecida: {cue}")
        results = [(net.recall(s, seed=j, clamp=c), net.trace) for j, (s, c) in enumerate(zip(self.cues, self.clamp))]
        self.out = np.array([r[0] for r in results])
        self.traces = [r[1] for r in results]

    @staticmethod
    def half(t, fraction=0.5):
        """Pista parcial da memória t: a fração de cima dos seus +1 acesa (e presa), o resto em −1."""
        on = np.where(t > 0)[0]
        clamp = on[: int(round(len(on) * fraction))]
        s = -np.ones_like(t)
        s[clamp] = 1
        return s, clamp

    def energy(self, S):
        """A energia da rede para cada estado de S."""
        return np.array([self.net.energy(s) for s in np.atleast_2d(S)])

    def scores(self):
        """Uma linha por pista: overlap m = ξ·s/N, overlap esparso (fração acesa dentro da memória − fora dela,
        sem os presos), a fração acesa do resto da memória e do fundo, e se foi exata."""
        rows = []
        for o, t, c in zip(self.out > 0, self.target > 0, self.clamp):
            free = np.ones(len(t), bool)
            free[np.asarray(c, int)] = False
            rest, background = o[free & t].mean(), o[free & ~t].mean()
            rows.append((rest - background, rest, background))
        sparse, rest, background = np.array(rows).T
        return pd.DataFrame({"memória": np.array(self.data.digits)[self.who],
                             "overlap m": (self.out * self.target).mean(1), "overlap esparso": sparse,
                             "resto aceso": rest, "fundo aceso": background,
                             "exata": (self.out == self.target).all(1)})

    def table(self):
        """Médias por memória e no total."""
        df = self.scores()
        table = df.groupby("memória").mean()
        table.loc["total"] = df.drop(columns="memória").mean()
        return table.rename(columns={"exata": "exatas (fração)"})

    def summary(self):
        """O overlap médio total (e o resto das medidas) de todas as pistas, mais o overlap esparso por memória."""
        df = self.scores()
        return {"overlap_m": df["overlap m"].mean(), "overlap_m_std": df["overlap m"].std(ddof=0),
                "overlap_esparso": df["overlap esparso"].mean(), "overlap_esparso_std": df["overlap esparso"].std(ddof=0),
                "resto_aceso": df["resto aceso"].mean(), "fundo_aceso": df["fundo aceso"].mean(),
                "exatas": df["exata"].mean(), "n_pistas": len(df),
                "overlap_esparso_por_memoria": df.groupby("memória")["overlap esparso"].mean().to_dict()}

    def accuracy(self):
        """Imprime o overlap médio total."""
        s = self.summary()
        print(f"overlap m: {s['overlap_m']:.2f} ± {s['overlap_m_std']:.2f}   overlap esparso: "
              f"{s['overlap_esparso']:.2f} ± {s['overlap_esparso_std']:.2f}   exatas: {s['exatas']:.0%}")
        return s

    def landscape(self, n_random=150, p_active=0.15, every=4, bins=70, smooth=2.5, seed=0):
        """Recupera estados aleatórios e as pistas guardando os caminhos, projeta tudo no plano PCA (self.proj)
        e guarda o mapa de energia (xc, yc, Z) em self.field: a energia média dos estados de cada casa, suavizada."""
        rng = np.random.default_rng(seed)
        starts = np.vstack([np.where(rng.random((n_random, self.xi.shape[1])) < p_active, 1, -1), self.cues])
        visited = np.concatenate([(self.net.recall(s, seed=j, every=every), self.net.path)[1] for j, s in enumerate(starts)])
        center = visited.mean(0)
        pcs = np.linalg.svd(visited - center, full_matrices=False)[2][:2]
        self.proj = lambda S: (np.atleast_2d(S) - center) @ pcs.T
        self.visited, self._bins = visited, (bins, smooth)
        self.field = self.energy_field(self.energy)

    def energy_field(self, energy):
        """O mapa (xc, yc, Z) dos estados visitados no landscape, no mesmo plano PCA, com outra função de energia
        (por exemplo, a mesma rede com as memórias mais fracas)."""
        bins, smooth = self._bins
        P2 = self.proj(self.visited)
        lims = [[p.min() - 1, p.max() + 1] for p in P2.T]
        count, xe, ye = np.histogram2d(*P2.T, bins, range=lims)
        total = np.histogram2d(*P2.T, bins, range=lims, weights=energy(self.visited))[0]
        w = gaussian_filter(count, smooth)
        Z = np.where(w > 0.02, gaussian_filter(total, smooth) / np.maximum(w, 1e-9), np.nan).T
        return (xe[1:] + xe[:-1]) / 2, (ye[1:] + ye[:-1]) / 2, Z
