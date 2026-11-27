"""Os modelos: Hopfield clássica (±1) e Hopfield com neurônios LIF (Brian2), com uma força c por memória.
LIFBatch roda K cópias independentes da LIF numa simulação só; HopfieldLIF é a cópia única, com a leitura da vanilla."""
import brian2 as b2
import numpy as np
from brian2 import Hz, mV, ms, second

b2.prefs.codegen.target = "cython"
b2.prefs.logging.warn_for_unused_objects = False       # sem isso há um gc a cada run (lento)
b2.BrianLogger.log_level_error()


def hebb(patterns, c=1.0):
    """Pesos de Hebb com força cₘ por memória: W = Σ cₘ ξᵐ ξᵐᵀ / N, diagonal 0 (c escalar: todas iguais)."""
    patterns = np.asarray(patterns, float)
    c = np.broadcast_to(np.asarray(c, float), (len(patterns),))
    W = (patterns.T * c) @ patterns / patterns.shape[1]
    np.fill_diagonal(W, 0)
    return W


def hebb01(patterns, c=1.0):
    """Hebb com ξ ∈ {0, 1} (Hopfield 1982; as sinapses potenciadas dentro de cada memória de Amit & Brunel 1997):
    W = Σ cₘ ξᵐ ξᵐᵀ / N, diagonal 0. Só pares que dividem uma memória têm peso; o fundo não tem E→E."""
    return hebb((np.asarray(patterns, float) + 1) / 2, c)


def hebb01n(patterns, c=1.0):
    """hebb01 com cada memória normalizada pelo seu tamanho nₘ (e não por N): W = Σ cₘ ξᵐ ξᵐᵀ / nₘ, ξ ∈ {0, 1},
    diagonal 0. O surto da memória inteira dá o mesmo G·cₘ a qualquer memória, grande ou pequena (28×28)."""
    V = (np.asarray(patterns, float) + 1) / 2
    return hebb(V, np.broadcast_to(np.asarray(c, float), (len(V),)) * V.shape[1] / V.sum(1))


WEIGHTS = {"hebb": hebb, "hebb01": hebb01, "hebb01n": hebb01n}


class Hopfield:
    """Hopfield clássica: pesos de Hebb, neurônios ±1, atualização assíncrona pelo sinal.

    Original (Hopfield 1982): neurônios V ∈ {0, 1} com limiar. É a mesma rede, via s = 2V − 1:
      pesos    Wᵢⱼ = Σ (2Vᵢ − 1)(2Vⱼ − 1) / N         (iguais aos daqui)
      limiar   θᵢ = ½ Σⱼ Wᵢⱼ
      regra    Vᵢ = 1 se Σⱼ Wᵢⱼ Vⱼ ≥ θᵢ, senão 0     (⇔ sinal de Σⱼ Wᵢⱼ sⱼ)
      energia  E = −½ VᵀWV + θ·V                     (E±1 = 4·E01 − ½ ΣW)"""

    def __init__(self, patterns, max_sweeps=20):
        self.patterns = np.asarray(patterns)
        self.W = hebb(self.patterns)
        self.max_sweeps = max_sweeps

    def set_strength(self, c):
        """Força cₘ de cada memória (escalar: todas): W = Σ cₘ ξᵐ ξᵐᵀ / N."""
        self.W = hebb(self.patterns, c)

    def test(self, cue, clamp=(), c=None, seed=0):
        """Teste de recuperação com as forças c (None: as atuais). Mesmo W·c e mesma pista da LIF; devolve o estado."""
        if c is not None:
            self.set_strength(c)
        return self.recall(cue, seed=seed, clamp=clamp)

    def energy(self, s):
        return -0.5 * s @ self.W @ s

    def field(self, i, s):
        """O campo do neurônio i no estado s."""
        return self.W[i] @ s

    def update(self, h):
        """Novo estado de um neurônio com campo h: o sinal do campo."""
        return 1 if h >= 0 else -1

    def noise_rest(self, sweeps=30, sigma=0.1, seed=0, noise="gauss", lam=1.0):
        """Repouso com ruído sináptico: começa com todos os neurônios em −1 (desligados) e atualiza um por vez, em ordem
        aleatória, s_i = sgn(h_i + σξ), ξ novo a cada atualização. noise="gauss": ξ ~ N(0, 1). noise="poisson": ξ =
        n/√λ, n ~ Poisson(λ), chutes só excitatórios como a entrada da LIF (mesmo dp σ, média σ√λ). Devolve o estado
        após cada varredura."""
        rng = np.random.default_rng(seed)
        draw = {"gauss": rng.standard_normal, "poisson": lambda: rng.poisson(lam) / np.sqrt(lam)}[noise]
        s, out = -np.ones(self.W.shape[0]), []
        for _ in range(sweeps):
            for i in rng.permutation(len(s)):
                s[i] = self.update(self.field(i, s) + sigma * draw())
            out.append(s.copy())
        return np.array(out)

    def recall(self, s, seed=0, every=0, clamp=()):
        """Atualiza um neurônio por vez, em ordem aleatória, até nenhum mudar; os de `clamp` ficam presos.
        Guarda a energia após cada atualização em self.trace e, se every > 0, um estado a cada `every` em self.path."""
        rng = np.random.default_rng(seed)
        s = s.copy()
        free = np.setdiff1d(np.arange(len(s)), clamp)
        trace, path = [self.energy(s)], [s.copy()]
        for _ in range(self.max_sweeps):
            changed = False
            for n, i in enumerate(rng.permutation(free)):
                h = round(self.field(i, s), 9)                # tira o erro de arredondamento: h = 0 é 0 (step)
                new = self.update(h)
                changed |= new != s[i]
                trace.append(trace[-1] - (new - s[i]) * h)   # ΔE ao trocar só o neurônio i
                s[i] = new
                if every and n % every == 0:
                    path.append(s.copy())
            if not changed:
                break
        self.trace, self.path = np.array(trace), np.array(path + [s.copy()])
        return s


class HopfieldCov(Hopfield):
    """Hopfield com a regra da covariância para memórias esparsas (Tsodyks & Feigel'man 1988), em V ∈ {0, 1}:
      pesos    Wᵢⱼ = Σ (Vᵢ − a)(Vⱼ − a) / N, a = fração média de pixels acesos
      limiar   θ = κ · min nₘ (1 − a)² / N (κ da entrada que a menor memória dá a um neurônio dela)
    escrita em ±1 como a Hopfield: s ← sinal(W s + b), b = Σⱼ Wᵢⱼ − 2θ; energia E = −½ sᵀWs − b·s.
    Com Hebb ±1, "tudo apagado" é o mínimo da energia; aqui cada memória tem o seu vale."""

    def __init__(self, patterns, kappa=0.3, max_sweeps=20):
        self.patterns, self.max_sweeps = np.asarray(patterns), max_sweeps
        V = (self.patterns + 1) / 2
        N, a = V.shape[1], V.mean()
        self.theta = kappa * V.sum(1).min() * (1 - a) ** 2 / N
        self.set_strength(1.0)

    def set_strength(self, c):
        """Força cₘ de cada memória: W = Σ cₘ (Vᵐ − a)(Vᵐ − a)ᵀ / N, com o limiar θ fixo (o de c = 1): com c baixo a
        memória deixa de ser estável, e a clássica com covariância esquece."""
        V = (self.patterns + 1) / 2
        c = np.broadcast_to(np.asarray(c, float), (len(V),))
        a = V.mean()
        self.W = ((V - a).T * c) @ (V - a) / V.shape[1]
        np.fill_diagonal(self.W, 0)
        self.b = self.W.sum(1) - 2 * self.theta

    def field(self, i, s):
        return self.W[i] @ s + self.b[i]

    def energy(self, s):
        return -0.5 * s @ self.W @ s - self.b @ s


EXT = dict(C=100, J=0.5, rate=0)    # entrada externa: fontes Poisson por neurônio, peso (mV), taxa (Hz)


class LIFBatch:
    """K LIFs independentes num NeuronGroup só: a cópia k são os neurônios k·N … k·N + N − 1. Sinapses só dentro da
    cópia. E→E: todos os pares i ≠ j (peso 0 permitido: set_weights troca W sem refazer a rede), atraso `delay` ms,
    w = Gₖ·Wₖ[pós, pré] − k mV. gain, sigma e adapt: escalares ou um por cópia. Com σ > 0 o ruído das K cópias sai de
    um sorteio só (b2.seed): a semente é do lote.

    Inibição global (w_glob = k mV): cada disparo tira k de todos os outros neurônios, um peso negativo constante somado
    a todo E→E. Faz o papel da população inibitória de Amit & Brunel (1997): as memórias competem.

    Entrada externa (ext, Amit & Brunel): cada neurônio recebe C fontes Poisson à taxa `rate` (Hz), com peso J:
    v += J·Poisson(C·rate·dt) a cada passo, um sorteio por neurônio (a superposição de C fontes Poisson é exatamente
    Poisson). A taxa pode ser trocada por chamada (rate=…). Como nas sinapses, o salto entra também durante o
    refratário; o limiar só é testado depois dele.

    Neurônio:  dv/dt = (μ − v − A)/τ + σ·ξ/√τ + I_pista;  dA/dt = −A/τ_a;  no limiar: v → reset, A → A + adapt (mV).
    Pista: corrente nos +1 da pista por t_cue s; os presos recebem até T. Leitura: +1 se ≥ readout_spikes spikes nos
    últimos readout_window s."""

    EQ = """dv/dt = (mu - v - A)/tau + sigma*xi*tau**-0.5 + I_cue : volt (unless refractory)
dA/dt = -A/tau_a : volt
I_cue : volt/second
sigma : volt (constant)
d_a : volt (constant)"""

    def __init__(self, Ws, gain=1, sigma=0, adapt=0, tau_a=300, mu=12, tau=20, threshold=20, reset=10, refractory=2,
                 delay=1.5, cue_amp=1.2, t_cue=0.1, T=0.3, readout_window=0.1, readout_spikes=2, bin_s=0.025, dt=0.1,
                 ext=None, w_glob=0):
        Ws = np.asarray(Ws, float)
        self.K, self.N = K, N = Ws.shape[:2]
        self.T, self.t_cue, self.bin_s = T, t_cue, bin_s
        self.readout_window, self.readout_spikes = readout_window, readout_spikes
        self.ns = dict(mu=mu * mV, tau=tau * ms, tau_a=tau_a * ms)
        self.cue_amp = cue_amp * mV / ms
        b2.defaultclock.dt = dt * ms
        eq = self.EQ
        self.ext = {**EXT, **ext} if ext is not None else None
        if self.ext:
            eq += "\nJ_ext : volt (constant)\nC_n : 1 (constant)"
            self.ns["rate_ext"] = self.ext["rate"] * Hz
        self.G = b2.NeuronGroup(K * N, eq, threshold=f"v > {threshold}*mV", reset=f"v = {reset}*mV; A += d_a",
                                refractory=refractory * ms, method="euler")
        if self.ext:
            self.G.J_ext = self.ext["J"] * mV
            self.G.C_n = self.ext["C"]                                      # por neurônio: um sorteio Poisson por neurônio
            self.G.run_regularly("v += J_ext * poisson(C_n * rate_ext * dt)", when="synapses")
        self.G.sigma = self.per_neuron(sigma) * mV
        self.G.d_a = self.per_neuron(adapt) * mV
        self._post, self._pre = np.nonzero(~np.eye(N, dtype=bool))          # a ordem de np.nonzero(W) da 22445d0
        off = np.arange(K) * N
        self.S = b2.Synapses(self.G, self.G, "w : volt", on_pre="v_post += w", delay=delay * ms)
        self.S.connect(i=(self._pre + off[:, None]).ravel(), j=(self._post + off[:, None]).ravel())
        self.mon = b2.SpikeMonitor(self.G)
        self.net = b2.Network(self.G, self.S, self.mon)
        self.net.store()
        self.w_glob = w_glob
        self.set_weights(Ws, gain)

    def per_neuron(self, x):
        """Escalar ou um valor por cópia → um valor por neurônio."""
        return np.repeat(np.broadcast_to(np.asarray(x, float), (self.K,)), self.N)

    def set_weights(self, Ws, gain=None):
        """w = Gₖ·Wₖ[pós, pré] − k mV no E→E de todas as cópias (gain=None: mantém o ganho).
        Ordem restore → w → store: um store() depois de um run guardaria o estado do fim da simulação."""
        if gain is not None:
            self.gain = np.broadcast_to(np.asarray(gain, float), (self.K,)).copy()
        self.net.restore()
        ee = (self.gain[:, None] * np.asarray(Ws, float)[:, self._post, self._pre] - self.w_glob).ravel()
        self.S.w = ee * mV
        self.net.store()

    def _run(self, seed, stages, sigma=None, rate=None):
        """Do estado limpo (t = 0, v = μ, A = 0), roda cada (duração, I_pista por neurônio), com σ e a taxa externa da
        chamada (None: as do construtor). Devolve (cópia, neurônio 0…N−1, t)."""
        if rate is not None and not self.ext:
            raise ValueError("rate sem entrada externa (ext=None)")
        ns = self.ns if rate is None else {**self.ns, "rate_ext": rate * Hz}
        self.net.restore()
        b2.seed(seed)
        if sigma is not None:
            self.G.sigma = self.per_neuron(sigma) * mV
        self.G.v = self.ns["mu"]
        for T, I in stages:
            self.G.I_cue = I
            self.net.run(T * second, namespace=ns)
        i, t = np.asarray(self.mon.i), np.asarray(self.mon.t / second)
        return i // self.N, i % self.N, t

    def rest(self, T, seed, sigma=None, rate=None):
        """Repouso de T s sem pista (sigma/rate=None: os do construtor)."""
        return self._run(seed, [(T, 0 * mV / ms)], sigma, rate)

    def test(self, cues, clamps, seed, sigma=None, rate=None):
        """Teste: corrente nos +1 de `cues` (K × N, ±1) por t_cue s, depois só nos presos (`clamps`, um por cópia) até T."""
        on, held = (np.asarray(cues) > 0).ravel(), np.zeros(self.K * self.N, bool)
        for k, c in enumerate(clamps):
            held[k * self.N + np.asarray(c, int)] = True
        return self._run(seed, [(self.t_cue, on * self.cue_amp), (self.T - self.t_cue, held * self.cue_amp)], sigma, rate)

    def counts(self, copy, neuron, t, bin_s=None):
        """Spikes por bin, cópia e neurônio (bins × K × N); o último bin leva o que cai em T."""
        bin_s = bin_s or self.bin_s
        nb = int(round(self.T / bin_s))
        counts = np.zeros((nb, self.K, self.N))
        np.add.at(counts, (np.minimum((t / bin_s).astype(int), nb - 1), copy, neuron), 1)
        return counts

    def states(self, copy, neuron, t):
        """Leitura do teste, K × N: +1 se ≥ readout_spikes spikes nos últimos readout_window s, −1 se não."""
        last = self.counts(copy, neuron, t)[-int(round(self.readout_window / self.bin_s)):].sum(0)
        return np.where(last >= self.readout_spikes, 1, -1)


class HopfieldLIF(LIFBatch):
    """Hopfield com neurônios LIF (uma cópia do LIFBatch): os pesos de Hebb da vanilla, sem centrar; cada spike de j
    soma G·Wᵢⱼ mV a i. recall tem a mesma chamada da vanilla (o Evaluator funciona igual) e guarda em trace/path a
    energia e o estado (disparou ou não) a cada bin_s. Com `patterns`, set_strength(c) troca as forças das memórias
    pela regra `rule` ("hebb": ±1; "hebb01": 0/1)."""

    def __init__(self, W, sigma=0, gain=1, patterns=None, rule="hebb", **kw):
        super().__init__([W], gain=gain, sigma=sigma, **kw)
        self.W, self.patterns, self.rule = np.asarray(W, float), patterns, rule

    @classmethod
    def from_patterns(cls, patterns, c=1.0, rule="hebb", **kw):
        """A LIF com os pesos das memórias (±1) pela regra `rule`, com força c."""
        return cls(WEIGHTS[rule](patterns, c), patterns=np.asarray(patterns), rule=rule, **kw)

    energy = Hopfield.energy

    def set_strength(self, c):
        """Força cₘ de cada memória (escalar: todas), pela regra da rede; sinapse = G·W mV."""
        self.W = WEIGHTS[self.rule](self.patterns, c)
        self.set_weights([self.W])

    def recall(self, s, seed=0, clamp=(), every=0, bin_s=None, sigma=None, rate=None):
        copy, i, t = LIFBatch.test(self, [s], [clamp], seed, sigma, rate)
        self.spikes = i, t
        counts = self.counts(copy, i, t, bin_s)[:, 0]
        self.path = np.where(counts > 0, 1, -1)
        self.trace = np.array([self.energy(x) for x in self.path])
        return self.states(copy, i, t)[0]

    def test(self, cue, clamp=(), sigma=None, seed=0, rate=None):
        """Teste de recuperação com ruído σ e taxa externa (None: as do construtor); devolve o estado lido."""
        return self.recall(cue, seed=seed, clamp=clamp, sigma=sigma, rate=rate)

    def rest(self, T, sigma=None, seed=0, rate=None):
        """Repouso de T s sem pista com ruído σ e taxa externa; devolve os spikes (neurônio, t)."""
        _, i, t = LIFBatch.rest(self, T, seed, sigma, rate)
        self.spikes = i, t
        return i, t
