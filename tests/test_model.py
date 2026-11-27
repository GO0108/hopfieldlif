import json
from pathlib import Path

import numpy as np
import pytest

from data import Data
from evaluator import Evaluator, overlap
from model import WEIGHTS, Hopfield, HopfieldCov, HopfieldLIF, LIFBatch, hebb, hebb01

REF = json.loads((Path(__file__).with_name("ref_etapa1.json")).read_text())


@pytest.fixture(scope="module")
def data():
    return Data()


@pytest.fixture(scope="module")
def ref():
    """As memórias do notebook original (ref_etapa1.json): as regressões testam o porte do modelo, não o Data."""
    return np.array(REF["xi"], float)


def cue_of(xi, k):
    return Evaluator.half(xi[k])                                    # pista parcial: metade de cima, presa


def test_regressao_etapa1(ref):
    """O m da clássica e da LIF (G = 35, σ = 0) é o do notebook original 22445d0 (tests/ref_etapa1.json), com as memórias dele."""
    reps, targets = REF["reps"], np.repeat(ref, REF["reps"], 0)
    van = Hopfield(ref)
    m = [overlap(van.test(*Evaluator.half(t), c=1, seed=j), t, Evaluator.half(t)[1]) for j, t in enumerate(targets)]
    np.testing.assert_allclose(m, REF["m_classica"], atol=1e-9)
    lif = HopfieldLIF.from_patterns(ref, gain=REF["G"])
    for k in range(len(ref)):                                       # σ = 0: as reps de uma memória são iguais
        cue, clamp = cue_of(ref, k)
        m_k = overlap(lif.test(cue, clamp, sigma=0, seed=0), ref[k], clamp)
        np.testing.assert_allclose(REF["m_lif"][k * reps:(k + 1) * reps], m_k, atol=1e-9)


def test_classica_invariante_a_c(data):
    """Pesos ±1 e sgn: enfraquecer todas as memórias pelo mesmo fator não muda a recuperação (controle de H1)."""
    net, c0 = Hopfield(data.xi), np.linspace(0.7, 1.3, len(data.xi))
    for k in range(len(data.xi)):
        cue, clamp = cue_of(data.xi, k)
        ref = net.test(cue, clamp, c=c0, seed=k)
        for g in (0.88 ** 8, 0.5, 2.0):
            assert (net.test(cue, clamp, c=g * c0, seed=k) == ref).all()


def test_hebb_com_forca():
    P = np.array([[1, -1, 1, -1], [1, 1, -1, -1]], float)
    W = hebb(P, [2.0, 0.5])
    expected = (2 * np.outer(P[0], P[0]) + 0.5 * np.outer(P[1], P[1])) / 4
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(W, expected)
    np.testing.assert_array_equal(hebb(P), Hopfield(P).W)


def test_strength_zero_silencia(data):
    """c = 0: sem pesos, só os presos disparam; voltar a c = 1 recupera de novo (restore → w → store)."""
    net = HopfieldLIF.from_patterns(data.xi, gain=REF["G"])
    cue, clamp = cue_of(data.xi, 0)
    net.set_strength(0)
    net.test(cue, clamp, sigma=0, seed=0)
    assert set(np.unique(net.spikes[0])) <= set(clamp)
    net.set_strength(1)
    m = overlap(net.test(cue, clamp, sigma=0, seed=0), data.xi[0], clamp)
    fresh = HopfieldLIF.from_patterns(data.xi, gain=REF["G"])                 # a mesma rede, sem passar por c = 0
    assert m == pytest.approx(overlap(fresh.test(cue, clamp, sigma=0, seed=0), data.xi[0], clamp), abs=1e-9)


def test_rest_reprodutivel(data):
    """Mesma semente, mesmo repouso, mesmo com um teste no meio; outra semente, outro repouso."""
    net = HopfieldLIF.from_patterns(data.xi, gain=REF["G"])
    i1, t1 = net.rest(0.5, sigma=6, seed=3)
    net.test(*cue_of(data.xi, 1), sigma=6, seed=9)
    i2, t2 = net.rest(0.5, sigma=6, seed=3)
    i3, t3 = net.rest(0.5, sigma=6, seed=4)
    assert len(t1) > 0
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_array_equal(t1, t2)
    assert len(t1) != len(t3) or not np.array_equal(t1, t3)


def test_lote_igual_separado(data):
    """K = 2 cópias (W, ganho e adaptação diferentes) num lote dão, spike a spike, o mesmo que separadas (σ = 0)."""
    Ws = [hebb(data.xi), hebb(data.xi, list(np.linspace(1.3, 0.7, len(data.xi))))]
    gains, adapt = [35, 30], [0.0, 0.5]
    cues, clamps = zip(cue_of(data.xi, 0), cue_of(data.xi, 2))
    batch = LIFBatch(Ws, gain=gains, sigma=0, adapt=adapt)
    copy, neuron, t = batch.test(np.array(cues), clamps, seed=0)
    states = batch.states(copy, neuron, t)
    for k in range(2):
        net = HopfieldLIF(Ws[k], gain=gains[k], adapt=adapt[k])
        s = net.recall(cues[k], clamp=clamps[k])
        i_k, t_k = net.spikes
        np.testing.assert_array_equal(neuron[copy == k], i_k)
        np.testing.assert_allclose(t[copy == k], t_k)
        np.testing.assert_array_equal(states[k], s)
    assert not np.array_equal(states[0], states[1])


def test_inibicao_global_nos_pesos(data):
    """w_glob = k: w = G·W − k em todo par i ≠ j (inclusive o fundo, que não tem peso de memória)."""
    from brian2 import mV
    a = HopfieldLIF.from_patterns(data.xi, gain=35, rule="hebb01")
    b = HopfieldLIF.from_patterns(data.xi, gain=35, rule="hebb01", w_glob=0.5)
    np.testing.assert_allclose(np.asarray(b.S.w / mV) - np.asarray(a.S.w / mV), -0.5)
    assert len(a.S.w) == a.N * (a.N - 1)


def test_inibicao_global_segura_a_atividade(data):
    """Com a pista, a inibição global k diminui os disparos (e com k grande a memória não completa)."""
    n = {}
    for k in (0, 0.5, 2):
        net = HopfieldLIF.from_patterns(data.xi, gain=60, w_glob=k)
        net.test(*cue_of(data.xi, 0), sigma=0)
        n[k] = len(net.spikes[0])
    assert n[0] > n[0.5] >= n[2] > 0


EXT = dict(C=100, J=0.5, rate=0)


def test_poisson_taxa(data):
    net = HopfieldLIF.from_patterns(data.xi, gain=35, w_glob=0.5, ext=EXT)
    assert len(net.rest(0.5, seed=1, rate=0)[1]) == 0
    slow, fast = (len(net.rest(0.5, seed=1, rate=r)[1]) for r in (5, 20))
    assert fast > slow > 0
    a, b = net.rest(0.5, seed=3, rate=20), net.rest(0.5, seed=3, rate=20)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert len(net.rest(0.5, seed=1)[1]) == 0                          # rate=None: volta ao ext["rate"] = 0


def test_poisson_independente(data):
    """Cada neurônio recebe as suas fontes: sem recorrência, os trens de dois neurônios não são iguais."""
    net = HopfieldLIF(np.zeros((4, 4)), ext={**EXT, "J": 2})
    i, t = net.rest(1.0, seed=0, rate=20)
    trains = [t[i == n] for n in range(4)]
    assert all(len(x) > 0 for x in trains)
    assert not all(len(x) == len(trains[0]) and np.allclose(x, trains[0]) for x in trains[1:])


def test_poisson_teste_deterministico(data):
    net = HopfieldLIF.from_patterns(data.xi, gain=35, w_glob=0.5, ext=EXT)
    cue, clamp = cue_of(data.xi, 1)
    np.testing.assert_array_equal(net.test(cue, clamp, seed=2, rate=0), net.test(cue, clamp, seed=2, rate=0))


def test_hebb01_pesos(data):
    """E→E à moda de Amit & Brunel: W = Σ cₘ ξᵐ ξᵐᵀ / N com ξ ∈ {0, 1}; só pares dentro de uma memória são ≠ 0."""
    V, c = (data.xi + 1) / 2, np.array(list(np.linspace(1.3, 0.7, len(data.xi))))
    expected = (V.T * c) @ V / V.shape[1]
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(hebb01(data.xi, c), expected)
    W = hebb01(data.xi)
    bg = (data.xi < 0).all(0)
    assert (W >= 0).all() and (W[bg] == 0).all()                     # fundo sem sinapse E→E
    net = HopfieldLIF.from_patterns(data.xi, rule="hebb01")
    net.set_strength(c)
    np.testing.assert_allclose(net.W, expected)
    assert WEIGHTS["hebb01"] is hebb01


def test_covariancia_recupera_as_memorias_que_o_hebb_manda_para_tudo_apagado(data):
    """Memórias esparsas: com Hebb ±1 a pista ruidosa cai em "tudo apagado"; com a covariância, na própria memória."""
    hebb_out = Evaluator(Hopfield(data.xi), data, cue="noise", noise=0.1, reps=3).out
    cov_out = Evaluator(HopfieldCov(data.xi), data, cue="noise", noise=0.1, reps=3).out
    assert (hebb_out < 0).all()
    assert (cov_out == np.repeat(data.xi, 3, 0)).all()


def test_covariancia_energia_nunca_sobe_e_o_traco_bate_com_a_energia(data):
    net = HopfieldCov(data.xi)
    s = np.where(np.random.default_rng(0).random(data.xi.shape[1]) < 0.15, 1, -1)
    out = net.recall(s, seed=0)
    assert (np.diff(net.trace) <= 1e-9).all()
    assert net.trace[-1] == pytest.approx(net.energy(out))


def test_covariancia_com_forca_baixa_esquece_e_com_forca_1_volta(data):
    """O limiar θ fica fixo (calculado com c = 1): com a força baixa a memória deixa de ser estável (a clássica com
    covariância esquece); com c = 1 ela volta. Com Hebb ±1, multiplicar W por c > 0 não muda nada."""
    net = HopfieldCov(data.xi)
    net.set_strength(0.1)
    assert (net.recall(data.xi[1], seed=0) < 0).all()
    net.set_strength(np.ones(len(data.xi)))
    assert (net.recall(data.xi[1], seed=0) == data.xi[1]).all()
