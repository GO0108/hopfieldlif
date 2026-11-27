import numpy as np
import pytest

from evaluator import overlap, rate, reactivations, sync

CELLS = [np.arange(k * 10, k * 10 + 10) for k in range(4)]       # 4 memórias disjuntas de 10 neurônios, N = 40


def test_rate_exata():
    i = np.repeat(np.arange(5), 2)                                # 10 spikes em 5 neurônios
    t = np.linspace(0, 0.9, 10)
    assert rate(i, t, np.arange(5), T=1.0) == pytest.approx(2.0)
    assert rate(np.array([], int), np.array([]), np.arange(5), T=1.0) == 0


def test_sync():
    cells = np.arange(5)
    i = np.arange(5)
    assert sync(i, np.full(5, 0.1), cells) == pytest.approx(1.0)          # todos juntos
    assert sync(i, 0.05 * np.arange(5), cells) == 0.0                     # a 50 ms uns dos outros
    assert sync(np.array([], int), np.array([]), cells) == 0              # sem spikes: 0, não NaN
    assert sync(np.zeros(5, int), np.full(5, 0.1), cells) == 0.0          # o mesmo neurônio não coincide consigo
    assert sync(np.array([0, 1, 9]), np.array([0.1, 0.1, 0.1]), cells) == pytest.approx(1.0)  # 9 não é da memória


def burst(cells, t0=1.0, dur=0.1, step=0.005):
    """Todos os neurônios de `cells` disparam a cada `step` por `dur` s a partir de t0."""
    ts = np.arange(t0, t0 + dur, step)
    return np.repeat(cells, len(ts)), np.tile(ts, len(cells))


def test_reativacao_um_surto():
    i, t = burst(CELLS[0])
    assert list(reactivations(i, t, CELLS, T=3.0, n=40)) == [1, 0, 0, 0]
    i2, t2 = burst(np.r_[CELLS[0], CELLS[1]])                    # o mesmo surto em 0 e 1: nenhuma é a maior
    assert list(reactivations(i2, t2, CELLS, T=3.0, n=40, margin=0.1)) == [0, 0, 0, 0]
    assert list(reactivations(i2, t2, CELLS, T=3.0, n=40)) == [0, 0, 0, 0]


def test_reativacao_curta_ou_sem_spikes():
    i, t = burst(CELLS[2], dur=0.05)                             # 50 ms < 3 bins de 25 ms
    assert list(reactivations(i, t, CELLS, T=3.0, n=40)) == [0, 0, 0, 0]
    assert list(reactivations(np.array([], int), np.array([]), CELLS, T=3.0, n=40)) == [0, 0, 0, 0]
    i, t = burst(CELLS[1]); i3, t3 = burst(CELLS[1], t0=2.0)    # dois surtos separados: dois eventos
    assert list(reactivations(np.r_[i, i3], np.r_[t, t3], CELLS, T=3.0, n=40)) == [0, 2, 0, 0]


def test_overlap():
    xi = -np.ones(40); xi[CELLS[0]] = 1
    assert overlap(xi, xi) == pytest.approx(1.0)                   # padrão perfeito
    assert overlap(np.ones(40), xi) == pytest.approx(0.0)          # tudo aceso
    s = xi.copy(); s[CELLS[0][:5]] = -1                            # metade de dentro apagada...
    assert overlap(s, xi) == pytest.approx(0.5)
    assert overlap(s, xi, clamp=CELLS[0][5:]) == pytest.approx(0.0)  # ...e a outra metade presa: fica fora
    assert overlap((xi > 0).astype(int), (xi > 0).astype(int)) == pytest.approx(1.0)  # aceita 0/1


def test_event_times():
    from evaluator import event_times
    i, t = burst(CELLS[1], t0=1.0, dur=0.1)
    ev = event_times(i, t, CELLS, T=3.0, n=40)
    assert len(ev) == 1 and ev[0][0] == 1
    assert ev[0][1] == pytest.approx(1.0) and ev[0][2] == pytest.approx(1.1)


def test_chi_nao_satura_com_a_taxa():
    """χ (Golomb 2007): 1 com todos juntos, ≈ 1/√N com neurônios independentes, mesmo onde o S do .tex já é ≈ 1."""
    from evaluator import chi
    cells, T = np.arange(50), 3.0
    ts = np.arange(0.005, T, 0.02)
    i = np.repeat(cells, len(ts))
    assert chi(i, np.tile(ts, 50), cells, T) == pytest.approx(1.0)          # trens idênticos
    rng = np.random.default_rng(0)
    n = rng.poisson(200 * T, 50)                                              # 200 spikes/s, independentes
    i, t = np.repeat(cells, n), rng.uniform(0, T, n.sum())
    assert sync(i, t, cells) > 0.99                                          # S satura por acaso ...
    assert chi(i, t, cells, T) < 0.25                                        # ... χ não (1/√50 ≈ 0,14)
    assert chi(np.array([], int), np.array([]), cells, T) == 0               # sem spikes: 0, não NaN
    assert chi(np.r_[i, [99] * 100], np.r_[t, np.full(100, 1.0)], cells, T) == chi(i, t, cells, T)   # 99 não é da memória


def test_pattern_events_no_traco_de_m():
    """A convergência para um padrão: m_k ≥ 0,5, o maior entre as memórias, por ≥ min_len passos seguidos."""
    from evaluator import pattern_events
    m = np.array([[0.1, 0.6, 0.7, 0.8, 0.2, 0.9, 0.9],
                  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95]])
    assert pattern_events(m, min_len=3) == [(0, 1, 4)]                 # o 0 por 3 passos; depois, 2 só (não conta)
    assert pattern_events(m, min_len=1) == [(0, 1, 4), (0, 5, 6), (1, 6, 7)]
    assert pattern_events(np.zeros((2, 5)), min_len=1) == []


def test_classica_com_ruido_parte_do_repouso():
    """noise_rest: começa com tudo em −1 e atualiza s_i = sgn(h_i + σξ); um estado por varredura, reprodutível, e o
    ruído muda a trajetória."""
    from model import Hopfield
    xi = -np.ones((2, 20))
    xi[0, :5] = xi[1, 10:15] = 1
    net = Hopfield(xi)
    a, b = net.noise_rest(sweeps=4, sigma=0.0, seed=1), net.noise_rest(sweeps=4, sigma=2.0, seed=1)
    assert a.shape == b.shape == (4, 20) and set(np.unique(b)) <= {-1, 1}
    assert (b == net.noise_rest(sweeps=4, sigma=2.0, seed=1)).all() and not (a == b).all()
