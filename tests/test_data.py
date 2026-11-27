import numpy as np
import pytest

from data import Data


@pytest.fixture(scope="module")
def data():
    return Data()


def test_memoria_e_o_traco_sem_os_pixels_compartilhados(data):
    """Memória = traço (intensidade ≥ 0,5 na imagem 14×14) menos os pixels que caem no traço de outra memória."""
    assert data.digits == (1, 5, 7) and data.threshold == 0.5 and data.disjoint
    strokes = np.array([im.ravel() >= 0.5 for im in data.small])
    shared = strokes.sum(0) > 1
    np.testing.assert_array_equal(data.patterns, (strokes & ~shared).astype(float))
    np.testing.assert_array_equal(data.xi, 2 * data.patterns - 1)


def test_memorias_sem_nenhum_pixel_em_comum(data):
    assert (data.patterns.sum(0) <= 1).all()
    assert data.patterns.sum(1).tolist() == [11, 16, 15]


def test_disjoint_false_mantem_o_traco_inteiro():
    d = Data(disjoint=False)
    np.testing.assert_array_equal(d.patterns, np.array([im.ravel() >= 0.5 for im in d.small], float))


def test_28x28_sem_limiar_usa_a_imagem_original_e_todo_pixel_aceso():
    d = Data(res=28, threshold=None, n_cand=50, steps=500)
    assert d.res == 28 and d.patterns.shape == (3, 784)
    np.testing.assert_array_equal(d.small, d.imgs)
    strokes = np.array([im.ravel() > 0 for im in d.imgs])
    np.testing.assert_array_equal(d.patterns, (strokes & ~(strokes.sum(0) > 1)).astype(float))


def test_borrao_gaussiano_normalizado_antes_do_limiar():
    from scipy.ndimage import gaussian_filter
    d = Data(res=28, threshold=0.5, blur=0.7, n_cand=50, steps=500)
    B = np.array([gaussian_filter(im, 0.7) for im in d.imgs])
    B = (B - B.min((1, 2), keepdims=True)) / np.ptp(B, (1, 2), keepdims=True)
    np.testing.assert_allclose(d.small, B)
    strokes = np.array([b.ravel() >= 0.5 for b in B])
    np.testing.assert_array_equal(d.patterns, (strokes & ~(strokes.sum(0) > 1)).astype(float))


def test_reencode_refaz_as_memorias_nos_mesmos_exemplos_sem_mudar_o_original(data):
    from scipy.ndimage import gaussian_filter
    same = data.reencode(blur=0, threshold=0.5)
    np.testing.assert_array_equal(same.patterns, data.patterns)
    d = data.reencode(blur=0.7, threshold=0.3)
    assert d.idx == data.idx and data.blur == 0 and data.threshold == 0.5
    B = np.array([gaussian_filter(im, 0.7) for im in data.small])
    B = (B - B.min((1, 2), keepdims=True)) / np.ptp(B, (1, 2), keepdims=True)
    np.testing.assert_allclose(d.small, B)
    strokes = np.array([b.ravel() >= 0.3 for b in B])
    np.testing.assert_array_equal(d.patterns, (strokes & ~(strokes.sum(0) > 1)).astype(float))
    np.testing.assert_array_equal(d.xi, 2 * d.patterns - 1)
