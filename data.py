"""Memórias do MNIST: um exemplo por dígito, reduzido a 14×14 (ou 28×28 original, com borrão gaussiano opcional) e
guardado como os pixels do traço (intensidade ≥ limiar, ou > 0 sem limiar), sem pixels em comum entre as memórias."""
from copy import copy
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter

from utils import download_mnist


class Data:
    """As memórias: ξ = +1 nos pixels do traço da imagem 14×14 e −1 no resto. Traço = intensidade (de 0 a 1, depois da
    média dos blocos 2×2) ≥ threshold; cada dígito fica com o seu número de pixels. Com disjoint, o pixel que cai no
    traço de mais de um dígito sai de todos: as memórias não dividem nenhum pixel. O exemplo de cada dígito é o que,
    entre os n_cand mais típicos, divide menos pixels com os outros (busca local de `steps` passos). res=28: a imagem
    original, sem a média dos blocos; threshold=None: traço = todo pixel com intensidade > 0. blur > 0: borrão gaussiano
    de desvio `blur` px e normalização da imagem para [0, 1], antes do limiar."""

    def __init__(self, digits=(1, 5, 7), threshold=0.5, disjoint=True, path="data/mnist.npz", seed=2, n_cand=2000,
                 steps=30000, res=14, blur=0):
        self.digits, self.threshold, self.disjoint, self.res, self.blur = tuple(digits), threshold, disjoint, res, blur
        self.X, self.Y = self.load(path)
        self.idx = self.pick_least_overlapping(n_cand=n_cand, steps=steps, seed=seed)
        self.imgs = self.X[self.idx]
        self.encode()

    def encode(self):
        """As memórias dos exemplos escolhidos: imagem processada (small), traço sem os compartilhados (patterns), ξ."""
        self.small = np.array([self.downsample(im) for im in self.imgs])
        self.patterns = np.zeros((len(self.digits), self.small[0].size))
        for k, im in enumerate(self.small):
            self.patterns[k, self.stroke_pixels(im)] = 1
        if self.disjoint:
            self.patterns[:, self.patterns.sum(0) > 1] = 0                 # pixel compartilhado: de nenhuma memória
        self.xi = 2 * self.patterns - 1

    def reencode(self, blur, threshold):
        """Uma cópia com outro borrão e outro limiar, nos mesmos exemplos (a busca não é refeita)."""
        d = copy(self)
        d.blur, d.threshold = blur, threshold
        d.encode()
        return d

    @staticmethod
    def load(path):
        """Lê o MNIST (baixa na primeira vez)."""
        with np.load(download_mnist(path)) as d:
            return d["x_train"] / 255, d["y_train"]

    def downsample(self, img):
        """28×28 -> res×res pela média de blocos (res = 28: a própria imagem); com blur, borrada e normalizada em [0, 1]."""
        k = 28 // self.res
        img = img.reshape(self.res, k, self.res, k).mean((1, 3))
        if self.blur:
            img = gaussian_filter(img, self.blur)
            img = (img - img.min()) / np.ptp(img)
        return img

    def stroke_pixels(self, img):
        """Os pixels do traço: intensidade ≥ threshold (None: > 0)."""
        return np.flatnonzero(img.ravel() > 0 if self.threshold is None else img.ravel() >= self.threshold)

    def typical_examples(self, cls, n):
        """Os n exemplos da classe mais parecidos (cosseno) com a média da classe."""
        idx = np.where(self.Y == cls)[0]
        Z = self.X[idx].reshape(len(idx), -1)
        return idx[np.argsort(-(Z @ Z.mean(0)) / np.linalg.norm(Z, axis=1))[:n]]

    def pick_least_overlapping(self, n_cand=2000, steps=30000, seed=2):
        """Busca local: troca o exemplo de um dígito se não aumentar a média de pixels em comum."""
        rng = np.random.default_rng(seed)
        cand = {c: self.typical_examples(c, n_cand) for c in self.digits}
        sets = {c: [set(self.stroke_pixels(self.downsample(self.X[i]))) for i in cand[c]] for c in self.digits}
        cost = lambda p: np.mean([len(sets[a][p[a]] & sets[b][p[b]]) for a, b in combinations(self.digits, 2)])
        pick = {c: 0 for c in self.digits}
        for _ in range(steps):
            c = self.digits[rng.integers(len(self.digits))]
            trial = {**pick, c: rng.integers(n_cand)}
            if cost(trial) <= cost(pick):
                pick = trial
        return [cand[c][pick[c]] for c in self.digits]
