"""Config (JSON sobre o default), caminhos, sementes, paralelismo, bootstrap e cache."""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "default.json"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def resolve(path):
    """Caminho do config: relativo à pasta final/ (ou absoluto)."""
    return Path(path) if os.path.isabs(path) else ROOT / path


def download_mnist(path):
    """Baixa o MNIST só na primeira vez."""
    path = resolve(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MNIST_URL, path)
    return path


def deep_update(base, new):
    """Atualiza o dicionário base com new, entrando nos subdicionários."""
    for k, v in new.items():
        base[k] = deep_update(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def load_config(path):
    """O config do experimento por cima do default.json: o experimento só precisa dizer o que muda."""
    with open(DEFAULT_CONFIG) as f:
        cfg = json.load(f)
    if Path(path).resolve() != DEFAULT_CONFIG:
        with open(path) as f:
            deep_update(cfg, json.load(f))
    return cfg


def seed_of(*keys):
    """Semente de ruído determinista para as chaves (ex.: semente, ciclo, "rest", j); chaves diferentes, sementes diferentes."""
    digest = hashlib.sha256(json.dumps([str(k) for k in keys]).encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1                      # < 2³¹, aceito pelo Brian2 e pelo NumPy


def _call(job):
    fn, args = job
    return fn(*args)


def pmap(jobs, workers=2):
    """[fn(*args) for fn, args in jobs], na ordem. O 1º roda aqui (compila o Cython, que fica no cache do disco); com
    workers > 1 os outros rodam em processos (fork), cada um com a sua rede do Brian2."""
    if not jobs:
        return []
    first = [_call(jobs[0])]
    if workers <= 1:
        return first + [_call(j) for j in jobs[1:]]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
        return first + list(ex.map(_call, jobs[1:]))


def seed_boot(df, by, col, n_boot=2000, ci=95, seed=0):
    """Média e IC de `ci`% de `col` por grupo `by`, com a semente como unidade: a média de cada semente (linhas de
    "seed") e o bootstrap percentil dessas médias. Colunas mean, lo, hi, n (nº de sementes)."""
    by = [by] if isinstance(by, str) else list(by)
    per = df.groupby(by + ["seed"])[col].mean()
    rng, q = np.random.default_rng(seed), [(100 - ci) / 2, 100 - (100 - ci) / 2]
    rows = {}
    for key, v in per.groupby(level=by):
        v = v.to_numpy()
        boot = rng.choice(v, (n_boot, len(v))).mean(1)
        lo, hi = np.percentile(boot, q)
        rows[key[0] if len(by) == 1 else key] = dict(mean=v.mean(), lo=lo, hi=hi, n=len(v))
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.names = by
    return out


def same_config(a, b):
    """As duas configs são iguais depois de passar pelo JSON (tupla = lista, np.int = int)?"""
    canon = lambda c: json.loads(json.dumps(to_builtin(c), sort_keys=True))
    return canon(a) == canon(b)


def to_builtin(x):
    """Tipos do NumPy → tipos do Python, para o JSON."""
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x
