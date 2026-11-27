import json

import pandas as pd
import pytest

from utils import DEFAULT_CONFIG, load_config


def test_config_herda_default(tmp_path):
    p = tmp_path / "exp.json"
    p.write_text(json.dumps({"name": "exp", "lif": {"gain": 5}}))
    cfg = load_config(p)
    assert cfg["lif"]["gain"] == 5
    assert cfg["lif"]["sigma"] == load_config(DEFAULT_CONFIG)["lif"]["sigma"]


def test_seed_of_determinista_e_distinta():
    from utils import seed_of
    assert seed_of(100, 3, "rest", 1) == seed_of(100, 3, "rest", 1)
    keys = [(s, c, k, j) for s in (100, 101) for c in range(9) for k in ("rest", "test") for j in range(8)]
    seeds = [seed_of(*k) for k in keys]
    assert len(set(seeds)) == len(keys)
    assert all(isinstance(s, int) and 0 <= s < 2**31 for s in seeds)
    assert seed_of(1, 23) != seed_of(12, 3)                        # chaves não se confundem ao juntar


@pytest.fixture
def cfg():
    return load_config(DEFAULT_CONFIG)


def counting_fn():
    calls = []

    def fn(cfg):
        calls.append(1)
        return {"tab": pd.DataFrame({"a": [1, 2], "b": [0.5, 0.25]})}
    return fn, calls


def test_run_or_load_chama_uma_vez(tmp_path, cfg):
    from run import run_or_load
    fn, calls = counting_fn()
    first = run_or_load(tmp_path / "exp", cfg, fn)
    second = run_or_load(tmp_path / "exp", cfg, fn)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first["tab"], second["tab"])
    assert (tmp_path / "exp" / "config.json").exists()


def test_config_diferente_erro(tmp_path, cfg):
    from run import run_or_load
    fn, calls = counting_fn()
    run_or_load(tmp_path / "exp", cfg, fn)
    other = json.loads(json.dumps(cfg))
    other["lif"]["gain"] = 99
    with pytest.raises(ValueError):
        run_or_load(tmp_path / "exp", other, fn)
    run_or_load(tmp_path / "exp", other, fn, recompute=True)
    assert len(calls) == 2
    assert json.loads((tmp_path / "exp" / "config.json").read_text())["lif"]["gain"] == 99


def test_pasta_incompleta_recalcula(tmp_path, cfg):
    from run import run_or_load
    (tmp_path / "exp" / "tables").mkdir(parents=True)             # rodada que caiu antes do config.json
    fn, calls = counting_fn()
    run_or_load(tmp_path / "exp", cfg, fn)
    assert len(calls) == 1


def _square(x):
    return x * x


def test_pmap_na_ordem():
    from utils import pmap
    jobs = [(_square, (k,)) for k in range(5)]
    assert pmap(jobs, workers=1) == [0, 1, 4, 9, 16]
    assert pmap(jobs, workers=2) == [0, 1, 4, 9, 16]
    assert pmap([], workers=2) == []


def test_seed_boot_media_por_semente():
    """IC de 95% por semente: primeiro a média de cada semente, depois o bootstrap entre sementes."""
    import pandas as pd
    from utils import seed_boot
    df = pd.DataFrame(dict(g=[0] * 4 + [1] * 4, seed=[1, 1, 1, 2, 1, 2, 3, 4], y=[0, 0, 0, 1, 2, 2, 2, 2]))
    out = seed_boot(df, "g", "y")
    assert out.loc[0, "mean"] == 0.5                       # média das sementes (0 e 1), não das linhas (0,25)
    assert out.loc[0, "lo"] <= 0.5 <= out.loc[0, "hi"] and out.loc[0, "n"] == 2
    assert out.loc[1, ["mean", "lo", "hi"]].tolist() == [2, 2, 2]   # sem variação entre sementes: IC de largura 0
    assert out.equals(seed_boot(df, "g", "y"))             # determinista


