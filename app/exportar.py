"""Exporta para o app da apresentação (app/apresentacao.html) o que o navegador não recalcula: as memórias, as
imagens originais, os planos PCA e os mapas de energia da clássica ±1 e da covariância (c = 1 e ao longo do
esquecimento da rede 101). Uso: python app/exportar.py  →  app/dados.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analise.graficos.base import COLORS                      # noqa: E402
from analise.graficos.classica import VanillaPlots            # noqa: E402
from analise.notebook.artigo import _mapa_cov                  # noqa: E402
from evaluator import Evaluator                                # noqa: E402
from model import Hopfield, HopfieldCov                        # noqa: E402

C50, GAMMA, FATORES, CICLOS = 0.40, 0.90, [1.0, 1.3, 0.7], 16   # rede 101: fatores por memória (dígitos 1, 5, 7)


def r(x, nd=3):
    """Lista com nd casas (NaN → None), para o JSON ficar pequeno."""
    a = np.asarray(x, float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a.ravel()] if a.ndim else round(float(a), nd)


def mapa(lab, net):
    """O plano PCA e os mapas de energia de uma clássica: c = 1 e cada ciclo do esquecimento (mesmo plano)."""
    VanillaPlots(lab)                                          # calcula lab.landscape()
    xc, yc, Z = lab.field
    c0 = C50 * np.array(FATORES) / GAMMA ** 8
    zs = []
    for n in range(CICLOS):
        net.set_strength(c0 * GAMMA ** n)
        zs.append(r(lab.energy_field(lab.energy)[2]))
    net.set_strength(1.0)
    P = lab.proj(np.zeros((1, lab.xi.shape[1])))               # o centro e os 2 PCs, a partir de proj
    eye = np.eye(lab.xi.shape[1])
    pcs = (lab.proj(eye) - P)                                  # (196, 2): proj(e_i) − proj(0)
    return dict(xc=r(xc), yc=r(yc), nx=len(xc), ny=len(yc), Z=r(Z), Zciclos=zs,
                pcs=r(pcs.T, 6), off=r(P[0], 6), estrelas=r(lab.proj(lab.xi), 3))


def main():
    cov, data, half = _mapa_cov()
    pm = Evaluator(Hopfield(data.xi), data, reps=cov.reps, **half)
    V = (data.xi + 1) / 2
    out = dict(
        N=int(data.xi.shape[1]), lado=14, digits=[int(d) for d in data.digits], xi=data.xi.astype(int).tolist(),
        imgs=[r(im, 2) for im in data.imgs], cores=COLORS[:3],
        cov=dict(a=float(V.mean()), theta=float(cov.net.theta)),
        c50=C50, gamma=GAMMA, fatores=FATORES, ciclos=CICLOS,
        sigma={"pm": 0.639, "cov": 0.01452},
        mapas={"pm": mapa(pm, pm.net), "cov": mapa(cov, cov.net)},
    )
    path = Path(__file__).with_name("dados.json")
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(path, f"{path.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
