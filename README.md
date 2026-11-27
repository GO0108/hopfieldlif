# Hopfield clássica × Hopfield LIF: reativação, esquecimento e sincronia

Três memórias (dígitos 1, 5 e 7 do MNIST, 14×14, sem pixels em comum) numa Hopfield clássica e numa Hopfield com
neurônios LIF (Brian2). As memórias enfraquecem em ciclos; a cada ciclo medimos o repouso (reativações, taxa,
sincronia) e a recuperação com pista, e testamos H1–H3. Guia de tudo: `TrabalhoFinal.ipynb`.

## A rede LIF

196 neurônios LIF, um por pixel, sem neurônios inibitórios:

$$\tau_m\frac{du_i}{dt} = -(u_i - u_{rest}) - A_i + \tau_m\Big[I^{pista}_i + \sum_{j\ne i}(G\,W_{ij} - k)\sum\delta(t - d - t_j) + J_{ext}\sum\delta(t - t^{ext}_i)\Big]$$

- **Pesos 0/1:** $W_{ij} = \frac1N\sum_m c_m \xi^m_i \xi^m_j$, só dentro de cada memória; ganho $G = 360$.
- **Inibição global:** cada disparo tira $k = 0{,}5$ mV de todos os outros neurônios.
- **Entrada Poisson:** 100 fontes por neurônio, 0,5 mV cada, a $\nu_{ext}$ (calibrado: 6 Hz).
- **Adaptação:** $A_i \to A_i + d_a$ a cada disparo ($d_a = 0{,}5$ mV), decai com $\tau_a = 300$ ms.
- $u_{rest} = 12$, limiar 20, reset 10 mV; $\tau_m = 20$ ms; refratário 2 ms; atraso $d = 1{,}5$ ms.

## Instalar

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## Treinar

Cada comando grava `results/<experimento>/tables/` e não roda de novo se a config não mudou (`--recompute` força).

```bash
python run.py configs/calibracao.json                       # calibração: ν_ext e c₅₀ (≈ 2 min)
python run.py configs/ruido_ganho_fixo.json                 # linha de base ±1 sem inibição (≈ 10 min)
python run.py configs/esquecimento.json                     # 12 redes × 9 ciclos, LIF e clássica ±1 (≈ 4 min; usa a calibração)
python run.py configs/esquecimento_classica_cov.json        # esquecimento da clássica com covariância (≈ 10 s)
python run.py configs/reativacao_classica.json              # H1: a clássica só com ruído (≈ 20 s)
python run.py configs/reativacao_classica_120.json          # H1 com as mesmas 120 oportunidades da LIF (≈ 1 min)
python run.py configs/reativacao_classica_cov.json          # H1 contra a clássica com covariância (≈ 2 min)
python run.py configs/ruido_tipos_lif.json                  # H1: a varredura de ν da LIF (robustez, ≈ 2 min)
```

## Inferir e visualizar

```bash
jupyter nbconvert --to notebook --execute --inplace TrabalhoFinal.ipynb   # ≈ 10 min com os caches
pytest
```

O notebook lê as tabelas de `results/` e simula na hora o que mostra (repousos curtos, testes de uma rede). Caches:
`results/guia/` (repousos, varreduras) e `results/animacoes/` (GIFs); apague um arquivo para refazê-lo.
`results/dados/` é pronto: `versoes.csv` (Tab. 3, as 6 outras versões das memórias, rodadas à parte com as configs
`configs/versoes/*_l03` … `*_28g`; em 28×28, G = 30, k = 0,1 mV e pesos
`hebb01n`; a tabela sai de `nb.versoes()`) e `trios.csv` (os 120 trios da clássica, `nb.trios()`). Os comandos para refazê-las estão na seção 8 do notebook.

## Arquivos

```
data.py        as memórias: MNIST → 14×14 → traço ≥ 0,5, sem pixels compartilhados (e outras versões)
model.py       Hopfield (±1), HopfieldCov (covariância), LIFBatch (LIFs em Brian2: inibição global, Poisson, adaptação), HopfieldLIF
evaluator.py   métricas: m, r, S, χ, eventos de reativação
run.py         treino: protocolos calibrate_noise, cycles, classic_noise, classic_cycles, lif_noise (CLI acima)
utils.py       config, sementes, paralelismo, bootstrap
analise/
  hipoteses.py   H1–H3: destino das memórias, bootstrap por rede, AUC, regressão logística
  graficos/      figuras base: base (cores, rede em círculo, memórias), classica, lif, resultados
  notebook/      o que o TrabalhoFinal.ipynb usa (`from analise import notebook as nb`):
                 comum (caminhos, caches, GIFs), simulacoes, conceitos, animacoes, tabelas, artigo
configs/       default.json (todos os parâmetros), um JSON por experimento e versoes/ (as 6 outras versões das memórias, Tab. 3)
results/       tabelas, caches e GIFs
tests/
```

As figuras do artigo: `python ../paper/figuras.py` (usa `analise/`).
