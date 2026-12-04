# Hopfield clássica × Hopfield LIF: reativação, esquecimento e sincronia

![A Hopfield LIF em repouso, só com ruído, reativando as memórias 1, 5 e 7](docs/reativacao.gif)

*A rede final em repouso (6 s, só ruído Poisson, sem pista). À esquerda, os neurônios que dispararam nos últimos
50 ms, na cor da memória a que pertencem (cinza: fundo). No meio, a memória recuperada (m ≥ 0,5) e o m de cada uma.
À direita, o mapa de energia em 3D: as estrelas são as memórias e a bola é o estado da rede, projetado no mapa da
clássica com covariância (ilustração: a LIF não tem energia própria). Gerado por `python app/gif_readme.py`.*

Três memórias (dígitos 1, 5 e 7 do MNIST, 14×14, sem pixels em comum) numa Hopfield clássica e numa Hopfield com
neurônios LIF (Brian2). As memórias enfraquecem em ciclos; a cada ciclo medimos o repouso (reativações, taxa,
sincronia) e a recuperação com pista, e testamos H1–H3. Complemento do artigo, seção a seção: `TrabalhoFinal.ipynb`.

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
python run.py configs/esquecimento_g080.json               # o mesmo com γ = 0,80; idem _g060 … _g095, de 0,05 em 0,05 (robustez de γ, seção 3.2 do notebook)
python run.py configs/reativacao_classica.json              # H1: a clássica só com ruído (≈ 20 s)
python run.py configs/reativacao_classica_120.json          # H1 com as mesmas 120 oportunidades da LIF (≈ 1 min)
python run.py configs/reativacao_classica_cov.json          # H1 contra a clássica com covariância (≈ 2 min)
python run.py configs/ruido_tipos_lif.json                  # H1: a varredura de ν da LIF (robustez, ≈ 2 min)
python run.py configs/ruido_tipos_lif_justo.json            # Poisson × gaussiano pareado × gaussiano de média 0 (≈ 6 min)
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
`hebb01n`; a tabela sai de `nb.versoes()`) e `trios.csv` (os 120 trios da clássica, `nb.trios()`). Os comandos para refazê-las estão na seção Reproduzir do notebook.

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

As figuras do artigo: `python ../paper/figuras.py --final` grava as Figs. 2–10 em `paper/figs_final/`. Elas são geradas por `analise/notebook/figuras_artigo.py`, a mesma função que a seção "Figuras de impressão" do notebook usa (`nb.figura_artigo(nome)`), então a figura do notebook é a do PDF.

## Do artigo ao código

Onde cada parte dos Métodos (`../paper/artigo_final.tex`) está implementada. As linhas são as de 2026-11-28.

| No artigo | Código | Config |
|---|---|---|
| Memórias: 1, 5, 7; 14×14; traço ≥ 0,5; sem pixels comuns (11/16/15 neurônios) | `data.py` (`Data`) | `data.digits`, `threshold`, `disjoint` |
| Pista: metade de cima do traço, com corrente nos 300 ms do teste | `evaluator.py:125` (`half`), `model.py:236` | `cue.fraction`, `lif.cue_amp`, `lif.T` |
| Neurônio LIF, Poisson, pesos 0/1, inibição global, adaptação (Eq. 2) | `model.py` (`LIFBatch`, `hebb01`) | `lif.*`, `ext.*` |
| Recuperação m e leitura do teste (≥ 2 disparos nos últimos 100 ms) | `evaluator.py:46` (`overlap`), `model.py:250` | `lif.readout_*` |
| Evento: m ≥ 0,5 em ≥ 3 janelas de 25 ms, maior entre as memórias; R | `evaluator.py:61–99`, `run.py:46` | `metrics.thr`, `min_bins`, `bin` |
| r, S (≤ 10 ms), χ (janelas de 10 ms) | `evaluator.py:15–43` | `metrics.delta` |
| Escolha de G, k, d_a (grade) | `analise/notebook/simulacoes.py` (`exploracao`) | cache `results/guia/exploracao_6hz.csv` |
| Calibração: menor ν com mediana de R > 0 e de m ≥ 0,5 em c = 1; c₅₀ | `run.py:95–116` (`c50`, `pick_calibration`) | `configs/calibracao.json` |
| Esquecimento: c⁰ = c₅₀·f/γ⁸, quadrado latino, ciclos 0–8 (9–15 só nas figuras) | `run.py:152–172` (`c0_plan`, `latin_rows`, `design_cycle`) | `cycles.*` em `esquecimento(_longo).json` |
| Lembrada (m ≥ 0,5 no ciclo 8) e exclusão (m < 0,5 no ciclo 0) | `analise/hipoteses.py:13` (`fates`) | — |
| Controles: clássica ±1 e covariância (θ = 0,3·n_min(1−a)²/N) | `model.py` (`Hopfield`, `HopfieldCov`), `run.py:266–288` | `vanilla.*` |
| H1: ruído no campo das clássicas, 120 varreduras, σ mais favorável | `run.py:291–338`, `hipoteses.py:64` (`h1`) | `reativacao_classica_120`, `_cov` |
| H2/H3: AUC das médias dos ciclos 0–2; bootstrap de 2000 redes, percentil | `hipoteses.py:36–143` (`boot`, `h2`, `h2_strat`, `h3`, `h3_logit`) | — |
| Clopper–Pearson (H1) e Tab. 2 | `analise/notebook/tabelas.py:163–191` | — |

**De onde vêm os números do esquecimento.** c⁰ é calculado de trás para frente: no ciclo 8, c₈ = c₅₀·f = 0,28 / 0,40 / 0,52. c₅₀ = 0,40 é medido (calibração). Os fatores ±30% e o ciclo 8 são escolhas herdadas da v2; a calibração confirma que ficam fora da transição (m = 0,04 em c = 0,30; 0,92 em c = 0,50). Com γ = 0,90 (testado de 0,60 a 0,95, notebook 5.0), c⁰ = c₈ / 0,9⁸ = 0,65 / 0,93 / 1,21.

## Ressalvas metodológicas

Pontos que o código faz e que o artigo não detalha, ou que um revisor apontaria:

- **Grade de G, k, d_a:** rodada com o ν da calibração (6 Hz) e 5 sementes; as três memórias reativam em todas as sementes em 11 das 60 combinações. O ponto escolhido dá 2,8 memórias em média (o 1 falha numa semente) e é vizinho de uma falha: G = 360 com d_a = 0,25 reativa 1,2 memória.
- **Parâmetros e testes nas mesmas imagens:** a grade e a calibração usaram as 3 memórias dos testes. Por isso H1 é em parte consequência da construção.
- **"Aceso" muda de definição:** no repouso, ≥ 1 disparo numa janela de 25 ms; no teste com pista, ≥ 2 disparos nos últimos 100 ms.
- **Refratário:** a entrada Poisson e as sinapses continuam somando durante o período refratário (`model.py:153`).
- **Trio de dígitos:** o critério "menos pixels em comum" não está no pipeline. O trio vem fixo na config; `results/dados/trios.csv` e `nb.trios()` só mostram a comparação.
- **Critério de H3 frouxo:** o código dá H3 como apoiada se *qualquer* das duas diferenças (S − r ou S − c⁰) tiver IC acima de 0. Na Tab. 3, "H3 em 4 versões" junta 4 diferenças (S e χ contra r e c⁰) sem correção para comparações múltiplas. O mesmo vale para H2 (S, χ, R, r) e para as 7 versões.
- **H2 na mesma força:** o código dá um veredicto único ("não apoiada"). O "não (S) / indicativa (R)" da Tab. 2 do artigo foi escrito à mão. O grupo tem só 12 memórias, e as esquecidas são todas do dígito 1 (o menor), então o efeito pode ser do tamanho.
- **H2 é quase garantida pelo desenho:** o fator f decide o destino, e a força sozinha já separa (AUC 0,96).
- **Referência de H1 desigual:** as clássicas rodam só com as forças do ciclo 0 e com o σ escolhido por rede, entre 9 níveis. A LIF usa os ciclos 0–2. A alternância da covariância tem só 5 sorteios por rede. A ±1 com memórias esparsas falha por construção.
- **Covariância como referência justa:** κ = 0,3 (θ em `model.py`, `HopfieldCov`) põe o esquecimento do 5 e do 7 em c ≈ 0,40–0,43, perto do c₅₀ = 0,40 da LIF, mas o 1 é esquecido já em c ≈ 0,54. Por isso a comparação vale para a forma da curva (gradual × degraus), não para o momento do esquecimento. As clássicas não entram em H2/H3.
- **Independência:** o IC de Clopper–Pearson de H1 trata os 36 repousos como independentes, mas eles vêm de 12 redes. O valor por rede (12/12, [0,74; 1]) também está no artigo.
- **Pouca variabilidade:** as 12 redes diferem só na semente Poisson e na linha do quadrado latino; as 3 imagens são fixas.
