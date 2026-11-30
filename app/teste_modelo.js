// Confere os modelos JS contra os resultados do trabalho: node app/teste_modelo.js
const M = require("./modelo.js");
const d = require("./dados.json");
const fmt = (a) => a.map((x) => x.toFixed(2)).join(" / ");
// clássicas: meia pista presa, sem ruído
for (const tipo of ["pm", "cov"]) {
  const res = [];
  for (let k = 0; k < 3; k++) {
    const net = new M.Classica(d.xi, tipo, d.cov, 7);
    const s = new Int8Array(d.N).fill(-1), preso = new Uint8Array(d.N);
    for (const i of M.metade(d.xi[k])) { s[i] = 1; preso[i] = 1; }
    net.reiniciar(s, preso); for (let q = 0; q < 40 && !net.parado; q++) net.passo(d.N);
    res.push(net.m()[k]);
  }
  console.log(`clássica ${tipo}: m com meia pista (1/5/7) = ${fmt(res)}`);
}
// LIF: repouso de 3 s, c = 1
const N = d.N, mem = d.xi.map((x) => x.map((v, i) => (v > 0 ? i : -1)).filter((i) => i >= 0)).flat();
for (const seed of [1, 2, 3]) {
  const net = new M.LIF(d.xi, seed); net.rodar(3000);
  const nMem = new Set(net.eventos.map((e) => e.k)).size;
  let sm = 0, sb = 0; for (const [, i] of net.disparos) (mem.includes(i) ? sm++ : sb++);
  console.log(`LIF repouso seed ${seed}: ${net.eventos.length} eventos, ${nMem} memórias, r_mem ${(sm / mem.length / 3).toFixed(1)} Hz, r_fundo ${(sb / (N - mem.length) / 3).toFixed(2)} Hz`);
}
// LIF com pista (0,3 s, meia pista com corrente o tempo todo), c = 1 e c = 0,28
for (const c of [1, 0.28]) {
  const res = [];
  for (let k = 0; k < 3; k++) {
    const net = new M.LIF(d.xi, 10 + k); net.setForca([c, c, c]);
    const preso = new Uint8Array(N); for (const i of M.metade(d.xi[k])) { net.pista[i] = 1; preso[i] = 1; }
    net.rodar(300); res.push(net.m(preso)[k]);
  }
  console.log(`LIF pista c = ${c}: m (1/5/7) = ${fmt(res)}`);
}
