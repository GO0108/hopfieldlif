// Os três modelos do trabalho, fiéis a final/model.py, para o app da apresentação (e testáveis no Node).
//   Classica("pm")  — Hopfield ±1:   W = Σ c ξξᵀ/N (diag 0), s_i ← sgn(W_i·s), E = −½ sᵀWs
//   Classica("cov") — covariância:   W = Σ c (V−a)(V−a)ᵀ/N, b = ΣW − 2θ (θ fixo), s_i ← sgn(W_i·s + b_i)
//   LIF             — Hopfield LIF:  τ dv/dt = μ − v − A + τ I_pista; v > 20 → 10 mV, A += d_a, refratário 2 ms
//                     (v preso em 10 mV; a entrada que chega no refratário se perde, como no Brian2);
//                     disparo de j soma G·W_ij − k em i após 1,5 ms; Poisson v += J·Poisson(C ν dt); dt = 0,1 ms
(function (root) {
  "use strict";

  // ---------------------------------------------------------------- aleatório com semente
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => {                                    // mulberry32
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let extra = null;
    u.gauss = () => {                                    // Box–Muller
      if (extra !== null) { const g = extra; extra = null; return g; }
      const r = Math.sqrt(-2 * Math.log(u() + 1e-12)), th = 2 * Math.PI * u();
      extra = r * Math.sin(th);
      return r * Math.cos(th);
    };
    u.poisson = (lam) => {                               // Knuth (λ pequeno)
      const L = Math.exp(-lam);
      let k = 0, p = 1;
      do { k++; p *= u(); } while (p > L);
      return k - 1;
    };
    u.perm = (arr) => {                                  // embaralha uma cópia
      const b = arr.slice();
      for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(u() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; }
      return b;
    };
    return u;
  }

  const membros = (xi) => xi.map((x) => x.map((v, i) => (v > 0 ? i : -1)).filter((i) => i >= 0));

  // overlap m = fração acesa dentro da memória − fração acesa fora, sem os presos (evaluator.overlap)
  function overlap(on, x, preso) {
    let dIn = 0, nIn = 0, dOut = 0, nOut = 0;
    for (let i = 0; i < x.length; i++) {
      if (preso && preso[i]) continue;
      if (x[i] > 0) { nIn++; dIn += on[i] ? 1 : 0; } else { nOut++; dOut += on[i] ? 1 : 0; }
    }
    return (nIn ? dIn / nIn : 0) - (nOut ? dOut / nOut : 0);
  }

  // a pista "metade de cima" da memória k (Evaluator.half): os primeiros round(n/2) +1 em ordem de linha
  function metade(x) {
    const on = x.map((v, i) => (v > 0 ? i : -1)).filter((i) => i >= 0);
    return on.slice(0, Math.round(on.length * 0.5));
  }

  // ---------------------------------------------------------------- clássicas (±1 e covariância)
  class Classica {
    constructor(xi, tipo, cov, seed = 1) {
      this.xi = xi; this.tipo = tipo; this.N = xi[0].length; this.P = xi.length;
      this.a = cov ? cov.a : 0; this.theta = cov ? cov.theta : 0;
      this.W = new Float64Array(this.N * this.N); this.b = new Float64Array(this.N);
      this.r = rng(seed);
      this.setForca([1, 1, 1]);
      this.reiniciar(new Int8Array(this.N).fill(-1), null);
    }
    setForca(c) {
      const { N, P, W, b } = this; this.c = c.slice(); W.fill(0);
      for (let m = 0; m < P; m++) {
        const v = this.xi[m].map((x) => (this.tipo === "cov" ? (x + 1) / 2 - this.a : x));
        for (let i = 0; i < N; i++) { if (!v[i]) continue; const vi = c[m] * v[i] / N; for (let j = 0; j < N; j++) W[i * N + j] += vi * v[j]; }
      }
      for (let i = 0; i < N; i++) W[i * N + i] = 0;
      for (let i = 0; i < N; i++) { let s = 0; for (let j = 0; j < N; j++) s += W[i * N + j]; b[i] = this.tipo === "cov" ? s - 2 * this.theta : 0; }
    }
    campo(i, s) { const { N, W } = this; let h = this.b[i]; for (let j = 0; j < N; j++) h += W[i * N + j] * s[j]; return h; }
    energia(s) {
      const { N, W, b } = this; let e = 0;
      for (let i = 0; i < N; i++) { if (!s[i]) continue; let h = 0; for (let j = 0; j < N; j++) h += W[i * N + j] * s[j]; e += -0.5 * s[i] * h - b[i] * s[i]; }
      return e;
    }
    // estado inicial s e os presos (Uint8Array ou null)
    reiniciar(s, preso) {
      this.s = Int8Array.from(s); this.preso = preso; this.ordem = []; this.mudou = false; this.varreduras = 0; this.parado = false;
    }
    // n atualizações assíncronas (ordem aleatória por varredura); sigma = ruído gaussiano no campo
    passo(n, sigma = 0) {
      for (let q = 0; q < n; q++) {
        if (!this.ordem.length) {
          if (this.varreduras > 0 && !this.mudou && sigma === 0) { this.parado = true; return; }
          const livres = []; for (let i = 0; i < this.N; i++) if (!(this.preso && this.preso[i])) livres.push(i);
          this.ordem = this.r.perm(livres); this.varreduras++; this.mudou = false;
        }
        const i = this.ordem.pop();
        const h = Math.round(this.campo(i, this.s) * 1e9) / 1e9 + (sigma ? sigma * this.r.gauss() : 0);
        const nv = h >= 0 ? 1 : -1;
        if (nv !== this.s[i]) { this.s[i] = nv; this.mudou = true; }
      }
    }
    m() { const on = Array.from(this.s, (v) => v > 0); return this.xi.map((x) => overlap(on, x, this.preso)); }
  }

  // ---------------------------------------------------------------- Hopfield LIF
  const LIF_PAR = { dt: 0.1, tau: 20, mu: 12, limiar: 20, reset: 10, refr: 2, atraso: 1.5, G: 360, k: 0.5, da: 0.5,
                    tauA: 300, C: 100, J: 0.5, nu: 6, pista: 1.2, bin: 25 };

  class LIF {
    constructor(xi, seed = 1, par = {}) {
      this.p = Object.assign({}, LIF_PAR, par); this.xi = xi; this.N = xi[0].length; this.P = xi.length;
      this.V = xi.map((x) => x.map((v) => (v > 0 ? 1 : 0)));
      this.grupo = new Int8Array(this.N).fill(-1);
      this.V.forEach((x, m) => x.forEach((v, i) => { if (v) this.grupo[i] = m; }));
      this.w = new Float64Array(this.N * this.N);
      this.nAtraso = Math.round(this.p.atraso / this.p.dt);
      this.r = rng(seed); this.setForca([1, 1, 1]); this.reiniciar();
    }
    setForca(c) {
      const { N, P, w, V } = this, { G, k } = this.p; this.c = c.slice();
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        let s = 0; for (let m = 0; m < P; m++) s += c[m] * V[m][i] * V[m][j];
        w[i * N + j] = i === j ? 0 : G * s / N - k;                 // w[pós, pré]
      }
    }
    reiniciar() {
      const { N } = this;
      this.v = new Float64Array(N).fill(this.p.mu); this.A = new Float64Array(N);
      this.refr = new Int32Array(N).fill(-1);                    // passo até o qual está refratário
      this.buf = Array.from({ length: this.nAtraso + 1 }, () => new Float64Array(N));
      this.t = 0; this.pista = new Uint8Array(N);
      this.disparos = [];                                         // [passo, neurônio] (o app guarda os últimos)
      this.binAtual = new Uint16Array(N); this.bins = [];          // contagem por neurônio em janelas de 25 ms
      this.mHist = []; this.eventos = []; this.corrida = [0, 0, 0];
    }
    passo() {
      const { N, p, v, A, refr, w } = this, dt = p.dt, t = this.t;
      const decA = Math.exp(-dt / p.tauA), lam = p.C * p.nu * 1e-3 * dt;
      // 1. integração (Euler); v congela no refratário, A decai sempre
      for (let i = 0; i < N; i++) {
        if (t > refr[i]) v[i] += dt * ((p.mu - v[i] - A[i]) / p.tau + (this.pista[i] ? p.pista : 0));
        A[i] *= decA;
      }
      // 2. limiar
      const disp = [];
      for (let i = 0; i < N; i++) if (t > refr[i] && v[i] > p.limiar) disp.push(i);
      // 3. sinapses que chegam agora (atraso) e entrada Poisson
      const slot = this.buf[t % this.buf.length];
      for (let i = 0; i < N; i++) {
        v[i] += slot[i] + p.J * this.r.poisson(lam); slot[i] = 0;
        if (t <= refr[i]) v[i] = p.reset;                         // no refratário a entrada se perde (como no Brian2)
      }
      const fut = this.buf[(t + this.nAtraso) % this.buf.length];
      for (const j of disp) for (let i = 0; i < N; i++) fut[i] += w[i * N + j];
      // 4. reset e adaptação
      const nRefr = Math.round(p.refr / dt);
      for (const i of disp) { v[i] = p.reset; A[i] += p.da; refr[i] = t + nRefr; this.binAtual[i]++; this.disparos.push([t, i]); }
      this.t++;
      if (this.t % Math.round(p.bin / dt) === 0) this.fecharJanela();
      return disp;
    }
    // fecha a janela de 25 ms: m_k (aceso = disparou na janela) e o critério de evento (≥ 0,5, maior, ≥ 3 janelas)
    fecharJanela() {
      const on = Array.from(this.binAtual, (c) => c > 0);
      const m = this.xi.map((x) => overlap(on, x, null));
      this.mHist.push(m); this.bins.push(this.binAtual); this.binAtual = new Uint16Array(this.N);
      if (this.bins.length > 4) this.bins.shift();
      const tFim = this.t * this.p.dt / 1000;
      for (let k = 0; k < this.P; k++) {
        const outro = Math.max(...m.filter((_, j) => j !== k));
        if (m[k] >= 0.5 && m[k] > outro) {
          this.corrida[k]++;
          if (this.corrida[k] === 3) this.eventos.push({ k, ini: tFim - 3 * this.p.bin / 1000, fim: tFim });
          else if (this.corrida[k] > 3) this.eventos[this.eventos.length - 1].fim = tFim;
        } else this.corrida[k] = 0;
      }
    }
    // estado lido: aceso = ≥ minimo disparos nas últimas 4 janelas (100 ms)
    estado(minimo = 2) {
      const tot = new Uint16Array(this.N);
      for (const b of this.bins) for (let i = 0; i < this.N; i++) tot[i] += b[i];
      for (let i = 0; i < this.N; i++) tot[i] += this.binAtual[i];
      return Array.from(tot, (c) => (c >= minimo ? 1 : -1));
    }
    m(preso = null) { const s = this.estado(2); return this.xi.map((x) => overlap(s.map((v) => v > 0), x, preso)); }
    rodar(ms) { const n = Math.round(ms / this.p.dt); for (let q = 0; q < n; q++) this.passo(); }
  }

  const api = { rng, overlap, metade, membros, Classica, LIF, LIF_PAR };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Modelos = api;
})(typeof window !== "undefined" ? window : globalThis);
