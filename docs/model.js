// Pure-JS forward pass for nanoinfer's GPT with a paged KV cache: the same math as
// src/nanoinfer/model_runner.py (prefill writes K/V for every token, decode writes the newest
// token's K/V and attends over positions gathered through the block table).
// tests/test_web_parity.py checks these logits against PyTorch.

export class TinyGPT {
  constructor(manifest, buffer) {
    this.cfg = manifest.config;
    this.chars = manifest.chars;
    this.stoi = new Map([...this.chars].map((c, i) => [c, i]));
    const f32 = new Float32Array(buffer);
    this.w = {};
    for (const [name, shape, offset] of manifest.tensors) {
      const n = shape.reduce((a, b) => a * b, 1);
      this.w[name] = f32.subarray(offset, offset + n);
    }
  }
  encode(s) { return [...s].filter((c) => this.stoi.has(c)).map((c) => this.stoi.get(c)); }
  decode(ids) { return ids.map((i) => this.chars[i]).join(""); }
}

const C = Math.sqrt(2 / Math.PI);
const gelu = (x) => 0.5 * x * (1 + Math.tanh(C * (x + 0.044715 * x * x * x)));

function layerNorm(x, g, b, out) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) { const d = x[i] - mean; v += d * d; }
  const inv = 1 / Math.sqrt(v / n + 1e-5);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * g[i] + b[i];
  return out;
}

// y = W x + b, with W in PyTorch Linear layout [out, in]
function linear(x, W, b, out) {
  const nin = x.length, nout = out.length;
  for (let o = 0; o < nout; o++) {
    let s = b ? b[o] : 0;
    const row = o * nin;
    for (let i = 0; i < nin; i++) s += W[row + i] * x[i];
    out[o] = s;
  }
  return out;
}

export class PagedRunner {
  // blocks: a BlockManager from engine.js (tables map seq.id -> block ids)
  constructor(model, blocks) {
    const c = model.cfg;
    this.m = model; this.bm = blocks;
    const slots = blocks.numBlocks * blocks.blockSize;
    this.k = Array.from({ length: c.n_layer }, () => new Float32Array(slots * c.n_embd));
    this.v = Array.from({ length: c.n_layer }, () => new Float32Array(slots * c.n_embd));
    const E = c.n_embd;
    this.buf = { h: new Float32Array(E), qkv: new Float32Array(3 * E), att: new Float32Array(E),
                 tmp: new Float32Array(E), fc: new Float32Array(4 * E), logits: new Float32Array(c.vocab_size),
                 scores: new Float32Array(c.block_size) };
  }
  slot(seq, p) { const bs = this.bm.blockSize; return this.bm.tables.get(seq.id)[Math.floor(p / bs)] * bs + (p % bs); }

  // run one token at position `pos` for `seq`, writing its K/V; returns logits if wantLogits
  token(seq, tokId, pos, wantLogits) {
    const { w, cfg } = this.m, E = cfg.n_embd, H = cfg.n_head, D = E / H, B = this.buf;
    const x = new Float32Array(E);
    for (let i = 0; i < E; i++) x[i] = w["wte.weight"][tokId * E + i] + w["wpe.weight"][pos * E + i];
    const mySlot = this.slot(seq, pos);
    const scale = 1 / Math.sqrt(D);
    for (let l = 0; l < cfg.n_layer; l++) {
      const p = `blocks.${l}.`;
      layerNorm(x, w[p + "ln1.weight"], w[p + "ln1.bias"], B.h);
      linear(B.h, w[p + "qkv.weight"], w[p + "qkv.bias"], B.qkv);
      const K = this.k[l], V = this.v[l];
      K.set(B.qkv.subarray(E, 2 * E), mySlot * E);
      V.set(B.qkv.subarray(2 * E, 3 * E), mySlot * E);
      for (let h = 0; h < H; h++) {
        let mx = -Infinity;
        for (let t = 0; t <= pos; t++) {
          const base = this.slot(seq, t) * E + h * D;
          let s = 0;
          for (let d = 0; d < D; d++) s += B.qkv[h * D + d] * K[base + d];
          s *= scale; B.scores[t] = s; if (s > mx) mx = s;
        }
        let z = 0;
        for (let t = 0; t <= pos; t++) { B.scores[t] = Math.exp(B.scores[t] - mx); z += B.scores[t]; }
        for (let d = 0; d < D; d++) B.att[h * D + d] = 0;
        for (let t = 0; t <= pos; t++) {
          const a = B.scores[t] / z, base = this.slot(seq, t) * E + h * D;
          for (let d = 0; d < D; d++) B.att[h * D + d] += a * V[base + d];
        }
      }
      linear(B.att, w[p + "proj.weight"], w[p + "proj.bias"], B.tmp);
      for (let i = 0; i < E; i++) x[i] += B.tmp[i];
      layerNorm(x, w[p + "ln2.weight"], w[p + "ln2.bias"], B.h);
      linear(B.h, w[p + "fc.weight"], w[p + "fc.bias"], B.fc);
      for (let i = 0; i < B.fc.length; i++) B.fc[i] = gelu(B.fc[i]);
      linear(B.fc, w[p + "out.weight"], w[p + "out.bias"], B.tmp);
      for (let i = 0; i < E; i++) x[i] += B.tmp[i];
    }
    if (!wantLogits) return null;
    layerNorm(x, w["ln_f.weight"], w["ln_f.bias"], B.h);
    return linear(B.h, w["wte.weight"], null, new Float32Array(cfg.vocab_size));
  }

  prefill(seq, tokens) {
    let logits = null;
    tokens.forEach((t, i) => { logits = this.token(seq, t, i, i === tokens.length - 1); });
    return logits;
  }
  decode(seq, tokens) { return this.token(seq, tokens[tokens.length - 1], tokens.length - 1, true); }
}

export function makeSampler(seed = 1) {
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return (logits, temperature = 0.8, topK = 20) => {
    if (temperature <= 0) { let best = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i; return best; }
    const idx = [...logits.keys()].sort((x, y) => logits[y] - logits[x]).slice(0, topK);
    const mx = logits[idx[0]];
    const p = idx.map((i) => Math.exp((logits[i] - mx) / temperature));
    let r = rnd() * p.reduce((s, x) => s + x, 0);
    for (let j = 0; j < idx.length; j++) { r -= p[j]; if (r <= 0) return idx[j]; }
    return idx[idx.length - 1];
  };
}
