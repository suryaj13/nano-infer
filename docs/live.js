import { BlockManager, OutOfBlocks, Scheduler, Sequence } from "./engine.js";
import { PagedRunner, TinyGPT, makeSampler } from "./model.js";

const $ = (id) => document.getElementById(id);
const BLOCK = 16;
const NAMES = ["ROMEO", "JULIET", "KING RICHARD III", "GLOUCESTER", "First Citizen", "MENENIUS",
  "CORIOLANUS", "DUKE VINCENTIO", "ISABELLA", "LUCIO", "PETRUCHIO", "KATHARINA", "QUEEN ELIZABETH",
  "BUCKINGHAM", "HENRY BOLINGBROKE", "JOHN OF GAUNT", "LEONTES", "PAULINA", "NURSE", "MERCUTIO",
  "BENVOLIO", "CLARENCE", "LADY ANNE", "SICINIUS", "VOLUMNIA", "ANGELO", "ESCALUS", "TRANIO"];
const OPENERS = ["", "O ", "My lord, ", "What ", "I pray you, ", "Good ", "Come, ", "Nay, ", "Now ", "Why, "];
let model = null, sim = null, raf = 0, policy = "continuous", runId = 0, speed = "watch", frame = 0;
const results = {};

// -- controls -----------------------------------------------------------------------------
function ctl() {
  const v = { n: +$("n").value, bs: +$("bs").value, kv: +$("kv").value, temp: +$("temp").value };
  $("v-n").textContent = v.n; $("v-bs").textContent = v.bs; $("v-kv").textContent = v.kv;
  $("v-temp").textContent = v.temp.toFixed(1);
  $("kv-tok").textContent = `${v.kv} × 16 = ${(v.kv * BLOCK).toLocaleString()} token slots`;
  return v;
}
["n", "bs", "kv", "temp"].forEach((k) => $(k).addEventListener("input", ctl));
document.querySelectorAll("#policy button").forEach((b) => b.addEventListener("click", () => {
  policy = b.dataset.p;
  document.querySelectorAll("#policy button").forEach((x) => x.classList.toggle("on", x === b));
}));
document.querySelectorAll("#speed button").forEach((b) => b.addEventListener("click", () => {
  speed = b.dataset.s;
  document.querySelectorAll("#speed button").forEach((x) => x.classList.toggle("on", x === b));
}));
$("run").addEventListener("click", () => start());
$("stop").addEventListener("click", () => stop());
$("add").addEventListener("click", () => addMine());
$("mine").addEventListener("keydown", (e) => e.key === "Enter" && addMine());

// -- requests -------------------------------------------------------------------------------
function makeRequests(n, seed) {
  let a = seed * 7919 + 13;
  const rnd = () => ((a = (a * 1103515245 + 12345) % 2147483648) / 2147483648);
  return Array.from({ length: n }, () => {
    const text = `${NAMES[Math.floor(rnd() * NAMES.length)]}:\n${OPENERS[Math.floor(rnd() * OPENERS.length)]}`;
    const out = Math.min(Math.floor(-Math.log(1 - rnd()) * 70) + 12, 200);  // long-tailed lengths
    return { text, out };
  });
}

function newReq(r) {
  const ids = model.encode(r.text);
  const seq = new Sequence(ids.length, Math.min(r.out, model.cfg.block_size - ids.length));
  return { seq, text: r.text, tokens: ids, gen: "", status: "wait", preempted: 0, el: null };
}

// -- serving loop ---------------------------------------------------------------------------
function start() {
  stop();
  const v = ctl();
  runId += 1;
  const bm = new BlockManager(v.kv, BLOCK);
  const reqs = makeRequests(v.n, 1).map(newReq);  // same workload every run, so policies compare fairly
  const need = Math.max(...reqs.map((r) => Math.ceil((r.tokens.length + r.seq.maxNewTokens) / BLOCK)));
  if (need > v.kv) { showDone(`KV cache too small: the longest request alone needs ${need} blocks.`, true); return; }
  sim = { v, bm, reqs, byId: new Map(reqs.map((r) => [r.seq.id, r])), runner: new PagedRunner(model, bm),
          sample: makeSampler(7), policy, passes: 0, fill: 0, decodes: 0, tokens: 0, ms: 0,
          flash: new Map(), done: false, error: null };
  if (policy === "continuous") {
    sim.sched = new Scheduler(bm, v.bs, 4096);
    reqs.forEach((r) => sim.sched.add(r.seq));
  } else {
    sim.groups = [];
    for (let i = 0; i < reqs.length; i += v.bs) sim.groups.push(reqs.slice(i, i + v.bs));
    sim.group = null;
  }
  $("done").style.display = "none";
  renderStreams(true);
  $("run").disabled = true; $("stop").disabled = false;
  loop();
}

function stop() { cancelAnimationFrame(raf); if (sim) sim.done = true; $("run").disabled = !model; $("stop").disabled = true; }

function addMine() {
  const text = $("mine").value.trim();
  if (!text || !model) return;
  $("mine").value = "";
  if (!sim || sim.done) { start(); }
  const r = newReq({ text: text.endsWith("\n") ? text : `${text}\n`, out: 120 });
  r.mine = true;
  sim.reqs.push(r); sim.byId.set(r.seq.id, r);
  if (sim.policy === "continuous") sim.sched.add(r.seq);
  else sim.groups.push([r]);
  renderStreams(true);
}

function emit(r, tok) {
  r.tokens.push(tok);
  r.gen += model.chars[tok];
  sim.tokens += 1;
}

function stepContinuous() {
  const { sched, runner, sample, v } = sim;
  const batch = sched.schedule();
  for (const s of batch.preempted) {
    const r = sim.byId.get(s.id); r.status = "pre"; r.preempted += 1;
    for (const b of sim.lastTables?.get(s.id) || []) sim.flash.set(b, sim.passes);
  }
  if (batch.prefill.length) {
    for (const s of batch.prefill) {
      const r = sim.byId.get(s.id);
      const logits = runner.prefill(s, r.tokens);
      r.status = "run";
      r.pending = sample(logits, v.temp);
    }
  } else {
    for (const s of batch.decode) {
      const r = sim.byId.get(s.id);
      r.pending = sample(runner.decode(s, r.tokens), v.temp);
    }
    sim.fill += batch.decode.length / v.bs; sim.decodes += 1;
  }
  const seqs = batch.prefill.length ? batch.prefill : batch.decode;
  for (const s of seqs) emit(sim.byId.get(s.id), sim.byId.get(s.id).pending);
  sched.update(batch);
  for (const s of seqs) if (s.done) sim.byId.get(s.id).status = "done";
  sim.lastTables = new Map([...sim.bm.tables].map(([k, b]) => [k, [...b]]));
  if (!sched.hasWork) sim.done = true;
}

function stepStatic() {
  const { bm, runner, sample, v } = sim;
  if (!sim.group) {
    if (!sim.groups.length) { sim.done = true; return; }
    sim.group = sim.groups.shift();
    try {
      for (const r of sim.group) bm.allocate(r.seq);
    } catch (e) { sim.error = e; sim.done = true; return; }
    for (const r of sim.group) {  // the whole group prefills together
      r.status = "run";
      emit(r, sample(runner.prefill(r.seq, r.tokens), v.temp));
      r.seq.append();
      if (r.seq.done) r.status = "done";
    }
    return;
  }
  try {
    for (const r of sim.group) bm.appendSlot(r.seq);
  } catch (e) { sim.error = e; sim.done = true; return; }
  // every row computes, including finished ones (padding): that's the cost of static batching
  const toks = sim.group.map((r) => sample(runner.decode(r.seq, r.tokens), v.temp));
  sim.group.forEach((r, i) => {
    if (r.seq.done) return;
    emit(r, toks[i]); r.seq.append();
    if (r.seq.done) r.status = "done";
  });
  sim.fill += sim.group.filter((r) => r.status !== "done").length / v.bs; sim.decodes += 1;
  if (sim.group.every((r) => r.seq.done)) { sim.group.forEach((r) => bm.free(r.seq)); sim.group = null; }
}

function loop() {
  const tick = () => {
    if (!sim || sim.done) return;
    frame += 1;
    const budget = speed === "max" ? 28 : 0, passes = speed === "fast" ? 4 : (frame % 3 === 0 ? 1 : 0);
    const t0 = performance.now();
    let n = 0;
    while (!sim.done && (budget ? performance.now() - t0 < budget : n < passes)) {
      try { sim.policy === "continuous" ? stepContinuous() : stepStatic(); }
      catch (e) { sim.error = e; sim.done = true; }
      sim.passes += 1; n += 1;
    }
    sim.ms += performance.now() - t0;
    render();
    if (sim.done) finish(); else raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
}

function finish() {
  $("run").disabled = false; $("stop").disabled = true; $("run").textContent = "▶ serve again";
  if (sim.error) {
    const oom = sim.error instanceof OutOfBlocks;
    showDone(oom ? `static batching ran out of KV memory: it has no way to preempt, so with ${sim.v.kv} blocks it can't fit a batch of ${sim.v.bs}. continuous batching handles the same cache by preempting and recomputing.` : `error: ${sim.error.message}`, true);
    return;
  }
  const tps = sim.tokens / (sim.ms / 1000);
  const key = `${sim.v.n}/${sim.v.bs}/${sim.v.kv}`;
  results[key] = { ...(results[key] || {}), [sim.policy]: tps };
  const other = results[key][sim.policy === "continuous" ? "static" : "continuous"];
  let msg = `${sim.policy} batching served ${sim.reqs.length} requests: <b>${sim.tokens.toLocaleString()}</b> tokens in ${(sim.ms / 1000).toFixed(1)}s = <b>${tps.toFixed(0)} tok/s</b> in your browser, ${sim.passes.toLocaleString()} forward passes.`;
  if (other) {
    const c = results[key].continuous, s = results[key].static;
    msg += ` Same settings: continuous <b>${c.toFixed(0)}</b> vs static <b style="color:var(--orange)">${s.toFixed(0)}</b> tok/s → <b>${(c / s).toFixed(2)}x</b>.`;
  } else msg += ` Now switch to ${sim.policy === "continuous" ? "static" : "continuous"} batching and run it again to compare.`;
  showDone(msg);
}
function showDone(html, bad = false) {
  $("done").style.display = "block"; $("done").innerHTML = html;
  $("done").style.borderColor = bad ? "#f8514966" : ""; $("done").style.background = bad ? "#2a1214" : "";
}

// -- rendering ------------------------------------------------------------------------------
const hue = (id) => (id * 137.508) % 360;
function renderStreams(rebuild) {
  const box = $("streams");
  if (rebuild) {
    box.innerHTML = "";
    for (const r of sim.reqs) {
      r.el = document.createElement("div");
      r.el.className = "stream";
      r.el.style.setProperty("--c", `hsl(${hue(r.seq.id)} 70% 58%)`);
      r.el.innerHTML = `<div class="hd"><span>req ${r.seq.id % 1000}${r.mine ? " · yours" : ""}</span><span class="st"></span></div><span class="pr"></span><span class="gen"></span>`;
      r.el.querySelector(".pr").textContent = r.text;
      box.appendChild(r.el);
    }
  }
  const rank = { run: 0, pre: 1, wait: 2, done: 3 };
  const order = [...sim.reqs].filter((r) => r.el).sort((a, b) => rank[a.status] - rank[b.status] || a.seq.id - b.seq.id);
  const key = order.map((r) => r.seq.id).join(",");
  if (key !== sim.orderKey) { sim.orderKey = key; for (const r of order) box.appendChild(r.el); }
  for (const r of sim.reqs) {
    if (!r.el) continue;
    r.el.className = `stream ${r.status}`;
    r.el.querySelector(".gen").textContent = r.gen;
    r.el.querySelector(".st").textContent = r.status === "done" ? `✓ ${r.gen.length} tok` : r.status === "pre" ? `preempted ×${r.preempted}` : r.status === "run" ? `${r.gen.length}/${r.seq.maxNewTokens}` : "waiting";
  }
}

function fit(cv) {
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = +cv.getAttribute("height");
  if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w, h];
}
function drawKV() {
  const [ctx, W, H] = fit($("kvc"));
  ctx.fillStyle = "#161b22"; ctx.fillRect(0, 0, W, H);
  const n = sim ? sim.v.kv : +$("kv").value;
  const cols = Math.ceil(Math.sqrt(n * W / H)), cell = Math.min(W / cols, H / Math.ceil(n / cols)), gap = cell > 8 ? 1.5 : 0.7;
  const owner = new Int32Array(n).fill(-1);
  if (sim) for (const [sid, blocks] of sim.bm.tables) for (const b of blocks) owner[b] = sid;
  for (let i = 0; i < n; i++) {
    const fl = sim ? sim.flash.get(i) : undefined;
    ctx.fillStyle = fl !== undefined && sim.passes - fl < 8 ? "#f85149" : owner[i] < 0 ? "#2b3038" : `hsl(${hue(owner[i])} 70% 58%)`;
    ctx.fillRect((i % cols) * cell + gap, Math.floor(i / cols) * cell + gap, cell - 2 * gap, cell - 2 * gap);
  }
}
function render() {
  drawKV();
  if (!sim) return;
  renderStreams(false);
  const used = sim.bm.numBlocks - sim.bm.numFree;
  $("s-tps").textContent = sim.ms ? (sim.tokens / (sim.ms / 1000)).toFixed(0) : "–";
  $("s-pass").textContent = sim.passes.toLocaleString();
  $("s-fill").textContent = `batch fill ${sim.decodes ? Math.round((100 * sim.fill) / sim.decodes) : 0}%`;
  $("s-kv").textContent = `${Math.round((100 * used) / sim.bm.numBlocks)}%`;
  $("s-kv2").textContent = `${used} / ${sim.bm.numBlocks} blocks`;
  $("s-pre").textContent = sim.sched ? sim.sched.numPreemptions : "n/a";
  const fin = sim.reqs.filter((r) => r.status === "done").length;
  $("s-fin").textContent = `${fin} / ${sim.reqs.length}`;
  const running = sim.reqs.filter((r) => r.status === "run").length;
  $("s-q").textContent = `waiting ${sim.reqs.length - fin - running} · running ${running}`;
}

// -- boot -----------------------------------------------------------------------------------
ctl(); drawKV();
const [manifest, weights] = await Promise.all([fetch("model/manifest.json").then((r) => r.json()), fetch("model/weights.bin").then((r) => r.arrayBuffer())]);
model = new TinyGPT(manifest, weights);
$("loading").textContent = `model ready: ${(weights.byteLength / 4 / 1e6).toFixed(2)}M floats · ${manifest.config.n_layer} layers · trained ${manifest.meta.steps} steps, val loss ${manifest.meta.val_loss}`;
$("run").disabled = false; $("add").disabled = false;
start();
window.__live = { get sim() { return sim; } };
