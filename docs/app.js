import { makeContinuous, runStatic, stepContinuous, workload } from "./engine.js";

const $ = (id) => document.getElementById(id);
const C = { bg: "#161b22", free: "#2b3038", grid: "#30363d", muted: "#8b949e", green: "#3fb950",
            orange: "#f0883e", blue: "#58a6ff", red: "#f85149", wait: "#3a404a" };
const BLOCK = 16;
let README = null;
let preset = "readme";
let state = null;
let raf = null;

// -- controls -------------------------------------------------------------------------
const ctl = ["n", "out", "seed", "bs", "kv", "sp"];
function readCtl() {
  const v = Object.fromEntries(ctl.map((k) => [k, +$(k).value]));
  $("v-n").textContent = v.n; $("v-out").textContent = v.out; $("v-seed").textContent = v.seed;
  $("v-bs").textContent = v.bs; $("v-kv").textContent = v.kv; $("v-sp").textContent = `${v.sp}x`;
  $("kv-tok").textContent = `${v.kv} × 16 = ${(v.kv * BLOCK).toLocaleString()} token slots`;
  document.querySelectorAll(".custom-only").forEach((el) => { el.style.display = preset === "custom" ? "" : "none"; });
  return v;
}
ctl.forEach((k) => $(k).addEventListener("input", () => { readCtl(); if (k !== "sp") reset(); }));
document.querySelectorAll("#preset button").forEach((b) => b.addEventListener("click", () => {
  preset = b.dataset.p;
  document.querySelectorAll("#preset button").forEach((x) => x.classList.toggle("on", x === b));
  readCtl(); reset();
}));
$("run").addEventListener("click", () => run());
$("pause").addEventListener("click", () => {
  if (!state) return;
  state.paused = !state.paused;
  $("pause").textContent = state.paused ? "resume" : "pause";
  if (!state.paused) loop();
});
$("reset").addEventListener("click", () => reset());

// -- simulation -----------------------------------------------------------------------
function rolling(xs, w = 25) {
  const out = []; let acc = 0;
  xs.forEach((x, i) => { acc += x - (i >= w ? xs[i - w] : 0); out.push(acc / Math.min(i + 1, w)); });
  return out;
}

function build() {
  const v = readCtl();
  const reqs = preset === "readme" ? README : workload(v.n, v.seed, v.out);
  const need = Math.max(...reqs.map(([p, o]) => Math.ceil((p + o) / BLOCK)));
  if (need > v.kv) {
    $("err").style.display = "block";
    $("err").textContent = `KV cache too small: the longest request needs ${need} blocks on its own. Raise KV cache blocks to at least ${need}.`;
    return null;
  }
  $("err").style.display = "none";
  const sim = makeContinuous(reqs, v.bs, v.kv, BLOCK);
  const seqs = [...sim.sched.waiting];
  const stat = runStatic(reqs, v.bs);
  return {
    v, reqs, sim, seqs, stat, staticRoll: rolling(stat.active), active: [], contRoll: [],
    status: new Map(seqs.map((s) => [s.id, "w"])), preemptedAt: new Map(), finished: 0,
    tokens: 0, pass: 0, log: [], paused: false, done: false, flash: new Map(),
  };
}

function step(st) {
  const batch = stepContinuous(st.sim);
  st.pass += 1;
  const seqs = batch.prefill.length ? batch.prefill : batch.decode;
  st.tokens += seqs.length;
  st.active.push(batch.decode.length);
  const w = 25, n = st.active.length;
  const prev = st.contRoll.length ? st.contRoll[n - 2] * Math.min(n - 1, w) : 0;
  st.contRoll.push((prev + batch.decode.length - (n > w ? st.active[n - 1 - w] : 0)) / Math.min(n, w));
  if (batch.prefill.length) {
    batch.prefill.forEach((s) => st.status.set(s.id, "r"));
    if (batch.prefill.length > 1 || st.log.length < 3) push(st, `pass ${st.pass} · prefill ${batch.prefill.length} new seq${batch.prefill.length > 1 ? "s" : ""}`, "a");
  }
  for (const s of batch.preempted) {
    st.status.set(s.id, "w"); st.preemptedAt.set(s.id, st.pass);
    for (const b of st.sim.bm.tables.get(s.id) || []) st.flash.set(b, st.pass);
    push(st, `pass ${st.pass} · out of blocks → preempt seq ${s.id} (${s.outLen} tokens done, will recompute)`, "p");
  }
  for (const s of seqs) {
    if (s.done && st.status.get(s.id) !== "f") {
      st.status.set(s.id, "f"); st.finished += 1;
      if (Math.random() < 0.12) push(st, `pass ${st.pass} · seq ${s.id} finished (${s.outLen} tokens), blocks freed`, "f");
    }
  }
  if (!st.sim.sched.hasWork) st.done = true;
}

function push(st, msg, cls) { st.log.push([msg, cls]); if (st.log.length > 5) st.log.shift(); }

// -- drawing --------------------------------------------------------------------------
function fit(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = +cv.getAttribute("height");
  if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w, h];
}
const hue = (id) => (id * 137.508) % 360;

function drawKV(st) {
  const [ctx, W, H] = fit($("kvc"));
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);
  const n = st ? st.v.kv : +$("kv").value;
  const cols = Math.ceil(Math.sqrt(n * W / H)), rows = Math.ceil(n / cols);
  const cell = Math.min(W / cols, H / rows), gap = cell > 7 ? 1.5 : 0.6;
  const owner = new Int32Array(n).fill(-1);
  if (st) for (const [sid, blocks] of st.sim.bm.tables) for (const b of blocks) owner[b] = sid;
  for (let i = 0; i < n; i++) {
    const x = (i % cols) * cell, y = Math.floor(i / cols) * cell;
    const fl = st && st.flash.get(i);
    if (fl && st.pass - fl < 6) ctx.fillStyle = C.red;
    else ctx.fillStyle = owner[i] < 0 ? C.free : `hsl(${hue(owner[i])} 70% 58%)`;
    ctx.fillRect(x + gap, y + gap, cell - 2 * gap, cell - 2 * gap);
  }
}

function drawChart(st) {
  const [ctx, W, H] = fit($("chart"));
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);
  const bs = st ? st.v.bs : +$("bs").value;
  const pad = { l: 30, r: 8, t: 10, b: 20 };
  const xmax = st ? Math.max(st.stat.steps, st.active.length) : 1000;
  const X = (i) => pad.l + (i / xmax) * (W - pad.l - pad.r);
  const Y = (v) => H - pad.b - (v / (bs * 1.08)) * (H - pad.t - pad.b);
  ctx.strokeStyle = C.grid; ctx.fillStyle = C.muted; ctx.font = "11px ui-monospace, monospace"; ctx.lineWidth = 1;
  for (const v of [0, bs / 2, bs]) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText(String(v), 4, Y(v) + 4); }
  ctx.fillText("forward pass →", W - 110, H - 5);
  if (!st) return;
  const line = (arr, upto, color, alpha) => {
    ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    const stride = Math.max(1, Math.floor(arr.length / 1500));
    for (let i = 0; i < Math.min(upto, arr.length); i += stride) i === 0 ? ctx.moveTo(X(i), Y(arr[i])) : ctx.lineTo(X(i), Y(arr[i]));
    ctx.stroke(); ctx.globalAlpha = 1;
  };
  line(st.staticRoll, st.staticRoll.length, C.orange, 0.18);
  line(st.staticRoll, st.done ? st.staticRoll.length : st.pass, C.orange, 0.95);
  line(st.contRoll, st.contRoll.length, C.green, 1);
  if (st.done) {
    ctx.strokeStyle = C.green; ctx.setLineDash([4, 4]); ctx.beginPath();
    ctx.moveTo(X(st.pass), pad.t); ctx.lineTo(X(st.pass), H - pad.b); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = C.green; ctx.fillText("continuous done", Math.min(X(st.pass) + 4, W - 120), pad.t + 10);
    ctx.strokeStyle = C.orange; ctx.setLineDash([4, 4]); ctx.beginPath();
    ctx.moveTo(X(st.stat.steps), pad.t); ctx.lineTo(X(st.stat.steps), H - pad.b); ctx.stroke(); ctx.setLineDash([]);
  }
}

function drawReqs(st) {
  const [ctx, W, H] = fit($("reqc"));
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);
  if (!st) return;
  const n = st.seqs.length, cols = Math.ceil(Math.sqrt(n * W / H)), cell = Math.min(W / cols, H / Math.ceil(n / cols));
  st.seqs.forEach((s, i) => {
    const stt = st.status.get(s.id), pre = st.preemptedAt.get(s.id);
    ctx.fillStyle = stt === "f" ? C.green : stt === "r" ? C.blue : pre && st.pass - pre < 40 ? C.red : C.wait;
    ctx.beginPath();
    ctx.arc((i % cols) * cell + cell / 2, Math.floor(i / cols) * cell + cell / 2, Math.max(1.2, cell * 0.36), 0, 7);
    ctx.fill();
  });
}

function stats(st) {
  if (!st) {
    ["s-pass", "s-pre", "s-fin"].forEach((k) => { $(k).textContent = "0"; });
    $("s-kv").textContent = "0%"; $("s-tpp").textContent = "–";
    $("s-kv2").textContent = `0 / ${+$("kv").value} blocks`;
    return;
  }
  const bm = st.sim.bm, sc = st.sim.sched;
  $("s-pass").textContent = st.pass.toLocaleString();
  $("s-pass2").textContent = `static needs ${st.stat.steps.toLocaleString()}`;
  $("s-tpp").textContent = st.pass ? (st.tokens / st.pass).toFixed(2) : "–";
  $("s-tpp2").textContent = `static ${(st.stat.tokens / st.stat.steps).toFixed(2)}`;
  $("s-kv").textContent = `${Math.round(bm.utilization() * 100)}%`;
  $("s-kv2").textContent = `${bm.numBlocks - bm.numFree} / ${bm.numBlocks} blocks`;
  $("s-pre").textContent = sc.numPreemptions.toLocaleString();
  $("s-fin").textContent = `${st.finished} / ${st.seqs.length}`;
  $("s-q").textContent = `waiting ${sc.waiting.length} · running ${sc.running.length}`;
  $("log").innerHTML = st.log.slice().reverse().map(([m, c]) => `<div class="${c}">${m}</div>`).join("");
  if (st.done) {
    const x = st.stat.steps / st.pass;
    $("done").style.display = "block";
    $("done").innerHTML = `continuous batching served all ${st.seqs.length} requests in <b>${st.pass.toLocaleString()}</b> forward passes vs <b style="color:var(--orange)">${st.stat.steps.toLocaleString()}</b> for static batching → <b>${x.toFixed(2)}x</b> ${x >= 1 ? "fewer" : "more"} passes, with ${st.sim.sched.numPreemptions} preemptions.` +
      (preset === "readme" && st.v.bs === 32 && (st.v.kv === 2048 || st.v.kv === 400) ? ` <span style="color:var(--muted)">(matches the README table)</span>` : "");
  }
}

function draw() { drawKV(state); drawChart(state); drawReqs(state); stats(state); }

function loop() {
  cancelAnimationFrame(raf);
  const tick = () => {
    if (!state || state.paused) return;
    const sp = +$("sp").value;
    for (let i = 0; i < sp && !state.done; i++) step(state);
    draw();
    if (state.done) { $("run").disabled = false; $("pause").disabled = true; $("run").textContent = "▶ rerun"; return; }
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
}

function run() {
  state = build();
  if (!state) return;
  $("done").style.display = "none";
  $("run").disabled = true; $("pause").disabled = false; $("pause").textContent = "pause";
  loop();
}

function reset() {
  cancelAnimationFrame(raf);
  state = null;
  $("done").style.display = "none"; $("log").innerHTML = "";
  $("run").disabled = false; $("pause").disabled = true; $("run").textContent = "▶ run";
  draw();
}

window.addEventListener("resize", draw);
fetch("readme_workload.json").then((r) => r.json()).then((w) => { README = w; readCtl(); draw(); });
// expose for automated checks
window.__nanoinfer = { get state() { return state; } };
