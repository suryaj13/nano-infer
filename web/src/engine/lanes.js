// One serving engine per policy, used by the race and the playground.
// In the race each tick gives both lanes exactly one forward pass. Every request has its own seeded sampler,
// so the two lanes should produce the same text; the race page checks that and reports the real count.
import { BlockManager, OutOfBlocks, Scheduler, Sequence } from "./engine.js";
import { PagedRunner, TinyGPT, makeSampler } from "./model.js";

export const BLOCK = 16, N_REQ = 32, BATCH = 16, TEMP = 0.8, ROOMY = 256;
const NAMES = ["ROMEO", "JULIET", "KING RICHARD III", "GLOUCESTER", "First Citizen", "MENENIUS",
  "CORIOLANUS", "DUKE VINCENTIO", "ISABELLA", "LUCIO", "PETRUCHIO", "KATHARINA", "QUEEN ELIZABETH",
  "BUCKINGHAM", "HENRY BOLINGBROKE", "JOHN OF GAUNT", "LEONTES", "PAULINA", "NURSE", "MERCUTIO",
  "BENVOLIO", "CLARENCE", "LADY ANNE", "SICINIUS", "VOLUMNIA", "ANGELO", "ESCALUS", "TRANIO"];
const OPENERS = ["", "O ", "My lord, ", "What ", "I pray you, ", "Good ", "Come, ", "Nay, ", "Now ", "Why, "];
export const color = (i) => `hsl(${(i * 137.508) % 360} 68% 60%)`;

// -- workload (same generator as the playground, so the two pages serve the same queue) -------
export function makeRequests(n, seed) {
  let a = seed * 7919 + 13;
  const rnd = () => ((a = (a * 1103515245 + 12345) % 2147483648) / 2147483648);
  return Array.from({ length: n }, () => {
    const text = `${NAMES[Math.floor(rnd() * NAMES.length)]}:\n${OPENERS[Math.floor(rnd() * OPENERS.length)]}`;
    const out = Math.min(Math.floor(-Math.log(1 - rnd()) * 70) + 12, 200); // long-tailed lengths
    return { text, out };
  });
}

// -- one engine --------------------------------------------------------------------------------
export class Lane {
  constructor(policy, mdl, specs, kvBlocks, batch = BATCH, temp = TEMP) {
    this.policy = policy; this.model = mdl; this.batch = batch; this.temp = temp;
    this.bm = new BlockManager(kvBlocks, BLOCK);
    this.runner = new PagedRunner(mdl, this.bm);
    this.reqs = specs.map((r, idx) => this.makeReq(r, idx));
    this.byId = new Map(this.reqs.map((r) => [r.seq.id, r]));
    this.total = this.reqs.reduce((s, r) => s + r.seq.maxNewTokens, 0);
    this.passes = 0; this.tokens = 0; this.ms = 0; this.fill = 0; this.decodes = 0;
    this.done = false; this.error = null; this.flash = new Map(); this.slots = [];
    if (policy === "continuous") {
      this.sched = new Scheduler(this.bm, batch, 4096);
      this.reqs.forEach((r) => this.sched.add(r.seq));
    } else {
      this.groups = [];
      for (let i = 0; i < this.reqs.length; i += batch) this.groups.push(this.reqs.slice(i, i + batch));
      this.group = null;
    }
  }
  makeReq(r, idx) {
    const ids = this.model.encode(r.text);
    const seq = new Sequence(ids.length, Math.min(r.out, this.model.cfg.block_size - ids.length));
    return { idx, seq, text: r.text, tokens: ids, gen: "", status: "wait", preempted: 0, mine: !!r.mine, sample: makeSampler(1000 + idx) };
  }
  // queue one more request on a lane that may already be running (the playground's "add your own prompt")
  add(spec) {
    const r = this.makeReq(spec, this.reqs.length);
    this.reqs.push(r); this.byId.set(r.seq.id, r); this.total += r.seq.maxNewTokens;
    if (this.sched) this.sched.add(r.seq); else this.groups.push([r]);
    if (this.done && !this.error) this.done = false;
    return r;
  }
  get preemptions() { return this.sched ? this.sched.numPreemptions : 0; }
  emit(r, tok) { r.tokens.push(tok); r.gen += this.model.chars[tok]; this.tokens += 1; }

  // one forward pass
  step() {
    if (this.done) return;
    const t0 = performance.now();
    try { this.policy === "continuous" ? this.stepContinuous() : this.stepStatic(); }
    catch (e) { this.error = e; this.done = true; }
    if (!this.error) this.passes += 1;
    this.ms += performance.now() - t0;
  }

  stepContinuous() {
    const { sched, runner } = this;
    const before = new Map([...this.bm.tables].map(([k, b]) => [k, [...b]]));
    const batch = sched.schedule();
    for (const s of batch.preempted) {
      const r = this.byId.get(s.id); r.status = "pre"; r.preempted += 1;
      for (const b of before.get(s.id) || []) this.flash.set(b, this.passes);
    }
    const seqs = batch.prefill.length ? batch.prefill : batch.decode;
    for (const s of seqs) {
      const r = this.byId.get(s.id);
      const logits = batch.prefill.length ? runner.prefill(s, r.tokens) : runner.decode(s, r.tokens);
      r.status = "run";
      this.emit(r, r.sample(logits, this.temp));
    }
    if (!batch.prefill.length) { this.fill += batch.decode.length / this.batch; this.decodes += 1; }
    sched.update(batch);
    for (const s of seqs) if (s.done) this.byId.get(s.id).status = "done";
    this.slots = sched.running.map((s) => ({ idx: this.byId.get(s.id).idx, pad: false }));
    if (!sched.hasWork) this.done = true;
  }

  stepStatic() {
    const { bm, runner } = this;
    if (!this.group) {
      this.group = this.groups.shift();
      for (const r of this.group) bm.allocate(r.seq); // throws OutOfBlocks: static can't preempt
      for (const r of this.group) { // the whole group prefills together
        r.status = "run";
        this.emit(r, r.sample(runner.prefill(r.seq, r.tokens), this.temp));
        r.seq.append();
        if (r.seq.done) r.status = "done";
      }
    } else {
      for (const r of this.group) if (!r.seq.done) bm.appendSlot(r.seq);
      for (const r of this.group) {
        // finished rows stay in the batch as padding until the longest one is done
        if (r.seq.done) continue;
        this.emit(r, r.sample(runner.decode(r.seq, r.tokens), this.temp));
        r.seq.append();
        if (r.seq.done) r.status = "done";
      }
      this.fill += this.group.filter((r) => !r.seq.done).length / this.batch; this.decodes += 1;
    }
    this.slots = this.group.map((r) => ({ idx: r.idx, pad: r.seq.done }));
    if (this.group.every((r) => r.seq.done)) {
      this.group.forEach((r) => bm.free(r.seq));
      this.group = null;
      if (!this.groups.length) this.done = true;
    }
  }
}

// how many blocks each policy needs at its peak, to pick an honest "tight" setting
export function memoryPlan(mdl, specs, batch = BATCH) {
  const need = specs.map((r) => {
    const p = mdl.encode(r.text).length;
    return Math.ceil((p + Math.min(r.out, mdl.cfg.block_size - p)) / BLOCK);
  });
  let staticPeak = 0;
  for (let i = 0; i < need.length; i += batch) staticPeak = Math.max(staticPeak, need.slice(i, i + batch).reduce((a, b) => a + b, 0));
  const single = Math.max(...need);
  const tight = Math.max(single + 8, Math.round((staticPeak * 0.45) / 8) * 8);
  return { single, staticPeak, tight };
}
