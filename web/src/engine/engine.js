// A line-for-line JS port of nanoinfer's BlockManager + Scheduler (src/nanoinfer/*.py), so the
// simulator runs in the browser. tests/test_web_parity.py checks it reproduces the Python
// numbers exactly on the README workload.

export class OutOfBlocks extends Error {}

let nextId = 0;

export class Sequence {
  constructor(promptLen, maxNewTokens) {
    this.id = nextId++;
    this.promptLen = promptLen;
    this.maxNewTokens = maxNewTokens;
    this.outLen = 0;
    this.status = "WAITING";
  }
  get numTokens() { return this.promptLen + this.outLen; }
  get done() { return this.status === "FINISHED"; }
  append() {
    this.outLen += 1;
    if (this.outLen >= this.maxNewTokens) this.status = "FINISHED";
  }
}

export class BlockManager {
  constructor(numBlocks, blockSize = 16) {
    if (numBlocks <= 0 || blockSize <= 0) throw new Error("num_blocks and block_size must be positive");
    this.numBlocks = numBlocks;
    this.blockSize = blockSize;
    this.free_ = Array.from({ length: numBlocks }, (_, i) => i); // deque: shift() = popleft
    this.tables = new Map();
  }
  get numFree() { return this.free_.length; }
  blocksNeeded(n) { return Math.ceil(n / this.blockSize); }
  canAllocate(seq) { return this.blocksNeeded(seq.numTokens) <= this.numFree; }
  needsNewBlock(seq) { return this.blocksNeeded(seq.numTokens) > this.tables.get(seq.id).length; }
  canAppend(seq) { return !this.needsNewBlock(seq) || this.numFree > 0; }
  allocate(seq) {
    if (this.tables.has(seq.id)) throw new Error(`seq ${seq.id} already allocated`);
    const n = this.blocksNeeded(seq.numTokens);
    if (n > this.numFree) throw new OutOfBlocks(`need ${n} blocks, ${this.numFree} free`);
    this.tables.set(seq.id, this.free_.splice(0, n));
  }
  appendSlot(seq) {
    if (this.needsNewBlock(seq)) {
      if (!this.free_.length) throw new OutOfBlocks(`seq ${seq.id} needs a block, none free`);
      this.tables.get(seq.id).push(this.free_.shift());
    }
  }
  free(seq) {
    const blocks = this.tables.get(seq.id) || [];
    this.tables.delete(seq.id);
    for (const b of blocks) this.free_.push(b);
  }
  utilization() { return 1 - this.numFree / this.numBlocks; }
}

export class Scheduler {
  constructor(blocks, maxNumSeqs = 64, maxPrefillTokens = 4096) {
    this.blocks = blocks;
    this.maxNumSeqs = maxNumSeqs;
    this.maxPrefillTokens = maxPrefillTokens;
    this.waiting = [];
    this.running = [];
    this.numPreemptions = 0;
  }
  add(seq) {
    if (this.blocks.blocksNeeded(seq.numTokens + seq.maxNewTokens) > this.blocks.numBlocks) {
      throw new Error(`seq ${seq.id} can never fit in the KV cache`);
    }
    this.waiting.push(seq);
  }
  get hasWork() { return this.waiting.length > 0 || this.running.length > 0; }

  schedule() {
    const batch = { prefill: [], decode: [], preempted: [] };
    let budget = this.maxPrefillTokens;
    while (this.waiting.length && this.running.length + batch.prefill.length < this.maxNumSeqs) {
      const seq = this.waiting[0];
      if (seq.numTokens > budget || !this.blocks.canAllocate(seq)) break;
      this.waiting.shift();
      this.blocks.allocate(seq);
      seq.status = "RUNNING";
      budget -= seq.numTokens;
      batch.prefill.push(seq);
    }
    if (batch.prefill.length) {
      this.running.push(...batch.prefill);
      return batch;
    }
    for (const seq of [...this.running]) {
      if (!this.running.includes(seq)) continue; // preempted earlier in this loop
      while (!this.blocks.canAppend(seq)) {
        const victim = this.running[this.running.length - 1];
        this.preempt(victim);
        batch.preempted.push(victim);
        if (victim === seq) break;
      }
      if (this.running.includes(seq)) {
        this.blocks.appendSlot(seq);
        batch.decode.push(seq);
      }
    }
    return batch;
  }
  preempt(seq) {
    this.running.splice(this.running.indexOf(seq), 1);
    this.blocks.free(seq);
    seq.status = "WAITING";
    this.waiting.unshift(seq);
    this.numPreemptions += 1;
  }
  update(batch) {
    const seqs = batch.prefill.length ? batch.prefill : batch.decode;
    const finished = [];
    for (const seq of seqs) {
      seq.append();
      if (seq.done) {
        this.running.splice(this.running.indexOf(seq), 1);
        this.blocks.free(seq);
        finished.push(seq);
      }
    }
    return finished;
  }
}

// -- simulations (mirror src/nanoinfer/simulate.py) ------------------------------------
export function runStatic(reqs, maxNumSeqs) {
  const active = [];
  let tokens = 0;
  for (let i = 0; i < reqs.length; i += maxNumSeqs) {
    const group = reqs.slice(i, i + maxNumSeqs);
    const longest = Math.max(...group.map(([, o]) => o));
    active.push(0); // prefill pass
    for (let t = 1; t < longest; t++) active.push(group.filter(([, o]) => o > t).length);
    tokens += group.reduce((s, [, o]) => s + o, 0);
  }
  return { steps: active.length, active, tokens };
}

export function makeContinuous(reqs, maxNumSeqs, numBlocks, blockSize = 16) {
  const bm = new BlockManager(numBlocks, blockSize);
  const sched = new Scheduler(bm, maxNumSeqs, 8192);
  for (const [p, o] of reqs) sched.add(new Sequence(p, o));
  return { bm, sched };
}

export function stepContinuous(sim) {
  const batch = sim.sched.schedule();
  const seqs = batch.prefill.length ? batch.prefill : batch.decode;
  if (!seqs.length) throw new Error("scheduler stalled");
  sim.sched.update(batch);
  return batch;
}

export function runContinuous(reqs, maxNumSeqs, numBlocks, blockSize = 16) {
  const sim = makeContinuous(reqs, maxNumSeqs, numBlocks, blockSize);
  const active = [];
  while (sim.sched.hasWork) active.push(stepContinuous(sim).decode.length);
  return { steps: active.length, active, preemptions: sim.sched.numPreemptions };
}

// Seeded workload generator for the playground (mulberry32). Long-tailed outputs like
// simulate.workload(); the exact README workload ships as readme_workload.json instead.
export function workload(n, seed = 0, meanOut = 120) {
  let a = seed >>> 0;
  const rnd = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return Array.from({ length: n }, () => [
    16 + Math.floor(rnd() * 497),
    Math.min(Math.floor(-Math.log(1 - rnd()) * meanOut) + 1, 1024),
  ]);
}
