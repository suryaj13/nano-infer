// node web/parity/model_parity.js <model dir> <prompt> <n> -> last-prompt logits + greedy continuation
import { readFileSync } from "node:fs";
import { BlockManager, Sequence } from "../src/engine/engine.js";
import { PagedRunner, TinyGPT, makeSampler } from "../src/engine/model.js";

const [dir, prompt, n] = process.argv.slice(2);
const manifest = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8"));
const raw = readFileSync(`${dir}/weights.bin`);
const model = new TinyGPT(manifest, raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
const bm = new BlockManager(64, 16);
const runner = new PagedRunner(model, bm);
const greedy = makeSampler();
const ids = model.encode(prompt);
const seq = new Sequence(ids.length, +n);
bm.allocate(seq);
const tokens = [...ids];
const first = runner.prefill(seq, tokens);
const out = [];
let logits = first;
for (let i = 0; i < +n; i++) {
  const t = greedy(logits, 0);
  out.push(t); tokens.push(t); seq.append();
  bm.appendSlot(seq);
  if (i < +n - 1) logits = runner.decode(seq, tokens);
}
console.log(JSON.stringify({ logits: [...first], greedy: out }));
