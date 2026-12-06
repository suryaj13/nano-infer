// node web/parity/race_check.js -> runs the browser race headlessly and prints what the page would report
import { readFileSync } from "node:fs";
import { OutOfBlocks } from "../src/engine/engine.js";
import { Lane, N_REQ, ROOMY, makeRequests, memoryPlan } from "../src/engine/lanes.js";
import { TinyGPT } from "../src/engine/model.js";

const dir = new URL("../public/model/", import.meta.url);
const buf = readFileSync(new URL("weights.bin", dir));
const model = new TinyGPT(JSON.parse(readFileSync(new URL("manifest.json", dir))), buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const specs = makeRequests(N_REQ, 1), plan = memoryPlan(model, specs);
const run = (kv) => {
  const S = new Lane("static", model, specs, kv), C = new Lane("continuous", model, specs, kv);
  while (!S.done) S.step();
  while (!C.done) C.step();
  return { S, C };
};
const roomy = run(ROOMY), tight = run(plan.tight);
console.log(JSON.stringify({
  plan,
  roomy: { static_passes: roomy.S.passes, continuous_passes: roomy.C.passes, tokens: [roomy.S.tokens, roomy.C.tokens], total: roomy.C.total,
    identical: roomy.S.reqs.filter((r, i) => r.gen === roomy.C.reqs[i].gen).length, preemptions: roomy.C.preemptions },
  tight: { static_oom: tight.S.error instanceof OutOfBlocks, continuous_passes: tight.C.passes, continuous_tokens: tight.C.tokens,
    preemptions: tight.C.preemptions, continuous_error: tight.C.error ? String(tight.C.error) : null,
    identical_to_roomy: tight.C.reqs.filter((r, i) => r.gen === roomy.C.reqs[i].gen).length },
}));
