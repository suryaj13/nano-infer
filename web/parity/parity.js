// node web/parity/parity.js -> prints the README numbers computed by the JS port
import { readFileSync } from "node:fs";
import { runContinuous, runStatic } from "../src/engine/engine.js";

const reqs = JSON.parse(readFileSync(new URL("../public/readme_workload.json", import.meta.url)));
const s = runStatic(reqs, 32);
const c = runContinuous(reqs, 32, 2048);
const q = runContinuous(reqs, 32, 400);
console.log(JSON.stringify({ static: s.steps, continuous: c.steps, squeezed: q.steps,
  squeezed_preemptions: q.preemptions }));
