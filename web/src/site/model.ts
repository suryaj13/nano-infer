import { useEffect, useState } from "react";
import { TinyGPT } from "@/engine/model.js";

let cached: Promise<{ model: any; manifest: any; floats: number }> | null = null;

/** Load the trained GPT once per page (3.3 MB of weights) and share it between views. */
export function useModel() {
  const [m, setM] = useState<{ model: any; manifest: any; floats: number } | null>(null);
  useEffect(() => {
    cached ??= Promise.all([
      fetch("model/manifest.json").then((r) => r.json()),
      fetch("model/weights.bin").then((r) => r.arrayBuffer()),
    ]).then(([manifest, weights]) => ({ model: new TinyGPT(manifest, weights), manifest, floats: weights.byteLength / 4 }));
    let live = true;
    cached.then((x) => live && setM(x));
    return () => { live = false; };
  }, []);
  return m;
}
