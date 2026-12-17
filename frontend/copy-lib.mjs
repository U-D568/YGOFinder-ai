// Copy the onnxruntime-web files the extension loads into lib/ (run by `npm install`).
// Single-threaded WebAssembly build: no special headers are needed.
// The .mjs files are saved as .js, which every server and Chrome serve as JavaScript.
import { copyFileSync, mkdirSync, rmSync } from "node:fs";

const FILES = {
  "ort.wasm.min.mjs": "ort.wasm.min.js",
  "ort-wasm-simd-threaded.mjs": "ort-wasm-simd-threaded.js",
  "ort-wasm-simd-threaded.wasm": "ort-wasm-simd-threaded.wasm",
};

rmSync("lib", { recursive: true, force: true });
mkdirSync("lib");
for (const [source, target] of Object.entries(FILES)) {
  copyFileSync(`node_modules/onnxruntime-web/dist/${source}`, `lib/${target}`);
  console.log(`lib/${target}`);
}
