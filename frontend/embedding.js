// Image -> 256-d embedding with the model exported by ai/scripts/export_onnx.py.
// The model resizes the image itself, so only the illustration has to be cut out here.
import * as ort from "./lib/ort.wasm.min.js";

// files copied by copy-lib.mjs
ort.env.wasm.wasmPaths = {
  mjs: new URL("./lib/ort-wasm-simd-threaded.js", import.meta.url).href,
  wasm: new URL("./lib/ort-wasm-simd-threaded.wasm", import.meta.url).href,
};
ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which extension pages do not have

// Position of the illustration on a whole card image (measured on ygoprodeck card images)
const CARD_RATIO = 1185 / 813; // height / width
const ART_BOX = { normal: [0.1181, 0.1814, 0.8831, 0.7063], pendulum: [0.0615, 0.1789, 0.9373, 0.6245] };

// A pendulum illustration on its own is taller; only its upper part is visible on the card
const PENDULUM_ART_RATIO = 908 / 712;
const PENDULUM_VISIBLE = 528 / 908;

export async function loadEmbedder(modelUrl) {
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
  return {
    /** layout: "normal" or "pendulum", used when the image is a whole card */
    async embed(bitmap, layout = "normal") {
      const [x, y, width, height] = illustrationBox(bitmap.width, bitmap.height, layout);
      const canvas = new OffscreenCanvas(width, height);
      const context = canvas.getContext("2d");
      context.drawImage(bitmap, x, y, width, height, 0, 0, width, height);
      const pixels = context.getImageData(0, 0, width, height).data; // RGBA
      const image = new ort.Tensor("uint8", new Uint8Array(pixels.buffer), [height, width, 4]);
      const { embedding } = await session.run({ image });
      return Array.from(embedding.data);
    },
  };
}

/** Whether the image shows a whole card, not only its illustration. */
export function isWholeCard(width, height) {
  return isClose(height / width, CARD_RATIO, 0.03);
}

/** [x, y, width, height] of the illustration in the image. */
export function illustrationBox(width, height, layout) {
  const ratio = height / width;
  if (isWholeCard(width, height)) {
    const [x1, y1, x2, y2] = ART_BOX[layout];
    return box(x1 * width, y1 * height, x2 * width, y2 * height);
  }
  if (isClose(ratio, PENDULUM_ART_RATIO, 0.05)) {
    return box(0, 0, width, height * PENDULUM_VISIBLE);
  }
  return [0, 0, width, height]; // already an illustration
}

function box(x1, y1, x2, y2) {
  const x = Math.round(x1);
  const y = Math.round(y1);
  return [x, y, Math.round(x2) - x, Math.round(y2) - y];
}

function isClose(value, target, relativeTolerance) {
  return Math.abs(value - target) <= target * relativeTolerance;
}
