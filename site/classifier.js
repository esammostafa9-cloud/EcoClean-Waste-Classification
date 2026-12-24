// Runs the EcoClean model with TensorFlow.js. No page code here, so it can be tested on its own.

export const SIZE = 224;
export const CLASS_NAMES = ["organic", "recyclable"];

// VGG16 expects blue, green, red order with the ImageNet average colour subtracted.
const CHANNELS = [
  { offset: 2, mean: 103.939 },
  { offset: 1, mean: 116.779 },
  { offset: 0, mean: 123.68 },
];

// Same bilinear resize as tf.image.resize, so the browser and the Python app give the same answer.
function axis(length) {
  return Array.from({ length: SIZE }, (_, i) => {
    const position = ((i + 0.5) * length) / SIZE - 0.5;
    const floor = Math.floor(position);
    return {
      low: Math.max(floor, 0),
      high: Math.min(Math.ceil(position), length - 1),
      mix: position - floor,
    };
  });
}

/**
 * Download the model from a folder. onProgress gets a fraction from 0 to 1.
 * The weights are one file read here, because the TensorFlow.js loader reports no progress within a file.
 */
export async function loadModel(tf, folder, onProgress = () => {}) {
  const [json, weights] = await Promise.all(
    ["model.json", "weights.bin"].map(async (name) => {
      const response = await fetch(`${folder}/${name}`);
      if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
      return response;
    }),
  );
  const { modelTopology, weightSpecs } = await json.json();
  const size = weightSpecs.reduce((total, { shape, quantization }) => {
    return total + shape.reduce((a, b) => a * b, 1) * (quantization ? 2 : 4);
  }, 0);

  const bytes = new Uint8Array(size);
  let received = 0;
  const reader = weights.body.getReader();
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    bytes.set(part.value, received);
    received += part.value.length;
    onProgress(received / size);
  }
  if (received !== size) throw new Error(`weights.bin: got ${received} of ${size} bytes`);
  return tf.loadLayersModel(tf.io.fromMemory({ modelTopology, weightSpecs, weightData: bytes.buffer }));
}

/** Turn RGBA pixels of any size into the values the model expects. */
export function preprocess({ data, width, height }) {
  const out = new Float32Array(SIZE * SIZE * 3);
  const columns = axis(width);
  let k = 0;
  for (const y of axis(height)) {
    for (const x of columns) {
      for (const { offset, mean } of CHANNELS) {
        const at = (row, column) => data[(row * width + column) * 4 + offset];
        const top = at(y.low, x.low) + (at(y.low, x.high) - at(y.low, x.low)) * x.mix;
        const bottom = at(y.high, x.low) + (at(y.high, x.high) - at(y.high, x.low)) * x.mix;
        out[k++] = top + (bottom - top) * y.mix - mean;
      }
    }
  }
  return out;
}

/** Return the probability of each class for one image. */
export async function classify(tf, model, pixels) {
  const scores = tf.tidy(() => model.predict(tf.tensor4d(preprocess(pixels), [1, SIZE, SIZE, 3])));
  const values = await scores.data();
  scores.dispose();
  return Object.fromEntries(CLASS_NAMES.map((name, i) => [name, values[i]]));
}
