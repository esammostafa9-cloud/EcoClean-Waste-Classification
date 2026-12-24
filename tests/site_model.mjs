// Classify one image with the browser code, so that test_notebook.py can compare it with Python.
// Usage: node tests/site_model.mjs MODEL_FOLDER PIXELS WIDTH HEIGHT (PIXELS is a file of raw RGBA bytes)
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { classify, loadModel } from "../site/classifier.js";

const tf = createRequire(import.meta.url)("../site/vendor/tf.es2017.min.js");
const [folder, pixels, width, height] = process.argv.slice(2);

globalThis.fetch = async (path) => new Response(await readFile(path)); // Node's fetch cannot read local files.
await tf.setBackend("cpu");
const model = await loadModel(tf, folder);
const image = { data: await readFile(pixels), width: Number(width), height: Number(height) };
console.log(JSON.stringify(await classify(tf, model, image)));
