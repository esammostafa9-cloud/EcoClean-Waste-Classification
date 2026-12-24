import { classify, loadModel } from "./classifier.js";

const MODEL_FOLDER = "model";
const MAX_SIDE = 2048; // Larger photos are scaled down first, to save memory on phones.
const SURE = 0.7; // Below this, the page says it is not sure.
const ICONS = { organic: "#apple", recyclable: "#bottle", unsure: "#unknown" };
const LABELS = { organic: "Organic", recyclable: "Recyclable" };

const $ = (id) => document.getElementById(id);
// The model is never fully certain, so do not round up to 100% or down to 0%.
const percent = (value) => (value > 0.99 ? ">99%" : value < 0.01 ? "<1%" : `${Math.round(value * 100)}%`);

let modelPromise = null;
let modelReady = false;
let downloaded = 0; // From 0 to 1.
let latestJob = 0;
let previewUrl = null;

function show(state, title, detail = "", { progress = null, scores = null } = {}) {
  $("answer").dataset.state = state;
  $("answer-title").textContent = title;
  $("answer-detail").textContent = detail;
  $("answer-icon").firstElementChild.setAttribute("href", ICONS[state] ?? "#unknown");
  $("progress").hidden = progress === null;
  if (progress !== null) $("progress").value = progress;
  $("scores").hidden = !scores;
  if (scores) {
    $("score-organic").textContent = percent(scores.organic);
    $("score-recyclable").textContent = percent(scores.recyclable);
    const organicWins = scores.organic >= scores.recyclable;
    $("bar").style.width = `${Math.max(scores.organic, scores.recyclable) * 100}%`;
    $("bar").style.marginLeft = organicWins ? "0" : "auto"; // Fill from the winning label's side.
  }
}

async function startModel() {
  const tf = window.tf;
  // WebGL runs on the graphics chip. Without it the model still works, but slowly.
  const fast = await tf.setBackend("webgl").catch(() => false);
  if (!fast) await tf.setBackend("cpu");
  await tf.ready();
  const model = await loadModel(tf, MODEL_FOLDER, (fraction) => {
    downloaded = fraction;
    $("progress").value = fraction;
  });
  modelReady = true;
  return { tf, model, fast };
}

function getModel() {
  // A failed download is forgotten, so the next photo tries again.
  modelPromise ??= startModel().catch((error) => {
    modelPromise = null;
    downloaded = 0;
    throw error;
  });
  return modelPromise;
}

async function readPixels(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingQuality = "high";
  context.fillStyle = "#fff"; // Transparent areas become white, like most training photos.
  context.fillRect(0, 0, width, height);
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return context.getImageData(0, 0, width, height);
}

/** Show the chosen photo, or go back to the empty picker when there is none. */
function showPhoto(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = file ? URL.createObjectURL(file) : null;
  if (file) $("preview").src = previewUrl;
  $("preview").hidden = !file;
  $("change").hidden = !file;
  $("picker").hidden = Boolean(file);
}

async function handle(file) {
  if (!file) return;
  const job = ++latestJob; // Only the newest photo may update the page.
  const isCurrent = () => job === latestJob;

  let pixels;
  try {
    pixels = await readPixels(file);
  } catch {
    if (!isCurrent()) return;
    showPhoto(null);
    show("error", "That file can't be opened", "Try a JPG, PNG or WebP photo.");
    return;
  }
  if (!isCurrent()) return;
  showPhoto(file);
  $("answer").scrollIntoView({ block: "nearest" });

  if (modelReady) show("busy", "Looking at your photo");
  else show("busy", "Downloading the model", "This happens once per visit.", { progress: downloaded });

  let ready;
  try {
    ready = await getModel();
  } catch (error) {
    console.error(error);
    if (isCurrent()) show("error", "The model didn't download", "Check your connection, then choose the photo again.");
    return;
  }
  if (!isCurrent()) return;
  show("busy", "Looking at your photo", ready.fast ? "" : "This browser has no graphics support, so it can take a minute.");
  await new Promise((resolve) => setTimeout(resolve, 30)); // Let the page redraw first.

  try {
    const scores = await classify(ready.tf, ready.model, pixels);
    if (!isCurrent()) return;
    const best = scores.organic >= scores.recyclable ? "organic" : "recyclable";
    if (scores[best] < SURE) {
      show("unsure", "Not sure", `Closest match: ${best}. Try a clearer photo of one item.`, { scores });
    } else {
      show(best, LABELS[best], "", { scores });
    }
  } catch (error) {
    console.error(error);
    if (isCurrent()) show("error", "Something went wrong", "Reload the page and try again.");
  }
}

$("file").addEventListener("change", (event) => {
  handle(event.target.files[0]);
  event.target.value = ""; // Allows choosing the same photo again.
});
document.addEventListener("paste", (event) => {
  handle([...event.clipboardData.files].find((file) => file.type.startsWith("image/")));
});

// Accept a drop anywhere on the page, so a missed drop does not open the photo and leave the page.
let dragDepth = 0;
const setOver = (over) => $("photo").classList.toggle("over", over);
document.addEventListener("dragenter", () => setOver(++dragDepth > 0));
document.addEventListener("dragleave", () => setOver(--dragDepth > 0));
document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  setOver(false);
  handle(event.dataTransfer.files[0]);
});

// Start the download when the page opens, so the first answer comes sooner. Skip it if the visitor saves data.
if (!navigator.connection?.saveData) {
  show("idle", "The answer shows here", "Getting the model ready (30 MB)", { progress: 0 });
  getModel()
    .then(() => "The model is ready.")
    .catch((error) => {
      console.error(error);
      return ""; // Choosing a photo tries again and explains the problem.
    })
    .then((detail) => {
      if ($("answer").dataset.state === "idle") show("idle", "The answer shows here", detail);
    });
}
