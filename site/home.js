// Fill in the download size and the test score from the exported model.
const $ = (id) => document.getElementById(id);
const percent = (value) => `${(value * 100).toFixed(1)}%`;

async function loadAbout() {
  const response = await fetch("model/about.json");
  if (!response.ok) return;
  const about = await response.json();
  $("size").textContent = Math.round(about.download_bytes / 1e6);
  const { metrics } = about;
  if (!metrics) return;
  const accuracy = percent(metrics.accuracy);
  const [low, high] = metrics.accuracy_95ci.map(percent);
  $("badge-tag").textContent = accuracy;
  $("badge-text").textContent = `correct on ${metrics.test_images} test photos`;
  $("accuracy").textContent = accuracy;
  $("accuracy").hidden = false;
  $("score-text").textContent =
    `The model got ${Math.round(metrics.accuracy * metrics.test_images)} of ${metrics.test_images} test photos right. ` +
    `It had never seen them before. With a test this small, the true figure is probably between ${low} and ${high}.`;
}
loadAbout().catch(console.error);
