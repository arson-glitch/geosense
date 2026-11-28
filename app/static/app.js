"use strict";

const $ = (id) => document.getElementById(id);

const state = { demo: false, duelAvailable: true };

/* ---------- helpers ---------- */

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function pct(p) {
  const v = p * 100;
  if (v >= 10) return `${Math.round(v)}%`;
  if (v >= 0.1) return `${v.toFixed(1)}%`;
  return "<0.1%";
}

async function api(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body && typeof body.detail === "string" ? body.detail : `The server answered with an error (${res.status}).`;
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return body;
}

function setDemo(isDemo) {
  state.demo = state.demo || Boolean(isDemo);
  $("demo-pill").hidden = !state.demo;
  document.querySelectorAll(".demo-tag").forEach((tag) => { tag.hidden = !state.demo; });
}

// Bars grow from 0 on the next frame so the transition is visible.
function renderBars(list, items) {
  list.replaceChildren();
  const fills = [];
  for (const { country, p } of items) {
    const row = el("li", "bar-row");
    const track = el("span", "bar-track");
    const fill = el("span", "bar-fill");
    track.append(fill);
    row.append(el("span", "bar-name", country), el("span", "bar-pct num", pct(p)), track);
    list.append(row);
    fills.push([fill, p]);
  }
  requestAnimationFrame(() => requestAnimationFrame(() => {
    for (const [fill, p] of fills) fill.style.width = `${p * 100}%`;
  }));
}

/* ---------- tabs (hash routing) ---------- */

function showView() {
  const view = location.hash === "#duel" ? "duel" : "cheat";
  $("view-cheat").hidden = view !== "cheat";
  $("view-duel").hidden = view !== "duel";
  document.querySelectorAll(".tab").forEach((tab) => {
    if (tab.dataset.view === view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
}
window.addEventListener("hashchange", showView);
showView();

/* ---------- world map ---------- */

// Class names that differ from world-atlas 110m names. Singapore is absent
// from the 110m file and is drawn as a dot.
const ATLAS_NAMES = { "United States": "United States of America" };
const SINGAPORE = [103.82, 1.35];

const atlas = fetch("/static/vendor/countries-110m.json")
  .then((r) => r.json())
  .then((topo) => topojson.feature(topo, topo.objects.countries).features
    .filter((f) => f.properties.name !== "Antarctica"))
  .catch(() => null);

const SVG_NS = "http://www.w3.org/2000/svg";
const regionInfo = new WeakMap();

function shade(p, max) {
  const g = Math.round(255 * (1 - Math.sqrt(p / max))); // sqrt keeps small values visible
  return `rgb(${g},${g},${g})`;
}

async function renderMap(probs) {
  const features = await atlas;
  const figure = $("map-figure");
  figure.hidden = !features;
  if (!features) return;

  const byName = new Map(probs.map((d) => [ATLAS_NAMES[d.country] || d.country, d]));
  const max = probs[0].p || 1;
  const width = 960;
  const projection = d3.geoEqualEarth().fitWidth(width, { type: "FeatureCollection", features });
  const path = d3.geoPath(projection);
  const [[, y0], [, y1]] = path.bounds({ type: "FeatureCollection", features });

  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 ${Math.floor(y0)} ${width} ${Math.ceil(y1 - y0)}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `World map shaded by probability. Darkest: ${probs[0].country}.`);

  const add = (node, name) => {
    const d = byName.get(name);
    node.setAttribute("class", "country");
    node.setAttribute("fill", d ? shade(d.p, max) : "#fff");
    regionInfo.set(node, d ? { name: d.country, p: d.p } : { name });
    svg.append(node);
  };

  for (const f of features) {
    const node = document.createElementNS(SVG_NS, "path");
    node.setAttribute("d", path(f));
    add(node, f.properties.name);
  }
  const [sx, sy] = projection(SINGAPORE);
  const dot = document.createElementNS(SVG_NS, "circle");
  dot.setAttribute("cx", sx);
  dot.setAttribute("cy", sy);
  dot.setAttribute("r", 4);
  add(dot, "Singapore");

  hideTooltip();
  $("map").replaceChildren(svg);
}

function mapTooltip() {
  const figure = $("map-figure");
  const tip = $("tooltip");
  let active = null;

  const hide = () => {
    tip.hidden = true;
    if (active) active.classList.remove("active");
    active = null;
  };

  const show = (event) => {
    const info = regionInfo.get(event.target);
    if (!info) return hide();
    if (active !== event.target) {
      if (active) active.classList.remove("active");
      active = event.target;
      active.classList.add("active");
      active.parentNode.append(active); // bring outline to front
      tip.replaceChildren(document.createTextNode(info.name));
      tip.append(info.p == null ? el("span", "muted", "not in the 56") : el("span", "num", pct(info.p)));
    }
    tip.hidden = false;
    const box = figure.getBoundingClientRect();
    const half = tip.offsetWidth / 2;
    const x = Math.min(Math.max(event.clientX - box.left, half), box.width - half);
    tip.style.left = `${x}px`;
    tip.style.top = `${event.clientY - box.top}px`;
  };

  $("map").addEventListener("pointermove", show);
  $("map").addEventListener("pointerdown", show);
  $("map").addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") hide(); });
  return hide;
}
const hideTooltip = mapTooltip();

/* ---------- Cheat mode ---------- */

let photoUrl = null;
let requestId = 0;

function resetCheat() {
  requestId += 1;
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = null;
  $("file").value = "";
  $("cheat-result").hidden = true;
  $("cheat-empty").hidden = false;
}

function cheatError(message) {
  resetCheat();
  $("cheat-error").textContent = message;
  $("cheat-error").hidden = false;
}

async function predict(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    cheatError("That file is not an image. Choose a JPEG, PNG or WebP photo.");
    return;
  }
  resetCheat();
  const id = requestId;
  photoUrl = URL.createObjectURL(file);
  $("photo").src = photoUrl;
  $("cheat-error").hidden = true;
  $("cheat-empty").hidden = true;
  $("cheat-result").hidden = false;
  $("loading").hidden = false;
  $("headline").hidden = true;
  $("details").hidden = true;

  const form = new FormData();
  form.append("image", file);
  form.append("crop_ui", $("crop-ui").checked ? "true" : "false");

  let data;
  try {
    data = await api("/api/predict", { method: "POST", body: form });
  } catch (err) {
    if (id === requestId) cheatError(err.status ? err.message : "Could not reach the server. Check that it is running and try again.");
    return;
  }
  if (id !== requestId) return; // user reset meanwhile

  setDemo(data.demo);
  $("loading").hidden = true;
  $("winner").textContent = data.top.country;
  $("winner-p").textContent = pct(data.top.p);
  $("winner-continent").textContent = data.top.continent;
  $("headline").hidden = false;
  $("details").hidden = false;

  renderBars($("top5"), data.probs.slice(0, 5));
  const continents = $("continents");
  continents.replaceChildren(...data.continents.map(({ continent, p }) => {
    const item = el("li");
    item.append(el("span", "muted", continent), el("span", "num", pct(p)));
    return item;
  }));
  renderMap(data.probs);
}

$("file").addEventListener("change", (e) => predict(e.target.files[0]));
$("reset").addEventListener("click", () => { resetCheat(); $("file").focus(); });

const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  predict(e.dataTransfer.files[0]);
});
// Dropping a file anywhere else should not navigate away from the app.
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

document.addEventListener("paste", (e) => {
  if ($("view-cheat").hidden) return;
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) predict(item.getAsFile());
});

/* ---------- Duel mode ---------- */

const duel = { rounds: [], index: 0, you: 0, ai: 0, answered: false };

function showDuel(part) {
  for (const id of ["duel-start", "duel-round", "duel-end"]) $(id).hidden = id !== part;
}

function duelNotice(message) {
  showDuel("duel-start");
  $("duel-start-btn").hidden = !state.duelAvailable;
  $("duel-notice").textContent = message;
  $("duel-notice").hidden = false;
}

const UNAVAILABLE = "The duel needs the image dataset, which is not available on this machine. Cheat mode still works.";

function duelFailed(err) {
  duelNotice(err.status === 503 ? UNAVAILABLE : "Could not reach the server. Check that it is running and try again.");
}

function updateScore() {
  $("score").textContent = `You ${duel.you} – ${duel.ai} GeoSense`;
}

async function startDuel() {
  if (!state.duelAvailable) return duelNotice(UNAVAILABLE);
  $("duel-start-btn").disabled = true;
  try {
    const data = await api("/api/duel/new", { method: "POST" });
    Object.assign(duel, { rounds: data.rounds, index: 0, you: 0, ai: 0 });
    $("duel-notice").hidden = true;
    showRound();
  } catch (err) {
    duelFailed(err);
  } finally {
    $("duel-start-btn").disabled = false;
  }
}

function showRound() {
  const round = duel.rounds[duel.index];
  duel.answered = false;
  showDuel("duel-round");
  $("round-label").textContent = `Round ${duel.index + 1} of ${duel.rounds.length}`;
  updateScore();
  $("duel-photo").src = round.image_url;
  $("duel-photo").alt = `Street-level photo for round ${duel.index + 1}`;
  $("reveal").hidden = true;

  const options = $("options");
  options.replaceChildren(...round.options.map((country, i) => {
    const button = el("button", "option");
    button.type = "button";
    button.dataset.country = country;
    button.append(el("span", "key", `${i + 1}`), el("span", "name", country));
    button.addEventListener("click", () => answer(country));
    return button;
  }));
  options.querySelector("button").focus({ preventScroll: true });
}

async function answer(choice) {
  if (duel.answered) return;
  duel.answered = true;
  const buttons = [...$("options").children];
  buttons.forEach((b) => { b.disabled = true; });

  let result;
  try {
    result = await api("/api/duel/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ round_id: duel.rounds[duel.index].round_id, choice }),
    });
  } catch (err) {
    duelFailed(err);
    return;
  }

  setDemo(result.demo);
  if (result.player_correct) duel.you += 1;
  if (result.ai.correct) duel.ai += 1;
  updateScore();

  for (const b of buttons) {
    const country = b.dataset.country;
    const tag = country === result.truth ? "Correct answer" : country === choice ? "Your pick" : null;
    b.classList.add(country === result.truth ? "correct" : country === choice ? "wrong" : "dim");
    if (tag) b.querySelector(".key").textContent = tag;
  }

  $("truth").textContent = result.truth;
  const mark = (node, ok) => {
    node.textContent = ok ? "Right" : "Wrong";
    node.className = `mark ${ok ? "yes" : "no"}`;
  };
  mark($("you-mark"), result.player_correct);
  $("you-line").textContent = `You picked ${choice}.`;
  mark($("ai-mark"), result.ai.correct);
  $("ai-line").textContent = `GeoSense guessed ${result.ai.country} with ${pct(result.ai.p)} confidence.`;
  renderBars($("ai-top"), result.ai.top);

  const last = duel.index === duel.rounds.length - 1;
  $("next").textContent = last ? "See final score" : "Next round";
  $("reveal").hidden = false;
  $("next").focus({ preventScroll: true });
}

function nextRound() {
  if (duel.index < duel.rounds.length - 1) {
    duel.index += 1;
    showRound();
    return;
  }
  showDuel("duel-end");
  $("final").textContent = `You ${duel.you} – ${duel.ai} GeoSense`;
  $("verdict").textContent = duel.you > duel.ai ? "You beat GeoSense."
    : duel.you < duel.ai ? "GeoSense wins this one." : "It is a draw.";
  $("again").focus({ preventScroll: true });
}

$("duel-start-btn").addEventListener("click", startDuel);
$("next").addEventListener("click", nextRound);
$("again").addEventListener("click", startDuel);

document.addEventListener("keydown", (e) => {
  if ($("view-duel").hidden || $("duel-round").hidden || e.metaKey || e.ctrlKey || e.altKey) return;
  const n = Number(e.key);
  if (!duel.answered && n >= 1 && n <= 4) {
    const button = $("options").children[n - 1];
    if (button) button.click();
  } else if (e.key === "Enter" && !$("reveal").hidden && !(e.target instanceof HTMLButtonElement)) {
    nextRound();
  }
});

/* ---------- start ---------- */

api("/api/meta")
  .then((meta) => {
    setDemo(meta.model && meta.model.demo);
    state.duelAvailable = meta.duel_available !== false;
    if (!state.duelAvailable) duelNotice(UNAVAILABLE);
  })
  .catch(() => {}); // pages still work; errors surface on first request
