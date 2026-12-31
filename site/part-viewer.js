// Interactive 3D shaft: the part as drawn, coloured by what each model read off its drawing.
// Data: parts/parts.json, written by make_site_parts.py from the saved test-set answers.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const root = document.getElementById("part-viewer");
const OK = 0x3f9b55, BAD = 0xd8452f, METAL = 0xa7abae;
const FIELD_NAMES = {
  dia: "Diameter", length: "Length", tol: "Tolerance", width: "Width", x: "From left end",
  size: "Size", end: "Which end",
};
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const els = {
  stage: root.querySelector(".pv-stage"),
  tabs: root.querySelector(".pv-parts"),
  modes: root.querySelector(".pv-modes"),
  chips: root.querySelector(".pv-features"),
  panel: root.querySelector(".pv-panel"),
  drawing: root.querySelector(".pv-drawing"),
  table: root.parentElement.querySelector(".pv-table"),
  summary: root.parentElement.querySelector(".pv-summary"),
};

let data, part, mode = "dim8b", focus = null, pinned = null;
let renderer, scene, camera, controls, partGroup, ghostGroup, raycaster, pointer, targets = [];

// ---------- formatting ----------
const fmtNum = (v) => (typeof v === "number" ? String(+v.toFixed(3)) : v);
function fmt(field, v) {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "object") return JSON.stringify(v);
  if (field === "dia") return "Ø" + fmtNum(v);
  if (["length", "width", "x"].includes(field)) return fmtNum(v) + " mm";
  return String(v);
}

// Features of a part: each a set of answer-key fields.
function features(p) {
  const t = p.truth, out = [];
  t.segments.forEach((s, i) => out.push({ id: "seg" + i, name: `Section ${i + 1}`, keys: ["dia", "length", "tol"].map((f) => `segments.${i}.${f}`) }));
  for (const [k, name, fs] of [["thread", "Thread", ["size", "length", "end"]], ["groove", "Groove", ["width", "dia", "x"]], ["cross_hole", "Cross hole", ["dia", "x"]]]) {
    if (t[k]) out.push({ id: k, name, keys: fs.map((f) => `${k}.${f}`) });
  }
  return out;
}
const truthAt = (p, key) => key.split(".").reduce((o, k) => (o == null ? o : o[/^\d+$/.test(k) ? +k : k]), p.truth);
const fieldOk = (p, m, key) => p.models[m].fields[key]?.ok;
const featureOk = (p, m, f) => f.keys.every((k) => fieldOk(p, m, k));

// ---------- geometry ----------
function pitchOf(size, dia) {
  const m = /x\s*(\d+(?:\.\d+)?)/i.exec(size || "");
  return m ? +m[1] : Math.max(1, dia * 0.12);
}

function buildPart(p) {
  const t = p.truth, segs = t.segments;
  const L = segs.reduce((a, s) => a + s.length, 0);
  const x0 = -L / 2;
  const group = new THREE.Group();
  targets = [];

  // Cut the shaft into pieces at section ends, the groove and the thread.
  const cuts = new Set([0, L]);
  let acc = 0;
  segs.forEach((s) => { acc += s.length; cuts.add(+acc.toFixed(4)); });
  if (t.groove) { cuts.add(t.groove.x); cuts.add(t.groove.x + t.groove.width); }
  let thr = null;
  if (t.thread) {
    thr = t.thread.end === "right" ? [L - t.thread.length, L] : [0, t.thread.length];
    cuts.add(thr[0]); cuts.add(thr[1]);
  }
  const xs = [...cuts].filter((x) => x >= 0 && x <= L).sort((a, b) => a - b);

  const segAt = (x) => { let a = 0; for (let i = 0; i < segs.length; i++) { if (x < a + segs[i].length + 1e-6) return i; a += segs[i].length; } return segs.length - 1; };

  for (let k = 0; k < xs.length - 1; k++) {
    const a = xs[k], b = xs[k + 1], len = b - a;
    if (len < 1e-3) continue;
    const mid = (a + b) / 2, si = segAt(mid), r = segs[si].dia / 2;
    let feature = "seg" + si, geo;
    if (t.groove && mid > t.groove.x && mid < t.groove.x + t.groove.width) {
      feature = "groove";
      geo = new THREE.CylinderGeometry(t.groove.dia / 2, t.groove.dia / 2, len, 64, 1);
    } else if (thr && mid > thr[0] && mid < thr[1]) {
      feature = "thread";
      const pitch = pitchOf(t.thread.size, segs[si].dia), depth = Math.min(0.6 * pitch, r * 0.15);
      const pts = [new THREE.Vector2(0, -len / 2)];
      const n = Math.max(2, Math.round(len / pitch));
      for (let j = 0; j <= n * 2; j++) pts.push(new THREE.Vector2(j % 2 ? r - depth : r, -len / 2 + (len * j) / (n * 2)));
      pts.push(new THREE.Vector2(0, len / 2));
      geo = new THREE.LatheGeometry(pts, 64);
    } else {
      geo = new THREE.CylinderGeometry(r, r, len, 64, 1);
    }
    geo.rotateZ(Math.PI / 2);
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: METAL, metalness: 0.75, roughness: 0.32 }));
    mesh.position.x = x0 + mid;
    mesh.userData.feature = feature;
    group.add(mesh); targets.push(mesh);
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 30), new THREE.LineBasicMaterial({ color: 0x1e201d, transparent: true, opacity: 0.35 }));
    edge.position.copy(mesh.position); group.add(edge);
  }

  if (t.cross_hole) {
    const si = segAt(t.cross_hole.x), h = segs[si].dia + 0.3;
    const geo = new THREE.CylinderGeometry(t.cross_hole.dia / 2, t.cross_hole.dia / 2, h, 40);
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x181a17, metalness: 0.2, roughness: 0.8 }));
    mesh.position.x = x0 + t.cross_hole.x;
    mesh.userData.feature = "cross_hole"; mesh.userData.hole = true;
    group.add(mesh); targets.push(mesh);
  }
  group.userData = { L, x0 };
  return group;
}

// The selected model's reading, drawn as a red outline wherever it differs from the drawing.
function buildGhost(p, m) {
  const g = new THREE.Group();
  const pred = p.models[m].pred;
  if (!pred || !Array.isArray(pred.segments)) return g;
  const { x0 } = partGroup.userData;
  const mat = () => new THREE.MeshBasicMaterial({ color: BAD, transparent: true, opacity: 0.16, depthWrite: false });
  const ring = (r, x) => {
    const c = new THREE.EllipseCurve(0, 0, r, r).getPoints(72).map((q) => new THREE.Vector3(0, q.x, q.y));
    const l = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(c), new THREE.LineBasicMaterial({ color: BAD }));
    l.position.x = x; return l;
  };
  let acc = 0;
  pred.segments.forEach((s, i) => {
    const d = +s?.dia, len = +s?.length;
    if (!(d > 0 && len > 0)) return;
    const same = fieldOk(p, m, `segments.${i}.dia`) && fieldOk(p, m, `segments.${i}.length`) && i < p.truth.segments.length;
    if (!same) {
      const geo = new THREE.CylinderGeometry(d / 2, d / 2, len, 64, 1, true); geo.rotateZ(Math.PI / 2);
      const mesh = new THREE.Mesh(geo, mat()); mesh.position.x = x0 + acc + len / 2; g.add(mesh);
      g.add(ring(d / 2, x0 + acc)); g.add(ring(d / 2, x0 + acc + len));
    }
    acc += len;
  });
  const gr = pred.groove;
  if (gr && +gr.x >= 0 && +gr.width > 0 && !(fieldOk(p, m, "groove.x") && fieldOk(p, m, "groove.width") && p.truth.groove)) {
    g.add(ring(Math.max(+gr.dia || 0, 1) / 2 + 0.6, x0 + +gr.x)); g.add(ring(Math.max(+gr.dia || 0, 1) / 2 + 0.6, x0 + +gr.x + +gr.width));
  }
  const ch = pred.cross_hole;
  if (ch && +ch.dia > 0 && +ch.x >= 0 && !(fieldOk(p, m, "cross_hole.x") && fieldOk(p, m, "cross_hole.dia") && p.truth.cross_hole)) {
    const h = (Math.max(...p.truth.segments.map((s) => s.dia)) + 8);
    const geo = new THREE.CylinderGeometry(+ch.dia / 2, +ch.dia / 2, h, 40, 1, true);
    const mesh = new THREE.Mesh(geo, mat()); mesh.position.x = x0 + +ch.x; g.add(mesh);
    const top = ring(+ch.dia / 2, 0); top.rotation.z = Math.PI / 2; top.position.set(x0 + +ch.x, h / 2, 0); g.add(top);
  }
  return g;
}

// ---------- colouring and panel ----------
function paint() {
  const feats = features(part);
  for (const mesh of targets) {
    const f = feats.find((q) => q.id === mesh.userData.feature);
    const mat = mesh.material;
    if (mesh.userData.hole) { mat.color.setHex(mode === "truth" ? 0x181a17 : featureOk(part, mode, f) ? 0x1f5a2c : 0x7a1f12); }
    else mat.color.setHex(mode === "truth" ? METAL : featureOk(part, mode, f) ? OK : BAD);
    const on = focus === mesh.userData.feature;
    mat.emissive.setHex(on ? 0xffffff : 0x000000);
    mat.emissiveIntensity = on ? 0.22 : 0;
  }
  [...els.chips.children].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.f === focus)));
  renderPanel();
}

function cell(p, m, key) {
  const f = key.split(".").pop(), v = p.models[m].fields[key];
  const ok = v.ok;
  return `<td class="${m === mode ? "pv-sel " : ""}${ok ? "pv-ok" : "pv-bad"}"><span class="pv-mark" aria-hidden="true">${ok ? "✓" : "✗"}</span> ${fmt(f, v.value)}<span class="pv-sr">${ok ? " (right)" : " (wrong)"}</span></td>`;
}

function extrasList(p, m) {
  const ex = p.models[m].extra, keys = Object.keys(ex);
  if (!keys.length) return "";
  const name = (k) => {
    const [a, b, c] = k.split(".");
    if (a === "segments") return `section ${+b + 1} ${(FIELD_NAMES[c] || c).toLowerCase()}`;
    return `${a.replace("_", " ")} ${(FIELD_NAMES[b] || b || "").toLowerCase()}`.trim();
  };
  return `<li><strong>${data.labels[m]}</strong> also reported, though the drawing has no such thing: ${keys.map((k) => `${name(k)} ${fmt(k.split(".").pop(), ex[k])}`).join(", ")}</li>`;
}

function renderPanel() {
  const feats = features(part), f = feats.find((q) => q.id === focus);
  const ms = Object.keys(data.labels);
  const head = `<tr><th scope="col">Field</th><th scope="col">On the drawing</th>${ms.map((m) => `<th scope="col"${m === mode ? ' class="pv-sel"' : ""}>${data.labels[m]}</th>`).join("")}</tr>`;
  if (!f) {
    els.panel.innerHTML = `<div class="pv-kicker">Test drawing #${part.id}</div>
      <h3>Hover a section of the part</h3>
      <p>Green means the model read every value of that feature right off the drawing; red means at least one was wrong. Red outlines show where the model thought the part was.</p>
      <div class="pv-scores">${ms.map((m) => `<div><span>${data.labels[m]}</span><b>${Math.round(part.models[m].score * 100)}%</b></div>`).join("")}</div>
      ${ms.some((m) => Object.keys(part.models[m].extra).length) ? `<ul class="pv-extra">${ms.map((m) => extrasList(part, m)).join("")}</ul>` : ""}`;
  } else {
    const rows = f.keys.map((k) => { const fld = k.split(".").pop(); return `<tr><th scope="row">${FIELD_NAMES[fld] || fld}</th><td>${fmt(fld, truthAt(part, k))}</td>${ms.map((m) => cell(part, m, k)).join("")}</tr>`; }).join("");
    els.panel.innerHTML = `<div class="pv-kicker">Test drawing #${part.id}</div><h3>${f.name}</h3>
      <table class="pv-fields"><thead>${head}</thead><tbody>${rows}</tbody></table>`;
  }
  // Full table for keyboard, screen-reader and no-WebGL readers.
  els.table.innerHTML = `<table class="pv-fields"><thead>${head.replace("Field", "Feature · field")}</thead><tbody>${feats.map((q) => q.keys.map((k) => { const fld = k.split(".").pop(); return `<tr><th scope="row">${q.name} · ${FIELD_NAMES[fld] || fld}</th><td>${fmt(fld, truthAt(part, k))}</td>${ms.map((m) => cell(part, m, k)).join("")}</tr>`; }).join("")).join("")}</tbody></table>`;
}

// ---------- scene ----------
function fit() {
  const { L } = partGroup.userData, w = els.stage.clientWidth, h = els.stage.clientHeight;
  camera.aspect = w / h; camera.updateProjectionMatrix();
  const maxD = Math.max(...part.truth.segments.map((s) => s.dia));
  const span = Math.max(L * 1.4, (maxD * 2.6) * camera.aspect);
  const dist = span / 2 / Math.tan((camera.fov * Math.PI) / 360) / camera.aspect;
  camera.position.set(dist * 0.28, dist * 0.42, dist * 0.86);
  controls.target.set(0, 0, 0); controls.update();
  renderer.setSize(w, h, false);
}

function loadPart(i) {
  part = data.parts[i];
  if (partGroup) scene.remove(partGroup);
  if (ghostGroup) scene.remove(ghostGroup);
  partGroup = buildPart(part); scene.add(partGroup);
  ghostGroup = new THREE.Group(); scene.add(ghostGroup);
  focus = pinned = null;
  els.chips.innerHTML = features(part).map((f) => `<button type="button" data-f="${f.id}" aria-pressed="false">${f.name}</button>`).join("");
  els.drawing.innerHTML = `<a href="parts/${part.image}" target="_blank" rel="noopener"><img src="parts/${part.image}" alt="The generated drawing of test part #${part.id} that both models read" loading="lazy" width="1400" height="990"></a><span>The drawing both models were given · open full size</span>`;
  [...els.tabs.children].forEach((b, j) => b.setAttribute("aria-selected", String(j === i)));
  setMode(mode);
  fit();
}

function setMode(m) {
  mode = m;
  [...els.modes.children].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.m === m)));
  scene.remove(ghostGroup);
  ghostGroup = m === "truth" ? new THREE.Group() : buildGhost(part, m);
  ghostGroup.rotation.x = partGroup.rotation.x;
  scene.add(ghostGroup);
  paint();
}

function onPointer(e) {
  const r = renderer.domElement.getBoundingClientRect();
  pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObjects(targets, false)[0];
  const f = hit ? hit.object.userData.feature : pinned;
  renderer.domElement.style.cursor = hit ? "pointer" : "grab";
  if (f !== focus) { focus = f; paint(); }
  return hit;
}

function init() {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  els.stage.prepend(renderer.domElement);
  scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  const key = new THREE.DirectionalLight(0xffffff, 1.3); key.position.set(60, 120, 90); scene.add(key);
  camera = new THREE.PerspectiveCamera(30, 1, 1, 5000);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableZoom = false; controls.enablePan = false; controls.enableDamping = true;
  controls.minPolarAngle = 0.35; controls.maxPolarAngle = 2.6;
  controls.minAzimuthAngle = -1.1; controls.maxAzimuthAngle = 1.1;
  let spinning = !reduceMotion;
  raycaster = new THREE.Raycaster(); pointer = new THREE.Vector2();

  const el = renderer.domElement;
  el.addEventListener("pointermove", onPointer);
  el.addEventListener("pointerleave", () => { if (focus !== pinned) { focus = pinned; paint(); } });
  el.addEventListener("pointerdown", () => { spinning = false; });
  el.addEventListener("click", (e) => { const hit = onPointer(e); pinned = hit ? hit.object.userData.feature : null; focus = pinned; paint(); });

  els.tabs.innerHTML = data.parts.map((p, i) => {
    const g = Math.round(p.models.dim8b.score * 100), b = Math.round(p.models.base8b.score * 100);
    return `<button type="button" role="tab" aria-selected="false" data-i="${i}"><b>Shaft ${String.fromCharCode(65 + i)}</b><span>DimReader ${g}% · Qwen ${b}%</span></button>`;
  }).join("");
  els.tabs.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) loadPart(+b.dataset.i); });
  els.modes.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setMode(b.dataset.m); });
  els.chips.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; pinned = focus = pinned === b.dataset.f ? null : b.dataset.f; spinning = false; paint(); });

  const s = data.summary;
  els.summary.innerHTML = `These are five shafts from the held-out test set, with the answers each model actually gave. DimReader-8B v2 is ahead on three and level on two. Across all ${s.n} shaft questions in the test set it scores <b>${s.new.toFixed(1)}%</b> and Qwen3-VL-8B, the model it was trained from, <b>${s.base.toFixed(1)}%</b>; DimReader-8B v2 is ahead on ${s.better}, behind on ${s.worse}, level on ${s.level}.`;

  new ResizeObserver(fit).observe(els.stage);
  loadPart(0);
  // Turn the shaft slowly about its own axis, as on a lathe, until the visitor takes over.
  renderer.setAnimationLoop(() => {
    if (spinning) { partGroup.rotation.x += 0.006; ghostGroup.rotation.x = partGroup.rotation.x; }
    controls.update(); renderer.render(scene, camera);
  });
}

async function start() {
  data = await (await fetch("parts/parts.json")).json();
  const probe = document.createElement("canvas");
  if (!(probe.getContext("webgl2") || probe.getContext("webgl"))) {
    root.classList.add("pv-nogl");
    part = data.parts[0];
    els.tabs.innerHTML = ""; renderPanel(); return;
  }
  init();
}

new IntersectionObserver((entries, obs) => {
  if (entries.some((e) => e.isIntersecting)) { obs.disconnect(); start(); }
}, { rootMargin: "300px" }).observe(root);
