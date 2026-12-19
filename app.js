'use strict';
/* PFP Modifier — tout tourne dans le navigateur (face-api / TensorFlow.js). */

const MODEL_URL = 'models';
const PREVIEW_SIDE = 1600;      // taille de travail pour détection et aperçus
const MAX_PIXELS = 16_000_000;  // limite de surface canvas (iOS)

const $ = (s, r = document) => r.querySelector(s);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));
let uidCounter = 0;
const nid = (p) => p + (++uidCounter);

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'value') e.value = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k);
  return e;
}

const state = {
  photos: [],   // {id, file, name, w, h, thumb, previewBlob, previewUrl, ready, processed, error}
  faces: [],    // {id, photoId, box:{x,y,w,h} (px originaux), angle, desc, thumb, groupId}
  groups: [],   // {id, name, replId}
  repls: [],    // {id, file, name, thumb, src(canvas), face:{cx,cy,size,angle}|null, useFace, ready, error}
  selected: new Set(),
  threshold: 0.52,
  settings: { shape: 'ellipse', scale: 1.4, rotate: true, outline: false },
  results: new Map(), // photoId -> {sig, url}
  busy: false,
};
let groupCounter = 0;

/* ---------- Modèles ---------- */
let modelsPromise = null;
function loadModels() {
  if (!modelsPromise) {
    modelsPromise = (async () => {
      setStatus('Chargement des modèles de reconnaissance (≈12 Mo, une seule fois)…', null);
      try { await faceapi.tf.setBackend('webgl'); } catch (e) { /* repli CPU */ }
      await faceapi.tf.ready();
      await Promise.all([
        faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL),
        faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
        faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
      ]);
    })().catch((err) => { modelsPromise = null; throw err; });
  }
  return modelsPromise;
}

/* ---------- Images ---------- */
function loadImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => resolve(Object.assign(img, { _url: url }));
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('format illisible')); };
    img.src = url;
  });
}
function freeImage(img) { URL.revokeObjectURL(img._url); img.removeAttribute('src'); }

function fitCanvas(src, w, h, maxSide) {
  let k = Math.min(1, maxSide / Math.max(w, h), Math.sqrt(MAX_PIXELS / (w * h)));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w * k));
  c.height = Math.max(1, Math.round(h * k));
  c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
  return c;
}
function toBlob(canvas, type = 'image/jpeg', q = 0.92) {
  return new Promise((res, rej) => canvas.toBlob((b) => (b ? res(b) : rej(new Error('export impossible'))), type, q));
}
function squareThumb(src, cx, cy, size, out = 160) {
  const c = document.createElement('canvas');
  c.width = c.height = out;
  const ctx = c.getContext('2d');
  ctx.drawImage(src, cx - size / 2, cy - size / 2, size, size, 0, 0, out, out);
  return c.toDataURL('image/jpeg', 0.82);
}
function coverThumb(canvas, out = 200) {
  const s = Math.min(canvas.width, canvas.height);
  return squareThumb(canvas, canvas.width / 2, canvas.height / 2, s, out);
}
const isImage = (f) => f && (f.type.startsWith('image/') || /\.(heic|heif|jpe?g|png|webp|gif|avif)$/i.test(f.name));

/* ---------- Photos ---------- */
let prepChain = Promise.resolve();
function addPhotos(files) {
  for (const file of files) {
    if (!isImage(file)) continue;
    const p = { id: nid('p'), file, name: file.name, w: 0, h: 0, thumb: null, previewBlob: null, previewUrl: null, ready: null, processed: false, error: null };
    p.ready = prepChain = prepChain.then(() => preparePhoto(p));
    state.photos.push(p);
  }
  renderPhotos();
  updateButtons();
}
async function preparePhoto(p) {
  if (!state.photos.includes(p)) return;
  try {
    const img = await loadImage(p.file);
    p.w = img.naturalWidth; p.h = img.naturalHeight;
    const c = fitCanvas(img, p.w, p.h, PREVIEW_SIDE);
    freeImage(img);
    p.previewBlob = await toBlob(c, 'image/jpeg', 0.9);
    p.previewUrl = URL.createObjectURL(p.previewBlob);
    p.thumb = coverThumb(c, 220);
  } catch (err) {
    p.error = 'Illisible';
    p.processed = true;
  }
  renderPhotos();
}
function removePhoto(id) {
  const p = state.photos.find((x) => x.id === id);
  if (!p) return;
  state.photos = state.photos.filter((x) => x !== p);
  const gone = new Set(state.faces.filter((f) => f.photoId === id).map((f) => f.id));
  state.faces = state.faces.filter((f) => !gone.has(f.id));
  gone.forEach((fid) => state.selected.delete(fid));
  if (p.previewUrl) URL.revokeObjectURL(p.previewUrl);
  const r = state.results.get(id);
  if (r) { URL.revokeObjectURL(r.url); state.results.delete(id); }
  cleanupGroups();
  renderAll();
}

/* ---------- Remplacements ---------- */
let replChain = Promise.resolve();
function addRepls(files, extra = null) {
  for (const file of files) {
    if (!isImage(file)) continue;
    const r = {
      id: nid('r'), file, name: file.name, thumb: null, preview: null, src: null, face: null,
      crop: null, cropEdited: false, bg: { mode: 'none', tol: 30 }, cut: null, rev: 0, ready: false, error: null,
      style: defaultStyle(), adj: defaultAdj(), collar: defaultCollar(),
    };
    if (extra) Object.assign(r, extra);
    state.repls.push(r);
    replChain = replChain.then(() => prepareRepl(r));
  }
  renderRepls();
}
async function prepareRepl(r) {
  if (!state.repls.includes(r)) return;
  try {
    if (!r.hash) r.hash = await hashBlob(r.file);
    const dup = state.repls.find((x) => x !== r && x.hash === r.hash);
    if (dup) {
      state.repls = state.repls.filter((x) => x !== r);
      toast(`« ${baseName(dup.name)} » est déjà dans la liste.`);
      renderRepls();
      return;
    }
    await libReady;
    const it = libItem(r.hash);
    if (it) {
      const fromFile = r.file !== it.src;
      await restoreFromLib(r, it);
      if (fromFile) toast(`Déjà dans la bibliothèque : « ${it.name} ». Recadrage et retouches récupérés.`);
      renderRepls(); renderGroups(); scheduleRender();
      return;
    }
    const img = await loadImage(r.file);
    r.src = fitCanvas(img, img.naturalWidth, img.naturalHeight, 1024);
    freeImage(img);
    r.thumb = coverThumb(r.src, 200);
    r.crop = defaultCrop(r, 'auto');
    const am = r.pudgy ? pudgyPreset(r.pudgy.kind) : autoModel();
    if (am) await applyModelToRepl(r, am);
    r.ready = true;
    updatePreview(r);
    renderRepls(); renderGroups();
    // Si l'image contient un visage, le cadrage par défaut se fait dessus.
    try {
      await loadModels();
      const dets = await faceapi.detectAllFaces(r.src, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 })).withFaceLandmarks();
      if (dets.length) {
        const d = dets.reduce((a, b) => (a.detection.box.area > b.detection.box.area ? a : b));
        const b = d.detection.box;
        r.face = { cx: b.x + b.width / 2, cy: b.y + b.height / 2, size: Math.max(b.width, b.height), angle: eyeAngle(d.landmarks) };
        if (!r.cropEdited) { r.crop = defaultCrop(r, 'auto'); r.rev++; }
      }
      if (!state.busy) setStatus('');
    } catch (e) { /* pas grave : centrage simple */ }
  } catch (err) {
    r.error = 'Illisible';
  }
  r.patch = null;
  if (r.ready) updatePreview(r);
  if (libItem(r.hash)) libSave(r); // sauvegardée pendant la recherche de visage : garde le cadrage final
  renderRepls(); renderGroups(); scheduleRender();
}

// Réglages propres à chaque image de remplacement ('global' = suivre l'étape 3)
const defaultStyle = () => ({ shape: 'global', size: 1, outline: 'global', flip: false });
const defaultAdj = () => ({ bright: 0, contrast: 0, sat: 0 });
const adjIsNeutral = (a) => !a.bright && !a.contrast && !a.sat;
// Retouches (luminosité, contraste, saturation) appliquées pixel par pixel : fonctionne partout, y compris vieux Safari.
function adjustCanvas(src, a) {
  if (adjIsNeutral(a)) return src;
  const c = document.createElement('canvas');
  c.width = src.width; c.height = src.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(src, 0, 0);
  const img = ctx.getImageData(0, 0, c.width, c.height), d = img.data;
  const C = a.contrast * 1.28, cf = (259 * (C + 255)) / (255 * (259 - C));
  const b = a.bright * 0.96, sf = 1 + a.sat / 100;
  for (let i = 0; i < d.length; i += 4) {
    let r = d[i], g = d[i + 1], bl = d[i + 2];
    const gray = 0.299 * r + 0.587 * g + 0.114 * bl;
    r = gray + (r - gray) * sf; g = gray + (g - gray) * sf; bl = gray + (bl - gray) * sf;
    d[i] = (r - 128) * cf + 128 + b; d[i + 1] = (g - 128) * cf + 128 + b; d[i + 2] = (bl - 128) * cf + 128 + b;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}
// 'auto' = visage s'il y en a un, sinon carré central ; 'face' ; 'full' = image entière visible
function defaultCrop(r, kind) {
  const w = r.src.width, h = r.src.height;
  if ((kind === 'auto' || kind === 'face') && r.face) {
    return { cx: r.face.cx, cy: r.face.cy, size: r.face.size * 1.6, angle: r.face.angle };
  }
  return { cx: w / 2, cy: h / 2, size: kind === 'full' ? Math.max(w, h) : Math.min(w, h), angle: 0 };
}
function updatePreview(r) {
  const p = getPatch(r, false);
  const c = document.createElement('canvas');
  c.width = c.height = 160;
  c.getContext('2d').drawImage(p, 0, 0, 160, 160);
  r.preview = c.toDataURL('image/png');
}
function removeRepl(id) {
  state.repls = state.repls.filter((r) => r.id !== id);
  state.groups.forEach((g) => { if (g.replId === id) g.replId = null; });
  renderAll(); scheduleRender();
}

/* ---------- Détection ---------- */
function centroid(pts) {
  let x = 0, y = 0;
  for (const p of pts) { x += p.x; y += p.y; }
  return { x: x / pts.length, y: y / pts.length };
}
function eyeAngle(lm) {
  const l = centroid(lm.getLeftEye()), r = centroid(lm.getRightEye());
  return Math.atan2(r.y - l.y, r.x - l.x);
}
async function detectPhoto(p) {
  await p.ready;
  if (p.error || !p.previewBlob) return [];
  const img = await loadImage(p.previewBlob);
  const c = document.createElement('canvas');
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  c.getContext('2d').drawImage(img, 0, 0);
  freeImage(img);
  const k = p.w / c.width;
  const dets = await faceapi
    .detectAllFaces(c, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.45, maxResults: 100 }))
    .withFaceLandmarks()
    .withFaceDescriptors();
  return dets.map((d) => {
    const b = d.detection.box;
    return {
      id: nid('f'),
      photoId: p.id,
      box: { x: b.x * k, y: b.y * k, w: b.width * k, h: b.height * k },
      angle: eyeAngle(d.landmarks),
      desc: d.descriptor,
      thumb: squareThumb(c, b.x + b.width / 2, b.y + b.height / 2, Math.max(b.width, b.height) * 1.35, 128),
      groupId: null,
    };
  });
}
async function detect() {
  const todo = state.photos.filter((p) => !p.processed);
  if (!todo.length || state.busy) return;
  state.busy = true; updateButtons();
  try {
    await loadModels();
    const found = [];
    for (let i = 0; i < todo.length; i++) {
      const p = todo[i];
      setStatus(`Analyse de « ${p.name} » (${i + 1}/${todo.length})`, i / todo.length);
      await nextFrame();
      try {
        const faces = await detectPhoto(p);
        if (!state.photos.includes(p)) continue;
        found.push(...faces);
        p.faceCount = faces.length;
      } catch (err) {
        console.error(err);
        p.error = 'Erreur';
      }
      p.processed = true;
      renderPhotos();
    }
    state.faces.push(...found);
    integrateFaces(found);
    setStatus(`${found.length} visage${found.length > 1 ? 's' : ''} trouvé${found.length > 1 ? 's' : ''} sur ${todo.length} photo${todo.length > 1 ? 's' : ''}.`);
  } catch (err) {
    console.error(err);
    setStatus('Impossible de charger les modèles : ' + err.message + '. Vérifie que l\'app est servie par un serveur (voir LISEZMOI).');
  } finally {
    state.busy = false;
    renderAll();
    scheduleRender();
  }
}

/* ---------- Regroupement ---------- */
function dist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s);
}
// Classification hiérarchique « average linkage », avec interdiction de réunir deux visages d'une même photo.
function clusterFaces(faces, t) {
  faces = faces.filter((f) => f.desc); // les visages ajoutés à la main n'ont pas d'empreinte
  const n = faces.length;
  if (!n) return [];
  const members = faces.map((f) => [f]);
  const active = new Array(n).fill(true);
  const D = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const d = faces[i].photoId === faces[j].photoId ? Infinity : dist(faces[i].desc, faces[j].desc);
    D[i][j] = D[j][i] = d;
  }
  for (;;) {
    let bi = -1, bj = -1, bd = t;
    for (let i = 0; i < n; i++) {
      if (!active[i]) continue;
      for (let j = i + 1; j < n; j++) if (active[j] && D[i][j] < bd) { bd = D[i][j]; bi = i; bj = j; }
    }
    if (bi < 0) break;
    const ni = members[bi].length, nj = members[bj].length;
    for (let k = 0; k < n; k++) {
      if (!active[k] || k === bi || k === bj) continue;
      const a = D[bi][k], b = D[bj][k];
      const d = a === Infinity || b === Infinity ? Infinity : (ni * a + nj * b) / (ni + nj);
      D[bi][k] = D[k][bi] = d;
    }
    members[bi].push(...members[bj]);
    active[bj] = false;
  }
  return members.filter((_, i) => active[i]);
}
function newGroup() {
  const g = { id: nid('g'), name: `Personne ${++groupCounter}`, replId: null };
  state.groups.push(g);
  return g;
}
const facesOf = (gid) => state.faces.filter((f) => f.groupId === gid);
// Rattache de nouveaux visages aux personnes existantes sans casser les corrections manuelles.
function integrateFaces(newFaces) {
  const clusters = clusterFaces(newFaces, state.threshold);
  for (const c of clusters) {
    let best = null, bd = state.threshold;
    for (const g of state.groups) {
      const all = facesOf(g.id), gf = all.filter((f) => f.desc);
      if (!gf.length || all.some((f) => c.some((x) => x.photoId === f.photoId))) continue;
      let s = 0;
      for (const a of c) for (const b of gf) s += dist(a.desc, b.desc);
      const d = s / (c.length * gf.length);
      if (d < bd) { bd = d; best = g; }
    }
    const g = best || newGroup();
    c.forEach((f) => { f.groupId = g.id; });
  }
}
function regroupAll() {
  const old = new Map(state.faces.map((f) => [f.id, f.groupId]));
  const oldGroups = new Map(state.groups.map((g) => [g.id, g]));
  const active = state.faces.filter((f) => f.groupId !== 'ignored');
  state.groups = []; groupCounter = 0;
  for (const c of clusterFaces(active, state.threshold)) {
    const g = newGroup();
    // Garde le nom et l'image de l'ancien groupe majoritaire
    const votes = new Map();
    c.forEach((f) => { f.groupId = g.id; const o = old.get(f.id); votes.set(o, (votes.get(o) || 0) + 1); });
    const top = [...votes.entries()].sort((a, b) => b[1] - a[1])[0];
    const og = top && oldGroups.get(top[0]);
    if (og) { g.replId = og.replId; if (!/^Personne \d+$/.test(og.name)) g.name = og.name; }
  }
  // Visages ajoutés à la main : restent avec la même image de remplacement
  for (const f of state.faces) {
    if (f.desc || f.groupId === 'ignored') continue;
    const og = oldGroups.get(old.get(f.id));
    let g = og && og.replId && state.groups.find((x) => x.replId === og.replId);
    if (!g) { g = newGroup(); if (og) { g.replId = og.replId; if (!/^Personne \d+$/.test(og.name)) g.name = og.name; } }
    f.groupId = g.id;
  }
  state.selected.clear();
  renderAll(); scheduleRender();
}
function cleanupGroups() {
  const used = new Set(state.faces.map((f) => f.groupId));
  state.groups = state.groups.filter((g) => used.has(g.id));
}
function sortedGroups() {
  const counts = new Map();
  state.faces.forEach((f) => counts.set(f.groupId, (counts.get(f.groupId) || 0) + 1));
  return state.groups.slice().sort((a, b) => (counts.get(b.id) || 0) - (counts.get(a.id) || 0));
}
function moveSelected(target) {
  if (!state.selected.size) return;
  let gid = target;
  if (target === 'new') gid = newGroup().id;
  state.faces.forEach((f) => { if (state.selected.has(f.id)) f.groupId = gid; });
  state.selected.clear();
  cleanupGroups();
  renderGroups(); scheduleRender();
}
function mergeGroups(intoId, fromId) {
  const into = state.groups.find((g) => g.id === intoId), from = state.groups.find((g) => g.id === fromId);
  if (!into || !from) return;
  state.faces.forEach((f) => { if (f.groupId === fromId) f.groupId = intoId; });
  if (!into.replId) into.replId = from.replId;
  cleanupGroups();
  renderGroups(); scheduleRender();
}

/* ---------- Rendu ---------- */
const rawSource = (r) => (r.bg.mode !== 'none' && r.cut ? r.cut : r.src);
function replSource(r) {
  if (r.view && r.viewKey === r.rev) return r.view;
  r.view = adjustCanvas(rawSource(r), r.adj); r.viewKey = r.rev;
  return r.view;
}
// Dessine le cadrage d'une image de remplacement dans un carré de N px.
function withCrop(ctx, crop, N, flip, fn) {
  ctx.save();
  ctx.translate(N / 2, N / 2);
  ctx.scale(N / crop.size, N / crop.size);
  if (flip) ctx.scale(-1, 1);
  ctx.rotate(-crop.angle);
  ctx.translate(-crop.cx, -crop.cy);
  fn();
  ctx.restore();
}
function drawCrop(ctx, src, crop, N, flip) {
  withCrop(ctx, crop, N, flip, () => ctx.drawImage(src, 0, 0));
}
// sticker = contour blanc qui suit la silhouette détourée
function getPatch(r, sticker) {
  const key = `${r.rev}|${sticker ? 1 : 0}`;
  if (r.patch && r.patchKey === key) return r.patch;
  const N = 768;
  const base = document.createElement('canvas');
  base.width = base.height = N;
  const bctx = base.getContext('2d');
  drawCrop(bctx, replSource(r), r.crop, N, r.style.flip);
  if (r.erase) { bctx.globalCompositeOperation = 'destination-out'; drawCrop(bctx, r.erase, r.crop, N, r.style.flip); }
  cutCollar(bctx, r.collar, r.src.width, r.src.height, r.crop, N, r.style.flip);
  let c = base;
  if (sticker) {
    const sil = document.createElement('canvas');
    sil.width = sil.height = N;
    const sctx = sil.getContext('2d');
    sctx.drawImage(base, 0, 0);
    sctx.globalCompositeOperation = 'source-in';
    sctx.fillStyle = '#fff';
    sctx.fillRect(0, 0, N, N);
    c = document.createElement('canvas');
    c.width = c.height = N;
    const ctx = c.getContext('2d');
    const lw = N * 0.025;
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2;
      ctx.drawImage(sil, Math.cos(a) * lw, Math.sin(a) * lw);
    }
    // garde seulement l'anneau extérieur, pour que le blanc ne transparaisse pas à travers l'image
    ctx.globalCompositeOperation = 'destination-out';
    for (let i = 0; i < 4; i++) ctx.drawImage(sil, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(base, 0, 0);
  }
  r.patch = c; r.patchKey = key;
  return c;
}
function shapePath(ctx, shape, s) {
  ctx.beginPath();
  addShape(ctx, shape, s);
}
function addShape(ctx, shape, s) {
  const h = s / 2;
  if (shape === 'circle') { ctx.moveTo(h, 0); ctx.arc(0, 0, h, 0, Math.PI * 2); }
  else if (shape === 'ellipse') { ctx.moveTo(h * 0.84, 0); ctx.ellipse(0, 0, h * 0.84, h, 0, 0, Math.PI * 2); }
  else if (shape === 'rounded') {
    const rr = s * 0.22;
    ctx.moveTo(-h + rr, -h);
    ctx.arcTo(h, -h, h, h, rr); ctx.arcTo(h, h, -h, h, rr);
    ctx.arcTo(-h, h, -h, -h, rr); ctx.arcTo(-h, -h, h, -h, rr);
    ctx.closePath();
  } else if (shape === 'hexagon') {
    for (let i = 0; i < 6; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 3;
      ctx[i ? 'lineTo' : 'moveTo'](Math.cos(a) * h, Math.sin(a) * h);
    }
    ctx.closePath();
  } else if (shape === 'star') {
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 5, rad = i % 2 ? h * 0.5 : h;
      ctx[i ? 'lineTo' : 'moveTo'](Math.cos(a) * rad, Math.sin(a) * rad + h * 0.06);
    }
    ctx.closePath();
  } else if (shape === 'heart') {
    ctx.moveTo(0, -h * 0.5);
    ctx.bezierCurveTo(h * 0.12, -h * 0.98, h * 1.02, -h * 0.98, h * 0.98, -h * 0.32);
    ctx.bezierCurveTo(h * 0.95, h * 0.2, h * 0.38, h * 0.55, 0, h * 0.95);
    ctx.bezierCurveTo(-h * 0.38, h * 0.55, -h * 0.95, h * 0.2, -h * 0.98, -h * 0.32);
    ctx.bezierCurveTo(-h * 1.02, -h * 0.98, -h * 0.12, -h * 0.98, 0, -h * 0.5);
    ctx.closePath();
  } else ctx.rect(-h, -h, s, s);
}
const replFor = (f) => {
  const g = state.groups.find((x) => x.id === f.groupId);
  const r = g && g.replId && state.repls.find((x) => x.id === g.replId);
  return r && r.ready ? r : null;
};
const NO_FADJ = { dx: 0, dy: 0, k: 1, rot: 0, hidden: false, flip: false };
const fadjOf = (f) => f.adj || NO_FADJ;
const effShape = (r) => (r.style.shape === 'global' ? state.settings.shape : r.style.shape);
const effOutline = (r) => (r.style.outline === 'global' ? state.settings.outline : r.style.outline === 'on');
const hasRepl = (p) => state.faces.some((f) => f.photoId === p.id && replFor(f));
// Ordre d'empilement des visages d'une photo : z croissant = du fond vers le devant (à z égal, ordre de la liste)
const byZ = (a, b) => (a.z || 0) - (b.z || 0);
const photoFaces = (pid) => state.faces.filter((f) => f.photoId === pid).sort(byZ);
function photoSig(p) {
  const st = state.settings;
  const parts = photoFaces(p.id).map((f) => {
    const r = replFor(f), a = fadjOf(f);
    if (!r || a.hidden) return '';
    return `${f.id}:${r.id}:${r.rev}:${a.dx.toFixed(4)}:${a.dy.toFixed(4)}:${a.k.toFixed(4)}:${a.rot.toFixed(4)}:${a.flip ? 1 : 0}`;
  }).filter(Boolean);
  if (!parts.length) return '';
  return `${st.shape}|${st.scale}|${st.rotate}|${st.outline}|${parts.join(',')}`;
}
// Position, taille et angle d'un visage remplacé, en pixels du canvas (k = échelle canvas / photo).
function faceGeom(f, r, k) {
  const st = state.settings, a = fadjOf(f);
  const fs = Math.max(f.box.w, f.box.h);
  return {
    x: (f.box.x + f.box.w / 2 + a.dx * fs) * k,
    y: (f.box.y + f.box.h / 2 + a.dy * fs) * k,
    s: fs * st.scale * r.style.size * a.k * k,
    angle: (st.rotate ? f.angle : 0) + a.rot,
  };
}
function drawFace(ctx, f, r, k) {
  const { x, y, s, angle } = faceGeom(f, r, k);
  const shape = effShape(r), outline = effOutline(r);
  const free = shape === 'none';
  const cutout = r.bg.mode !== 'none' && r.cut;
  const patch = getPatch(r, free && outline && cutout);
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  if (fadjOf(f).flip) ctx.scale(-1, 1); // miroir de ce visage seulement
  if (free) {
    ctx.drawImage(patch, -s / 2, -s / 2, s, s);
    if (outline && !cutout) {
      ctx.lineWidth = Math.max(2, s * 0.03);
      ctx.strokeStyle = '#fff';
      ctx.strokeRect(-s / 2, -s / 2, s, s);
    }
  } else {
    shapePath(ctx, shape, s);
    ctx.save();
    ctx.clip();
    ctx.drawImage(patch, -s / 2, -s / 2, s, s);
    ctx.restore();
    if (outline) {
      ctx.lineWidth = Math.max(2, s * 0.03);
      ctx.strokeStyle = '#fff';
      ctx.lineJoin = 'round';
      ctx.stroke();
    }
  }
  ctx.restore();
}
function drawFaces(ctx, p, k) {
  for (const f of photoFaces(p.id)) {
    if (fadjOf(f).hidden) continue;
    const r = replFor(f);
    if (r) drawFace(ctx, f, r, k);
  }
}
async function renderPhoto(p, full) {
  const img = await loadImage(full ? p.file : p.previewBlob);
  const c = fitCanvas(img, img.naturalWidth, img.naturalHeight, full ? Infinity : PREVIEW_SIDE);
  freeImage(img);
  drawFaces(c.getContext('2d'), p, c.width / p.w);
  return toBlob(c, 'image/jpeg', full ? 0.93 : 0.85);
}

let renderTimer = null, renderToken = 0;
function scheduleRender() {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(renderResults, 250);
}
async function renderResults() {
  const token = ++renderToken;
  drawResultsGrid();
  for (const p of state.photos) {
    if (token !== renderToken) return;
    if (!p.processed || p.error) continue;
    const sig = photoSig(p);
    const cur = state.results.get(p.id);
    if (!sig) {
      if (cur) { URL.revokeObjectURL(cur.url); state.results.delete(p.id); drawResultsGrid(); }
      continue;
    }
    if (cur && cur.sig === sig) continue;
    markBusy(p.id, true);
    try {
      const blob = await renderPhoto(p, false);
      if (token !== renderToken) return;
      if (cur) URL.revokeObjectURL(cur.url);
      state.results.set(p.id, { sig, url: URL.createObjectURL(blob) });
    } catch (err) { console.error(err); }
    drawResultsGrid();
    await nextFrame();
  }
}

/* ---------- Export ---------- */
const outName = (p) => p.name.replace(/\.[^.]+$/, '') + '-pfp.jpg';
async function buildFiles(photos) {
  const files = [];
  for (const p of photos) {
    const blob = await renderPhoto(p, true);
    files.push(new File([blob], outName(p), { type: 'image/jpeg' }));
  }
  return files;
}
async function deliver(files) {
  if (navigator.canShare && navigator.share) {
    let ok = false;
    try { ok = navigator.canShare({ files }); } catch (e) { ok = false; }
    if (ok) {
      try { await navigator.share({ files }); return 'done'; }
      catch (e) {
        if (e.name === 'AbortError') return 'done';
        if (e.name === 'NotAllowedError') return 'retap';
      }
    }
  }
  for (const f of files) {
    const a = el('a', { href: URL.createObjectURL(f), download: f.name });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
    await sleep(350);
  }
  return 'done';
}
// Le partage iOS exige un geste récent : si la préparation a été longue, on demande un second appui.
async function saveWithButton(btn, getFiles, label) {
  if (btn._files) {
    const files = btn._files; btn._files = null; btn.textContent = label;
    await deliver(files);
    return;
  }
  btn.disabled = true; btn.textContent = 'Préparation…';
  try {
    const files = await getFiles();
    btn.disabled = false;
    if ((await deliver(files)) === 'retap') { btn._files = files; btn.textContent = 'Toucher pour enregistrer'; return; }
  } catch (err) {
    console.error(err); alertStatus('Export impossible : ' + err.message);
  }
  btn.disabled = false; btn.textContent = label;
  updateButtons();
}

/* ---------- Visionneuse ---------- */
const viewer = { photo: null, fullFile: null, fullUrl: null, token: 0 };
async function openViewer(id, edit) {
  const p = state.photos.find((x) => x.id === id);
  const r = state.results.get(id);
  if (!p) return;
  viewer.photo = p; viewer.fullFile = null;
  const token = ++viewer.token;
  if (viewer.fullUrl) { URL.revokeObjectURL(viewer.fullUrl); viewer.fullUrl = null; }
  setFxMode(false);
  $('#viewer-img').src = r ? r.url : p.previewUrl;
  $('#viewer-edit').hidden = !canFx(p);
  $('#viewer-edit').textContent = hasRepl(p) ? 'Ajuster les visages' : 'Ajouter un visage';
  $('#viewer-save').hidden = !r;
  $('#viewer-save').textContent = 'Préparation…';
  $('#viewer-save').disabled = true;
  $('#viewer').hidden = false;
  document.body.style.overflow = 'hidden';
  if (edit) { startFx(); return; }
  if (!r) return;
  try {
    const [file] = await buildFiles([p]);
    if (token !== viewer.token) return;
    viewer.fullFile = file;
    viewer.fullUrl = URL.createObjectURL(file);
    $('#viewer-img').src = viewer.fullUrl; // l'appui long enregistre la pleine résolution
    $('#viewer-save').textContent = 'Enregistrer';
    $('#viewer-save').disabled = false;
  } catch (err) {
    $('#viewer-save').textContent = 'Erreur';
  }
}
function closeViewer() {
  viewer.token++;
  setFxMode(false);
  $('#viewer').hidden = true;
  document.body.style.overflow = '';
  if (viewer.fullUrl) { URL.revokeObjectURL(viewer.fullUrl); viewer.fullUrl = null; }
  $('#viewer-img').removeAttribute('src');
}

/* ---------- Ajustement visage par visage sur la photo finale ---------- */
const fx = { on: false, base: null, k: 1, sel: null, pointers: new Map(), mode: null, moved: false, view: { z: 1, x: 0, y: 0 },
  undo: [], redo: [], pushed: false, sliding: false, wheelT: 0, hold: null, start: null,
  fit: 1, dpr: 1, tap: null, lock: false };
// Verrou : seule l'image verrouillée réagit aux gestes, tout le reste déplace / zoome la photo. Choix retenu sur l'appareil.
try { fx.lock = localStorage.getItem('pfp-fx-lock') === '1'; } catch (e) { /* stockage indisponible */ }
const FX_HIST = 100, FX_HOLD_MS = 500;
const FX_ZMAX = 10, FX_ZMIN = 0.5;
const FX_MARGIN = 0.15; // on peut amener au centre de l'écran tout point de la photo, et un peu au-delà des bords
// Le canvas occupe tout l'écran. Un point b de la photo (px de fx.base) s'affiche en (b - view) * fxS(), en px canvas ;
// z = 1 : la photo entière tient à l'écran (fx.fit = échelle correspondante).
const fxS = () => fx.fit * fx.view.z;
const fxPx = () => fx.dpr / fxS(); // 1 px écran, en px photo
function fxFitView() {
  const cv = $('#viewer-canvas');
  fx.view.z = 1;
  fx.view.x = (fx.base.width - cv.width / fx.fit) / 2;
  fx.view.y = (fx.base.height - cv.height / fx.fit) / 2;
}
const fxIsFit = () => {
  const v = fx.view, cv = $('#viewer-canvas'), u = fxPx();
  return Math.abs(v.z - 1) < 0.001 && Math.abs(v.x - (fx.base.width - cv.width / fx.fit) / 2) < u && Math.abs(v.y - (fx.base.height - cv.height / fx.fit) / 2) < u;
};
// Ajuste le canvas à la taille de l'écran (ouverture, rotation du téléphone) en gardant le centre de la vue.
function fxLayout(reset) {
  if (!fx.on || !fx.base) return;
  const cv = $('#viewer-canvas'), rc = cv.getBoundingClientRect(), v = fx.view;
  if (!rc.width || !rc.height) return;
  const keep = !reset && !fxIsFit() ? { x: v.x + cv.width / (2 * fxS()), y: v.y + cv.height / (2 * fxS()) } : null;
  fx.dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = Math.round(rc.width * fx.dpr); cv.height = Math.round(rc.height * fx.dpr);
  fx.fit = Math.min(cv.width / fx.base.width, cv.height / fx.base.height);
  if (keep) { v.x = keep.x - cv.width / (2 * fxS()); v.y = keep.y - cv.height / (2 * fxS()); fxClampView(); } else fxFitView();
  syncFxZoom(); drawFx();
}
function fxClampView() {
  const v = fx.view, cv = $('#viewer-canvas');
  v.z = Math.min(FX_ZMAX, Math.max(FX_ZMIN, v.z));
  // le centre de la vue reste dans la photo agrandie de FX_MARGIN : on peut dépasser le cadre
  const W = fx.base.width, H = fx.base.height, mx = W * FX_MARGIN, my = H * FX_MARGIN;
  const hw = cv.width / (2 * fxS()), hh = cv.height / (2 * fxS());
  v.x = Math.min(W + mx - hw, Math.max(-mx - hw, v.x));
  v.y = Math.min(H + my - hh, Math.max(-my - hh, v.y));
}
// Zoome en gardant fixe le point (cx, cy) du canvas (px canvas à l'écran).
function fxZoomAt(z, cx, cy) {
  const v = fx.view, bx = cx / fxS() + v.x, by = cy / fxS() + v.y;
  v.z = Math.min(FX_ZMAX, Math.max(FX_ZMIN, z));
  v.x = bx - cx / fxS(); v.y = by - cy / fxS();
  fxClampView(); syncFxZoom(); drawFx();
}
function fxZoomCenter(f) {
  const cv = $('#viewer-canvas'), v = fx.view;
  let cx = cv.width / 2, cy = cv.height / 2;
  if (fx.sel) { // zoomer vers le visage sélectionné
    const g = faceGeom(fx.sel, replFor(fx.sel), fx.k);
    cx = Math.min(cv.width, Math.max(0, (g.x - v.x) * fxS())); cy = Math.min(cv.height, Math.max(0, (g.y - v.y) * fxS()));
  }
  fxZoomAt(v.z * f, cx, cy);
}
function syncFxZoom() {
  $('#fx-zoom-out').textContent = Math.round(fx.view.z * 100) + ' %';
  const v = fx.view;
  $('#fx-zoom-fit').disabled = fxIsFit();
  $('#fx-zoom-minus').disabled = v.z <= FX_ZMIN + 0.001;
  $('#fx-zoom-in').disabled = fx.view.z >= FX_ZMAX - 0.001;
}
function setFxMode(on) {
  fx.on = on;
  $('#viewer').classList.toggle('fx', on);
  $('#viewer').classList.remove('fx-moving');
  $('#viewer-img').hidden = on;
  $('#viewer-canvas').hidden = !on;
  $('#viewer-bar').hidden = on;
  $('#fx-bar').hidden = !on;
  if (!on) { fx.base = null; fx.sel = null; fx.pointers.clear(); }
  fx.view = { z: 1, x: 0, y: 0 }; fx.mode = null;
  fx.undo = []; fx.redo = [];
  fxCancelHold(); fxCloseMenu();
}
const fxFaces = () => photoFaces(viewer.photo.id).filter((f) => replFor(f));

/* Annuler / rétablir : instantané des visages de la photo (réglages, ordre, visages ajoutés ou supprimés) */
function fxSnap() {
  const pid = viewer.photo.id, faces = state.faces.filter((f) => f.photoId === pid);
  const gids = new Set(faces.map((f) => f.groupId));
  return {
    pid, count: viewer.photo.faceCount,
    faces: faces.map((f) => ({ f, adj: f.adj ? { ...f.adj } : null, z: f.z, groupId: f.groupId })),
    groups: state.groups.filter((g) => gids.has(g.id)),
  };
}
function fxPush() {
  if (!viewer.photo) return;
  fx.undo.push(fxSnap());
  if (fx.undo.length > FX_HIST) fx.undo.shift();
  fx.redo = [];
  syncFxHist();
}
function fxApply(s) {
  const p = state.photos.find((x) => x.id === s.pid);
  if (!p) return;
  const before = state.faces.filter((f) => f.photoId === s.pid).length;
  for (const it of s.faces) { it.f.adj = it.adj ? { ...it.adj } : null; it.f.z = it.z; it.f.groupId = it.groupId; }
  state.faces = state.faces.filter((f) => f.photoId !== s.pid).concat(s.faces.map((it) => it.f));
  for (const g of s.groups) if (!state.groups.includes(g)) state.groups.push(g);
  cleanupGroups();
  p.faceCount = s.count;
  if (fx.sel && !state.faces.includes(fx.sel)) fx.sel = null;
  if (before !== s.faces.length) renderAll();
  syncFx(); drawFx();
}
function fxUndo() { if (!fx.undo.length) return; fxCloseMenu(); fx.redo.push(fxSnap()); fxApply(fx.undo.pop()); }
function fxRedo() { if (!fx.redo.length) return; fxCloseMenu(); fx.undo.push(fxSnap()); fxApply(fx.redo.pop()); }
function syncFxHist() {
  $('#fx-undo').disabled = !fx.undo.length;
  $('#fx-redo').disabled = !fx.redo.length;
}
// Avancer (+1) / reculer (-1) d'un cran le visage f parmi ceux de la photo ; ±Infinity : premier plan / arrière-plan
function fxRestack(f, dir) {
  const list = fxFaces(), i = list.indexOf(f), j = Math.min(list.length - 1, Math.max(0, i + dir));
  if (i < 0 || i === j) return;
  fxPush();
  list.splice(i, 1); list.splice(j, 0, f);
  list.forEach((x, n) => { x.z = n; });
  syncFx(); drawFx();
}
// Corbeille : un visage ajouté à la main est retiré ; un visage détecté retrouve son visage d'origine
function fxDelete(f) {
  if (!f) return;
  if (!f.manual && fadjOf(f).hidden) return;
  fxPush();
  fxCloseMenu();
  if (f.manual) { removeManualFace(f); toast('Image supprimée'); return; }
  if (!f.adj) f.adj = { ...NO_FADJ };
  f.adj.hidden = true;
  fx.sel = null;
  syncFx(); drawFx();
  toast('Image retirée : visage d\'origine remis');
}
/* Appui long sur une image : menu */
function fxCancelHold() { if (fx.hold) { clearTimeout(fx.hold); fx.hold = null; } }
function fxOpenMenu(f, x, y) {
  fxCancelHold();
  fx.sel = f; syncFx(); drawFx();
  const m = $('#fx-menu'), list = fxFaces(), i = list.indexOf(f);
  $('#fxm-top').disabled = $('#fxm-front').disabled = i < 0 || i === list.length - 1;
  $('#fxm-bottom').disabled = $('#fxm-back').disabled = i <= 0;
  $('#fxm-del').disabled = !f.manual && fadjOf(f).hidden;
  m.hidden = false;
  const w = m.offsetWidth, h = m.offsetHeight, pad = 8;
  let top = y - h - 18;
  if (top < pad) top = y + 18;
  m.style.left = Math.min(window.innerWidth - w - pad, Math.max(pad, x - w / 2)) + 'px';
  m.style.top = Math.min(window.innerHeight - h - pad, Math.max(pad, top)) + 'px';
  if (navigator.vibrate) navigator.vibrate(12);
}
function fxCloseMenu() { const m = $('#fx-menu'); if (m) m.hidden = true; }
const readyRepls = () => state.repls.filter((r) => r.ready && !r.error && (r.preview || r.thumb));
const canFx = (p) => hasRepl(p) || readyRepls().length > 0;
// Ajoute à la main un visage que la détection a manqué, au centre de la vue, avec l'image r.
function addManualFace(r) {
  const p = viewer.photo, cv = $('#viewer-canvas'), v = fx.view;
  if (!p || !fx.base) return;
  fxPush();
  const top = fxFaces().reduce((m, x) => Math.max(m, x.z || 0), 0);
  const sizes = state.faces.filter((f) => f.photoId === p.id && f.groupId !== 'ignored').map((f) => Math.max(f.box.w, f.box.h)).sort((a, b) => a - b);
  // taille : celle des autres visages de la photo, sinon environ 1/7 de la photo (et adaptée au zoom)
  let size = sizes.length ? sizes[sizes.length >> 1] : Math.min(p.w, p.h) / 7;
  size = Math.min(size, Math.min(p.w, p.h) / (3 * v.z) * 1.5);
  const cx = (v.x + cv.width / (2 * fxS())) / fx.k, cy = (v.y + cv.height / (2 * fxS())) / fx.k;
  let g = state.groups.find((x) => x.replId === r.id);
  if (!g) { g = newGroup(); g.replId = r.id; g.name = baseName(r.name || g.name); }
  const f = {
    id: nid('f'), photoId: p.id, manual: true,
    box: { x: cx - size / 2, y: cy - size / 2, w: size, h: size },
    angle: 0, desc: null, groupId: g.id, z: top + 1,
    thumb: squareThumb(fx.base, cx * fx.k, cy * fx.k, size * fx.k * 1.35, 128),
  };
  state.faces.push(f);
  p.faceCount = (p.faceCount || 0) + 1;
  fx.sel = f;
  $('#fx-add-pick').hidden = true;
  syncFx(); drawFx(); renderAll();
}
function removeManualFace(f) {
  const p = state.photos.find((x) => x.id === f.photoId);
  state.faces = state.faces.filter((x) => x !== f);
  state.selected.delete(f.id);
  if (p) p.faceCount = Math.max(0, (p.faceCount || 1) - 1);
  cleanupGroups();
  fx.sel = null;
  syncFx(); drawFx(); renderAll();
}
function renderFxAddPick() {
  const rs = readyRepls();
  $('#fx-add-list').replaceChildren(...rs.map((r) => el('button', {
    class: 'pick-cell', title: r.name, 'aria-label': 'Ajouter un visage avec ' + r.name, onclick: () => addManualFace(r),
  }, el('span', { class: 'fx-add-opt' }, el('img', { src: r.preview || r.thumb, alt: '' })), replCaption(r))));
}
async function startFx() {
  const p = viewer.photo;
  const token = ++viewer.token;
  if (viewer.fullUrl) { URL.revokeObjectURL(viewer.fullUrl); viewer.fullUrl = null; }
  viewer.fullFile = null;
  setFxMode(true);
  const img = await loadImage(p.previewBlob);
  if (token !== viewer.token) { freeImage(img); return; }
  fx.base = fitCanvas(img, img.naturalWidth, img.naturalHeight, PREVIEW_SIDE);
  freeImage(img);
  fx.k = fx.base.width / p.w;
  const faces = fxFaces();
  fx.sel = faces.length === 1 ? faces[0] : null;
  $('#fx-add-pick').hidden = faces.length > 0; // aucun visage : propose tout de suite d'en ajouter un
  renderFxAddPick();
  syncFx(); fxLayout(true);
}
// Nom de l'image au coin bas gauche de son cadre (à l'écran seulement, jamais dans la photo enregistrée).
// Cadre trop étroit pour « SMB Gen3 #431 » : le numéro seul.
function drawFxName(ctx, f, g, u) {
  const r = replFor(f), c = replLabel(r), size = 11 * u, pad = 4 * u, room = Math.max(g.s - 4 * u, 34 * u);
  ctx.font = `600 ${size}px system-ui, -apple-system, "Segoe UI", sans-serif`;
  const fits = (t) => ctx.measureText(t).width + 2 * pad <= room;
  let t = c.sub ? `${c.sub} ${c.main}` : c.main;
  if (!fits(t)) t = c.main;
  if (!fits(t) && !c.sub) { while (t.length > 1 && !fits(t + '…')) t = t.slice(0, -1); t += '…'; }
  const w = ctx.measureText(t).width + 2 * pad, h = size + 5 * u, x = -g.s / 2 + 2 * u, y = g.s / 2 - h - 2 * u;
  ctx.globalAlpha = 0.65;
  ctx.fillStyle = 'rgba(12,13,20,.6)';
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = '#fff'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  ctx.fillText(t, x + pad, y + h / 2 + 0.5 * u);
}
function drawFx() {
  if (!fx.on || !fx.base) return;
  const cv = $('#viewer-canvas'), ctx = cv.getContext('2d'), v = fx.view;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = '#2a2a2e'; // hors de la photo
  ctx.fillRect(0, 0, cv.width, cv.height);
  const S = fxS(), u = fxPx();
  ctx.setTransform(S, 0, 0, S, -v.x * S, -v.y * S);
  ctx.drawImage(fx.base, 0, 0);
  drawFaces(ctx, viewer.photo, fx.k);
  // ce qui dépasse de la photo sera coupé à l'enregistrement : on l'assombrit et on trace le bord
  const W = fx.base.width, H = fx.base.height;
  const x0 = v.x, y0 = v.y, x1 = v.x + cv.width / S, y1 = v.y + cv.height / S;
  if (x0 < 0 || y0 < 0 || x1 > W || y1 > H) {
    ctx.beginPath();
    ctx.rect(x0, y0, x1 - x0, y1 - y0);
    ctx.rect(0, 0, W, H);
    ctx.fillStyle = 'rgba(20,20,24,.62)';
    ctx.fill('evenodd');
    ctx.lineWidth = 1.5 * u; ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(255,255,255,.7)';
    ctx.strokeRect(0, 0, W, H);
  }
  for (const f of fxFaces()) {
    const g = faceGeom(f, replFor(f), fx.k), hidden = fadjOf(f).hidden, sel = f === fx.sel;
    ctx.save();
    ctx.translate(g.x, g.y); ctx.rotate(g.angle);
    if (hidden) { ctx.fillStyle = 'rgba(255,255,255,.18)'; ctx.fillRect(-g.s / 2, -g.s / 2, g.s, g.s); }
    ctx.lineWidth = (sel ? 3 : 1.5) * u;
    ctx.setLineDash(sel ? [] : [6 * u, 5 * u]);
    ctx.strokeStyle = sel ? '#ffd166' : 'rgba(255,255,255,.85)';
    if (fx.lock && fx.sel && !sel) ctx.globalAlpha = 0.4; // verrouillé : les autres s'effacent un peu
    ctx.strokeRect(-g.s / 2, -g.s / 2, g.s, g.s);
    drawFxName(ctx, f, g, u);
    ctx.restore();
  }
}
// Verrou : image réglable sous le doigt. Zone d'au moins 44 px de large pour rester attrapable une fois dézoomé.
function fxOnSel(pt, k = 0.5) {
  const g = faceGeom(fx.sel, replFor(fx.sel), fx.k);
  return Math.hypot(pt.x - g.x, pt.y - g.y) < Math.max(g.s * k, 22 * fxPx());
}
const fxTarget = (pt) => (!fx.lock ? fxHit(pt) : fx.sel && fxOnSel(pt) ? fx.sel : null);
function fxLockTo(f) {
  fx.sel = f; syncFx(); drawFx();
  if (navigator.vibrate) navigator.vibrate(12);
  toast('🔒 ' + baseName(replFor(f).name));
}
// Déplace l'image choisie de px pixels à l'écran : plus on zoome, plus c'est fin.
const FX_DIRS = { left: [-1, 0], up: [0, -1], down: [0, 1], right: [1, 0] };
function fxNudge(dir, px) {
  const f = fx.sel, [x, y] = FX_DIRS[dir], d = (px * fxPx()) / (Math.max(f.box.w, f.box.h) * fx.k);
  editAdj(f, (a) => { a.dx += x * d; a.dy += y * d; });
}
// Un appui = un petit pas ; maintenu = déplacement continu qui accélère. Le tout compte pour une seule étape à annuler.
function wireNudge(btn, dir) {
  let timer = null;
  const stop = () => { clearTimeout(timer); timer = null; };
  btn.addEventListener('pointerdown', (e) => {
    if (e.button || !fx.sel) return;
    stop();
    try { btn.setPointerCapture(e.pointerId); } catch (err) { /* pointeur déjà relâché */ }
    const f = fx.sel;
    let n = 0;
    fxCloseMenu(); fxPush(); fxNudge(dir, 2);
    const tick = () => {
      if (!fx.on || fx.sel !== f) { stop(); return; }
      fxNudge(dir, Math.min(8, 2 + n++ / 8));
      timer = setTimeout(tick, 33);
    };
    timer = setTimeout(tick, 350);
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((t) => btn.addEventListener(t, stop));
  btn.addEventListener('contextmenu', (e) => e.preventDefault());
  btn.addEventListener('click', (e) => { if (!e.detail && fx.sel) { fxPush(); fxNudge(dir, 2); } }); // activé au clavier
}
function fxToggleLock() {
  fx.lock = !fx.lock;
  try { localStorage.setItem('pfp-fx-lock', fx.lock ? '1' : '0'); } catch (e) { /* stockage indisponible */ }
  fxCloseMenu(); syncFx(); drawFx();
  toast(!fx.lock ? '🔓 Toutes les images réagissent' : fx.sel ? '🔒 ' + baseName(replFor(fx.sel).name) : '🔒 Touche l\'image à verrouiller');
}
function syncFx() {
  const f = fx.sel, a = f ? fadjOf(f) : null;
  $('#fx-controls').hidden = $('#fx-move').hidden = !f;
  $('#fx-lock').textContent = fx.lock ? '🔒' : '🔓';
  $('#fx-lock').setAttribute('aria-pressed', fx.lock ? 'true' : 'false');
  syncFxHist();
  if (!f) return;
  const list = fxFaces(), i = list.indexOf(f);
  $('#fx-top').disabled = $('#fx-front').disabled = i < 0 || i === list.length - 1;
  $('#fx-bottom').disabled = $('#fx-back').disabled = i <= 0;
  // corbeille et « Remettre » font l'inverse l'une de l'autre : une seule à la fois
  $('#fx-del').hidden = !f.manual && a.hidden;
  $('#fx-hide').hidden = !a.hidden;
  $('#fx-size').value = Math.log2(a.k);
  $('#fx-size-out').textContent = Math.round(a.k * 100) + ' %';
  const deg = Math.round((a.rot * 180) / Math.PI);
  $('#fx-rot').value = deg;
  $('#fx-rot-out').textContent = deg + '°';
  $('#fx-flip').setAttribute('aria-pressed', a.flip ? 'true' : 'false');
}
function editAdj(f, fn) {
  if (!f.adj) f.adj = { ...NO_FADJ };
  fn(f.adj);
  f.adj.k = Math.min(4, Math.max(0.25, f.adj.k));
  f.adj.rot = Math.atan2(Math.sin(f.adj.rot), Math.cos(f.adj.rot));
  syncFx(); drawFx();
}
// Point du canvas à l'écran (px canvas, sans zoom)
function fxScreen(e) {
  const cv = $('#viewer-canvas'), rc = cv.getBoundingClientRect();
  return { x: ((e.clientX - rc.left) / rc.width) * cv.width, y: ((e.clientY - rc.top) / rc.height) * cv.height };
}
// Point de la photo sous le doigt (tient compte du zoom)
function fxPoint(e) {
  const s = fxScreen(e), v = fx.view;
  return { x: s.x / fxS() + v.x, y: s.y / fxS() + v.y };
}
function fxHit(pt) {
  let best = null, bd = Infinity, top = null;
  for (const f of fxFaces()) { // du fond vers le devant
    const g = faceGeom(f, replFor(f), fx.k);
    const d = Math.hypot(pt.x - g.x, pt.y - g.y);
    if (d < g.s * 0.45) top = f;
    if (d < g.s * 0.6 && d < bd) { bd = d; best = f; }
  }
  return top || best;
}
async function finishFx() {
  const p = viewer.photo;
  // vignette des visages ajoutés à la main : à leur position finale
  if (fx.base) for (const f of state.faces) {
    if (!f.manual || f.photoId !== p.id || !replFor(f)) continue;
    const g = faceGeom(f, replFor(f), fx.k);
    f.thumb = squareThumb(fx.base, g.x, g.y, (g.s / state.settings.scale) * 1.1, 128);
  }
  setFxMode(false);
  renderGroups();
  const sig = photoSig(p), cur = state.results.get(p.id);
  if (sig && (!cur || cur.sig !== sig)) {
    const blob = await renderPhoto(p, false);
    const old = state.results.get(p.id);
    if (old) URL.revokeObjectURL(old.url);
    state.results.set(p.id, { sig, url: URL.createObjectURL(blob) });
  } else if (!sig && cur) {
    URL.revokeObjectURL(cur.url); state.results.delete(p.id);
  }
  drawResultsGrid();
  if (!$('#viewer').hidden) openViewer(p.id);
}
(function wireFx() {
  const cv = $('#viewer-canvas');
  cv.addEventListener('pointerdown', (e) => {
    if (!fx.base) return;
    cv.setPointerCapture(e.pointerId);
    const pt = fxPoint(e);
    fx.pointers.set(e.pointerId, { ...pt, s: fxScreen(e) });
    if (fx.pointers.size === 1) {
      // Le premier doigt décide : sur un visage = régler ce visage, ailleurs = zoomer / se déplacer dans la photo.
      const hit = fxTarget(pt);
      fx.mode = hit ? 'face' : 'view';
      fx.tap = fx.lock && !hit ? fxHit(pt) : null; // autre image, pendant un verrouillage
      const other = fx.tap;
      fx.moved = false; fx.pushed = false;
      fx.start = { x: e.clientX, y: e.clientY };
      fxCloseMenu();
      if (hit && hit !== fx.sel) { fx.sel = hit; syncFx(); drawFx(); }
      // maintenir le doigt sur une image (sans bouger) ouvre le menu
      fxCancelHold();
      if (hit) fx.hold = setTimeout(() => { fx.hold = null; fx.mode = 'menu'; fxOpenMenu(hit, fx.start.x, fx.start.y); }, FX_HOLD_MS);
      // verrouillé : l'appui long sur une autre image lui passe le verrou
      else if (other) fx.hold = setTimeout(() => { fx.hold = null; fx.mode = 'menu'; fxLockTo(other); }, FX_HOLD_MS);
    } else {
      fxCancelHold();
      if (fx.mode === 'menu') fx.mode = null;
      // petit visage verrouillé, pincé de part et d'autre : c'est lui qu'on règle
      if (fx.mode === 'view' && fx.lock && fx.sel && !fx.moved && fx.pointers.size === 2) {
        const [a, b] = [...fx.pointers.values()];
        if (fxOnSel({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, 0.6)) fx.mode = 'face';
      }
    }
  });
  cv.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    if (!fx.base || fx.mode === 'menu') return; // appui long déjà traité
    const pt = fxPoint(e), hit = fxTarget(pt), other = fx.lock && !hit ? fxHit(pt) : null;
    fxCancelHold();
    if (hit) { fx.mode = 'menu'; fxOpenMenu(hit, e.clientX, e.clientY); }
    else if (other) { fx.mode = 'menu'; fxLockTo(other); }
  });
  cv.addEventListener('pointermove', (e) => {
    if (!fx.pointers.has(e.pointerId)) return;
    if (fx.hold && fx.start && Math.hypot(e.clientX - fx.start.x, e.clientY - fx.start.y) > 8) fxCancelHold();
    if (fx.mode === 'menu' || fx.hold) return; // pas de déplacement tant que l'appui long n'est pas tranché
    if (!fx.moved && fx.start && (fx.pointers.size > 1 || Math.hypot(e.clientX - fx.start.x, e.clientY - fx.start.y) > 5)) {
      fx.moved = true;
      $('#viewer').classList.add('fx-moving'); // les boutons s'effacent pendant le geste
    }
    if (fx.mode === 'view') {
      const before = [...fx.pointers.values()].map((p) => p.s);
      fx.pointers.get(e.pointerId).s = fxScreen(e);
      const after = [...fx.pointers.values()].map((p) => p.s);
      const v = fx.view;
      if (after.length === 1) {
        const dx = after[0].x - before[0].x, dy = after[0].y - before[0].y;
        v.x -= dx / fxS(); v.y -= dy / fxS();
        fxClampView(); syncFxZoom(); drawFx();
      } else {
        const [a0, b0] = before, [a1, b1] = after;
        const m0 = { x: (a0.x + b0.x) / 2, y: (a0.y + b0.y) / 2 }, m1 = { x: (a1.x + b1.x) / 2, y: (a1.y + b1.y) / 2 };
        const d0 = Math.hypot(b0.x - a0.x, b0.y - a0.y), d1 = Math.hypot(b1.x - a1.x, b1.y - a1.y);
        const bx = m0.x / fxS() + v.x, by = m0.y / fxS() + v.y;
        if (d0 > 0 && d1 > 0) v.z = Math.min(FX_ZMAX, Math.max(FX_ZMIN, (v.z * d1) / d0));
        v.x = bx - m1.x / fxS(); v.y = by - m1.y / fxS();
        fxClampView(); syncFxZoom(); drawFx();
      }
      return;
    }
    if (!fx.sel) return;
    const before = [...fx.pointers.values()].map((p) => ({ ...p }));
    fx.pointers.set(e.pointerId, { ...fxPoint(e), s: fxScreen(e) });
    const after = [...fx.pointers.values()];
    const fs = Math.max(fx.sel.box.w, fx.sel.box.h) * fx.k;
    if (!fx.pushed) { fxPush(); fx.pushed = true; }
    editAdj(fx.sel, (a) => {
      if (after.length === 1) {
        a.dx += (after[0].x - before[0].x) / fs; a.dy += (after[0].y - before[0].y) / fs;
      } else {
        const [a0, b0] = before, [a1, b1] = after;
        a.dx += (a1.x + b1.x - a0.x - b0.x) / 2 / fs; a.dy += (a1.y + b1.y - a0.y - b0.y) / 2 / fs;
        const d0 = Math.hypot(b0.x - a0.x, b0.y - a0.y), d1 = Math.hypot(b1.x - a1.x, b1.y - a1.y);
        if (d0 > 0 && d1 > 0) a.k *= d1 / d0;
        a.rot += Math.atan2(b1.y - a1.y, b1.x - a1.x) - Math.atan2(b0.y - a0.y, b0.x - a0.x);
      }
    });
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((t) => cv.addEventListener(t, (e) => {
    if (!fx.pointers.has(e.pointerId)) return;
    fx.pointers.delete(e.pointerId);
    fxCancelHold();
    if (fx.pointers.size) return;
    // simple toucher (sans glisser) hors d'un visage : désélectionne ; verrou en attente : choisit l'image à verrouiller
    if (fx.mode === 'view' && !fx.moved && t === 'pointerup') {
      if (fx.lock) { if (!fx.sel && fx.tap) fxLockTo(fx.tap); }
      else if (fx.sel) { fx.sel = null; syncFx(); drawFx(); }
    }
    fx.mode = null; fx.tap = null;
    $('#viewer').classList.remove('fx-moving');
  }));
  cv.addEventListener('wheel', (e) => {
    if (!fx.base) return;
    e.preventDefault();
    const hit = fxTarget(fxPoint(e));
    // molette sur le visage sélectionné = sa taille ; ailleurs (ou pincement du trackpad) = zoom de la photo
    if (hit && hit === fx.sel && !e.ctrlKey) {
      if (Date.now() - fx.wheelT > 600) fxPush(); // un coup de molette continu = une seule étape à annuler
      fx.wheelT = Date.now();
      editAdj(fx.sel, (a) => { a.k *= Math.exp(-e.deltaY * 0.0015); });
    }
    else { const s = fxScreen(e); fxZoomAt(fx.view.z * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), s.x, s.y); }
  }, { passive: false });
  $('#fx-zoom-in').addEventListener('click', () => fxZoomCenter(1.6));
  $('#fx-zoom-minus').addEventListener('click', () => fxZoomCenter(1 / 1.6));
  $('#fx-zoom-fit').addEventListener('click', () => { fxFitView(); syncFxZoom(); drawFx(); });
  const slide = () => { if (!fx.sliding) { fxPush(); fx.sliding = true; } }; // un glissement de curseur = une étape
  ['#fx-size', '#fx-rot'].forEach((id) => $(id).addEventListener('change', () => { fx.sliding = false; }));
  $('#fx-size').addEventListener('input', (e) => { if (fx.sel) { slide(); editAdj(fx.sel, (a) => { a.k = Math.pow(2, +e.target.value); }); } });
  $('#fx-rot').addEventListener('input', (e) => { if (fx.sel) { slide(); editAdj(fx.sel, (a) => { a.rot = (+e.target.value * Math.PI) / 180; }); } });
  $('#fx-flip').addEventListener('click', () => { if (fx.sel) { fxPush(); editAdj(fx.sel, (a) => { a.flip = !a.flip; }); } });
  $('#fx-hide').addEventListener('click', () => { if (fx.sel) { fxPush(); editAdj(fx.sel, (a) => { a.hidden = !a.hidden; }); } });
  $('#fx-reset').addEventListener('click', () => { if (fx.sel && fx.sel.adj) { fxPush(); fx.sel.adj = null; syncFx(); drawFx(); } });
  $('#fx-del').addEventListener('click', () => fxDelete(fx.sel));
  for (const [id, dir] of [['top', Infinity], ['front', 1], ['back', -1], ['bottom', -Infinity]]) {
    $('#fx-' + id).addEventListener('click', () => { if (fx.sel) fxRestack(fx.sel, dir); });
    $('#fxm-' + id).addEventListener('click', () => { fxCloseMenu(); if (fx.sel) fxRestack(fx.sel, dir); });
  }
  $('#fx-lock').addEventListener('click', fxToggleLock);
  for (const dir of Object.keys(FX_DIRS)) wireNudge($('#fx-' + dir), dir);
  $('#fx-undo').addEventListener('click', fxUndo);
  $('#fx-redo').addEventListener('click', fxRedo);
  $('#fxm-del').addEventListener('click', () => fxDelete(fx.sel));
  document.addEventListener('pointerdown', (e) => { if (!$('#fx-menu').hidden && !e.target.closest('#fx-menu, #viewer-canvas')) fxCloseMenu(); });
  $('#fx-add').addEventListener('click', () => {
    const pick = $('#fx-add-pick');
    if (!readyRepls().length) { toast('Ajoute d\'abord une image de remplacement (étape 1).'); return; }
    renderFxAddPick();
    pick.hidden = !pick.hidden;
  });
  $('#fx-add-cancel').addEventListener('click', () => { $('#fx-add-pick').hidden = true; });
  $('#fx-done').addEventListener('click', finishFx);
  $('#viewer-edit').addEventListener('click', () => { if (viewer.photo) startFx(); });
  window.addEventListener('resize', () => fxLayout(false));
})();

/* ---------- Éditeur de cadrage / détourage ---------- */
const ed = { tool: 'move', erase: null, undo: [], stroke: false, hover: null, brush: 36, r: null, crop: null, bg: null, cut: null, style: null, adj: null, view: null, viewKey: '', cuts: new Map(), pointers: new Map(), token: 0 };
const BG_LABELS = { auto: 'Détourage du sujet…', flat: 'Retrait du fond uni…' };
const sizeBounds = (r) => { const m = Math.max(r.src.width, r.src.height); return [m * 0.04, m * 3]; };

function openEditor(id) {
  const r = state.repls.find((x) => x.id === id);
  if (!r || !r.ready) return;
  ed.r = r;
  ed.crop = { ...r.crop };
  ed.bg = { ...r.bg };
  ed.cut = r.cut;
  ed.style = { ...r.style };
  ed.adj = { ...r.adj };
  ed.view = null;
  ed.erase = r.erase ? cloneCanvas(r.erase) : null;
  ed.collar = { ...defaultCollar(), ...r.collar };
  ed.collarDrag = null;
  renderModels();
  ed.undo = []; ed.stroke = false; ed.hover = null; ed.tool = 'move';
  ed.cuts = new Map();
  if (r.cut) ed.cuts.set(cutKey(r.bg), r.cut);
  ed.pointers.clear();
  $('#ed-name').value = baseName(r.name);
  $('#ed-face').hidden = !r.face;
  $('#ed-keep').hidden = !!state.libError || !r.hash || !!libItem(r.hash);
  $('#ed-tol').value = ed.bg.tol;
  $('#editor').hidden = false;
  document.body.style.overflow = 'hidden';
  syncEditorControls();
  requestAnimationFrame(drawEditor);
}
function closeEditor() {
  ed.token++;
  $('#editor').hidden = true;
  document.body.style.overflow = '';
  ed.r = null; ed.cuts = new Map();
}
const cutKey = (bg) => (bg.mode === 'flat' ? 'flat' + bg.tol : bg.mode);

function cloneCanvas(src) {
  const c = document.createElement('canvas');
  c.width = src.width; c.height = src.height;
  c.getContext('2d').drawImage(src, 0, 0);
  return c;
}
/* ---- Gomme : masque (dans les coordonnées de l'image) des zones effacées ---- */
function screenToCanvas(x, y) {
  const cv = $('#ed-canvas'), rc = cv.getBoundingClientRect();
  return { x: ((x - rc.left) / rc.width) * cv.width, y: ((y - rc.top) / rc.height) * cv.height, u: cv.width / rc.width };
}
function canvasToSrc(p) {
  const C = $('#ed-canvas').width, F = C * 0.72, s = F / ed.crop.size, a = ed.crop.angle;
  let qx = (p.x - C / 2) / s;
  const qy = (p.y - C / 2) / s;
  if (ed.style.flip) qx = -qx;
  return { x: qx * Math.cos(a) - qy * Math.sin(a) + ed.crop.cx, y: qx * Math.sin(a) + qy * Math.cos(a) + ed.crop.cy, s };
}
function paintStroke(p0, p1) {
  if (!ed.erase) {
    ed.erase = document.createElement('canvas');
    ed.erase.width = ed.r.src.width; ed.erase.height = ed.r.src.height;
  }
  const a = canvasToSrc(p0), b = canvasToSrc(p1);
  const rad = (ed.brush * p1.u) / 2 / b.s;
  const ctx = ed.erase.getContext('2d');
  ctx.globalCompositeOperation = ed.tool === 'erase' ? 'source-over' : 'destination-out';
  ctx.strokeStyle = ctx.fillStyle = '#000';
  ctx.lineWidth = rad * 2; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  ctx.beginPath(); ctx.arc(b.x, b.y, rad, 0, Math.PI * 2); ctx.fill();
}
// Active la ligne du col, placée par défaut un peu sous le centre de la vue.
function enableCollar() {
  if (ed.collar.on) return;
  const w = ed.r.src.width, h = ed.r.src.height;
  if (!ed.collar.placed) {
    ed.collar.vx = ed.crop.cx / w;
    ed.collar.vy = (ed.crop.cy + ed.crop.size * 0.18) / h;
  }
  ed.collar.on = true; ed.collar.placed = true;
}
function pushUndo() {
  ed.undo.push(ed.erase ? cloneCanvas(ed.erase) : null);
  if (ed.undo.length > 25) ed.undo.shift();
}
function popUndo() {
  if (!ed.undo.length) return;
  ed.erase = ed.undo.pop();
  syncEditorControls(); drawEditor();
}
const TIPS = {
  move: 'Glisse pour déplacer · pince ou molette pour zoomer · tourne avec deux doigts. La zone claire est ce qui sera posé sur les visages.',
  erase: 'Frotte pour effacer. Deux doigts (ou molette) pour déplacer et zoomer.',
  restore: 'Frotte pour faire revenir ce qui a été gommé. Deux doigts (ou molette) pour déplacer et zoomer.',
  collar: 'Glisse pour placer la pointe de la ligne jaune sur le col. Tout ce qui est sous la ligne est retiré. Deux doigts pour déplacer et zoomer.',
};
function syncEditorControls() {
  $('#ed-tool').querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === ed.tool));
  $('#ed-brush-row').hidden = ed.tool !== 'erase' && ed.tool !== 'restore';
  $('#ed-collar-on').checked = ed.collar.on;
  $('#ed-copen').value = ed.collar.open; $('#ed-copen-out').textContent = Math.round(ed.collar.open) + '°';
  $('#ed-ctilt').value = ed.collar.tilt; $('#ed-ctilt-out').textContent = Math.round(ed.collar.tilt) + '°';
  $('#ed-cround').value = ed.collar.round; $('#ed-cround-out').textContent = Math.round(ed.collar.round);
  $('#ed-brush-out').textContent = ed.brush + ' px';
  $('#ed-undo').disabled = !ed.undo.length;
  $('#ed-erase-clear').disabled = !ed.erase;
  $('#ed-tip').textContent = TIPS[ed.tool];
  $('#ed-canvas').classList.toggle('brush', ed.tool !== 'move');
  const r = ed.r;
  const [mn, mx] = sizeBounds(r);
  const v = Math.log(ed.crop.size / mx) / Math.log(mn / mx);
  $('#ed-zoom').value = v;
  $('#ed-zoom-out').textContent = Math.round((r.src.width / ed.crop.size) * 100) + ' %';
  let deg = Math.round((ed.crop.angle * 180) / Math.PI);
  deg = ((deg + 540) % 360) - 180;
  $('#ed-rot').value = deg;
  $('#ed-rot-out').textContent = deg + '°';
  $('#ed-bgmode').querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === ed.bg.mode));
  $('#ed-tol-row').hidden = ed.bg.mode !== 'flat';
  $('#ed-tol-out').textContent = ed.bg.tol;
  $('#ed-shape').querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === ed.style.shape));
  $('#ed-outline').querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === ed.style.outline));
  $('#ed-size').value = ed.style.size;
  $('#ed-size-out').textContent = Math.round(ed.style.size * 100) + ' %';
  $('#ed-flip').setAttribute('aria-pressed', ed.style.flip ? 'true' : 'false');
  for (const k of ['bright', 'contrast', 'sat']) {
    $('#ed-' + k).value = ed.adj[k];
    $('#ed-' + k + '-out').textContent = (ed.adj[k] > 0 ? '+' : '') + ed.adj[k];
  }
}
function editorSource() {
  const raw = ed.bg.mode !== 'none' && ed.cut ? ed.cut : ed.r.src;
  const key = `${ed.adj.bright}|${ed.adj.contrast}|${ed.adj.sat}`;
  if (ed.view && ed.viewRaw === raw && ed.viewKey === key) return ed.view;
  ed.view = adjustCanvas(raw, ed.adj); ed.viewRaw = raw; ed.viewKey = key;
  return ed.view;
}

function drawEditor() {
  if (!ed.r) return;
  const cv = $('#ed-canvas');
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const css = cv.clientWidth;
  if (!css) return;
  const C = Math.round(css * dpr);
  if (cv.width !== C) { cv.width = C; cv.height = C; }
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, C, C);
  const F = C * 0.72;
  let layer = ed.layer;
  if (!layer || layer.width !== C) { layer = ed.layer = document.createElement('canvas'); layer.width = layer.height = C; }
  const lctx = layer.getContext('2d');
  lctx.globalCompositeOperation = 'source-over';
  lctx.clearRect(0, 0, C, C);
  lctx.save();
  lctx.translate((C - F) / 2, (C - F) / 2);
  drawCrop(lctx, editorSource(), ed.crop, F, ed.style.flip);
  if (ed.erase) { lctx.globalCompositeOperation = 'destination-out'; drawCrop(lctx, ed.erase, ed.crop, F, ed.style.flip); }
  cutCollar(lctx, ed.collar, ed.r.src.width, ed.r.src.height, ed.crop, F, ed.style.flip);
  lctx.restore();
  ctx.drawImage(layer, 0, 0);
  // voile en dehors de la forme qui sera utilisée sur la photo
  const eff = ed.style.shape === 'global' ? state.settings.shape : ed.style.shape;
  const shape = eff === 'none' ? 'square' : eff;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, C, C);
  ctx.translate(C / 2, C / 2);
  addShape(ctx, shape, F);
  ctx.fillStyle = 'rgba(14, 16, 24, 0.58)';
  ctx.fill('evenodd');
  ctx.beginPath();
  addShape(ctx, shape, F);
  ctx.lineWidth = 2 * dpr;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
  if (eff === 'none') ctx.setLineDash([8 * dpr, 6 * dpr]);
  ctx.stroke();
  ctx.restore();
  // ligne du col (jaune) et sa pointe
  if (ed.collar.on || ed.tool === 'collar') {
    const w = ed.r.src.width, h = ed.r.src.height, u = (ed.crop.size / F) * dpr;
    ctx.save();
    ctx.translate((C - F) / 2, (C - F) / 2);
    withCrop(ctx, ed.crop, F, ed.style.flip, () => {
      ctx.beginPath(); collarPath(ctx, ed.collar, w, h, false);
      ctx.lineJoin = 'round';
      ctx.lineWidth = 5 * u; ctx.strokeStyle = 'rgba(0,0,0,.55)'; ctx.stroke();
      ctx.lineWidth = 2.5 * u; ctx.strokeStyle = ed.collar.on ? '#ffd166' : 'rgba(255,209,102,.6)';
      if (!ed.collar.on) ctx.setLineDash([8 * u, 6 * u]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(ed.collar.vx * w, ed.collar.vy * h, 8 * u, 0, Math.PI * 2);
      ctx.fillStyle = '#ffd166'; ctx.fill();
      ctx.lineWidth = 2 * u; ctx.strokeStyle = '#000'; ctx.stroke();
    });
    ctx.restore();
  }
  if ((ed.tool === 'erase' || ed.tool === 'restore') && ed.hover) {
    const h = screenToCanvas(ed.hover.x, ed.hover.y);
    ctx.beginPath();
    ctx.arc(h.x, h.y, (ed.brush * h.u) / 2, 0, Math.PI * 2);
    ctx.lineWidth = 1.5 * dpr;
    ctx.strokeStyle = '#fff'; ctx.stroke();
    ctx.setLineDash([3 * dpr, 3 * dpr]); ctx.strokeStyle = '#000'; ctx.stroke();
    ctx.setLineDash([]);
  }
}

function clampSize() {
  const [mn, mx] = sizeBounds(ed.r);
  ed.crop.size = Math.min(mx, Math.max(mn, ed.crop.size));
}
// déplacement en pixels écran → déplacement du centre de cadrage dans l'image
function panBy(dx, dy) {
  const cv = $('#ed-canvas');
  const F = cv.clientWidth * 0.72;
  const s = F / ed.crop.size, a = ed.crop.angle;
  if (ed.style.flip) dx = -dx;
  ed.crop.cx -= (dx * Math.cos(a) - dy * Math.sin(a)) / s;
  ed.crop.cy -= (dx * Math.sin(a) + dy * Math.cos(a)) / s;
}

async function setEditorBg(mode, tol) {
  ed.bg = { mode, tol: tol ?? ed.bg.tol };
  syncEditorControls();
  if (mode === 'none') { ed.cut = null; $('#ed-status').textContent = ''; drawEditor(); return; }
  const key = cutKey(ed.bg);
  if (ed.cuts.has(key)) { ed.cut = ed.cuts.get(key); drawEditor(); return; }
  const token = ++ed.token;
  const r = ed.r;
  $('#ed-status').textContent = BG_LABELS[mode] + (mode !== 'flat' ? ' (le premier usage charge le modèle)' : '');
  $('#ed-ok').disabled = $('#ed-keep').disabled = true;
  try {
    await nextFrame();
    const cut = await BG.cut(r.src, mode, ed.bg.tol);
    if (token !== ed.token || ed.r !== r) return;
    ed.cuts.set(key, cut);
    ed.cut = cut;
    $('#ed-status').textContent = '';
  } catch (err) {
    console.error(err);
    if (token !== ed.token) return;
    $('#ed-status').textContent = 'Détourage impossible : ' + err.message;
    ed.bg.mode = 'none'; ed.cut = null;
    syncEditorControls();
  } finally {
    if (token === ed.token) $('#ed-ok').disabled = $('#ed-keep').disabled = false;
  }
  drawEditor();
}

// keep : « Valider et garder » met aussi l'image dans la bibliothèque sans attendre l'enregistrement d'une photo.
// Une image déjà dans la bibliothèque y est mise à jour à chaque validation.
function applyEditor(keep = false) {
  const r = ed.r;
  if (!r) return;
  const inLib = !!libItem(r.hash);
  r.crop = { ...ed.crop };
  r.cropEdited = true;
  r.bg = { ...ed.bg };
  r.cut = ed.bg.mode !== 'none' ? ed.cut : null;
  r.style = { ...ed.style };
  const nm = $('#ed-name').value.trim();
  if (nm && nm !== baseName(r.name)) {
    r.name = nm;
    if (libItem(r.hash)) renameLib(r.hash, nm);
  }
  r.adj = { ...ed.adj };
  r.erase = ed.erase;
  r.collar = { ...ed.collar };
  r.rev++;
  r.patch = null; r.view = null;
  updatePreview(r);
  closeEditor();
  renderRepls(); renderGroups(); scheduleRender();
  if (keep || inLib) {
    libSave(r).then((added) => {
      if (added === true) toast(`« ${baseName(r.name)} » gardée dans la bibliothèque.`);
      else if (added === false) toast(`« ${baseName(r.name)} » mise à jour dans la bibliothèque.`);
    });
  }
}

(function wireEditor() {
  const cv = $('#ed-canvas');
  cv.addEventListener('pointerdown', (e) => {
    if (!ed.r) return;
    cv.setPointerCapture(e.pointerId);
    ed.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    ed.hover = { x: e.clientX, y: e.clientY };
    if (ed.tool === 'move') return;
    if (ed.tool === 'collar') {
      if (ed.pointers.size === 1) {
        if (!ed.collar.on) enableCollar();
        const p = canvasToSrc(screenToCanvas(e.clientX, e.clientY));
        ed.collarDrag = { dx: ed.collar.vx * ed.r.src.width - p.x, dy: ed.collar.vy * ed.r.src.height - p.y };
      } else ed.collarDrag = null;
      syncEditorControls(); drawEditor();
      return;
    }
    if (ed.pointers.size === 1) {
      pushUndo(); ed.stroke = true;
      const p = screenToCanvas(e.clientX, e.clientY);
      paintStroke(p, p);
    } else if (ed.stroke) {
      // un deuxième doigt : c'était un geste de déplacement, pas un coup de gomme
      ed.stroke = false; popUndo();
    }
    syncEditorControls(); drawEditor();
  });
  cv.addEventListener('pointermove', (e) => {
    if (!ed.r) return;
    ed.hover = { x: e.clientX, y: e.clientY };
    if (!ed.pointers.has(e.pointerId)) { if (ed.tool !== 'move') drawEditor(); return; }
    const before = [...ed.pointers.values()].map((p) => ({ ...p }));
    ed.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const after = [...ed.pointers.values()];
    if (ed.tool !== 'move' && after.length === 1) {
      if (ed.tool === 'collar') {
        if (ed.collarDrag) {
          const p = canvasToSrc(screenToCanvas(after[0].x, after[0].y));
          ed.collar.vx = (p.x + ed.collarDrag.dx) / ed.r.src.width;
          ed.collar.vy = (p.y + ed.collarDrag.dy) / ed.r.src.height;
        }
      } else if (ed.stroke) paintStroke(screenToCanvas(before[0].x, before[0].y), screenToCanvas(after[0].x, after[0].y));
      drawEditor();
      return;
    }
    if (after.length === 1) {
      panBy(after[0].x - before[0].x, after[0].y - before[0].y);
    } else if (after.length >= 2) {
      const [a0, b0] = before, [a1, b1] = after;
      const d0 = Math.hypot(b0.x - a0.x, b0.y - a0.y), d1 = Math.hypot(b1.x - a1.x, b1.y - a1.y);
      const t0 = Math.atan2(b0.y - a0.y, b0.x - a0.x), t1 = Math.atan2(b1.y - a1.y, b1.x - a1.x);
      panBy((a1.x + b1.x - a0.x - b0.x) / 2, (a1.y + b1.y - a0.y - b0.y) / 2);
      if (d0 > 0 && d1 > 0) ed.crop.size *= d0 / d1;
      ed.crop.angle -= (t1 - t0) * (ed.style.flip ? -1 : 1);
      clampSize();
    }
    syncEditorControls();
    drawEditor();
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((t) => cv.addEventListener(t, (e) => {
    ed.pointers.delete(e.pointerId);
    if (!ed.pointers.size) { ed.stroke = false; ed.collarDrag = null; }
  }));
  cv.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { ed.hover = null; drawEditor(); } });
  $('#ed-tool').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-v]');
    if (b && ed.r) { ed.tool = b.dataset.v; ed.hover = null; syncEditorControls(); drawEditor(); }
  });
  $('#ed-brush').addEventListener('input', (e) => { ed.brush = +e.target.value; syncEditorControls(); drawEditor(); });
  $('#ed-undo').addEventListener('click', popUndo);
  $('#ed-erase-clear').addEventListener('click', () => { if (ed.erase) { pushUndo(); ed.erase = null; syncEditorControls(); drawEditor(); } });
  cv.addEventListener('wheel', (e) => {
    if (!ed.r) return;
    e.preventDefault();
    ed.crop.size *= Math.exp(e.deltaY * 0.0015);
    clampSize(); syncEditorControls(); drawEditor();
  }, { passive: false });

  $('#ed-zoom').addEventListener('input', (e) => {
    const [mn, mx] = sizeBounds(ed.r);
    ed.crop.size = mx * Math.pow(mn / mx, +e.target.value);
    syncEditorControls(); drawEditor();
  });
  $('#ed-rot').addEventListener('input', (e) => {
    ed.crop.angle = (+e.target.value * Math.PI) / 180;
    syncEditorControls(); drawEditor();
  });
  $('#ed-face').addEventListener('click', () => { ed.crop = defaultCrop(ed.r, 'face'); syncEditorControls(); drawEditor(); });
  $('#ed-full').addEventListener('click', () => { ed.crop = defaultCrop(ed.r, 'full'); syncEditorControls(); drawEditor(); });
  $('#ed-center').addEventListener('click', () => { ed.crop = defaultCrop(ed.r, 'center'); syncEditorControls(); drawEditor(); });
  $('#ed-bgmode').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-v]');
    if (b && ed.r) setEditorBg(b.dataset.v);
  });
  let tolTimer = null;
  $('#ed-tol').addEventListener('input', (e) => {
    $('#ed-tol-out').textContent = e.target.value;
    clearTimeout(tolTimer);
    tolTimer = setTimeout(() => setEditorBg('flat', +e.target.value), 200);
  });
  const segPick = (id, fn) => $(id).addEventListener('click', (e) => {
    const b = e.target.closest('button[data-v]');
    if (b && ed.r) { fn(b.dataset.v); syncEditorControls(); drawEditor(); }
  });
  segPick('#ed-shape', (v) => { ed.style.shape = v; });
  segPick('#ed-outline', (v) => { ed.style.outline = v; });
  $('#ed-size').addEventListener('input', (e) => { ed.style.size = +e.target.value; syncEditorControls(); });
  $('#ed-flip').addEventListener('click', () => { ed.style.flip = !ed.style.flip; syncEditorControls(); drawEditor(); });
  let adjFrame = 0;
  for (const k of ['bright', 'contrast', 'sat']) {
    $('#ed-' + k).addEventListener('input', (e) => {
      ed.adj[k] = +e.target.value;
      syncEditorControls();
      cancelAnimationFrame(adjFrame);
      adjFrame = requestAnimationFrame(drawEditor);
    });
  }
  $('#ed-adj-reset').addEventListener('click', () => { ed.adj = defaultAdj(); syncEditorControls(); drawEditor(); });
  $('#ed-collar-on').addEventListener('change', (e) => {
    if (!ed.r) return;
    if (e.target.checked) { enableCollar(); ed.tool = 'collar'; } else ed.collar.on = false;
    syncEditorControls(); drawEditor();
  });
  for (const [id, key] of [['#ed-copen', 'open'], ['#ed-ctilt', 'tilt'], ['#ed-cround', 'round']]) {
    $(id).addEventListener('input', (e) => {
      if (!ed.r) return;
      if (!ed.collar.on) enableCollar();
      ed.collar[key] = +e.target.value;
      syncEditorControls(); drawEditor();
    });
  }
  $('#ed-fit').addEventListener('click', () => {
    if (!ed.r) return;
    const f = frameContent(ed.bg.mode !== 'none' && ed.cut ? ed.cut : ed.r.src, ed.erase, ed.collar);
    if (f) { ed.crop = f; syncEditorControls(); drawEditor(); }
  });
  $('#ed-msave').addEventListener('click', saveModel);
  $('#ed-cancel').addEventListener('click', closeEditor);
  $('#ed-ok').addEventListener('click', () => applyEditor(false));
  $('#ed-keep').addEventListener('click', () => applyEditor(true));
  window.addEventListener('resize', () => { if (ed.r) drawEditor(); });
})();

/* ---------- Bibliothèque d'images de remplacement (IndexedDB, sur l'appareil) ---------- */
const LIB = (() => {
  let dbp = null;
  function db() {
    if (!dbp) {
      dbp = new Promise((res, rej) => {
        const q = indexedDB.open('pfp-lib', 2);
        q.onupgradeneeded = () => {
          for (const name of ['items', 'models']) {
            if (!q.result.objectStoreNames.contains(name)) q.result.createObjectStore(name, { keyPath: 'id' });
          }
        };
        q.onsuccess = () => res(q.result);
        q.onerror = () => rej(q.error);
      }).catch((e) => { dbp = null; throw e; });
    }
    return dbp;
  }
  async function tx(mode, fn, store = 'items') {
    const d = await db();
    return new Promise((res, rej) => {
      const t = d.transaction(store, mode);
      const r = fn(t.objectStore(store));
      t.oncomplete = () => res(r && r.result);
      t.onerror = t.onabort = () => rej(t.error);
    });
  }
  return {
    all: () => tx('readonly', (s) => s.getAll()),
    put: (item) => tx('readwrite', (s) => s.put(item)),
    del: (id) => tx('readwrite', (s) => s.delete(id)),
    allModels: () => tx('readonly', (s) => s.getAll(), 'models'),
    putModel: (m) => tx('readwrite', (s) => s.put(m), 'models'),
    delModel: (id) => tx('readwrite', (s) => s.delete(id), 'models'),
  };
})();
state.lib = [];
const libReady = LIB.all()
  .then((items) => { state.lib = items || []; })
  .catch((err) => { console.warn('Bibliothèque indisponible :', err); state.libError = true; })
  .then(() => renderLib());

// Empreinte du fichier : la même image n'est jamais enregistrée deux fois.
async function hashBlob(b) {
  const buf = await b.arrayBuffer();
  if (window.crypto && crypto.subtle) {
    const h = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
    return 'h' + [...h.slice(0, 16)].map((x) => x.toString(16).padStart(2, '0')).join('');
  }
  const u = new Uint8Array(buf);
  let a = 0x811c9dc5, c = 0x01000193;
  for (let i = 0; i < u.length; i++) { a = Math.imul(a ^ u[i], 16777619) >>> 0; c = Math.imul(c ^ u[i], 2246822519) >>> 0; }
  return 'f' + a.toString(16) + c.toString(16) + u.length.toString(16);
}
async function blobToCanvas(b) {
  const img = await loadImage(b);
  const c = document.createElement('canvas');
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  c.getContext('2d').drawImage(img, 0, 0);
  freeImage(img);
  return c;
}
const baseName = (n) => n.replace(/\.[^.]+$/, '');
const libItem = (id) => state.lib.find((x) => x.id === id);

async function restoreFromLib(r, it) {
  r.src = await blobToCanvas(it.src);
  r.cut = it.cut ? await blobToCanvas(it.cut) : null;
  r.erase = it.erase ? await blobToCanvas(it.erase) : null;
  r.face = it.face || null;
  r.crop = { ...it.crop }; r.cropEdited = true;
  r.bg = { ...it.bg }; r.style = { ...defaultStyle(), ...it.style }; r.adj = { ...defaultAdj(), ...it.adj };
  r.collar = { ...defaultCollar(), ...it.collar };
  if (it.pudgy) r.pudgy = { ...it.pudgy };
  r.name = it.name;
  r.thumb = coverThumb(r.src, 200);
  r.rev++; r.patch = null; r.view = null;
  r.ready = true;
  updatePreview(r);
  r.savedRev = r.rev;
}

const libQueue = new Map(); // évite deux écritures simultanées d'une même image
function libSave(r) {
  if (!r.ready || r.error || !r.hash || r.savedRev === r.rev) return Promise.resolve();
  const prevJob = libQueue.get(r.hash) || Promise.resolve();
  const job = prevJob.then(async () => {
    if (r.savedRev === r.rev) return;
    const rev = r.rev, prev = libItem(r.hash);
    const item = {
      id: r.hash,
      name: prev ? prev.name : baseName(r.name),
      created: prev ? prev.created : Date.now(),
      updated: Date.now(),
      src: prev ? prev.src : await toBlob(r.src, 'image/jpeg', 0.92),
      cut: r.bg.mode !== 'none' && r.cut ? await toBlob(r.cut, 'image/png') : null,
      erase: r.erase ? await toBlob(r.erase, 'image/png') : null,
      crop: { ...r.crop }, bg: { ...r.bg }, style: { ...r.style }, adj: { ...r.adj }, collar: { ...r.collar }, face: r.face,
      pudgy: r.pudgy || (prev && prev.pudgy) || null,
      thumb: r.preview,
    };
    await LIB.put(item);
    state.lib = state.lib.filter((x) => x.id !== item.id).concat(item);
    r.savedRev = rev; r.name = item.name;
    if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
    renderLib();
    return !prev;
  }).catch((err) => { console.error(err); toast('Bibliothèque : enregistrement impossible (' + err.message + ').'); });
  libQueue.set(r.hash, job);
  return job;
}
// Seules les images réellement posées sur les photos enregistrées vont dans la bibliothèque.
async function libSaveForPhotos(photos) {
  const ids = new Set(photos.map((p) => p.id));
  const repls = new Set();
  for (const f of state.faces) {
    if (!ids.has(f.photoId) || fadjOf(f).hidden) continue;
    const r = replFor(f);
    if (r) repls.add(r);
  }
  const res = await Promise.all([...repls].map(libSave));
  const added = res.filter((x) => x === true).length;
  if (added) toast(`${added} image${added > 1 ? 's' : ''} ajoutée${added > 1 ? 's' : ''} à la bibliothèque.`);
}

function useLib(it) {
  const have = state.repls.find((r) => r.hash === it.id);
  if (have) { toast(`« ${it.name} » est déjà dans la liste.`); return; }
  const r = {
    id: nid('r'), file: it.src, name: it.name, hash: it.id, thumb: it.thumb, preview: it.thumb, src: null, face: null,
    crop: null, cropEdited: true, bg: { mode: 'none', tol: 30 }, cut: null, rev: 0, ready: false, error: null,
    style: defaultStyle(), adj: defaultAdj(), collar: defaultCollar(),
  };
  state.repls.push(r);
  replChain = replChain.then(() => prepareRepl(r));
  renderRepls(); renderLib();
}
async function renameLib(id, name) {
  const it = libItem(id);
  name = name.trim();
  if (!it || !name || name === it.name) { renderLib(); return; }
  const next = { ...it, name, updated: it.updated };
  await LIB.put(next);
  state.lib = state.lib.map((x) => (x.id === id ? next : x));
  state.repls.forEach((r) => { if (r.hash === id) r.name = name; });
  renderLib(); renderRepls(); renderGroups();
}
async function deleteLib(it) {
  if (!confirm(`Retirer « ${it.name} » de la bibliothèque ?\nL'image reste dans la liste en cours si elle y est.`)) return;
  await LIB.del(it.id);
  state.lib = state.lib.filter((x) => x.id !== it.id);
  state.repls.forEach((r) => { if (r.hash === it.id) r.savedRev = undefined; });
  renderLib();
}

const norm = (s) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
function renderLib() {
  const box = $('#lib-list');
  if (box.contains(document.activeElement) && document.activeElement.tagName === 'INPUT') return; // ne pas gêner la saisie
  const words = norm($('#lib-q').value.trim()).split(/\s+/).filter(Boolean);
  const items = state.lib
    .filter((it) => words.every((w) => norm(it.name).includes(w)))
    .sort((a, b) => b.updated - a.updated);
  $('#lib-count').textContent = state.lib.length ? String(state.lib.length) : '';
  $('#lib-q').hidden = state.lib.length < 2;
  $('#lib-export').disabled = !state.lib.length;
  let empty = null;
  if (state.libError) empty = 'La bibliothèque n\'est pas disponible dans ce navigateur (navigation privée ?).';
  else if (!state.lib.length) empty = 'Vide pour l\'instant. « Sélectionner et sauvegarder » y range tes images ; celles posées sur des photos que tu enregistres y sont aussi gardées, avec leur recadrage, détourage et gomme.';
  else if (!items.length) empty = 'Aucune image ne porte ce nom.';
  box.replaceChildren(...(empty ? [el('p', { class: 'pane-hint', text: empty })] : items.map((it) => {
    const inSession = state.repls.some((r) => r.hash === it.id);
    return el('div', { class: 'lib-item' + (inSession ? ' on' : '') },
      el('button', { class: 'lib-use checker', title: inSession ? 'Déjà dans la liste' : 'Utiliser', 'aria-label': 'Utiliser ' + it.name, onclick: () => useLib(it) },
        el('img', { src: it.thumb, alt: '' }),
        replCaption(it),
        inSession ? el('span', { class: 'tag', text: 'utilisée' }) : null),
      el('input', {
        class: 'lib-name', value: it.name, 'aria-label': 'Nom de l\'image', enterkeyhint: 'done',
        onchange: (e) => renameLib(it.id, e.target.value),
        onkeydown: (e) => { if (e.key === 'Enter') e.target.blur(); },
        onblur: () => setTimeout(renderLib, 0),
      }),
      el('button', { class: 'x', text: '×', 'aria-label': 'Retirer ' + it.name + ' de la bibliothèque', onclick: () => deleteLib(it) }));
  })));
}

/* Sauvegarde / restauration de la bibliothèque dans un fichier (pour la ranger dans un dossier de Fichiers) */
const blobToDataURL = (b) => new Promise((res, rej) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.onerror = () => rej(fr.error); fr.readAsDataURL(b); });
const dataURLToBlob = async (u) => (u ? (await fetch(u)).blob() : null);
async function exportLib() {
  const items = [];
  for (const it of state.lib) {
    items.push({ ...it, src: await blobToDataURL(it.src), cut: it.cut && await blobToDataURL(it.cut), erase: it.erase && await blobToDataURL(it.erase) });
  }
  const json = JSON.stringify({ format: 'pfp-modifier-bibliotheque', version: 1, items });
  const day = new Date().toISOString().slice(0, 10);
  return [new File([json], `pfp-bibliotheque-${day}.json`, { type: 'application/json' })];
}
async function importLib(file) {
  try {
    const data = JSON.parse(await file.text());
    if (data.format !== 'pfp-modifier-bibliotheque' || !Array.isArray(data.items)) throw new Error('ce n\'est pas une sauvegarde de bibliothèque');
    let added = 0, updated = 0;
    for (const raw of data.items) {
      const prev = libItem(raw.id);
      if (prev && prev.updated >= raw.updated) continue;
      const it = { ...raw, src: await dataURLToBlob(raw.src), cut: await dataURLToBlob(raw.cut), erase: await dataURLToBlob(raw.erase) };
      await LIB.put(it);
      state.lib = state.lib.filter((x) => x.id !== it.id).concat(it);
      if (prev) updated++; else added++;
    }
    renderLib();
    toast(`Bibliothèque importée : ${added} ajoutée${added > 1 ? 's' : ''}, ${updated} mise${updated > 1 ? 's' : ''} à jour.`);
  } catch (err) {
    console.error(err);
    toast('Import impossible : ' + err.message);
  }
}

let toastTimer = null;
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 3500);
}

/* ---------- Découpe au col (garder la tête) et modèles de découpe ---------- */
// vx, vy : pointe de la ligne (fraction de la largeur / hauteur de l'image) ;
// open : ouverture en degrés (< 180 = V, > 180 = Λ) ; tilt : inclinaison ; round : arrondi de la pointe (0-100).
const defaultCollar = () => ({ on: false, vx: 0.5, vy: 0.62, open: 150, tilt: 0, round: 0 });
function collarPath(ctx, c, w, h, closed) {
  const V = { x: c.vx * w, y: c.vy * h };
  const R = Math.hypot(w, h) * 2;
  const t = (c.tilt * Math.PI) / 180, half = (c.open * Math.PI) / 360;
  const dir = (a) => ({ x: Math.sin(t + a), y: -Math.cos(t + a) });
  const dl = dir(-half), dr = dir(half), down = { x: -Math.sin(t), y: Math.cos(t) };
  const rd = (c.round / 100) * 0.4 * Math.min(w, h);
  const L = { x: V.x + dl.x * R, y: V.y + dl.y * R }, Rt = { x: V.x + dr.x * R, y: V.y + dr.y * R };
  ctx.moveTo(L.x, L.y);
  if (rd > 0) {
    ctx.lineTo(V.x + dl.x * rd, V.y + dl.y * rd);
    ctx.quadraticCurveTo(V.x, V.y, V.x + dr.x * rd, V.y + dr.y * rd);
  } else ctx.lineTo(V.x, V.y);
  ctx.lineTo(Rt.x, Rt.y);
  if (closed) {
    ctx.lineTo(Rt.x + down.x * R, Rt.y + down.y * R);
    ctx.lineTo(L.x + down.x * R, L.y + down.y * R);
    ctx.closePath();
  }
}
// Retire (destination-out) tout ce qui est sous la ligne du col, dans le repère d'un cadrage.
function cutCollar(ctx, collar, w, h, crop, N, flip) {
  if (!collar || !collar.on) return;
  ctx.save();
  ctx.globalCompositeOperation = 'destination-out';
  withCrop(ctx, crop, N, flip, () => { ctx.beginPath(); collarPath(ctx, collar, w, h, true); ctx.fill(); });
  ctx.restore();
}
// Boîte englobante de ce qui reste visible (pour cadrer sur la tête).
function frameContent(src, erase, collar) {
  const w = src.width, h = src.height, k = Math.min(1, 320 / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w * k)); c.height = Math.max(1, Math.round(h * k));
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.scale(k, k);
  ctx.drawImage(src, 0, 0);
  ctx.globalCompositeOperation = 'destination-out';
  if (erase) ctx.drawImage(erase, 0, 0, w, h);
  if (collar && collar.on) { ctx.beginPath(); collarPath(ctx, collar, w, h, true); ctx.fill(); }
  const d = ctx.getImageData(0, 0, c.width, c.height).data;
  let x0 = Infinity, y0 = Infinity, x1 = -1, y1 = -1;
  for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) {
    if (d[(y * c.width + x) * 4 + 3] > 40) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return null;
  x0 /= k; y0 /= k; x1 = (x1 + 1) / k; y1 = (y1 + 1) / k;
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, size: Math.max(x1 - x0, y1 - y0) * 1.04, angle: 0 };
}

state.models = [];
LIB.allModels()
  .then((m) => { state.models = m || []; })
  .catch((err) => console.warn('Modèles indisponibles :', err))
  .then(() => { renderModels(); renderAutoModel(); });
let autoModelId = '';
try { autoModelId = localStorage.getItem('pfp-auto-model') || ''; } catch (e) { /* stockage indisponible */ }
const autoModel = () => state.models.find((m) => m.id === autoModelId && !m.preset) || null;

function modelFromEditor(name) {
  const w = ed.r.src.width, h = ed.r.src.height, M = Math.max(w, h);
  return {
    name, created: Date.now(), autoFrame: $('#ed-mfit').checked,
    crop: { cx: ed.crop.cx / w, cy: ed.crop.cy / h, size: ed.crop.size / M, angle: ed.crop.angle },
    bg: { ...ed.bg }, style: { ...ed.style }, adj: { ...ed.adj }, collar: { ...ed.collar },
  };
}
function modelCrop(m, w, h) {
  return { cx: m.crop.cx * w, cy: m.crop.cy * h, size: m.crop.size * Math.max(w, h), angle: m.crop.angle };
}
async function applyModelToEditor(m) {
  const r = ed.r, w = r.src.width, h = r.src.height;
  ed.collar = { ...defaultCollar(), ...m.collar };
  ed.style = { ...defaultStyle(), ...m.style };
  ed.adj = { ...defaultAdj(), ...m.adj };
  ed.crop = modelCrop(m, w, h);
  syncEditorControls(); drawEditor();
  await setEditorBg(m.bg.mode, m.bg.tol);
  if (ed.r !== r) return;
  if (m.autoFrame) {
    const f = frameContent(ed.bg.mode !== 'none' && ed.cut ? ed.cut : r.src, ed.erase, ed.collar);
    if (f) ed.crop = f;
  }
  syncEditorControls(); drawEditor();
}
async function applyModelToRepl(r, m) {
  r.collar = { ...defaultCollar(), ...m.collar };
  r.style = { ...defaultStyle(), ...m.style };
  r.adj = { ...defaultAdj(), ...m.adj };
  r.bg = { ...m.bg };
  r.cut = null;
  if (m.bg.mode !== 'none') {
    try { r.cut = await BG.cut(r.src, m.bg.mode, m.bg.tol); } catch (err) { console.error(err); r.bg = { mode: 'none', tol: 30 }; }
  }
  r.crop = modelCrop(m, r.src.width, r.src.height);
  if (m.autoFrame) { const f = frameContent(rawSource(r), r.erase, r.collar); if (f) r.crop = f; }
  r.cropEdited = true;
  r.rev++; r.patch = null; r.view = null;
}
async function saveModel() {
  if (!ed.r) return;
  const name = $('#ed-mname').value.trim() || 'Modèle ' + (state.models.length + 1);
  const prev = state.models.find((m) => !m.preset && norm(m.name) === norm(name)); // même nom = mise à jour, pas de doublon
  const m = { ...modelFromEditor(name), id: prev ? prev.id : 'm' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6) };
  try {
    await LIB.putModel(m);
    state.models = state.models.filter((x) => x.id !== m.id).concat(m);
    $('#ed-mname').value = '';
    toast(prev ? `Modèle « ${name} » mis à jour.` : `Modèle « ${name} » enregistré.`);
  } catch (err) { toast('Modèle non enregistré : ' + err.message); }
  renderModels(); renderAutoModel();
}
async function deleteModel(m) {
  if (!confirm(`Supprimer le modèle « ${m.name} » ?`)) return;
  await LIB.delModel(m.id);
  state.models = state.models.filter((x) => x.id !== m.id);
  renderModels(); renderAutoModel();
}
function renderModels() {
  const box = $('#ed-models');
  const list = state.models.filter((m) => !m.preset).sort((a, b) => a.name.localeCompare(b.name, 'fr'));
  renderPresetBox();
  box.replaceChildren(...(list.length ? list.map((m) => el('span', { class: 'model-chip' },
    el('button', { class: 'apply', text: m.name, title: 'Appliquer ce modèle', onclick: () => { if (ed.r) applyModelToEditor(m); } }),
    el('button', { class: 'del', text: '×', 'aria-label': 'Supprimer le modèle ' + m.name, onclick: () => deleteModel(m) })))
    : [el('span', { class: 'pane-hint', text: 'Aucun modèle pour l\'instant.' })]));
}
function renderAutoModel() {
  const sel = $('#auto-model');
  const models = state.models.filter((m) => !m.preset);
  $('#auto-model-row').hidden = !models.length;
  if (autoModelId && !autoModel()) autoModelId = '';
  sel.replaceChildren(el('option', { value: '', text: 'telles quelles' }),
    ...models.sort((a, b) => a.name.localeCompare(b.name, 'fr')).map((m) => el('option', { value: m.id, text: 'modèle « ' + m.name + ' »' })));
  sel.value = autoModelId;
}
$('#auto-model').addEventListener('change', (e) => {
  autoModelId = e.target.value;
  try { localStorage.setItem('pfp-auto-model', autoModelId); } catch (err) { /* stockage indisponible */ }
});

/* ---------- Collections NFT (Pudgy Penguins, BAYC, MAYC, SMB) : ajout par numéro et preset de découpe par collection ---------- */
// Collections NFT : une image par numéro, préparée avec le preset de sa collection.
// (Le champ r.pudgy = {kind, n} sert pour toutes les collections, nom gardé pour les bibliothèques existantes.)
const IPFS_GATEWAYS = ['https://ipfs.filebase.io', 'https://gateway.pinata.cloud', 'https://ipfs.io', 'https://dweb.link', 'https://w3s.link', 'https://4everland.io'];
const ipfsUrls = (uri) => {
  const path = String(uri).replace(/^ipfs:\/\/(ipfs\/)?/, '').replace(/^https?:\/\/[^/]+\/ipfs\//, '');
  return IPFS_GATEWAYS.map((g) => `${g}/ipfs/${path}`);
};
const presetOf = (crop, collar, tol = 14) => ({
  autoFrame: true, crop: { ...crop, angle: 0 }, bg: { mode: 'flat', tol },
  style: { shape: 'none', size: 1, outline: 'global', flip: false }, adj: { bright: 0, contrast: 0, sat: 0 },
  collar: { on: true, tilt: 0, ...collar },
});
async function fetchT(url, ms = 30000) {
  const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), ms);
  try {
    const res = await fetch(url, { mode: 'cors', signal: ctl.signal });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    return res;
  } finally { clearTimeout(timer); }
}
// Essaie chaque adresse jusqu'à ce qu'une réponde.
async function firstOk(urls, read) {
  let last = null;
  for (const u of urls) {
    try { return await read(await fetchT(u)); } catch (err) { last = err; }
  }
  throw last || new Error('introuvable');
}
const readImage = async (res) => {
  const b = await res.blob();
  if (!b.type.startsWith('image/')) throw new Error('pas une image');
  return b;
};
const readJson = (res) => res.json();
// Images « pixel art » (SMB) : agrandies sans flou avant tout traitement.
async function pixelUp(blob) {
  const bmp = await createImageBitmap(blob);
  const k = Math.max(1, Math.floor(1024 / Math.max(bmp.width, bmp.height)));
  if (k === 1) { bmp.close && bmp.close(); return blob; }
  const c = document.createElement('canvas');
  c.width = bmp.width * k; c.height = bmp.height * k;
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close && bmp.close();
  return toBlob(c, 'image/png');
}
// Index fournis avec l'app (data/…), lus une fois puis gardés (et mis en cache hors ligne par le service worker).
const indexCache = new Map();
function loadIndex(path) {
  if (!indexCache.has(path)) indexCache.set(path, fetchT(path, 30000).then(readJson).catch((e) => { indexCache.delete(path); throw e; }));
  return indexCache.get(path);
}

const PUDGY = {
  big: {
    label: 'Big', name: 'Big Pudgy', group: 'Pudgy Penguins', min: 0, max: 8887,
    image: (n) => firstOk(ipfsUrls(`QmNf1UsmdGaMbpatQ6toXSkzDpizaGmC9zfunCyoz1enD5/penguin/${n}.png`), readImage),
    // preset d'origine : fond uni retiré, coupé au col (buste), tête recadrée
    preset: presetOf({ cx: 0.5, cy: 0.42, size: 0.8 }, { vx: 0.5, vy: 0.8, open: 140, round: 30 }),
  },
  lil: {
    label: 'Lil', name: 'Lil Pudgy', group: 'Pudgy Penguins', min: 0, max: 22221,
    image: (n) => firstOk([`https://api.pudgypenguins.io/lil/image/${n}`], readImage),
    preset: presetOf({ cx: 0.5, cy: 0.55, size: 0.4 }, { vx: 0.5, vy: 0.73, open: 170, round: 20 }),
  },
  bayc: {
    label: 'BAYC', name: 'BAYC', group: 'Bored Ape Yacht Club', min: 0, max: 9999,
    image: async (n) => {
      const meta = await firstOk(ipfsUrls(`QmeSjSinHpPnmXmspMjwiXyN6zS4E9zccariGR3jxcaWtq/${n}`), readJson);
      return firstOk(ipfsUrls(meta.image), readImage);
    },
    preset: presetOf({ cx: 0.52, cy: 0.5, size: 0.8 }, { vx: 0.52, vy: 0.82, open: 150, round: 20 }),
  },
  mayc: {
    label: 'MAYC', name: 'MAYC', group: 'Bored Ape Yacht Club', min: 0, max: 30007,
    image: async (n) => {
      // index numéro -> image (data/mayc, par tranches de 1000) ; l'API officielle est derrière Cloudflare
      const part = await loadIndex(`data/mayc/${Math.floor(n / 1000)}.json`).catch(() => ({}));
      if (part[n]) return firstOk(ipfsUrls(part[n]), readImage);
      const meta = await firstOk([`https://boredapeyachtclub.com/api/mutants/${n}`], readJson).catch(() => { throw new Error('introuvable : pas dans l’index (HTTP 404)'); });
      return firstOk(ipfsUrls(meta.image), readImage);
    },
    preset: presetOf({ cx: 0.52, cy: 0.5, size: 0.8 }, { vx: 0.52, vy: 0.82, open: 150, round: 20 }),
  },
  smb2: {
    label: 'SMB Gen2', name: 'SMB', group: 'MonkeDAO', min: 1, max: 5000,
    image: async (n) => {
      // index numéro -> image (data/smb2.json) : une seule requête vers Arweave, parfois lent
      const idx = await loadIndex('data/smb2.json').catch(() => null);
      const id = idx && idx.image[n];
      if (id) return pixelUp(await firstOk([idx.base + id, idx.base + id], (r) => readImage(r)));
      const meta = await firstOk([`https://arweave.net/w4RVczdWwyiWS8tXgDenLEL7iFDdu4bi2YVmGyQo_dE/${n}.json`], readJson);
      return pixelUp(await firstOk([meta.image], readImage));
    },
    preset: presetOf({ cx: 0.5, cy: 0.5, size: 0.84 }, { vx: 0.5, vy: 0.82, open: 160, round: 10 }, 6),
  },
  smb3: {
    label: 'SMB Gen3', name: 'SMB Gen3', group: 'MonkeDAO', min: 1, max: 15000,
    image: async (n) => {
      const idx = await loadIndex('data/smb3.json');
      const id = idx.meta[n];
      if (!id) throw new Error('pas dans l\'index (tonneau pas encore ouvert ?)');
      // Irys redirige vers *.datasprite-cdn.com, que certains réseaux / VPN ne résolvent pas :
      // repli sur le CDN d'images de Magic Eden (même PNG, au pixel près).
      const viaMe = (u) => 'https://img-cdn.magiceden.dev/rs:fit:0:0:0:0/plain/' + u;
      let img = idx.image && idx.image[n] ? idx.base + idx.image[n] : null;
      if (!img) img = (await firstOk([/^https?:/.test(id) ? id : idx.base + id], readJson)).image;
      return pixelUp(await firstOk([img, viaMe(img)], readImage));
    },
    preset: presetOf({ cx: 0.5, cy: 0.5, size: 0.84 }, { vx: 0.5, vy: 0.79, open: 178, round: 0 }, 6),
  },
};
// Pudgys « classiques » : peau bleue ou rose, sans chapeau ni accessoire, visage « Cute » (trouvés dans les métadonnées on-chain).
const PUDGY_CLASSICS = [
  { kind: 'lil', n: 2928, label: 'Lil bleu', color: '#4467b5' },
  { kind: 'lil', n: 7646, label: 'Lil rose', color: '#f5c2dc' },
  { kind: 'big', n: 6803, label: 'Big classique', color: '#1b2233' }, // les Big n'ont pas de peau bleue
];
const pudgyPreset = (kind) => state.models.find((m) => m.preset === kind) || { ...PUDGY[kind].preset, name: 'Preset ' + PUDGY[kind].label };

async function fetchPudgy(kind, n) {
  const blob = await PUDGY[kind].image(n);
  const ext = blob.type === 'image/png' ? 'png' : blob.type === 'image/jpeg' ? 'jpg' : 'img';
  return new File([blob], `${PUDGY[kind].name} #${n}.${ext}`, { type: blob.type });
}
function parseNums(txt, max, min = 0) {
  const out = [], bad = [];
  for (const t of txt.split(/[\s,;]+/).filter(Boolean)) {
    const n = Number(t.replace(/^#/, ''));
    if (Number.isInteger(n) && n >= min && n <= max) { if (!out.includes(n)) out.push(n); } else bad.push(t);
  }
  return { out, bad };
}
let pudgyBusy = 0;
async function addPudgys(kind, nums) {
  const btn = $('#pg-add');
  const busyLabel = () => { btn.textContent = pudgyBusy ? `Ajouter (${pudgyBusy} en cours…)` : 'Ajouter'; };
  pudgyBusy += nums.length; busyLabel();
  const failed = [];
  const have = (n) => state.repls.some((r) => r.pudgy && r.pudgy.kind === kind && r.pudgy.n === n);
  const dl = nums.map((n) => {
    if (have(n)) { toast(`${PUDGY[kind].name} #${n} est déjà dans la liste.`); return null; }
    return fetchPudgy(kind, n).catch((err) => { console.error(err); failed.push({ n, why: err.message }); return null; });
  });
  // ajoutés dans l'ordre demandé, chacun dès qu'il est prêt
  for (let i = 0; i < nums.length; i++) {
    const file = await dl[i];
    if (file && !have(nums[i])) addRepls([file], { pudgy: { kind, n: nums[i] } });
    pudgyBusy--; busyLabel();
  }
  if (failed.length) {
    const unknown = failed.filter((f) => /HTTP 404|index/.test(f.why));
    toast(`Téléchargement impossible : ${PUDGY[kind].name} #${failed.map((f) => f.n).join(', #')}. `
      + (unknown.length === failed.length ? 'Ce numéro n\'existe pas (ou plus) dans la collection.' : 'Vérifie la connexion.'));
  }
}
function syncPudgyKind() {
  const k = PUDGY[$('#pg-kind').value];
  $('#pg-num').placeholder = `N° ${k.min} à ${k.max} (ex. 12 ou 12, 340)`;
  $('#pg-num').setAttribute('aria-label', `Numéro(s) ${k.name}`);
}
function submitPudgy() {
  const kind = $('#pg-kind').value, k = PUDGY[kind], { out, bad } = parseNums($('#pg-num').value, k.max, k.min);
  if (bad.length) { toast(`Numéro invalide : ${bad.join(', ')} (${k.name} : ${k.min} à ${k.max}).`); return; }
  if (!out.length) { $('#pg-num').focus(); return; }
  $('#pg-num').value = '';
  addPudgys(kind, out);
}
// Menu des collections, regroupées par projet
(() => {
  const groups = new Map();
  for (const [id, k] of Object.entries(PUDGY)) {
    if (!groups.has(k.group)) groups.set(k.group, []);
    groups.get(k.group).push(el('option', { value: id, text: k.label === k.name ? k.label : `${k.label} (${k.name})` }));
  }
  $('#pg-kind').replaceChildren(...[...groups].map(([label, opts]) => el('optgroup', { label }, opts)));
  $('#pg-kind').addEventListener('change', syncPudgyKind);
  syncPudgyKind();
})();
$('#pg-add').addEventListener('click', submitPudgy);
$('#pg-num').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); submitPudgy(); } });
$('#pg-classics').replaceChildren(...PUDGY_CLASSICS.map((c) => el('button', {
  class: 'btn small', title: `${PUDGY[c.kind].name} #${c.n}`, onclick: () => addPudgys(c.kind, [c.n]),
}, el('span', { class: 'dot', style: `background:${c.color}` }), c.label)));

// Preset dans l'éditeur (visible seulement pour un Pudgy)
function renderPresetBox() {
  const box = $('#ed-preset'), p = ed.r && ed.r.pudgy;
  box.hidden = !p;
  if (!p) return;
  const k = PUDGY[p.kind], custom = state.models.some((m) => m.preset === p.kind);
  $('#ed-preset-title').textContent = `${k.name} #${p.n} — preset ${k.label} ${custom ? '(personnalisé)' : "(d'origine)"}`;
  $('#ed-preset-save').textContent = `Enregistrer comme preset ${k.label}`;
  $('#ed-preset-reset').hidden = !custom;
}
async function reapplyPreset(kind, except) {
  const m = pudgyPreset(kind);
  const list = state.repls.filter((r) => r.ready && !r.error && r.pudgy && r.pudgy.kind === kind && r !== except);
  for (const r of list) { await applyModelToRepl(r, m); updatePreview(r); }
  if (list.length) { renderRepls(); renderGroups(); scheduleRender(); }
  return list.length;
}
async function savePreset() {
  const p = ed.r && ed.r.pudgy;
  if (!p) return;
  const k = PUDGY[p.kind];
  const m = { ...modelFromEditor('Preset ' + k.label), id: 'preset-' + p.kind, preset: p.kind };
  try { await LIB.putModel(m); } catch (err) { toast('Preset non enregistré : ' + err.message); return; }
  state.models = state.models.filter((x) => x.id !== m.id).concat(m);
  renderPresetBox();
  const n = await reapplyPreset(p.kind, ed.r);
  toast(`Preset ${k.label} enregistré` + (n ? ` et appliqué aux ${n} autre${n > 1 ? 's' : ''} ${k.name}.` : '. Il servira pour les prochains ' + k.name + '.'));
}
async function resetPreset() {
  const p = ed.r && ed.r.pudgy;
  if (!p) return;
  const k = PUDGY[p.kind];
  if (!confirm(`Revenir au preset ${k.label} d'origine ?`)) return;
  await LIB.delModel('preset-' + p.kind);
  state.models = state.models.filter((m) => m.preset !== p.kind);
  await applyModelToEditor(pudgyPreset(p.kind));
  renderPresetBox();
  const n = await reapplyPreset(p.kind, ed.r);
  toast(`Preset ${k.label} d'origine rétabli` + (n ? ` (${n} autre${n > 1 ? 's' : ''} ${k.name} mis à jour).` : '.'));
}
$('#ed-preset-save').addEventListener('click', savePreset);
$('#ed-preset-apply').addEventListener('click', () => { if (ed.r && ed.r.pudgy) applyModelToEditor(pudgyPreset(ed.r.pudgy.kind)); });
$('#ed-preset-reset').addEventListener('click', resetPreset);

/* ---------- UI ---------- */
function setStatus(msg, pct) {
  const s = $('#status');
  s.hidden = !msg;
  $('#status-text').textContent = msg || '';
  const pr = $('#progress');
  pr.hidden = pct === undefined;
  if (pct === null) pr.removeAttribute('value');
  else if (pct !== undefined) pr.value = pct;
}
const alertStatus = (m) => setStatus(m);

function updateButtons() {
  const pending = state.photos.filter((p) => !p.processed).length;
  const b = $('#btn-detect');
  b.disabled = state.busy || !pending;
  b.textContent = state.busy ? 'Analyse en cours…'
    : pending ? `Détecter les visages (${pending} photo${pending > 1 ? 's' : ''})`
    : 'Détecter les visages';
  const ready = state.photos.filter((p) => state.results.has(p.id)).length;
  const sa = $('#btn-save-all');
  if (!sa._files) {
    sa.disabled = !ready;
    sa.textContent = ready ? `Tout enregistrer (${ready})` : 'Tout enregistrer';
  }
  $('#cluster-row').hidden = !state.faces.length;
}

function renderPhotos() {
  const box = $('#photos');
  box.replaceChildren(...state.photos.map((p) => {
    let tag = null;
    if (p.error) tag = el('span', { class: 'tag err', text: p.error });
    else if (p.processed) tag = el('span', { class: 'tag', text: `${p.faceCount || 0} visage${(p.faceCount || 0) > 1 ? 's' : ''}` });
    return el('div', { class: 'thumb' + (p.processed ? '' : ' pending'), title: p.name },
      p.thumb ? el('img', { src: p.thumb, alt: p.name }) : null,
      tag,
      el('button', { class: 'x', 'aria-label': 'Retirer ' + p.name, text: '×', onclick: () => removePhoto(p.id) }));
  }));
  $('#photo-count').textContent = state.photos.length ? String(state.photos.length) : '';
  updateButtons();
}

// Nom affiché sur les vignettes. Image d'une collection : le numéro en grand, la collection en petit.
function replLabel(r) {
  const name = r.name.replace(/\.(png|jpe?g|jfif|webp|gif|avif|heic|heif|bmp|svg|img)$/i, '');
  const k = r.pudgy && PUDGY[r.pudgy.kind];
  const nft = k && name === `${k.name} #${r.pudgy.n}`;
  return { main: nft ? '#' + r.pudgy.n : name, sub: nft ? k.name : '' };
}
function replCaption(r) {
  const c = replLabel(r);
  return el('span', { class: 'cap' }, el('b', { text: c.main }), c.sub ? el('small', { text: c.sub }) : null);
}

/* Sélection des images de la liste à sauvegarder dans la bibliothèque.
   Tout ce qui n'y est pas encore est coché d'office ; « off » retient ce qui a été décoché. */
const replSel = { on: false, busy: false, off: new Set() };
const unsavedRepls = () => (state.libError ? [] : state.repls.filter((r) => r.ready && !r.error && r.hash && !libItem(r.hash)));
const pickedRepls = () => unsavedRepls().filter((r) => !replSel.off.has(r.id));
function toggleReplSel(on) { replSel.on = on; replSel.off.clear(); renderRepls(); }
async function saveReplSel() {
  const list = pickedRepls();
  if (!list.length || replSel.busy) return;
  replSel.busy = true; syncReplSel();
  const res = await Promise.all(list.map(libSave));
  replSel.busy = false;
  const ok = res.filter((x) => x === true).length, s = ok > 1 ? 's' : '';
  if (ok === list.length) { toast(`${ok} image${s} sauvegardée${s} dans la bibliothèque.`); toggleReplSel(false); return; }
  if (ok) toast(`${ok} image${s} sauvegardée${s} sur ${list.length}. Réessaie pour les autres.`); // sinon libSave a déjà affiché l'erreur
  renderRepls();
}
function syncReplSel() {
  const todo = unsavedRepls(), n = pickedRepls().length;
  if (!todo.length && !replSel.busy) replSel.on = false;
  $('#repl-sel').hidden = !todo.length;
  $('#rs-start').hidden = replSel.on;
  $('#rs-start').textContent = `Sélectionner et sauvegarder (${todo.length})`;
  for (const id of ['#rs-save', '#rs-all', '#rs-cancel']) { $(id).hidden = !replSel.on; $(id).disabled = replSel.busy; }
  $('#rs-save').textContent = replSel.busy ? 'Sauvegarde…' : `Sauvegarder (${n})`;
  if (!n) $('#rs-save').disabled = true;
  $('#rs-all').textContent = n === todo.length ? 'Tout décocher' : 'Tout cocher';
}
$('#rs-start').addEventListener('click', () => toggleReplSel(true));
$('#rs-cancel').addEventListener('click', () => toggleReplSel(false));
$('#rs-save').addEventListener('click', saveReplSel);
$('#rs-all').addEventListener('click', () => {
  const todo = unsavedRepls(), all = pickedRepls().length === todo.length;
  replSel.off = new Set(all ? todo.map((r) => r.id) : []);
  renderRepls();
});

function renderRepls() {
  const box = $('#repls');
  syncReplSel();
  const todo = replSel.on ? new Set(unsavedRepls()) : null;
  box.replaceChildren(...state.repls.map((r) => {
    const can = todo && todo.has(r), picked = can && !replSel.off.has(r.id);
    const img = r.preview || r.thumb ? el('img', { src: r.preview || r.thumb, alt: r.name }) : null;
    const cls = 'thumb repl' + (r.ready ? '' : ' pending') + (todo ? (can ? ' pickable' + (picked ? ' picked' : '') : ' locked') : '');
    if (todo) {
      return el('div', { class: cls, title: r.name },
        el('button', {
          class: 'open', disabled: !can || replSel.busy, 'aria-pressed': picked ? 'true' : 'false', 'aria-label': 'Sauvegarder ' + r.name,
          onclick: () => { if (picked) replSel.off.add(r.id); else replSel.off.delete(r.id); renderRepls(); },
        }, img),
        libItem(r.hash) ? el('span', { class: 'edit-hint', text: 'Déjà gardée' }) : null,
        replCaption(r));
    }
    const tag = r.error ? el('span', { class: 'tag err', text: r.error }) : null;
    return el('div', { class: cls, title: r.name },
      el('button', { class: 'open', 'aria-label': 'Ajuster ' + r.name, disabled: !r.ready, onclick: () => openEditor(r.id) }, img),
      r.ready && !r.error ? el('span', { class: 'edit-hint', text: 'Ajuster' }) : null,
      tag,
      replCaption(r),
      el('button', { class: 'x', 'aria-label': 'Retirer ' + r.name, text: '×', onclick: () => removeRepl(r.id) }));
  }));
  $('#repl-count').textContent = state.repls.length ? String(state.repls.length) : '';
  $('#repl-hint').hidden = !state.repls.some((r) => r.ready);
  $('#repl-hint').textContent = replSel.on
    ? 'Touche les images pour les cocher ou les décocher, puis « Sauvegarder » : elles iront dans la bibliothèque.'
    : 'Touche une image pour ajuster son cadrage ou retirer son arrière-plan.';
  renderLib();
}

function faceButton(f) {
  const photo = state.photos.find((p) => p.id === f.photoId);
  return el('button', {
    class: 'face' + (state.selected.has(f.id) ? ' sel' : ''),
    title: photo ? photo.name : '',
    'aria-pressed': state.selected.has(f.id) ? 'true' : 'false',
    onclick: () => {
      if (state.selected.has(f.id)) state.selected.delete(f.id); else state.selected.add(f.id);
      renderGroups();
    },
  }, el('img', { src: f.thumb, alt: 'Visage' }));
}

function renderGroups() {
  const box = $('#groups');
  const groups = sortedGroups();
  const ignored = facesOf('ignored');
  const cards = [];
  if (!state.faces.length) {
    cards.push(el('div', { class: 'empty' },
      el('strong', { text: 'Aucun visage pour l\'instant.' }),
      el('ol', {},
        el('li', { text: 'Ajoute les photos où se trouvent les visages.' }),
        el('li', { text: 'Ajoute une ou plusieurs images de remplacement.' }),
        el('li', { text: 'Lance « Détecter les visages », vérifie les groupes, puis associe une image à chaque personne.' }))));
  }
  for (const g of groups) {
    const faces = facesOf(g.id);
    const others = groups.filter((x) => x.id !== g.id);
    const head = el('div', { class: 'group-head' },
      el('input', { class: 'name', id: 'name-' + g.id, value: g.name, 'aria-label': 'Nom de la personne', oninput: (e) => { g.name = e.target.value; refreshSelbar(); } }),
      el('span', { class: 'count', text: `${faces.length} visage${faces.length > 1 ? 's' : ''}` }),
      others.length ? el('select', {
        'aria-label': 'Fusionner avec une autre personne',
        onchange: (e) => { if (e.target.value) mergeGroups(g.id, e.target.value); },
      }, el('option', { value: '', text: 'Fusionner avec…' }), others.map((o) => el('option', { value: o.id, text: o.name }))) : null);
    const pick = el('div', { class: 'repl-pick' },
      el('span', { class: 'lbl', text: 'Remplacer par' }),
      state.repls.length
        ? el('div', { class: 'repl-row' },
            el('button', { class: 'pick-cell', onclick: () => { g.replId = null; renderGroups(); scheduleRender(); } },
              el('span', { class: 'repl-opt' + (!g.replId ? ' on' : ''), text: 'Aucun' })),
            state.repls.filter((r) => r.preview || r.thumb).map((r) => el('button', {
              class: 'pick-cell', title: r.name, 'aria-label': 'Remplacer par ' + r.name,
              onclick: () => { g.replId = r.id; renderGroups(); scheduleRender(); },
            }, el('span', { class: 'repl-opt' + (g.replId === r.id ? ' on' : '') }, el('img', { src: r.preview || r.thumb, alt: '' })), replCaption(r))),
            g.replId ? el('button', { class: 'btn small adjust', text: 'Ajuster l\'image', onclick: () => openEditor(g.replId) }) : null)
        : el('span', { class: 'lbl', text: '— ajoute d\'abord des images de remplacement (étape 1)' }));
    cards.push(el('div', { class: 'group' + (g.replId ? ' has-repl' : '') }, head, el('div', { class: 'faces' }, faces.map(faceButton)), pick));
  }
  if (ignored.length) {
    cards.push(el('div', { class: 'group ignored' },
      el('div', { class: 'group-head' },
        el('strong', { text: 'Visages ignorés' }),
        el('span', { class: 'count', text: `${ignored.length} · jamais remplacés · sélectionne-les pour les restaurer` })),
      el('div', { class: 'faces' }, ignored.map(faceButton))));
  }
  box.replaceChildren(...cards);
  refreshSelbar();
}

function refreshSelbar() {
  const n = state.selected.size;
  $('#selbar').hidden = !n;
  if (!n) return;
  $('#sel-what').textContent = `${n} visage${n > 1 ? 's' : ''} sélectionné${n > 1 ? 's' : ''}`;
  const sel = $('#sel-move');
  sel.replaceChildren(el('option', { value: '', text: 'Déplacer vers…' }),
    sortedGroups().map((g) => el('option', { value: g.id, text: g.name })));
}

function drawResultsGrid() {
  const box = $('#results');
  const items = state.photos.filter((p) => p.processed && !p.error);
  if (!items.length) {
    box.replaceChildren(el('div', { class: 'empty', text: 'Les photos modifiées apparaîtront ici dès qu\'une personne aura une image de remplacement.' }));
  } else {
    box.replaceChildren(...items.map((p) => {
      const r = state.results.get(p.id);
      const changed = !!photoSig(p);
      return el('figure', { class: 'result' + (changed ? '' : ' unchanged') },
        el('button', { class: 'frame', id: 'frame-' + p.id, 'aria-label': 'Agrandir ' + p.name, onclick: () => openViewer(p.id) },
          el('img', { src: r ? r.url : (p.previewUrl || p.thumb), alt: p.name, loading: 'lazy' })),
        el('figcaption', {}, el('span', { text: changed ? p.name : 'Inchangée · ' + p.name }),
          canFx(p) ? el('button', { class: 'btn small', text: hasRepl(p) ? 'Ajuster' : '+ Visage', 'aria-label': (hasRepl(p) ? 'Ajuster les visages de ' : 'Ajouter un visage sur ') + p.name, onclick: () => openViewer(p.id, true) }) : null));
    }));
  }
  updateButtons();
}
function markBusy(id, on) {
  const f = document.getElementById('frame-' + id);
  if (f) f.classList.toggle('busy', on);
}
function renderAll() { renderPhotos(); renderRepls(); renderGroups(); drawResultsGrid(); }

/* ---------- Événements ---------- */
function wireDrop(zoneId, inputId, handler) {
  const zone = $(zoneId), input = $(inputId);
  input.addEventListener('change', () => { handler([...input.files]); input.value = ''; });
  ['dragenter', 'dragover'].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => zone.addEventListener(t, () => zone.classList.remove('over')));
  zone.addEventListener('drop', (e) => { e.preventDefault(); handler([...(e.dataTransfer?.files || [])]); });
}
wireDrop('#drop-photos', '#in-photos', addPhotos);
wireDrop('#drop-repls', '#in-repls', addRepls);

$('#btn-detect').addEventListener('click', detect);
$('#threshold').addEventListener('input', (e) => { state.threshold = +e.target.value; $('#threshold-out').textContent = state.threshold.toFixed(2); });
$('#btn-regroup').addEventListener('click', regroupAll);

$('#lib-q').addEventListener('input', renderLib);
$('#lib-export').addEventListener('click', (e) => saveWithButton(e.currentTarget, exportLib, 'Sauvegarder dans Fichiers'));
$('#lib-import').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) importLib(f); });

$('#sel-new').addEventListener('click', () => moveSelected('new'));
$('#sel-ignore').addEventListener('click', () => moveSelected('ignored'));
$('#sel-clear').addEventListener('click', () => { state.selected.clear(); renderGroups(); });
$('#sel-move').addEventListener('change', (e) => { if (e.target.value) moveSelected(e.target.value); });

$('#shape').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-v]');
  if (!b) return;
  state.settings.shape = b.dataset.v;
  $('#shape').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
  scheduleRender();
});
$('#scale').addEventListener('input', (e) => {
  state.settings.scale = +e.target.value;
  $('#scale-out').textContent = Math.round(state.settings.scale * 100) + ' %';
  scheduleRender();
});
$('#rotate').addEventListener('change', (e) => { state.settings.rotate = e.target.checked; scheduleRender(); });
$('#outline').addEventListener('change', (e) => { state.settings.outline = e.target.checked; scheduleRender(); });

$('#btn-save-all').addEventListener('click', (e) => {
  const btn = e.currentTarget;
  const photos = state.photos.filter((p) => state.results.has(p.id));
  saveWithButton(btn, async () => {
    const files = await buildFiles(photos);
    libSaveForPhotos(photos);
    return files;
  }, `Tout enregistrer (${photos.length})`);
});

$('#viewer-close').addEventListener('click', closeViewer);
$('#viewer-save').addEventListener('click', async () => {
  if (!viewer.fullFile) return;
  const p = viewer.photo;
  libSaveForPhotos([p]);
  await deliver([viewer.fullFile]);
});
document.addEventListener('keydown', (e) => {
  if (fx.on && $('#editor').hidden) {
    const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
    if (mod && (k === 'y' || (k === 'z' && e.shiftKey))) { e.preventDefault(); fxRedo(); return; }
    if (mod && k === 'z') { e.preventDefault(); fxUndo(); return; }
    if ((e.key === 'Delete' || e.key === 'Backspace') && fx.sel && !/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) { e.preventDefault(); fxDelete(fx.sel); return; }
    if (/^Arrow/.test(e.key) && fx.sel && !mod && e.target.tagName !== 'INPUT') { // Maj = grands pas
      e.preventDefault();
      if (!e.repeat) fxPush();
      fxNudge(e.key.slice(5).toLowerCase(), e.shiftKey ? 10 : 2);
      return;
    }
    if (e.key === 'Escape' && !$('#fx-menu').hidden) { fxCloseMenu(); return; }
  }
  if (e.key !== 'Escape') return;
  if (!$('#editor').hidden) closeEditor();
  else if (fx.on) finishFx();
  else if (!$('#viewer').hidden) closeViewer();
});
const showOrig = (on) => {
  const p = viewer.photo;
  if (!p) return;
  const r = state.results.get(p.id);
  $('#viewer-img').src = on ? p.previewUrl : (viewer.fullUrl || (r ? r.url : p.previewUrl));
};
const ob = $('#viewer-orig');
ob.addEventListener('pointerdown', (e) => { e.preventDefault(); showOrig(true); });
['pointerup', 'pointerleave', 'pointercancel'].forEach((t) => ob.addEventListener(t, () => showOrig(false)));
ob.addEventListener('contextmenu', (e) => e.preventDefault());

if (typeof faceapi === 'undefined') {
  setStatus('La bibliothèque de reconnaissance n\'a pas pu être chargée (fichier vendor/face-api.js manquant ?).');
}
renderAll();

/* ---------- Version affichée et vérification de mise à jour ---------- */
// Mis à jour par nouvelle-version.py à chaque publication (avec sw.js et version.json).
const APP_VERSION = { version: 'pfp-v20', built: '2026-12-19T12:30:17Z' };
const fmtBuilt = (iso) => {
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleDateString('fr-FR', { day: '2-digit', month: '2-digit', year: 'numeric' }) + ' à ' + d.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' });
};
$('#ver-date').textContent = 'Version du ' + fmtBuilt(APP_VERSION.built);
$('#ver-date').title = APP_VERSION.version;
let verChecking = false;
async function checkVersion() {
  if (verChecking) return;
  verChecking = true;
  const st = $('#ver-status'), btn = $('#ver-update');
  try {
    const res = await fetch('version.json?t=' + Date.now(), { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const v = await res.json();
    if (v.version === APP_VERSION.version) {
      st.className = 'ok'; st.textContent = 'à jour ✓'; btn.hidden = true;
    } else if (Date.parse(v.built) > Date.parse(APP_VERSION.built)) {
      st.className = 'new'; st.textContent = 'nouvelle version du ' + fmtBuilt(v.built) + ' disponible'; btn.hidden = false;
    } else {
      st.className = ''; st.textContent = 'en ligne : version du ' + fmtBuilt(v.built); btn.hidden = true;
    }
  } catch (err) {
    st.className = ''; st.textContent = navigator.onLine === false ? 'hors ligne : vérification impossible' : 'vérification impossible'; btn.hidden = true;
  } finally { verChecking = false; }
}
async function updateApp() {
  const btn = $('#ver-update');
  btn.disabled = true; btn.textContent = 'Mise à jour…';
  try {
    const reg = 'serviceWorker' in navigator ? await navigator.serviceWorker.getRegistration() : null;
    if (reg) {
      const changed = new Promise((res) => {
        navigator.serviceWorker.addEventListener('controllerchange', res, { once: true });
        setTimeout(res, 10000);
      });
      await reg.update();
      if (reg.installing || reg.waiting) await changed;
    }
  } catch (err) { console.warn(err); }
  location.reload();
}
$('#ver-update').addEventListener('click', updateApp);
checkVersion();
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') checkVersion(); });
window.addEventListener('online', checkVersion);

/* ---------- Hors ligne (PWA) ---------- */
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
  navigator.serviceWorker.register('sw.js')
    .then(() => navigator.serviceWorker.ready)
    .then(() => { $('#offline-badge').hidden = false; })
    .catch((err) => console.warn('Mode hors ligne indisponible :', err));
}
