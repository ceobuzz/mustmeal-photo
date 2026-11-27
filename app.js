// MUSTMEAL photo booth — offline. Face detection + person cut-out run on the device (MediaPipe, Apache-2.0).
// The real head (face + pagdi/dupatta) is only moved and scaled, never recoloured or redrawn.
const $ = s => document.querySelector(s);
const OUT_W = 1200, OUT_H = 1800;            // 2:3 = 4x6 inch print at 300 dpi
const TOP_ZONE = 0.22 * OUT_H, BAND_H = Math.round(0.12 * OUT_H);
const OFFLINE_FILES = 75;
const BURG = '#6D162E', MUST = '#E2A81C', CREAM = '#FBF5E6', DEEP = '#450C1C', HELPLINE = '1800 103 3211';
let TEMPLATES = [], current = null, stream = null, facing = (localStorage.getItem('mm_facing') || 'user'), fd = null, fd2 = null, seg = null, GAMCHA = null, logoImg = null, lastBlob = null;

let SCREEN = 'busy';
function show(id) {
  SCREEN = id; document.querySelectorAll('.screen').forEach(e => e.classList.toggle('on', e.id === id));
  if (id !== 'home' && id !== 'busy' && !(history.state && history.state.mm)) history.pushState({ mm: 1 }, '');
}
// phone Back button / gesture: picture -> all pictures -> home; camera -> home (never closes the app by mistake)
addEventListener('popstate', () => {
  if (SCREEN === 'view') show('done');
  else if (SCREEN === 'cam') { stopCamera(); show('home'); }
  else if (SCREEN === 'done') show('home');
  else if (SCREEN === 'busy') history.pushState({ mm: 1 }, '');
});
function loadImg(src) { return new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; }); }

// ---------- models ----------
function once(model) { return new Promise(ok => model.onResults(r => ok(r))); }
async function initModels() {
  fd = new FaceDetection({ locateFile: f => 'lib/face_detection/' + f });
  fd.setOptions({ model: 'short', minDetectionConfidence: 0.45 });
  fd2 = new FaceDetection({ locateFile: f => 'lib/face_detection/' + f });
  fd2.setOptions({ model: 'full', minDetectionConfidence: 0.45 });
  await fd.initialize(); await fd2.initialize();
  // cut-out engine. CPU on purpose: identical result on every phone (some phone graphics chips mix up the labels)
  const { FilesetResolver, ImageSegmenter } = await import('./lib/tasks_vision/vision_bundle.mjs');
  const files = await FilesetResolver.forVisionTasks('lib/tasks_vision/wasm');
  seg = await ImageSegmenter.createFromOptions(files, { baseOptions: { modelAssetPath: 'lib/tasks_vision/selfie_multiclass_256x256.tflite', delegate: 'CPU' }, runningMode: 'IMAGE', outputCategoryMask: false, outputConfidenceMasks: true });
}
// Square crop of the photo (grey outside the edges), scaled to `size`. The models squash non-square input,
// and miss faces that are small in the frame, so we always look at square, zoomed views.
function squareView(src, x, y, side, size) {
  const c = document.createElement('canvas'); c.width = c.height = size; const q = c.getContext('2d');
  q.fillStyle = '#808080'; q.fillRect(0, 0, size, size);
  q.drawImage(src, x, y, side, side, 0, 0, size, size); return c;
}
async function runFD(model, canvas) { const p = once(model); await model.send({ image: canvas }); return (await p).detections || []; }
// find faces: whole photo first, then overlapping zoomed squares. Results are in photo coordinates (0..1).
async function detect(src) {
  const W = src.width, H = src.height, S = Math.max(W, H), m = Math.min(W, H);
  const views = [[(W - S) / 2, (H - S) / 2, S]];
  for (const t of [0.5, 0, 1]) views.push(W > H ? [t * (W - m), 0, m] : [0, t * (H - m), m]);
  const z = 0.6 * m;
  for (const ty of [0.2, 0.5, 0.8]) for (const tx of [0.5, 0.2, 0.8]) views.push([tx * (W - z) + 0 * z, ty * (H - z), z]);
  for (const model of [fd, fd2]) for (const [x, y, side] of views) {
    const d = await runFD(model, squareView(src, x, y, side, 640));
    const out = d.map(e => ({
      boundingBox: { xCenter: (x + e.boundingBox.xCenter * side) / W, yCenter: (y + e.boundingBox.yCenter * side) / H, width: e.boundingBox.width * side / W, height: e.boundingBox.height * side / H },
      landmarks: (e.landmarks || []).map(k => ({ x: (x + k.x * side) / W, y: (y + k.y * side) / H }))
    })).filter(e => e.boundingBox.xCenter > 0 && e.boundingBox.xCenter < 1 && e.boundingBox.yCenter > 0 && e.boundingBox.yCenter < 1);
    if (out.length) return out;
  }
  return [];
}
// ---------- core compose ----------
function toCanvas(img, max = 1600) {
  const k = Math.min(1, max / Math.max(img.width, img.height));
  const c = document.createElement('canvas'); c.width = Math.round(img.width * k); c.height = Math.round(img.height * k);
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height); return c;
}
function pickFace(dets, W, H) {
  let best = null, bestA = 0;
  for (const d of dets) { const b = d.boundingBox, a = b.width * b.height * (1.5 - Math.abs(b.xCenter - 0.5)); if (a > bestA) { bestA = a; best = d; } }
  if (!best) return null;
  const b = best.boundingBox, k = best.landmarks || [];
  // head tilt from the two eyes; only a tiny levelling rotation is ever applied (max 12 degrees)
  let ang = 0;
  if (k.length >= 2) { ang = Math.atan2((k[1].y - k[0].y) * H, (k[1].x - k[0].x) * W); if (Math.abs(ang) > 12 * Math.PI / 180) ang = 0; }
  return { cx: b.xCenter * W, cy: b.yCenter * H, w: b.width * W, h: b.height * H, ang };
}
// ---------- head cut-out ----------
// Google's multiclass segmenter labels every pixel: 0 background, 1 hair, 2 body skin, 3 face skin (incl. beard),
// 4 clothes, 5 accessories. A pagdi / dupatta comes out as 4 or 5. The model runs on a zoomed square around the head.
const N_SEG = 512;
function headParts(src, f, view) {
  const side = view ? view.side : 3.9 * Math.max(f.w, f.h), x0 = view ? view.x0 : f.cx - side / 2, y0 = view ? view.y0 : f.cy - 0.68 * side;
  const r = seg.segment(squareView(src, x0, y0, side, N_SEG));
  const cm = r.confidenceMasks, n = cm[0].width, P = cm.map(m => Float32Array.from(m.getAsFloat32Array()));
  r.close();
  return { P, n, x0, y0, side };
}
const sm01 = t => { t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3 - 2 * t); };
// separable box mean, radius r
function boxMean(a, w, h, r) {
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { let s = 0, n = 0; const b = y * w;
    for (let x = 0; x <= r && x < w; x++) { s += a[b + x]; n++; }
    for (let x = 0; x < w; x++) { t[b + x] = s / n; const xa = x + r + 1, xr = x - r; if (xa < w) { s += a[b + xa]; n++; } if (xr >= 0) { s -= a[b + xr]; n--; } } }
  for (let x = 0; x < w; x++) { let s = 0, n = 0;
    for (let y = 0; y <= r && y < h; y++) { s += t[y * w + x]; n++; }
    for (let y = 0; y < h; y++) { o[y * w + x] = s / n; const ya = y + r + 1, yr = y - r; if (ya < h) { s += t[ya * w + x]; n++; } if (yr >= 0) { s -= t[yr * w + x]; n--; } } }
  return o;
}
// edge-aware refinement: the soft model mask is snapped to the real edges of the photo (hair line, pagdi edge, jaw)
function guidedAlpha(p, I, w, h, r, eps) {
  const mI = boxMean(I, w, h, r), mp = boxMean(p, w, h, r), n = w * h;
  const II = new Float32Array(n), Ip = new Float32Array(n);
  for (let i = 0; i < n; i++) { II[i] = I[i] * I[i]; Ip[i] = I[i] * p[i]; }
  const mII = boxMean(II, w, h, r), mIp = boxMean(Ip, w, h, r), a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) { const v = mII[i] - mI[i] * mI[i], c = mIp[i] - mI[i] * mp[i]; a[i] = c / (v + eps); b[i] = mp[i] - a[i] * mI[i]; }
  const ma = boxMean(a, w, h, r), mb = boxMean(b, w, h, r), q = new Float32Array(n);
  for (let i = 0; i < n; i++) q[i] = ma[i] * I[i] + mb[i];
  return q;
}
function floatToCanvas(a, n) {
  const c = document.createElement('canvas'); c.width = c.height = n; const x = c.getContext('2d'), id = x.createImageData(n, n);
  for (let i = 0; i < n * n; i++) { const v = Math.round(255 * a[i]); id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = v; id.data[i * 4 + 3] = 255; }
  x.putImageData(id, 0, 0); return c;
}
function cutHead(src, parts, f, boxOnly) {
  const { P, n, x0, y0, side } = parts, k = n / side;                 // photo px -> mask px
  const fx = (f.cx - x0) * k, fy = (f.cy - y0) * k, fw = f.w * k, fh = f.h * k;
  const ye = fy - 0.1 * fh, yc = fy + 0.25 * fh, chin = fy + 0.5 * fh, ecy = fy - 0.6 * fh;
  const C = new Uint8Array(n * n);                                     // 1 face / hair, 2 head cover, 3 own neck
  const cls = new Uint8Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x; let c = 0, m = P[0][i];
    for (let j = 1; j < 6; j++) if (P[j][i] > m) { m = P[j][i]; c = j; }
    cls[i] = c; if (!c) continue;
    const dx = (x - fx) / fw, ad = Math.abs(dx), ey = (y - ecy) / (1.95 * fh);
    if (y < yc) {
      // above the jaw line: wide oval over the eyes (whole pagdi / dupatta top), narrower from eyes to jaw
      const rx = y < ye ? 1.7 : 1.28;
      if ((dx / rx) * (dx / rx) + ey * ey > 1) continue;
      C[i] = (c === 4 || c === 5) ? 2 : (c === 2 ? (ad < 0.85 ? 1 : 0) : 1);
    } else {
      const t = (y - chin) / fh;                                       // below the jaw line: jaw, beard and a short piece of neck only
      if (c === 3) C[i] = ad < 0.85 && t < 0.85 ? 1 : 0;
      else if (c === 1) C[i] = ad < 0.62 && t < 0.85 ? 1 : (ad < 1.28 && y < yc + 0.3 * fh ? 1 : 0);
      else if (c === 2) C[i] = ad < 0.44 && t < 0.42 ? 3 : 0;
      else if ((c === 4 || c === 5) && ad > 0.5 && ad < 1.3 && t < 0.55) C[i] = 2;   // dupatta falling beside the neck
    }
  }
  // a head cover must hang from the top of the head: cloth that only touches from below is a collar or shoulder -> dropped
  const flood = (seedOK, passOK) => {
    const seen = new Uint8Array(n * n), st = [];
    for (let i = 0; i < n * n; i++) if (seedOK(i)) { seen[i] = 1; st.push(i); }
    while (st.length) { const i = st.pop(), x = i % n;
      if (x > 0 && !seen[i - 1] && passOK(i - 1)) { seen[i - 1] = 1; st.push(i - 1); }
      if (x < n - 1 && !seen[i + 1] && passOK(i + 1)) { seen[i + 1] = 1; st.push(i + 1); }
      if (i >= n && !seen[i - n] && passOK(i - n)) { seen[i - n] = 1; st.push(i - n); }
      if (i < n * (n - 1) && !seen[i + n] && passOK(i + n)) { seen[i + n] = 1; st.push(i + n); } }
    return seen;
  };
  const brow = fy - 0.45 * fh;
  const cov = flood(i => C[i] === 2 && ((i / n) | 0) < brow, i => C[i] === 2);
  for (let i = 0; i < n * n; i++) if (C[i] === 2 && !cov[i]) C[i] = 0;
  // keep only what is joined to the face
  const fi = Math.round(fy) * n + Math.round(fx);
  const blob = flood(i => C[i] && Math.abs((i % n) - fx) < 4 && Math.abs(((i / n) | 0) - fy) < 4, i => C[i] > 0);
  if (boxOnly) {                                                       // where the head is, in photo px (for the close second look)
    let a = n, b = n, c = -1, d2 = -1;
    for (let i = 0; i < n * n; i++) if (C[i] && blob[i]) { const x = i % n, y = (i / n) | 0; if (x < a) a = x; if (x > c) c = x; if (y < b) b = y; if (y > d2) d2 = y; }
    return c < 0 ? null : { cx: x0 + (a + c) / 2 / k, cy: y0 + (b + d2) / 2 / k, w: (c - a + 1) / k, h: (d2 - b + 1) / k };
  }
  const A = new Float32Array(n * n), S = new Float32Array(n * n), NK = new Float32Array(n * n), HR = new Float32Array(n * n);
  // small bites in the hair / pagdi outline (grey hair against a pale wall) are closed, above the eye line only
  const kept = new Float32Array(n * n); for (let i = 0; i < n * n; i++) kept[i] = C[i] && blob[i] ? 1 : 0;
  const cr = Math.max(2, Math.round(0.035 * fw)), dil = boxMean(kept, n, n, cr);
  for (let i = 0; i < n * n; i++) dil[i] = dil[i] > 1e-6 ? 1 : 0;
  const clo = boxMean(dil, n, n, cr), yTop = Math.round(ye);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x;
    if ((!C[i] || !blob[i]) && y < yTop && clo[i] > 0.999) { A[i] = 0.9; continue; }   // closed bite
    if (!C[i] || !blob[i]) continue;
    let a = sm01((1 - P[0][i] - 0.2) / 0.5);
    const t = (y - chin) / fh, ad = Math.abs(x - fx) / fw;
    if (C[i] === 3) NK[i] = 1;
    if (C[i] === 3) a *= (1 - sm01((t - 0.02) / 0.36)) * (1 - sm01((ad - 0.26) / 0.18));   // a short piece of own neck, fading down and sideways into the poster hero's neck
    else if (C[i] === 2 && y >= yc) a *= 1 - sm01((t - 0.05) / 0.5);   // dupatta sides fade out below the jaw
    else if (y >= yc) { a *= 1 - sm01((t - 0.5) / 0.35); if (cls[i] === 1 && ad >= 0.62) a *= 1 - sm01((y - yc) / (0.3 * fh)); }
    A[i] = a; S[i] = Math.min(1, P[2][i] + P[3][i]); HR[i] = P[1][i];
  }
  // crop of the photo around the head
  const W = src.width, H = src.height;
  const L = Math.max(0, Math.floor(f.cx - 1.9 * f.w)), R = Math.min(W, Math.ceil(f.cx + 1.9 * f.w));
  const T = Math.max(0, Math.floor(f.cy - f.h / 2 - 2.1 * f.h)), B = Math.min(H, Math.ceil(f.cy + f.h / 2 + 0.9 * f.h));
  const q = Math.min(1, 820 / (R - L)), w = Math.round((R - L) * q), h = Math.round((B - T) * q);
  const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d', { willReadFrequently: true });
  x.imageSmoothingQuality = 'high'; x.drawImage(src, L, T, R - L, B - T, 0, 0, w, h);
  const id = x.getImageData(0, 0, w, h), d = id.data;
  const up = (arr) => {                                                 // mask (n x n) -> crop size, smooth
    const m = document.createElement('canvas'); m.width = w; m.height = h; const mx = m.getContext('2d', { willReadFrequently: true });
    mx.imageSmoothingQuality = 'high'; mx.drawImage(floatToCanvas(arr, n), (x0 - L) * q, (y0 - T) * q, side * q, side * q);
    const md = mx.getImageData(0, 0, w, h).data, o = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) o[i] = md[i * 4] / 255; return o;
  };
  const a0 = up(A), skin = up(S), neck = up(NK), hair = up(HR), I = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) I[i] = (0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]) / 255;
  const fwc = f.w * q, gr = Math.max(3, Math.round(0.035 * fwc));
  const g = guidedAlpha(a0, I, w, h, gr, 0.0015);
  const al = new Float32Array(w * h), o0 = new Uint8ClampedArray(d);
  for (let i = 0; i < w * h; i++) {
    // the edge follows the real photo edge inside the model's soft band; where the model is sure, it is trusted
    const m = a0[i]; let a;
    if (m < 0.03) a = 0; else if (m > 0.97) a = 1;
    else a = Math.min(Math.min(1, m * 2.5), Math.max(sm01((g[i] - 0.4) / 0.3), sm01((m - 0.42) / 0.3)));
    al[i] = a;
  }
  { // short / grey hair against a wall of similar colour: the model can count wall as hair (a flat grey 'cap').
    // Hair pixels that are the wall's colour are dropped, with a soft fade, so only real hair stays.
    const bg = [], fy0 = (f.cy - T) * q;
    for (let y = 0; y < Math.min(h, fy0); y += 2) for (let xx = 0; xx < w; xx += 2) { const i = y * w + xx; if (a0[i] < 0.02) bg.push(i); }
    if (bg.length > 200) {
      const med = c => { const v = bg.map(i => o0[i * 4 + c]).sort((p, q2) => p - q2); return v[v.length >> 1]; };
      const B = [med(0), med(1), med(2)];
      for (let i = 0; i < w * h; i++) {
        if (al[i] < 0.02 || hair[i] < 0.5 || skin[i] > 0.3) continue;
        const dd = Math.hypot(o0[i * 4] - B[0], o0[i * 4 + 1] - B[1], o0[i * 4 + 2] - B[2]);
        al[i] *= sm01((dd - 22) / 30);
      }
    }
  }
  { // pull the edge in by one pixel so no backdrop colour rides on the hair / pagdi edge
    const e = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let xx = 0; xx < w; xx++) { let m = 1;
      for (let yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++) for (let x2 = Math.max(0, xx - 1); x2 <= Math.min(w - 1, xx + 1); x2++) { const v = al[yy * w + x2]; if (v < m) m = v; }
      e[y * w + xx] = m; }
    for (let i = 0; i < w * h; i++) e[i] = 0.5 * (al[i] + e[i]);
    const sb = boxMean(e, w, h, 1);                                     // one-pixel smoothing: no stair-steps on the hair line
    for (let i = 0; i < w * h; i++) { al[i] = sm01((sb[i] - 0.12) / 0.76); if (al[i] < 0.02) skin[i] = 0; }
  }
  // backdrop colour must not cling to the edge: soft-edge pixels take the colour of the solid head pixels next to them
  const rr = Math.max(2, Math.round(0.016 * fwc));
  for (let y = 0; y < h; y++) for (let xx = 0; xx < w; xx++) {
    const i = y * w + xx, a = al[i]; d[i * 4 + 3] = Math.round(255 * a);
    if (a < 0.02 || a > 0.97) continue;
    let r = 0, g2 = 0, b = 0, m = 0;
    for (let yy = Math.max(0, y - rr); yy <= Math.min(h - 1, y + rr); yy++) for (let x2 = Math.max(0, xx - rr); x2 <= Math.min(w - 1, xx + rr); x2++) {
      const j = yy * w + x2; if (al[j] > 0.985) { r += o0[j * 4]; g2 += o0[j * 4 + 1]; b += o0[j * 4 + 2]; m++; }
    }
    if (m) { const t = 1 - a; d[i * 4] += (r / m - d[i * 4]) * t; d[i * 4 + 1] += (g2 / m - d[i * 4 + 1]) * t; d[i * 4 + 2] += (b / m - d[i * 4 + 2]) * t; }
  }
  x.putImageData(id, 0, 0);
  const bm = faceBreadth(cls, n, fx, fy, fw, fh) / k;                   // true face breadth in photo px
  const nw = neckWidth(cls, n, fx, fy, fw, fh) / k;                     // the person's own neck width in photo px (0 if hidden)
  return { canvas: c, skin, neck, hair, ax: (f.cx - L) * q, ay: (f.cy + f.h / 2 - T) * q, fw: f.w * q, bm: bm * q, nw: nw * q, face: { x: (f.cx - L) * q, y: (f.cy - T) * q, w: f.w * q, h: f.h * q } };
}
// width of the face-skin area between the eye line and the nose (cheekbone breadth), in mask px
function faceBreadth(cls, n, fx, fy, fw, fh) {
  const ws = [];
  for (let y = Math.round(fy - 0.12 * fh); y <= Math.round(fy + 0.12 * fh); y++) {
    if (y < 0 || y >= n) continue; let a = Math.round(fx), b = a;
    if (cls[y * n + a] !== 3) continue;
    while (a > 0 && cls[y * n + a - 1] === 3) a--; while (b < n - 1 && cls[y * n + b + 1] === 3) b++;
    ws.push(b - a + 1);
  }
  ws.sort((p, q) => p - q); return ws.length ? ws[ws.length >> 1] : fw;
}
// width of the bare neck a little below the jaw (median of a few rows); 0 when a beard or dupatta hides it
function neckWidth(cls, n, fx, fy, fw, fh) {
  const ws = [];
  for (let y = Math.round(fy + 0.72 * fh); y <= Math.round(fy + 0.9 * fh); y++) {
    if (y < 0 || y >= n) continue; let a = Math.round(fx), b = a;
    const ok = c => c === 2 || c === 3;
    if (!ok(cls[y * n + a])) continue;
    while (a > 0 && ok(cls[y * n + a - 1])) a--; while (b < n - 1 && ok(cls[y * n + b + 1])) b++;
    if (b - a + 1 < 1.2 * fw) ws.push(b - a + 1);
  }
  ws.sort((p, q) => p - q); return ws.length >= 3 ? ws[ws.length >> 1] : 0;
}
function topOpaqueRow(c) {
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) if (d[(y * c.width + x) * 4 + 3] > 40) return y;
  return c.height;
}
// ---------- one photo -> every template ----------
// Find the face and cut the real head ONCE; it is then only moved / scaled / slightly levelled onto each template.
async function prepareHead(photo) {
  const src = toCanvas(photo, 2000);
  const f = pickFace(await detect(src), src.width, src.height);
  if (!f) throw new Error('noface');
  let parts = headParts(src, f);
  // second, closer look: the model sees only the head, so hair and pagdi edges come out about twice as fine
  const bb = cutHead(src, parts, f, true);
  if (bb) { const s2 = 1.22 * Math.max(bb.w, bb.h); if (s2 < 0.85 * parts.side) parts = headParts(src, f, { side: s2, x0: bb.cx - s2 / 2, y0: bb.cy - s2 / 2 }); }
  const head = cutHead(src, parts, f);
  head.facePx = Math.round(f.w); head.photo = (photo.width || 0) + '×' + (photo.height || 0);
  head.top = topOpaqueRow(head.canvas); head.ang = f.ang; head.ref = Math.max(head.fw, 0.93 * head.bm);   // face breadth used for sizing (wide faces are not blown up)
  return head;
}
// ----- making the face sit naturally in the poster light -----
const isSkin = (r, g, b) => { const cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 128, cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 128; return cr > 135 && cr < 178 && cb > 80 && cb < 132 && r > 60; };
function meanSkin(ctx, x, y, w, h, minN = 40) {
  x = Math.max(0, Math.round(x)); y = Math.max(0, Math.round(y)); w = Math.max(1, Math.round(w)); h = Math.max(1, Math.round(h));
  const d = ctx.getImageData(x, y, w, h).data; let r = 0, g = 0, b = 0, n = 0;
  for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 200 && isSkin(d[i], d[i + 1], d[i + 2])) { r += d[i]; g += d[i + 1]; b += d[i + 2]; n++; }
  return n > minN ? [r / n, g / n, b / n] : null;
}
function meanNeck(ctx, x, y, w, h) {
  x = Math.max(0, Math.round(x)); y = Math.max(0, Math.round(y)); w = Math.max(1, Math.round(w)); h = Math.max(1, Math.round(h));
  const d = ctx.getImageData(x, y, w, h).data; let r = 0, g = 0, b = 0, n = 0;
  for (let i = 0; i < d.length; i += 4) { const R = d[i], G = d[i + 1], B = d[i + 2];
    if (R > 90 && R >= G && G >= B && R - B > 25 && G > 0.42 * R) { r += R; g += G; b += B; n++; } }
  return n > 0.4 * (d.length / 4) ? [r / n, g / n, b / n] : null;
}
// the poster hero's own skin tone, from the neck just under the grey oval (scene light already on it)
function templateSkin(tpl) {
  if (tpl._skin !== undefined) return tpl._skin;
  const c = document.createElement('canvas'); c.width = OUT_W; c.height = OUT_H; const x = c.getContext('2d', { willReadFrequently: true });
  x.drawImage(tpl._img, 0, 0, OUT_W, OUT_H);
  const fw = tpl.faceW;
  // narrow column on the hero's own neck, just under the chin line (never the collar or kurta)
  const ok = c2 => c2 && c2[1] > 0.35 * c2[0] ? c2 : null;   // real skin only, never a red kurta
  tpl._skin = ok(meanSkin(x, tpl.headX - 0.2 * fw, tpl.chinY + 0.06 * fw, 0.4 * fw, 0.26 * fw, 25))
           || ok(meanNeck(x, tpl.headX - 0.18 * fw, tpl.chinY + 0.04 * fw, 0.36 * fw, 0.18 * fw))
           || ok(meanSkin(x, tpl.headX - 0.3 * fw, tpl.chinY, 0.6 * fw, 0.5 * fw, 25))
           || ok(meanSkin(x, tpl.headX - 1.6 * fw, tpl.chinY, 3.2 * fw, 2.2 * fw))
           || [205, 150, 115];                                                  // neutral warm skin if the poster shows none   // fallback: arms / chest skin
  return tpl._skin;
}
// Match ONLY real skin (face + neck, as labelled by the model) to the poster hero's skin. One even gain over all skin,
// so there is no band on the face. Hair, pagdi and dupatta pixels are never touched.
function gradedHead(tpl, head, noNeck) {
  const tgt = templateSkin(tpl); if (!tgt) return noNeck ? headNoNeck(head) : head.canvas;
  const w = head.canvas.width, h = head.canvas.height, F = head.face, sk = head.skin;
  if (!head._px) head._px = head.canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h);
  const s0 = head._px.data;
  if (head._src === undefined) {
    let r = 0, g = 0, b = 0, m = 0;
    for (let y = Math.max(0, Math.round(F.y - 0.35 * F.h)); y < Math.min(h, F.y + 0.25 * F.h); y++)
      for (let x = Math.max(0, Math.round(F.x - 0.42 * F.w)); x < Math.min(w, F.x + 0.42 * F.w); x++) {
        const i = y * w + x; if (sk[i] < 0.8 || s0[i * 4 + 3] < 250 || !isSkin(s0[i * 4], s0[i * 4 + 1], s0[i * 4 + 2])) continue;
        r += s0[i * 4]; g += s0[i * 4 + 1]; b += s0[i * 4 + 2]; m++;
      }
    head._src = m > 60 ? [r / m, g / m, b / m] : null;
  }
  const srcM = head._src; if (!srcM) return noNeck ? headNoNeck(head) : head.canvas;
  const S = 0.8, gain = [0, 1, 2].map(i => 1 + (Math.max(0.12, Math.min(1.7, tgt[i] / srcM[i])) - 1) * S);
  const out = document.createElement('canvas'); out.width = w; out.height = h; const ox = out.getContext('2d');
  const id = new ImageData(new Uint8ClampedArray(s0), w, h), d = id.data;
  for (let i = 0; i < w * h; i++) {
    if (sk[i] < 0.02 || !d[i * 4 + 3]) continue;
    // full strength on skin-coloured pixels; white / grey beard, teeth and eye whites only take a little of the warm light
    const r0 = d[i * 4], b0 = d[i * 4 + 2], wt = sk[i] * (0.3 + 0.7 * sm01(((r0 - b0) / Math.max(40, r0) - 0.06) / 0.2));
    d[i * 4] = d[i * 4] * (1 + (gain[0] - 1) * wt); d[i * 4 + 1] = d[i * 4 + 1] * (1 + (gain[1] - 1) * wt); d[i * 4 + 2] = d[i * 4 + 2] * (1 + (gain[2] - 1) * wt);
  }
  const hr = head.hair;                                                // hair picks up half of the poster's warm light
  if (hr) for (let i = 0; i < w * h; i++) { const wt = 0.5 * hr[i] * (1 - sk[i]); if (wt < 0.03 || !d[i * 4 + 3]) continue;
    for (let c = 0; c < 3; c++) d[i * 4 + c] = d[i * 4 + c] * (1 + (Math.sqrt(gain[c]) - 1) * wt * 2); }
  if (noNeck) { const nk = head.neck; for (let i = 0; i < w * h; i++) if (nk[i] > 0.01) d[i * 4 + 3] *= 1 - nk[i]; }
  ox.putImageData(id, 0, 0);
  return out;
}
// the head without the person's own neck: used when a gamcha covers the neck
function headNoNeck(head) {
  if (head._nn) return head._nn;
  const w = head.canvas.width, h = head.canvas.height, c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d');
  x.drawImage(head.canvas, 0, 0); const id = x.getImageData(0, 0, w, h), nk = head.neck;
  for (let i = 0; i < w * h; i++) if (nk[i] > 0.01) id.data[i * 4 + 3] *= 1 - nk[i];
  x.putImageData(id, 0, 0); return head._nn = c;
}
// Burgundy gamcha round the hero's neck: hides the join between the real face and the painted body.
// It is a ready-made picture (never redrawn), only moved and scaled to each poster's neck.
// Gamcha in two layers: the part that goes round the BACK of the neck is drawn before the head (the head covers its
// middle, only the sides show), the FRONT part after the head. Its size follows the farmer's own neck as placed on the
// poster, so a slim neck gets a slim gamcha. The cloth pictures are never redrawn, only moved and scaled.
function gamchaWidth(tpl, head) {
  const s = tpl.faceW / head.ref, face = head.bm * s;                   // face breadth on the poster
  const neck = head.nw ? head.nw * s : 0.78 * face;                    // hidden neck (beard): a normal neck for that face
  return Math.max(0.82 * face, Math.min(1.0 * face, 1.22 * neck));     // cloth bunched round the neck, never wider than the jaw line
}
function drawGamchaBack(o, tpl, head) {
  if (!GAMCHA.back) return;
  const m = GAMCHA.meta, w = gamchaWidth(tpl, head), bw = 1.08 * w, sc = bw / m.backW, h = 0.8 * m.backH * sc;
  // the loop behind the neck shows just above the front fold, at the two sides of the neck
  o.drawImage(GAMCHA.back, tpl.headX - bw / 2, tpl.chinY - 0.1 * w - 0.28 * h, bw, h);
}
function drawGamcha(o, tpl, head) {
  const m = GAMCHA.meta, w = gamchaWidth(tpl, head), s = w / m.bandW;
  const y = tpl.chinY - 0.1 * w;                                        // top of the front fold sits just over the jaw line
  o.save(); o.filter = 'brightness(1.06)'; o.shadowColor = 'rgba(35,10,4,0.45)'; o.shadowBlur = Math.max(4, 0.06 * w); o.shadowOffsetY = Math.max(2, 0.03 * w);
  o.drawImage(GAMCHA.img, tpl.headX - m.bandCx * s, y - m.bandTop * s, GAMCHA.img.width * s, GAMCHA.img.height * s); o.restore();
}
function placeHead(tpl, head) {
  const out = document.createElement('canvas'); out.width = OUT_W; out.height = OUT_H; const o = out.getContext('2d');
  o.imageSmoothingQuality = 'high';
  o.drawImage(tpl._img, 0, 0, OUT_W, OUT_H);
  const s = tpl.faceW / head.ref;
  const gam = !!(tpl.gamcha && GAMCHA);
  // soft contact shadow under the chin, painted on the poster hero's neck / gamcha (not on the person)
  o.save(); o.filter = 'blur(' + Math.max(4, Math.round(0.08 * tpl.faceW)) + 'px)'; o.fillStyle = 'rgba(45,18,6,0.5)';
  o.beginPath(); o.ellipse(tpl.headX, tpl.chinY + 0.1 * tpl.faceW, 0.4 * tpl.faceW, 0.17 * tpl.faceW, 0, 0, Math.PI * 2); o.fill(); o.restore();
  if (gam) drawGamchaBack(o, tpl, head);
  const hc = gradedHead(tpl, head, false);
  o.save(); o.translate(tpl.headX, tpl.chinY); o.rotate(-head.ang);
  o.drawImage(hc, -head.ax * s, -head.ay * s, head.canvas.width * s, head.canvas.height * s); o.restore();
  // the gamcha goes on LAST, as its own layer over the joined head and body, so it covers the whole neck join
  if (gam) drawGamcha(o, tpl, head);
  if (tpl._front) o.drawImage(tpl._front, 0, 0, OUT_W, OUT_H);
  return out;
}
function fitText(o, text, font, size, maxW) {
  do { o.font = font.replace(/#/g, size); if (o.measureText(text).width <= maxW) break; size -= 2; } while (size > 16);
  return size;
}
function rrect(o, x, y, w, h, r) { o.beginPath(); o.moveTo(x + r, y); o.arcTo(x + w, y, x + w, y + h, r); o.arcTo(x + w, y + h, x, y + h, r); o.arcTo(x, y + h, x, y, r); o.arcTo(x, y, x + w, y, r); o.closePath(); }

// Slogan emblem inside the picture (on the template's blank mustard panel)
function drawEmblem(o, tpl, name) {
  const P = tpl.panel || { x: 150, y: 1330, w: 900, h: 150 };
  const pad = 8, x = P.x - pad, y = P.y - pad, w = P.w + 2 * pad, h = P.h + 2 * pad, r = Math.min(26, h / 4);
  o.save();
  o.shadowColor = 'rgba(40,6,16,0.45)'; o.shadowBlur = 22; o.shadowOffsetY = 8;
  rrect(o, x, y, w, h, r); o.fillStyle = BURG; o.fill(); o.restore();
  o.lineWidth = 5; o.strokeStyle = MUST; rrect(o, x + 9, y + 9, w - 18, h - 18, Math.max(6, r - 8)); o.stroke();
  const main = tpl.pa || (tpl.en || '').toUpperCase();
  const mainFont = tpl.pa ? '#px AnekG' : '800 #px AnekL';
  const sub = name || (tpl.pa ? (tpl.en || '').toUpperCase() : '');
  const subFont = name ? '800 #px AnekL, AnekG' : '800 #px AnekL';
  const maxW = w - 70;
  o.textAlign = 'center'; o.textBaseline = 'middle';
  const ms = fitText(o, main, mainFont, Math.round((sub ? 0.5 : 0.62) * h), maxW);
  const ss = sub ? fitText(o, sub, subFont, Math.round(0.22 * h), maxW) : 0;
  const total = ms * 1.02 + (sub ? ss * 1.15 : 0), top = y + (h - total) / 2;
  o.font = mainFont.replace(/#/g, ms); o.fillStyle = MUST; o.fillText(main, x + w / 2, top + ms * 0.55);
  if (sub) { o.font = subFont.replace(/#/g, ss); o.fillStyle = CREAM; o.fillText(sub, x + w / 2, top + ms * 1.02 + ss * 0.6); }
}
// farmer's name on a small burgundy ribbon just above the logo band (only when a name is typed)
function drawNameRibbon(o, name) {
  if (!name) return;
  const f = '800 #px AnekL, AnekG', sz = fitText(o, name, f, 44, OUT_W - 260);
  o.font = f.replace(/#/g, sz); const tw = o.measureText(name).width, w = tw + 90, h = sz + 34;
  const x = (OUT_W - w) / 2, y = OUT_H - BAND_H - h + 4;
  rrect(o, x, y, w, h, h / 2); o.fillStyle = BURG; o.fill(); o.lineWidth = 4; o.strokeStyle = MUST; o.stroke();
  o.fillStyle = CREAM; o.textAlign = 'center'; o.textBaseline = 'middle'; o.fillText(name, OUT_W / 2, y + h / 2 + 2);
}
function drawBand(o) {
  const by = OUT_H - BAND_H;
  o.fillStyle = BURG; o.fillRect(0, by, OUT_W, BAND_H);
  o.fillStyle = MUST; o.fillRect(0, by, OUT_W, 8);
  if (logoImg) { const lh2 = 118, lw2 = lh2 * logoImg.width / logoImg.height; o.drawImage(logoImg, 56, by + 8 + (BAND_H - 8 - lh2) / 2, lw2, lh2); }
  o.textAlign = 'right'; o.textBaseline = 'alphabetic'; o.fillStyle = CREAM; o.font = '600 30px AnekL';
  o.fillText('TOLL-FREE HELPLINE', OUT_W - 60, by + 92);
  o.fillStyle = MUST; o.font = '800 64px AnekL'; o.fillText(HELPLINE, OUT_W - 56, by + 160);
}
function finish(base, tpl, name) {
  const out = document.createElement('canvas'); out.width = OUT_W; out.height = OUT_H; const o = out.getContext('2d');
  o.drawImage(base, 0, 0);
  if (tpl.baked) drawNameRibbon(o, name); else drawEmblem(o, tpl, name);   // baked = title emblem is part of the artwork
  drawBand(o);
  return out;
}
async function compose(tpl, photo, name = '') { const h = await prepareHead(photo); return finish(placeHead(tpl, h), tpl, name); }

// ---------- UI ----------
let HEAD = null, RESULTS = [], viewIdx = -1;
async function buildTemplates() {
  TEMPLATES = await (await fetch('templates/templates.json')).json();
  for (const t of TEMPLATES) { t._img = await loadImg(t.img); if (t.front) t._front = await loadImg(t.front); }
  try { const meta = await (await fetch('templates/gamcha.json')).json(); GAMCHA = { meta, img: await loadImg(meta.img), back: meta.back ? await loadImg(meta.back) : null }; } catch (e) { GAMCHA = null; }
}
async function startCamera() {
  show('cam');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 2560 }, height: { ideal: 1920 } }, audio: false });
    const v = $('#video'); v.srcObject = stream; v.classList.toggle('mirror', facing === 'user'); await v.play();
  } catch (e) { $('#camhint').textContent = 'Camera not available — use Gallery'; }
}
function stopCamera() { if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; }
const toBlob = c => new Promise(ok => c.toBlob(ok, 'image/jpeg', 0.92));
// make every template, showing each one as soon as it is ready
let RUN = 0, BUSY = false;
function lockButtons(on) { for (const id of ['#addname', '#sendall', '#saveall', '#again', '#newp']) $(id).disabled = on; document.querySelectorAll('.gsel .g').forEach(b => b.disabled = on); }
// Man / Woman: a person only ever gets posters with a body of their own gender
let GENDER = (() => { try { return localStorage.getItem('mm_gender') || 'm'; } catch (e) { return 'm'; } })();
const myTemplates = () => TEMPLATES.filter(t => (t.gender || 'm') === GENDER);
function paintGender() { document.querySelectorAll('.gsel .g').forEach(b => b.classList.toggle('on', b.dataset.g === GENDER)); if (TEMPLATES.length) $('#tcount').textContent = myTemplates().length; }
document.querySelectorAll('.gsel .g').forEach(b => b.onclick = () => {
  if (b.dataset.g === GENDER) return;
  GENDER = b.dataset.g; try { localStorage.setItem('mm_gender', GENDER); } catch (e) {} paintGender();
  if (SCREEN === 'done' && HEAD) renderAll($('#name').value.trim());   // remake the pictures for the chosen gender
});
paintGender();
async function renderAll(name) {
  const run = ++RUN; lockButtons(true);
  RESULTS.forEach(r => URL.revokeObjectURL(r.url)); RESULTS = [];
  const g = $('#results'); g.innerHTML = '';
  const list = myTemplates();
  for (let i = 0; i < list.length; i++) {
    $('#progress').textContent = `Making ${i + 1} of ${list.length}…`; $('#pbar').style.width = (100 * i / list.length) + '%';
    const t = list[i], blob = await toBlob(finish(placeHead(t, HEAD), t, name));
    if (run !== RUN) return;   // a newer run (name added / new person) took over
    const r = { blob, url: URL.createObjectURL(blob), id: t.id }; RESULTS.push(r);
    const b = document.createElement('button'); b.className = 'res'; b.innerHTML = `<img src="${r.url}" alt="">`;
    b.onclick = () => openView(i); g.appendChild(b);
    if (i === 0) show('done');
    await new Promise(ok => setTimeout(ok, 0));   // let the screen update between pictures
  }
  $('#pbar').style.width = '0'; $('#progress').textContent = `${RESULTS.length} hero posters ready`; $('#caminfo').textContent = HEAD ? `photo ${HEAD.photo} · face ${HEAD.facePx}px` : ''; lockButtons(false); SENT = 0; updateSend();
}
async function process(img) {
  if (BUSY) return; BUSY = true;
  stopCamera(); show('busy'); $('#busytext').textContent = 'Finding the face…';
  try {
    HEAD = await prepareHead(img); $('#name').value = '';
    await renderAll('');
    if (HEAD.facePx < 120) alertBox('Tip: come closer to the camera for a sharper face.');
    const n = +(localStorage.getItem('mm_count') || 0) + 1; try { localStorage.setItem('mm_count', n); } catch (e) {}
    $('#count').textContent = n;
  } catch (e) {
    alertBox(e.message === 'noface' ? 'Face not found. Face the camera, keep the face inside the outline, and try again.' : 'Something went wrong. Try again.');
    lockButtons(false); startCamera();
  } finally { BUSY = false; }
}
function alertBox(msg) { const a = $('#msg'); a.textContent = msg; a.classList.add('on'); setTimeout(() => a.classList.remove('on'), 4000); }
const fileOf = (r, k) => new File([r.blob], `MUSTMEAL_${r.id}_${Date.now()}_${k}.jpg`, { type: 'image/jpeg' });
async function shareFiles(files) {
  if (navigator.canShare && navigator.canShare({ files })) { try { await navigator.share({ files, title: 'MUSTMEAL' }); } catch (e) {} return true; }
  return false;
}
function download(r, k) { const a = document.createElement('a'); a.href = r.url; a.download = fileOf(r, k).name; a.click(); }
function openView(i) { viewIdx = i; $('#big').src = RESULTS[i].url; $('#vcount').textContent = `${i + 1} / ${RESULTS.length}`; show('view'); }
// swipe left / right on the big picture
(() => { let x0 = null; const el = $('#big');
  el.addEventListener('touchstart', e => { x0 = e.touches[0].clientX; }, { passive: true });
  el.addEventListener('touchend', e => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; x0 = null;
    if (Math.abs(dx) > 50) (dx < 0 ? $('#vnext') : $('#vprev')).click(); }, { passive: true }); })();

// Full-resolution still from the camera sensor when the phone allows it (much sharper than a video frame);
// otherwise the live video frame. The saved photo is NOT mirrored (only the live preview is).
async function grabPhoto() {
  const v = $('#video'), track = stream && stream.getVideoTracks()[0];
  if (track && window.ImageCapture) {
    try {
      const blob = await Promise.race([new ImageCapture(track).takePhoto(), new Promise((_, no) => setTimeout(() => no(new Error('slow')), 3500))]);
      const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
      if (bmp.width >= v.videoWidth) return bmp;
    } catch (e) {}
  }
  const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0); return c;
}
let SHOOTING = false;
$('#shoot').onclick = async () => {
  const v = $('#video'); if (!v.videoWidth || SHOOTING || BUSY) return;
  SHOOTING = true; try { process(await grabPhoto()); } finally { SHOOTING = false; }
};
$('#start').onclick = () => startCamera();
$('#flip').onclick = () => { stopCamera(); facing = facing === 'user' ? 'environment' : 'user'; try { localStorage.setItem('mm_facing', facing); } catch (e) {} startCamera(); };
const onGallery = async e => { const f = e.target.files[0]; if (!f) return; const img = await loadImg(URL.createObjectURL(f)); e.target.value = ''; process(img); };
$('#gallery').onchange = onGallery; $('#gallery2').onchange = onGallery;
$('#back').onclick = () => { stopCamera(); show('home'); };
$('#addname').onclick = () => { $('#name').blur(); renderAll($('#name').value.trim()); };
$('#name').onkeydown = e => { if (e.key === 'Enter') $('#addname').onclick(); };
let SENT = 0, PART = 0;
function updateSend() {
  $('#sendtxt').textContent = PART && SENT < RESULTS.length ? `Send next ${RESULTS.length - SENT} (part 2)` : 'Send all (WhatsApp / Gmail)';
}
async function tryShare(files) {
  if (!(navigator.canShare && navigator.canShare({ files }))) return 'no';
  try { await navigator.share({ files, title: 'MUSTMEAL' }); return 'ok'; }
  catch (e) { return e.name === 'AbortError' ? 'cancel' : 'no'; }
}
$('#sendall').onclick = async () => {
  if (!RESULTS.length) return;
  const all = RESULTS.map(fileOf);
  if (PART && SENT < all.length) { const r = await tryShare(all.slice(SENT)); if (r === 'ok') { SENT = all.length; PART = 0; } updateSend(); return; }
  const r = await tryShare(all);
  if (r === 'ok' || r === 'cancel') return;
  const half = Math.ceil(all.length / 2), r2 = await tryShare(all.slice(0, half));
  if (r2 === 'ok') { SENT = half; PART = 1; updateSend(); alertBox('Sent the first ' + half + '. Tap the button again to send the rest.'); }
  else if (r2 === 'no') { saveAll(); alertBox('Sharing not available on this phone — pictures saved to the phone instead.'); }
};
// phones block many downloads at once, so save one after another
async function saveAll() { for (let i = 0; i < RESULTS.length; i++) { download(RESULTS[i], i); await new Promise(ok => setTimeout(ok, 350)); } }
$('#saveall').onclick = saveAll;
$('#again').onclick = () => { RUN++; startCamera(); };
$('#newp').onclick = () => { RUN++; lockButtons(false); RESULTS.forEach(r => URL.revokeObjectURL(r.url)); RESULTS = []; HEAD = null; show('home'); };
$('#vback').onclick = () => show('done');
$('#vshare').onclick = async () => { const r = RESULTS[viewIdx]; if ((await tryShare([fileOf(r, 0)])) === 'no') download(r, 0); };
$('#vsave').onclick = () => download(RESULTS[viewIdx], 0);
$('#vprev').onclick = () => openView((viewIdx + RESULTS.length - 1) % RESULTS.length);
$('#vnext').onclick = () => openView((viewIdx + 1) % RESULTS.length);

(async () => {
  show('busy'); $('#busytext').textContent = 'Loading…';
  try { logoImg = await loadImg('logo.svg'); } catch (e) {}
  await Promise.all([document.fonts.load('150px AnekG', 'ਦੁੱਧ'), document.fonts.load('800 50px AnekL'), document.fonts.load('600 30px AnekL')]).catch(() => {});
  try { await initModels(); await buildTemplates(); }
  catch (e) { $('#busytext').innerHTML = 'Could not load the app.<br>Connect to the internet once and reopen.'; $('.spin').style.display = 'none'; return; }
  $('#count').textContent = localStorage.getItem('mm_count') || 0;
  paintGender();
  show('home');
  keepAwake(); document.addEventListener('visibilitychange', () => { if (!document.hidden) keepAwake(); });
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('sw.js').catch(() => {});
    navigator.serviceWorker.ready.then(checkOffline); navigator.serviceWorker.addEventListener('controllerchange', checkOffline);
    setTimeout(checkOffline, 4000);
  }
})();
// the stall phone must not go to sleep between farmers
async function keepAwake() { try { if (navigator.wakeLock) await navigator.wakeLock.request('screen'); } catch (e) {} }
// shows "Ready offline" once every file of the app is saved on the phone
async function checkOffline() {
  try {
    const ks = await caches.keys(); if (!ks.length) return setTimeout(checkOffline, 4000);
    const c = await caches.open(ks[ks.length - 1]), n = (await c.keys()).length;
    const ok = n >= OFFLINE_FILES; $('#offline').textContent = ok ? '✓ Ready offline' : 'Saving for offline…';
    $('#offline').classList.toggle('ok', ok); if (!ok) setTimeout(checkOffline, 4000);
  } catch (e) {}
}
window.MM = { setGamcha: g => { GAMCHA = g; }, compose, prepareHead, placeHead, finish, initModels, loadImg, get templates() { return TEMPLATES; }, get results() { return RESULTS; } };
