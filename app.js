// MUSTMEAL photo booth — offline. Face detection + person cut-out run on the device (MediaPipe, Apache-2.0).
// The real head (face + pagdi/dupatta) is only moved and scaled, never recoloured or redrawn.
const $ = s => document.querySelector(s);
const OUT_W = 1200, OUT_H = 1800;            // 2:3 = 4x6 inch print at 300 dpi
const TOP_ZONE = 0.22 * OUT_H, BAND_H = Math.round(0.12 * OUT_H);
const OFFLINE_FILES = 58;
const BURG = '#6D162E', MUST = '#E2A81C', CREAM = '#FBF5E6', DEEP = '#450C1C', HELPLINE = '1800 103 3211';
let TEMPLATES = [], current = null, stream = null, facing = (localStorage.getItem('mm_facing') || 'user'), fd = null, fd2 = null, ss = null, logoImg = null, lastBlob = null;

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
  ss = new SelfieSegmentation({ locateFile: f => 'lib/selfie_segmentation/' + f });
  ss.setOptions({ modelSelection: 0 });
  await fd.initialize(); await fd2.initialize(); await ss.initialize();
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
// person mask, computed on a zoomed square around the head (sharp edges on pagdi / dupatta)
async function headMask(src, f) {
  // tight zoom on the head (pagdi top to beard) so the model sees it large: much sharper edges
  // wide enough for the tallest pagdi and the full dupatta width, so nothing is ever sliced off flat
  const W = src.width, H = src.height, side = 3.9 * Math.max(f.w, f.h);
  const x = f.cx - side / 2, y = f.cy - 0.68 * side;
  const v = squareView(src, x, y, side, 640);
  const p = once(ss); await ss.send({ image: v }); const sm = (await p).segmentationMask;
  const mk = document.createElement('canvas'); mk.width = W; mk.height = H;
  mk.getContext('2d').drawImage(sm, x, y, side, side);
  return mk;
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
function keepFaceBlob(mx, w, h, fx, fy) {
  const id = mx.getImageData(0, 0, w, h), d = id.data, seen = new Uint8Array(w * h);
  const st = []; const sx0 = Math.round(fx), sy0 = Math.round(fy);
  for (let dy = -6; dy <= 6; dy += 3) for (let dx = -6; dx <= 6; dx += 3) {
    const x = sx0 + dx, y = sy0 + dy; if (x >= 0 && y >= 0 && x < w && y < h && d[(y * w + x) * 4 + 3]) { seen[y * w + x] = 1; st.push(y * w + x); }
  }
  if (!st.length) return;                       // face not in mask: leave as is
  while (st.length) {
    const i = st.pop(), x = i % w, y = (i / w) | 0;
    if (x > 0 && !seen[i - 1] && d[(i - 1) * 4 + 3]) { seen[i - 1] = 1; st.push(i - 1); }
    if (x < w - 1 && !seen[i + 1] && d[(i + 1) * 4 + 3]) { seen[i + 1] = 1; st.push(i + 1); }
    if (y > 0 && !seen[i - w] && d[(i - w) * 4 + 3]) { seen[i - w] = 1; st.push(i - w); }
    if (y < h - 1 && !seen[i + w] && d[(i + w) * 4 + 3]) { seen[i + w] = 1; st.push(i + w); }
  }
  for (let i = 0; i < w * h; i++) if (!seen[i]) d[i * 4 + 3] = 0;
  mx.putImageData(id, 0, 0);
}
function erodeAlpha(mx, w, h, r) {
  const id = mx.getImageData(0, 0, w, h), d = id.data, a = new Uint8Array(w * h), t = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) a[i] = d[i * 4 + 3];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {      // horizontal min
    let m = 255; for (let k = -r; k <= r && m; k++) { const xx = x + k; if (xx >= 0 && xx < w) m = Math.min(m, a[y * w + xx]); }
    t[y * w + x] = m;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {      // vertical min
    let m = 255; for (let k = -r; k <= r && m; k++) { const yy = y + k; if (yy >= 0 && yy < h) m = Math.min(m, t[yy * w + x]); }
    d[(y * w + x) * 4 + 3] = m;
  }
  mx.putImageData(id, 0, 0);
}
// Backdrop colour = median of the photo's border around the head crop. Edge pixels of the cut-out that match it
// closely are removed, but only beside/below the face (from the eyebrows down) and never inside the face core,
// so the pagdi / dupatta on top is never trimmed.
function trimBackdrop(mx, src, L, T, w, h, f) {
  const sc = src.getContext('2d', { willReadFrequently: true });
  const px = sc.getImageData(Math.round(L), Math.round(T), w, h).data;
  const samp = [];
  for (let x = 0; x < w; x += 4) { samp.push(0 * w + x); samp.push((Math.min(h - 1, 2)) * w + x); }
  for (let y = 0; y < h * 0.6; y += 4) { samp.push(y * w); samp.push(y * w + w - 1); }
  const ch = k => samp.map(i => px[i * 4 + k]).sort((a, b) => a - b)[samp.length >> 1];
  const bg = [ch(0), ch(1), ch(2)];
  const id = mx.getImageData(0, 0, w, h), d = id.data;
  const fx = f.cx - L, fy = f.cy - T, yTop = fy - 0.25 * f.h, band = Math.max(4, Math.round(0.06 * f.w));
  // distance-to-edge test: a pixel is "edge" if any transparent pixel lies within `band` horizontally
  for (let y = Math.max(0, Math.round(yTop)); y < h; y++) {
    let lastT = -1e9;
    const row = y * w;
    const rowAlpha = i => d[(row + i) * 4 + 3];
    const nearEdge = new Uint8Array(w);
    for (let x = 0; x < w; x++) { if (!rowAlpha(x)) lastT = x; if (x - lastT <= band) nearEdge[x] = 1; }
    lastT = 1e9;
    for (let x = w - 1; x >= 0; x--) { if (!rowAlpha(x)) lastT = x; if (lastT - x <= band) nearEdge[x] = 1; }
    for (let x = 0; x < w; x++) {
      const i = (row + x) * 4; if (!d[i + 3] || !nearEdge[x]) continue;
      const ex = (x - fx) / (0.55 * f.w), ey = (y - fy) / (0.6 * f.h); if (ex * ex + ey * ey < 1) continue;   // face core untouched
      if (Math.abs(px[i] - bg[0]) < 11 && Math.abs(px[i + 1] - bg[1]) < 11 && Math.abs(px[i + 2] - bg[2]) < 11) d[i + 3] = 0;
    }
  }
  mx.putImageData(id, 0, 0);
  keepFaceBlob(mx, w, h, fx, fy);
}
// Below the chin: remove smooth pixels that match the person's clothing colour (sampled at the shoulders).
// Beard hair is textured, so it is kept; the poster's own neck and collar show instead of the photo's kurta.
function dropCollar(mx, src, L, T, w, h, f) {
  const sc = src.getContext('2d', { willReadFrequently: true });
  const px = sc.getImageData(Math.round(L), Math.round(T), w, h).data;
  const fx = f.cx - L, chin = f.cy + f.h / 2 - T;
  const sy = Math.min(h - 3, Math.round(chin + 0.3 * f.h)), samp = [];
  for (const sx0 of [fx - 1.35 * f.w, fx + 1.35 * f.w]) for (let dy = -6; dy <= 6; dy += 3) for (let dx = -10; dx <= 10; dx += 5) {
    const x = Math.round(sx0 + dx), y = sy + dy; if (x >= 0 && x < w && y >= 0 && y < h) samp.push((y * w + x) * 4);
  }
  if (samp.length < 10) return;
  const med = k => samp.map(i => px[i + k]).sort((a, b) => a - b)[samp.length >> 1];
  const cl = [med(0), med(1), med(2)];
  const lum = i => 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
  const id = mx.getImageData(0, 0, w, h), d = id.data;
  for (let y = Math.round(chin + 0.08 * f.h); y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const i = (y * w + x) * 4; if (!d[i + 3]) continue;
    if (Math.abs(px[i] - cl[0]) > 22 || Math.abs(px[i + 1] - cl[1]) > 22 || Math.abs(px[i + 2] - cl[2]) > 22) continue;
    let m = 0, m2 = 0;                                // 5x5 texture: hair is busy, cloth is smooth
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const v = lum(i + (dy * w + dx) * 4); m += v; m2 += v * v; }
    m /= 25; if (m2 / 25 - m * m < 30) d[i + 3] = 0;
  }
  mx.putImageData(id, 0, 0);
}
function beardOnlyBelowChin(mx, src, L, T, w, h, f) {
  const sc = src.getContext('2d', { willReadFrequently: true });
  const px = sc.getImageData(Math.round(L), Math.round(T), w, h).data;
  const chin = Math.round(f.cy + f.h / 2 - T + 0.06 * f.h);
  const id = mx.getImageData(0, 0, w, h), d = id.data;
  const lum = i => 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
  const keep = new Uint8Array(w * h);
  for (let y = Math.max(2, chin); y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const i = (y * w + x) * 4; if (!d[i + 3]) continue;
    let m = 0, m2 = 0;
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const v = lum(i + (dy * w + dx) * 4); m += v; m2 += v * v; }
    m /= 25; if (m2 / 25 - m * m > 55 || isSkin(px[i], px[i + 1], px[i + 2])) keep[y * w + x] = 1;   // keep beard hair and neck skin; drop cloth
  }
  // close small gaps inside the beard (dilate 4 then erode 4)
  const r = 4, tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = chin; y < h; y++) for (let x = 0; x < w; x++) { let v = 0; for (let k = -r; k <= r && !v; k++) { const xx = x + k; if (xx >= 0 && xx < w && keep[y * w + xx]) v = 1; } tmp[y * w + x] = v; }
  for (let y = chin; y < h; y++) for (let x = 0; x < w; x++) { let v = 0; for (let k = -r; k <= r && !v; k++) { const yy = y + k; if (yy >= chin && yy < h && tmp[yy * w + x]) v = 1; } out[y * w + x] = v; }
  for (let y = chin; y < h; y++) for (let x = 0; x < w; x++) { let v = 1; for (let k = -r; k <= r && v; k++) { const xx = x + k; if (xx >= 0 && xx < w && !out[y * w + xx]) v = 0; } tmp[y * w + x] = v; }
  for (let y = chin; y < h; y++) for (let x = 0; x < w; x++) { let v = 1; for (let k = -r; k <= r && v; k++) { const yy = y + k; if (yy >= chin && yy < h && !tmp[yy * w + x]) v = 0; } if (!v) d[(y * w + x) * 4 + 3] = 0; }
  mx.putImageData(id, 0, 0);
  keepFaceBlob(mx, w, h, f.cx - L, f.cy - T);
}
function openBelowBrow(mx, w, h, y0, r) {
  y0 = Math.max(0, Math.round(y0));
  const id = mx.getImageData(0, 0, w, h), d = id.data, a = new Uint8Array(w * h), t = new Uint8Array(w * h), e = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) a[i] = d[i * 4 + 3] > 0 ? 1 : 0;
  const pass = (src, dst, horiz, op) => { for (let y = y0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = op; for (let k = -r; k <= r; k++) { const xx = horiz ? x + k : x, yy = horiz ? y : y + k; if (xx < 0 || xx >= w || yy < y0 || yy >= h) continue; const s2 = src[yy * w + xx]; if (op ? !s2 : s2) { v = 1 - op; break; } }
    dst[y * w + x] = v; } };
  pass(a, t, true, 1); pass(t, e, false, 1);        // erode
  pass(e, t, true, 0); pass(t, e, false, 0);        // dilate
  for (let y = y0; y < h; y++) for (let x = 0; x < w; x++) if (!e[y * w + x]) d[(y * w + x) * 4 + 3] = 0;
  mx.putImageData(id, 0, 0);
}
function cutHead(src, mask, f) {
  const W = src.width, H = src.height;
  const L = Math.max(0, f.cx - 1.9 * f.w), R = Math.min(W, f.cx + 1.9 * f.w);
  const T = Math.max(0, f.cy - f.h / 2 - 2.1 * f.h), B = Math.min(H, f.cy + f.h / 2 + 0.45 * f.h);
  const w = Math.round(R - L), h = Math.round(B - T);
  const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d');
  // hard-threshold the soft mask (removes see-through background), then soften only the edge
  const m = document.createElement('canvas'); m.width = w; m.height = h; const mx = m.getContext('2d', { willReadFrequently: true });
  mx.drawImage(mask, L, T, w, h, 0, 0, w, h);
  const id = mx.getImageData(0, 0, w, h), d = id.data;
  for (let i = 0; i < d.length; i += 4) { const a = Math.max(d[i + 3], d[i]) ; const v = a > 165 ? 255 : 0; d[i] = d[i + 1] = d[i + 2] = 255; d[i + 3] = v; }
  mx.putImageData(id, 0, 0);
  // keep only the head zone: a tall oval for face + pagdi/dupatta, and a narrow neck below it (drops shoulders, other people, box edges)
  const sh = document.createElement('canvas'); sh.width = w; sh.height = h; const sx = sh.getContext('2d'); sx.fillStyle = '#fff';
  const fcx = f.cx - L, fcy = f.cy - T, cut = fcy + 0.2 * f.h;  // below the cut line: only jaw/beard and neck, no shoulders
  sx.save(); sx.beginPath(); sx.rect(0, 0, w, cut); sx.clip();
  // above the eyes: wide oval (whole pagdi / dupatta top). Eyes to chin: narrower oval (face, beard, dupatta at the cheeks)
  // so a raised hand, arm or shoulder beside the face is left out
  const eye = fcy - 0.1 * f.h;
  sx.save(); sx.beginPath(); sx.rect(0, 0, w, eye); sx.clip();
  sx.beginPath(); sx.ellipse(fcx, fcy - 0.6 * f.h, 1.7 * f.w, 1.95 * f.h, 0, 0, Math.PI * 2); sx.fill(); sx.restore();
  sx.beginPath(); sx.ellipse(fcx, fcy - 0.6 * f.h, 1.28 * f.w, 1.95 * f.h, 0, 0, Math.PI * 2); sx.fill(); sx.restore();
  sx.beginPath(); sx.moveTo(fcx - 0.62 * f.w, cut - 1); sx.lineTo(fcx + 0.62 * f.w, cut - 1);
  sx.lineTo(fcx + 0.38 * f.w, fcy + 0.75 * f.h); sx.lineTo(fcx + 0.3 * f.w, h); sx.lineTo(fcx - 0.3 * f.w, h);
  sx.lineTo(fcx - 0.38 * f.w, fcy + 0.75 * f.h); sx.closePath(); sx.fill();
  mx.globalCompositeOperation = 'destination-in'; mx.drawImage(sh, 0, 0);
  mx.globalCompositeOperation = 'source-over';
  keepFaceBlob(mx, w, h, fcx, fcy);   // drop loose background bits that are not joined to the face
  erodeAlpha(mx, w, h, Math.max(2, Math.round(w / 220)));   // pull the edge in a little so no background halo shows
  trimBackdrop(mx, src, L, T, w, h, f);   // remove leftover backdrop slivers at the edge (never in the pagdi zone)
  sideClean(mx, src, L, T, w, h, f);   // beside the lower face keep only the head-cloth colour and hair (drops shirt shoulders / hands)
  beardOnlyBelowChin(mx, src, L, T, w, h, f);   // below the chin keep only beard hair; the poster's own neck shows (no collar, no photo neck)
  openBelowBrow(mx, w, h, f.cy - T - 0.25 * f.h, Math.max(4, Math.round(0.05 * f.w)));   // removes thin slivers beside the face; pagdi zone untouched
  x.filter = 'blur(' + Math.max(1, w / 400) + 'px)'; x.drawImage(m, 0, 0); x.filter = 'none';
  x.globalCompositeOperation = 'source-in'; x.drawImage(src, L, T, w, h, 0, 0, w, h);
  // soft fade below the chin so the neck blends into the template's neck
  const chin = (f.cy + f.h / 2) - T;
  // fully solid down to the beard line, then a short fade of the lower neck only (no see-through ghosting)
  const g = x.createLinearGradient(0, chin + 0.22 * f.h, 0, h);
  g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(1, 'rgba(0,0,0,1)');
  x.globalCompositeOperation = 'destination-out'; x.fillStyle = g; x.fillRect(0, chin, w, h - chin);
  return { canvas: c, ax: f.cx - L, ay: chin, fw: f.w, face: { x: f.cx - L, y: f.cy - T, w: f.w, h: f.h } };
}
// Beside the lower face (eye line to chin, outside the cheeks) a shirt shoulder or a hand can join the head.
// Keep a pixel there only if it matches the person's own head cloth (pagdi / dupatta, sampled above the forehead)
// or is dark hair / beard. The pagdi zone above the eyes is never touched.
function sideClean(mx, src, L, T, w, h, f) {
  const fcx = f.cx - L, fcy = f.cy - T;
  const sc = src.getContext ? src : toCanvas(src);
  const sd = sc.getContext('2d', { willReadFrequently: true }).getImageData(L, T, w, h).data;
  const id = mx.getImageData(0, 0, w, h), d = id.data;
  const rs = [], gs = [], bs = [];
  const y0 = Math.max(0, Math.round(fcy - 1.15 * f.h)), y1 = Math.max(1, Math.round(fcy - 0.62 * f.h));
  for (let y = y0; y < y1; y += 2) for (let x = Math.max(0, Math.round(fcx - 0.6 * f.w)); x < Math.min(w, fcx + 0.6 * f.w); x += 2) {
    const i = (y * w + x) * 4; if (d[i + 3] > 200) { rs.push(sd[i]); gs.push(sd[i + 1]); bs.push(sd[i + 2]); }
  }
  if (rs.length < 30) return;
  const med = a => a.sort((p, q) => p - q)[a.length >> 1], cr = med(rs), cg = med(gs), cb = med(bs);
  const ya = Math.round(fcy - 0.1 * f.h), yb = Math.min(h, Math.round(fcy + 0.2 * f.h));
  for (let y = Math.max(0, ya); y < yb; y++) for (let x = 0; x < w; x++) {
    if (Math.abs(x - fcx) < 0.74 * f.w) continue;
    const i = (y * w + x) * 4; if (!d[i + 3]) continue;
    const r = sd[i], g = sd[i + 1], b = sd[i + 2], lum = 0.3 * r + 0.59 * g + 0.11 * b;
    const dist = Math.hypot(r - cr, g - cg, b - cb);
    if (dist > 70 && lum > 75) d[i + 3] = 0;
  }
  mx.putImageData(id, 0, 0);
  keepFaceBlob(mx, w, h, fcx, fcy);
}
function topOpaqueRow(c) {
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) if (d[(y * c.width + x) * 4 + 3] > 40) return y;
  return c.height;
}
// ---------- one photo -> every template ----------
// Find the face and cut the real head ONCE; it is then only moved / scaled / slightly levelled onto each template.
async function prepareHead(photo) {
  const src = toCanvas(photo);
  const f = pickFace(await detect(src), src.width, src.height);
  if (!f) throw new Error('noface');
  const head = cutHead(src, await headMask(src, f), f);
  head.top = topOpaqueRow(head.canvas); head.ang = f.ang;
  return head;
}
// ----- making the face sit naturally in the poster light -----
const isSkin = (r, g, b) => { const cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 128, cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 128; return cr > 135 && cr < 178 && cb > 80 && cb < 132 && r > 60; };
function meanSkin(ctx, x, y, w, h) {
  x = Math.max(0, Math.round(x)); y = Math.max(0, Math.round(y)); w = Math.max(1, Math.round(w)); h = Math.max(1, Math.round(h));
  const d = ctx.getImageData(x, y, w, h).data; let r = 0, g = 0, b = 0, n = 0;
  for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 200 && isSkin(d[i], d[i + 1], d[i + 2])) { r += d[i]; g += d[i + 1]; b += d[i + 2]; n++; }
  return n > 40 ? [r / n, g / n, b / n] : null;
}
// the poster hero's own skin tone, from the neck just under the grey oval (scene light already on it)
function templateSkin(tpl) {
  if (tpl._skin !== undefined) return tpl._skin;
  const c = document.createElement('canvas'); c.width = OUT_W; c.height = OUT_H; const x = c.getContext('2d', { willReadFrequently: true });
  x.drawImage(tpl._img, 0, 0, OUT_W, OUT_H);
  const fw = tpl.faceW;
  tpl._skin = meanSkin(x, tpl.headX - 0.35 * fw, tpl.chinY + 0.02 * fw, 0.7 * fw, 0.35 * fw)
           || meanSkin(x, tpl.headX - 1.6 * fw, tpl.chinY, 3.2 * fw, 2.2 * fw);   // fallback: arms / chest skin
  return tpl._skin;
}
// Warm-match ONLY the face skin (forehead below the pagdi line down to the neck). The pagdi / dupatta pixels are never touched.
function gradedHead(tpl, head) {
  const tgt = templateSkin(tpl); if (!tgt) return head.canvas;
  if (!head._ctx) { head._ctx = head.canvas.getContext('2d', { willReadFrequently: true }); }
  const F = head.face;
  if (head._src === undefined) head._src = meanSkin(head._ctx, F.x - 0.3 * F.w, F.y - 0.15 * F.h, 0.6 * F.w, 0.45 * F.h);
  const srcM = head._src; if (!srcM) return head.canvas;
  const k = [0, 1, 2].map(i => Math.max(0.65, Math.min(1.45, tgt[i] / srcM[i])));
  const S = 0.9;                                     // match the poster hero's skin almost fully
  const gain = k.map(v => 1 + (v - 1) * S);
  const w = head.canvas.width, h = head.canvas.height, out = document.createElement('canvas'); out.width = w; out.height = h;
  const ox = out.getContext('2d'); ox.drawImage(head.canvas, 0, 0);
  // zone: from just under the pagdi / dupatta edge (upper forehead) down; soft vertical ramp at the top
  const top = Math.round(F.y - 0.42 * F.h), ramp = 0.16 * F.h;
  const id = ox.getImageData(0, Math.max(0, top), w, h - Math.max(0, top)), d = id.data;
  for (let yy = 0; yy < id.height; yy++) {
    const wy = Math.min(1, yy / ramp);
    for (let xx = 0; xx < w; xx++) {
      const i = (yy * w + xx) * 4; if (d[i + 3] < 8) continue;
      const r = d[i], g = d[i + 1], b = d[i + 2];
      // whole face (skin, eyes, beard) within the face width; the pagdi above and the dupatta at the sides are outside this zone
      const dx = Math.abs(xx - F.x) / (0.58 * F.w); if (dx > 1) continue;
      const wx = Math.min(1, (1 - dx) * 5), wt = wx * wy * (isSkin(r, g, b) ? 1 : 0.7);
      d[i] = Math.min(255, r * (1 + (gain[0] - 1) * wt)); d[i + 1] = Math.min(255, g * (1 + (gain[1] - 1) * wt)); d[i + 2] = Math.min(255, b * (1 + (gain[2] - 1) * wt));
    }
  }
  ox.putImageData(id, 0, Math.max(0, top));
  return out;
}
function placeHead(tpl, head) {
  const out = document.createElement('canvas'); out.width = OUT_W; out.height = OUT_H; const o = out.getContext('2d');
  o.drawImage(tpl._img, 0, 0, OUT_W, OUT_H);
  const s = tpl.faceW / head.fw;
  // soft contact shadow under the chin, painted on the poster body (not on the person)
  o.save(); o.filter = 'blur(' + Math.round(0.09 * tpl.faceW) + 'px)'; o.fillStyle = 'rgba(30,12,4,0.42)';
  o.beginPath(); o.ellipse(tpl.headX, tpl.chinY + 0.12 * tpl.faceW, 0.5 * tpl.faceW, 0.2 * tpl.faceW, 0, 0, Math.PI * 2); o.fill(); o.restore();
  const hc = gradedHead(tpl, head);
  o.save(); o.translate(tpl.headX, tpl.chinY); o.rotate(-head.ang);
  o.shadowColor = 'rgba(30,10,0,0.22)'; o.shadowBlur = 10; o.shadowOffsetY = 3;
  o.drawImage(hc, -head.ax * s, -head.ay * s, head.canvas.width * s, head.canvas.height * s); o.restore();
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
// MUSTMEAL champion rosette pinned on the hero's chest, just below the farmer's beard line (never on the head)
function drawRosette(o, tpl) {
  if (!logoImg) return;
  // sits on the chest below the beard line (a Sikh farmer's beard can reach well below the chin)
  const fw = tpl.faceW, R = tpl.rosette ? tpl.rosette.r : Math.max(52, Math.min(72, 0.45 * fw));
  const cx = tpl.rosette ? tpl.rosette.x : tpl.headX + 0.75 * fw;      // pinned on one side of the chest, like a medal
  const cy = tpl.rosette ? tpl.rosette.y : tpl.chinY + 1.05 * fw + R;
  o.save(); o.shadowColor = 'rgba(30,5,12,0.45)'; o.shadowBlur = 14; o.shadowOffsetY = 5;
  // ribbon tails
  for (const [dx, col] of [[-0.42, BURG], [0.42, MUST]]) {
    o.beginPath(); o.moveTo(cx + dx * R - 0.28 * R, cy + 0.3 * R); o.lineTo(cx + dx * R + 0.28 * R, cy + 0.3 * R);
    o.lineTo(cx + dx * R * 1.5 + 0.3 * R, cy + 1.75 * R); o.lineTo(cx + dx * R * 1.5, cy + 1.5 * R); o.lineTo(cx + dx * R * 1.5 - 0.3 * R, cy + 1.75 * R); o.closePath();
    o.fillStyle = col; o.fill();
  }
  // scalloped mustard ring
  o.beginPath(); const n = 24;
  for (let i = 0; i <= n * 2; i++) { const a = i * Math.PI / n, rr = i % 2 ? R : R * 0.9; o.lineTo(cx + rr * Math.cos(a), cy + rr * Math.sin(a)); }
  o.closePath(); o.fillStyle = MUST; o.fill(); o.restore();
  o.beginPath(); o.arc(cx, cy, R * 0.8, 0, Math.PI * 2); o.fillStyle = BURG; o.fill();
  o.beginPath(); o.arc(cx, cy, R * 0.72, 0, Math.PI * 2); o.lineWidth = Math.max(2, R * 0.04); o.strokeStyle = CREAM; o.stroke();
  // the real logo, across the badge like a seal banner (logo is never redrawn, only scaled)
  const lw = 2.2 * R, lh = lw * logoImg.height / logoImg.width;
  o.drawImage(logoImg, cx - lw / 2, cy - lh / 2, lw, lh);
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
  drawRosette(o, tpl);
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
}
async function startCamera() {
  show('cam');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false });
    const v = $('#video'); v.srcObject = stream; v.classList.toggle('mirror', facing === 'user'); await v.play();
  } catch (e) { $('#camhint').textContent = 'Camera not available — use Gallery'; }
}
function stopCamera() { if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; }
const toBlob = c => new Promise(ok => c.toBlob(ok, 'image/jpeg', 0.92));
// make every template, showing each one as soon as it is ready
let RUN = 0, BUSY = false;
function lockButtons(on) { for (const id of ['#addname', '#sendall', '#saveall', '#again', '#newp']) $(id).disabled = on; }
async function renderAll(name) {
  const run = ++RUN; lockButtons(true);
  RESULTS.forEach(r => URL.revokeObjectURL(r.url)); RESULTS = [];
  const g = $('#results'); g.innerHTML = '';
  for (let i = 0; i < TEMPLATES.length; i++) {
    $('#progress').textContent = `Making ${i + 1} of ${TEMPLATES.length}…`;
    const t = TEMPLATES[i], blob = await toBlob(finish(placeHead(t, HEAD), t, name));
    if (run !== RUN) return;   // a newer run (name added / new person) took over
    const r = { blob, url: URL.createObjectURL(blob), id: t.id }; RESULTS.push(r);
    const b = document.createElement('button'); b.className = 'res'; b.innerHTML = `<img src="${r.url}" alt="">`;
    b.onclick = () => openView(i); g.appendChild(b);
    if (i === 0) show('done');
    await new Promise(ok => setTimeout(ok, 0));   // let the screen update between pictures
  }
  $('#progress').textContent = `${RESULTS.length} photos ready`; lockButtons(false); SENT = 0; updateSend();
}
async function process(img) {
  if (BUSY) return; BUSY = true;
  stopCamera(); show('busy'); $('#busytext').textContent = 'Finding the face…';
  try {
    HEAD = await prepareHead(img); $('#name').value = '';
    await renderAll('');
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
function openView(i) { viewIdx = i; $('#big').src = RESULTS[i].url; show('view'); }

$('#shoot').onclick = () => {
  const v = $('#video'); if (!v.videoWidth) return;
  const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
  // the saved photo is NOT mirrored (only the live preview is), so the pagdi appears exactly as it really is
  c.getContext('2d').drawImage(v, 0, 0); process(c);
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
  $('#sendall').textContent = PART && SENT < RESULTS.length ? `Send next ${RESULTS.length - SENT} (part 2)` : 'Send all (WhatsApp / Gmail)';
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
  $('#tcount').textContent = TEMPLATES.length;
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
window.MM = { compose, prepareHead, placeHead, finish, initModels, loadImg, get templates() { return TEMPLATES; }, get results() { return RESULTS; } };
