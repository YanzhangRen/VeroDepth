'use strict';
(() => {
const D = window.VERODEPTH_DATA, NS = 'http://www.w3.org/2000/svg';
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const reduced = matchMedia('(prefers-reduced-motion: reduce)'), small = matchMedia('(max-width: 640px)');
const TEST = window.VERODEPTH_TEST;                          // set by the screenshot scripts to hold the first screen at a fixed time
const C = {ink: '#15191f', ink2: '#48515e', line: '#dfe3e8', image: '#2a6fbb', radar: '#b3202e', belief: '#d39b1f', grey: '#7a8694', grid: '#1f8a7a'};
const el = (name, attrs, parent, text) => {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.append(e);
  return e;
};
const html = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const press = (group, on) => $$('button', group).forEach(b => b.setAttribute('aria-pressed', b === on));
const onButton = (group, fn) => group.addEventListener('click', e => { const b = e.target.closest('button'); if (b) fn(b); });
const near = (node, fn, margin = '600px') => {
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); fn(); } }, {rootMargin: margin});
  io.observe(node);
};
const frame = key => D.hero.find(f => f.key === key);

/* ---------- packed arrays ---------- */
const cache = new Map();
function unpack(url) {
  if (!cache.has(url)) cache.set(url, (async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    const buf = await r.arrayBuffer(), b = new Uint8Array(buf);
    if (b[0] !== 0x1f || b[1] !== 0x8b) return b;            // the server already decompressed it
    const s = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(s).arrayBuffer());
  })().catch(e => { cache.delete(url); throw e; }));
  return cache.get(url);
}
function d16(b, off, w, h) {                                   // row-wise differences, low-byte plane then high-byte plane
  const n = w * h, out = new Uint16Array(n);
  for (let y = 0, i = 0; y < h; y++) for (let x = 0, v = 0; x < w; x++, i++) out[i] = v = (v + b[off + i] + (b[off + n + i] << 8)) & 65535;
  return out;
}
const depthOf = async key => { const f = frame(key); return d16(await unpack(`static/data/depth-${key}.bin`), 0, f.w, f.h); };

/* ---------- colour ---------- */
const MAGMA_R = ['#fcfdbf', '#fed799', '#feb078', '#fb8761', '#f1605d', '#d8456c', '#b5367a', '#932b80', '#721f81', '#4f127b', '#2c115f', '#100b2d', '#000004']
  .map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
const logDepth = z => clamp(Math.log(z / 3) / Math.log(100 / 3), 0, 1);
const magma = t => { const x = t * 12, i = Math.min(11, Math.floor(x)); return MAGMA_R[i].map((a, k) => Math.round(a + (MAGMA_R[i + 1][k] - a) * (x - i))); };

/* ---------- tooltip ---------- */
const tip = $('#tip');
function showTip(text, x, y) {
  tip.hidden = false; tip.textContent = text;
  const r = tip.getBoundingClientRect();
  tip.style.transform = `translate(${clamp(x - r.width / 2, 8, innerWidth - r.width - 8)}px,${y - r.height - 14 < 8 ? y + 18 : y - r.height - 14}px)`;
}
const hideTip = () => { tip.hidden = true; };
addEventListener('scroll', hideTip, {passive: true});
function hint(node, text) {
  node.setAttribute('tabindex', 0); node.setAttribute('role', 'img'); node.setAttribute('aria-label', text.replace(/\n/g, ', ')); node.classList.add('hint');
  node.addEventListener('pointermove', e => showTip(text, e.clientX, e.clientY));
  node.addEventListener('pointerleave', hideTip);
  node.addEventListener('focus', () => { const r = node.getBoundingClientRect(); showTip(text, r.left + r.width / 2, r.top); });
  node.addEventListener('blur', hideTip);
}

/* ---------- 3D scenes shared by the first screen and the viewer ---------- */
const photoOf = async key => { const i = new Image(); i.src = `static/images/hero/${key}-rgb.webp`; await i.decode(); return i; };
const NAMES = {zju_00919: 'Scooter rider', zju_04061: 'Tree-lined road', zju_03671: 'Parked cars', zju_02615: 'Courtyard'};
const smooth = (t, a, b) => { const x = clamp((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };

/* ---------- first screen: radar pulse, then depth, then the photo sweep over the surface ---------- */
(() => {
  const VIEW = {zju_04061: [-.17, .13], zju_00919: [-.2, .06], zju_03671: [-.08, .2], zju_02615: [-.12, .12]};
  const root = $('#top'), cv = $('#hero-gl'), reel = $('#hero-scenes'), rings = $$('.ring'), keys = Object.keys(VIEW), LAST = 12.4;
  let s3, scene, key = keys[0], t = 0, then = 0, raf = 0, seen = true, busy = false, cap = small.matches ? 1.5 : 2, slow = 0, held = -1e9;
  const off = {yaw: 0, pitch: 0}, look = {x: 0, y: 0, tx: 0, ty: 0};
  const still = () => { root.classList.add('still'); cancelAnimationFrame(raf); };
  const load = k => Promise.all([depthOf(k), photoOf(k)]);
  const sweep = (a, b) => { const x = (t - a) / (b - a); return x <= 0 ? 0 : x >= 1 ? 1e3 : 1 + 60 * x ** 1.7; };
  function render() {
    const [W, H] = s3.resize(cap), tall = W < H, [a, b] = VIEW[key], p = smooth(t, 0, LAST) * .5 + t / LAST * .5;
    s3.camera({pivot: [0, scene.ground + 1.2, 13], yaw: clamp(a + (b - a) * p + off.yaw + look.x * .05, -.48, .36), pitch: clamp(.105 + .085 * p + off.pitch + look.y * .02, .04, .42), dist: 14.6 - .9 * p, focal: tall ? Math.max(W * .95, H * .56) : Math.max(W * .56, H * .92), shift: [0, tall ? -.2 : -.3]});
    const depth = sweep(1.5, 4), photo = sweep(4.6, 7);
    s3.draw(scene, {front: [depth, photo], glow: 1, rings: .5 * (1 - smooth(t, 4.6, 6.4)), reach: sweep(.15, 1.9), dots: 1 - .92 * smooth(t, 5, 7.4), arcs: .55 * (1 - smooth(t, 1.9, 3.6)), size: tall ? 9 : 13});
    const on = smooth(t, .6, 1.4) * (1 - smooth(t, 5, 6.2));
    for (const r of rings) { const d = +r.dataset.r, [x, y, w] = s3.project([d * Math.sin(-.3), scene.ground, d * Math.cos(-.3)]); r.style.opacity = w > 0 && x > 8 && x < innerWidth - 60 ? on : 0; r.style.transform = `translate(${x - 20}px,${y - 12}px)`; }
  }
  function show(k, z, photo) { if (scene) s3.free(scene); s3.resize(cap); scene = s3.make(frame(k), z, photo, {step: small.matches ? 2 : 1, far: 56}); key = k; t = 0; off.yaw = off.pitch = 0; press(reel, $(`[data-k=${k}]`, reel)); }
  async function go(k) {                                        // fade out, swap, fade in
    if (busy) return; busy = true;
    try { const [data] = await Promise.all([load(k), new Promise(r => { cv.style.opacity = 0; setTimeout(r, 360); })]); show(k, ...data); if (reduced.matches) t = LAST; render(); } catch (e) { console.warn(e); held = performance.now(); t = 8; }
    cv.style.opacity = 1; busy = false; tick();
  }
  function step(now) {
    raf = 0; if (!seen || !scene) return; const dt = Math.min(.1, (now - then) / 1000 || 0); then = now;
    if (!busy) t += dt; look.x += (look.tx - look.x) * .06; look.y += (look.ty - look.y) * .06;
    if (now - held < 9000) t = Math.min(t, LAST - .4);
    render();
    if (dt > .05 && ++slow > 14 && cap > .8) { cap *= .72; slow = 0; }   // weak GPU: lower the resolution, keep the motion
    if (t > 6 && !busy) load(keys[(keys.indexOf(key) + 1) % keys.length]).catch(() => {});   // cached for the next scene
    if (t > LAST && !busy) return void go(keys[(keys.indexOf(key) + 1) % keys.length]);
    tick();
  }
  function tick() { if (reduced.matches || TEST) { if (scene) render(); return; } if (!raf && seen) { then = performance.now(); raf = requestAnimationFrame(step); } }
  for (const k of keys) { const b = html('button', {type: 'button', title: NAMES[k]}, html('img', {src: `static/images/hero/${k}-thumb.webp`, alt: NAMES[k]})); b.dataset.k = k; b.addEventListener('click', () => { if (k !== key) go(k); else { t = 0; held = -1e9; tick(); } }); reel.append(b); }
  let last = null;
  cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); last = e; });
  cv.addEventListener('pointermove', e => {
    if (last) { off.yaw = clamp(off.yaw + (e.clientX - last.clientX) * .0035, -.6, .6); off.pitch = clamp(off.pitch + (e.clientY - last.clientY) * .0035, -.15, .3); last = e; held = performance.now(); if (reduced.matches) render(); }
  });
  for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => { last = null; });
  root.addEventListener('pointermove', e => { if (e.pointerType === 'mouse' && !last) { look.tx = e.clientX / innerWidth * 2 - 1; look.ty = e.clientY / innerHeight * 2 - 1; } });
  cv.addEventListener('webglcontextlost', still);
  new IntersectionObserver(es => { seen = es[es.length - 1].isIntersecting; if (seen) tick(); }).observe(root);
  new ResizeObserver(() => { if (scene && !raf) render(); }).observe(cv);
  if (TEST?.key) key = TEST.key;
  try { s3 = new Scene3D(cv, magma); } catch (e) { console.warn(e); return still(); }
  load(key).then(d => { show(key, ...d); if (reduced.matches) t = LAST; if (TEST) { t = TEST.t; cap = TEST.cap || cap; TEST.at = x => { t = x; render(); }; } render(); tick(); root.dataset.ready = 1; }).catch(e => { console.warn(e); still(); });
})();

/* ---------- section bar, headline numbers ---------- */
new IntersectionObserver(es => { const e = es[es.length - 1]; $('#nav').classList.toggle('on', !e.isIntersecting); }, {rootMargin: '-45% 0px 0px 0px'}).observe($('#top'));
if (!reduced.matches && !TEST) for (const b of $$('.nums b')) {
  const full = b.textContent, m = full.match(/[\d.]+/)[0], digits = (m.split('.')[1] || '').length, put = x => { b.textContent = full.replace(m, x.toFixed(digits)); };
  if (b.getBoundingClientRect().top < innerHeight) continue;
  put(0); near(b, () => { let t0; const step = now => { t0 ??= now; const x = Math.min(1, (now - t0) / 1300); put(m * (1 - (1 - x) ** 3)); if (x < 1) requestAnimationFrame(step); else b.textContent = full; }; requestAnimationFrame(step); }, '0px 0px -8% 0px');
}

/* ---------- before and after ---------- */
const meters = x => x.toFixed(2) + '\u00a0m';
function slider(stage, {what, unit}) {
  const range = html('input', {type: 'range', min: 0, max: 100, value: 50}); range.setAttribute('aria-label', 'Divider: SemoDepth on the left, VeroDepth on the right');
  const make = (cls, name) => { const img = html('img', {alt: `${name} ${what}`, draggable: false}), big = html('b'); return {img, big, node: html('div', {className: 'side ' + cls}, html('div', {className: 'pan'}, img), html('p', {className: 'score' + (cls ? '' : ' right')}, name, big, html('small', {textContent: unit})))}; };
  const vero = make('', 'VeroDepth'), semo = make('cut', 'SemoDepth'), tag = html('span'), mark = html('div', {className: 'mark'}, tag); let raf = 0, token = 0;
  stage.append(vero.node, semo.node, html('div', {className: 'handle'}), html('div', {className: 'pan top'}, mark), range); stage.style.pointerEvents = 'auto';
  const cut = p => { p = clamp(p, 0, 100); stage.style.setProperty('--cut', p + '%'); range.value = p; };
  function glide(stops) {                                       // [[seconds, position], ...]
    cancelAnimationFrame(raf); const a = stage.getBoundingClientRect(), m = mark.getBoundingClientRect(), rest = clamp((m.left + m.width / 2 - a.left) / a.width * 100, 12, 88);
    if (reduced.matches || TEST) return cut(rest); stops.push([stops[stops.length - 1][0] + 1.3, rest]);
    let t0; const step = now => { t0 ??= now; const t = (now - t0) / 1000; let i = 1; while (i < stops.length - 1 && t > stops[i][0]) i++; const [a, p] = stops[i - 1], [b, q] = stops[i]; cut(p + (q - p) * smooth(t, a, b)); if (t < stops[stops.length - 1][0]) raf = requestAnimationFrame(step); };
    cut(stops[0][1]); raf = requestAnimationFrame(step);
  }
  const move = e => { cancelAnimationFrame(raf); const r = stage.getBoundingClientRect(); cut((e.clientX - r.left) / r.width * 100); };
  stage.addEventListener('pointerdown', e => { stage.setPointerCapture(e.pointerId); move(e); }); stage.addEventListener('pointermove', e => { if (e.buttons) move(e); });
  range.addEventListener('input', () => { cancelAnimationFrame(raf); cut(+range.value); });
  return {glide, async show(f) {
    const my = ++token, src = [`static/images/compare/${f.key}-semo.webp`, `static/images/compare/${f.key}-vero.webp`];
    await Promise.all(src.map(s => { const i = new Image(); i.src = s; return i.decode().catch(() => {}); })); if (my !== token) return false;
    const [x, y, w, h] = f.box; [semo.img.src, vero.img.src] = src; semo.big.textContent = meters(f.semo[0]); vero.big.textContent = meters(f.vero[0]);
    Object.assign(mark.style, {left: x + '%', top: y + '%', width: w + '%', height: h + '%'}); mark.className = `mark${y < 34 ? ' low' : ''}${x > 50 ? ' end' : ''}`; tag.textContent = `${f.mark}: ${meters(f.semo[1])} → ${meters(f.vero[1])}`;
    stage.style.setProperty('--m', clamp((x + w / 2 - (stage.classList.contains('strip2') ? 27 : 23.5)) / (stage.classList.contains('strip2') ? 45.3 : 53), 0, 1)); return true;
  }};
}
function gallery(name, list, opt, after = () => {}) {
  const stage = $(`#${name}-stage`), thumbs = $(`#${name}-thumbs`), note = $(`#${name}-note`), s = slider(stage, opt); let shown = false, inView = false;
  const intro = () => { if (shown && inView) { s.glide([[0, 100], [.8, 100], [2.6, 4], [3.2, 4]]); inView = null; } };
  async function pick(f, b, first) {
    press(thumbs, b); after(f); if (!await s.show(f)) return; shown = true;
    note.replaceChildren(html('b', {textContent: `${opt.set}, ${f.name.toLowerCase()}. `}), `${f.where}, SemoDepth is off by `, html('b', {textContent: meters(f.semo[1])}), ' on average. VeroDepth is off by ', html('b', {textContent: meters(f.vero[1])}), '.');
    if (first) intro(); else s.glide([[0, 100], [.3, 100]]);
  }
  for (const f of list) { const b = html('button', {type: 'button', title: f.name}, html('img', {src: `static/images/compare/${f.key}-thumb.webp`, alt: f.name, loading: 'lazy'})); b.addEventListener('click', () => pick(f, b)); thumbs.append(b); }
  near(stage, () => pick(list[0], thumbs.firstChild, true));
  new IntersectionObserver((es, io) => { if (es.some(e => e.isIntersecting)) { io.disconnect(); inView = true; intro(); } }, {threshold: .55}).observe(stage);
}
gallery('err', D.errors, {what: 'error map', unit: 'mean error', set: 'nuScenes'});
(() => {
  const img = html('img', {alt: 'Camera image'}), box = $('#flat-photo'); box.append(html('div', {className: 'pan'}, img));
  gallery('flat', D.flat, {what: 'depth map', unit: 'mean error', set: 'ZJU-4DRadarCam'}, f => { img.src = `static/images/compare/${f.key}-rgb.webp`; const [x, , w] = f.box; box.style.setProperty('--m', clamp((x + w / 2 - 27) / 45.3, 0, 1)); });
})();

/* ---------- 3D viewer with a tape measure ---------- */
(() => {
  const DIST = {zju_04061: [14, 15.5], zju_00919: [13, 16], zju_03671: [12, 13.5]}, cv = $('#pc-canvas'), over = $('#pc-over'), tape = $('#pc-tape'), hover = $('#pc-range'), msg = $('#pc-msg'), read = $('#pc-read'), sets = $('#pc-sets'), pre = $('#pc-presets'), bR = $('#pc-radar'), bD = $('#pc-depth');
  let s3, scene, key, token = 0, yaw, pitch, zoom, idle, radar = false, tint = false, visible = false, raf = 0, t0 = 0, pts = [], failed = false;
  const bold = t => html('b', {textContent: t}), HOW = 'Click two points to measure between them. Drag to turn the scene.';
  const home = () => { yaw = -.12; pitch = .17; zoom = 1; idle = !reduced.matches && !TEST; t0 = performance.now(); }; home();
  const sway = () => idle ? .16 * Math.sin((performance.now() - t0) / 3000) : 0, stop = () => { yaw += sway(); idle = false; };
  const pos = (e, x, y, w = 0) => { e.style.transform = `translate(${x}px,${y}px) translate(-50%,-50%)`; e.hidden = !!w; };
  function render() {
    const [W, H] = s3.resize(2), [P, R] = DIST[key];
    s3.camera({pivot: [0, scene.ground + 1.2, P], yaw: yaw + sway(), pitch, dist: R * zoom, focal: W < H * 1.4 ? W * .66 : Math.max(W * .64, H * 1.2), shift: [0, -.1]});
    s3.draw(scene, {tint: tint ? 1 : 0, dots: radar ? 1 : 0, size: 15, rings: tint ? .4 : 0});
    over.replaceChildren(); const q = pts.map(p => s3.project(s3.point(scene, ...p)));
    if (q.length === 2) { const d = `M${q[0][0]} ${q[0][1]}L${q[1][0]} ${q[1][1]}`; el('path', {d, class: 'back'}, over); el('path', {d}, over); }
    for (const [x, y] of q) el('circle', {cx: x, cy: y, r: 6.5}, over);
    if (q.length === 2 && q.every(p => p[2] > 0)) pos(tape, (q[0][0] + q[1][0]) / 2, Math.min((q[0][1] + q[1][1]) / 2, H / s3.q) - 28); else tape.hidden = true;
  }
  const tick = () => { if (raf || !scene) return; raf = requestAnimationFrame(() => { raf = 0; if (!scene) return; render(); if (idle && visible) tick(); }); };
  const length = () => { const [a, b] = pts.map(p => s3.point(scene, ...p)); return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); };
  function measure(list, m) {
    pts = list; press(pre, m ? $(`[data-n="${m[0]}"]`, pre) : null);
    if (pts.length === 2) { const d = meters(length()); tape.textContent = d; read.replaceChildren(...(m ? [m[0] + ': ', bold(d), ' from the predicted depth, ', bold(meters(m[6])), ' from LiDAR.'] : ['Distance between the two points: ', bold(d), ', from the predicted depth alone.'])); }
    else read.textContent = pts.length ? 'Now click the second point.' : HOW;
    tick();
  }
  async function load(k) {
    const my = ++token; msg.hidden = false; msg.textContent = 'Loading the scene…';
    try {
      if (!s3) s3 = new Scene3D(cv, magma); const [z, photo] = await Promise.all([depthOf(k), photoOf(k)]); if (my !== token) return;
      if (scene) s3.free(scene); scene = s3.make(frame(k), z, photo, {step: small.matches ? 2 : 1, far: 48}); key = k; home(); msg.hidden = true;
      pre.replaceChildren(...D.measure[k].map(m => { const b = html('button', {type: 'button', textContent: m[0]}); b.dataset.n = m[0]; b.addEventListener('click', () => { stop(); measure([[m[1], m[2]], [m[3], m[4]]], m); }); return b; }));
      const m = D.measure[k][0]; measure([[m[1], m[2]], [m[3], m[4]]], m);
    } catch (e) { console.warn(e); failed = true; msg.hidden = false; msg.textContent = s3 ? 'The scene could not be loaded.' : 'This browser does not support WebGL 2.'; }
  }
  const turn = (a, b) => { stop(); yaw = clamp(yaw + a, -.5, .42); pitch = clamp(pitch + b, .04, .55); tick(); };
  const at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  let last = null, moved = 0, ask = 0; const touches = new Map();
  cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); touches.set(e.pointerId, e); last = e; moved = 0; hover.hidden = true; });
  cv.addEventListener('pointermove', e => {
    if (!scene) return;
    if (!touches.has(e.pointerId)) {
      if (e.pointerType !== 'mouse' || ask) return; const [x, y] = at(e);
      ask = requestAnimationFrame(() => { ask = 0; if (touches.size) return; const p = s3.pick(scene, x, y, 7); if (!p) { hover.hidden = true; return; } hover.textContent = Math.hypot(...s3.point(scene, ...p)).toFixed(1) + ' m away'; pos(hover, clamp(x, 50, cv.clientWidth - 50), y - 24); }); return;
    }
    moved += Math.abs(e.clientX - last.clientX) + Math.abs(e.clientY - last.clientY);
    if (touches.size === 2) { const o = [...touches.values()].find(t => t.pointerId !== e.pointerId), p = touches.get(e.pointerId), g = t => Math.hypot(t.clientX - o.clientX, t.clientY - o.clientY); stop(); zoom = clamp(zoom * g(p) / Math.max(1, g(e)), .35, 2.2); tick(); }
    else if (moved > 5) { cv.classList.add('turn'); turn((e.clientX - last.clientX) * .005, (e.clientY - last.clientY) * .005); }
    touches.set(e.pointerId, e); last = e;
  });
  cv.addEventListener('pointerup', e => {
    if (scene && touches.size === 1 && moved <= 5) { stop(); render(); const p = s3.pick(scene, ...at(e), 12); if (p) measure(pts.length === 1 ? [pts[0], p] : [p]); }
  });
  for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, e => { touches.delete(e.pointerId); last = [...touches.values()][0]; cv.classList.remove('turn'); });
  cv.addEventListener('pointerleave', () => { hover.hidden = true; });
  cv.addEventListener('wheel', e => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); stop(); zoom = clamp(zoom * Math.exp(e.deltaY * .004), .35, 2.2); tick(); }, {passive: false});
  cv.addEventListener('keydown', e => {
    const m = {ArrowLeft: [-.08, 0], ArrowRight: [.08, 0], ArrowUp: [0, .06], ArrowDown: [0, -.06]}[e.key];
    if (m) { e.preventDefault(); turn(...m); } else if ('+=-'.includes(e.key)) { stop(); zoom = clamp(zoom * (e.key === '-' ? 1.12 : .89), .35, 2.2); tick(); }
  });
  bR.addEventListener('click', () => { radar = !radar; bR.setAttribute('aria-pressed', radar); tick(); });
  bD.addEventListener('click', () => { tint = !tint; bD.setAttribute('aria-pressed', tint); tick(); });
  $('#pc-reset').addEventListener('click', () => { home(); measure([]); });
  for (const k in DIST) { const b = html('button', {type: 'button', textContent: NAMES[k]}); b.addEventListener('click', () => { press(sets, b); load(k); }); sets.append(b); }
  press(sets, sets.firstChild);
  new IntersectionObserver(es => { visible = es[es.length - 1].isIntersecting; if (visible && !failed) tick(); }).observe(cv);
  new ResizeObserver(tick).observe(cv);
  near(cv, () => load(Object.keys(DIST)[0]));
})();

/* ---------- belief explorer ---------- */
(() => {
  const B = D.belief, f = frame(B.key), stage = $('#xp-stage'), over = $('#xp-over'), read = $('#xp-read'), img = $('img', stage);
  const PRE = {A: [1005, 107], B: [1005, 191]}, logz = B.bins.map(Math.log);
  let raw = null, lidar = null, stride = 8, [u, v] = PRE.A, preset = 'A';
  stage.style.setProperty('--mx', 580);
  const Z0 = Math.log(2), Z1 = Math.log(80), X = (l, w) => (l - Z0) / (Z1 - Z0) * w;
  const cell = () => { const s = B.strides[stride]; return {s, r: Math.min(s.rows - 1, Math.floor(v / stride)), c: Math.floor(u / stride)}; };
  const dist = (s, off, r, c) => { const o = off + (r * s.cols + c) * 128, p = new Float64Array(128); let t = 0; for (let k = 0; k < 128; k++) t += p[k] = (raw[o + k] / 255) ** 2; return p.map(x => x / (t || 1)); };
  const mean = p => Math.exp(p.reduce((a, x, k) => a + x * logz[k], 0));
  const returns = c => f.radar.filter(r => Math.floor(r[0] / stride) === c);
  function ctx(cv) {
    const w = cv.clientWidth, h = cv.clientHeight, q = Math.min(2, devicePixelRatio || 1);
    if (cv.width !== Math.round(w * q) || cv.height !== Math.round(h * q)) { cv.width = Math.round(w * q); cv.height = Math.round(h * q); }
    const g = cv.getContext('2d'); g.setTransform(q, 0, 0, q, 0, 0); g.clearRect(0, 0, w, h); g.font = '13px "Source Sans 3",sans-serif'; return {g, w, h};
  }
  function axis(g, x0, w, h, top) {
    g.fillStyle = C.ink2; g.strokeStyle = C.line; g.lineWidth = 1; g.textAlign = 'center';
    for (const z of [2, 5, 10, 20, 50]) { const x = Math.round(x0 + X(Math.log(z), w)) + .5; g.beginPath(); g.moveTo(x, top); g.lineTo(x, h); g.stroke(); g.textAlign = z === 2 && !x0 ? 'left' : 'center'; g.fillText(z, z === 2 && !x0 ? 0 : x, h + 17); }
    g.textAlign = 'right'; g.fillText('Depth (m)', x0 + w, h + 33);
  }
  const RAMP = [[255, 255, 255], [243, 221, 164], [211, 155, 31], [98, 62, 0]];
  const gold = t => { const x = clamp(t, 0, 1) * 3, i = Math.min(2, Math.floor(x)); return RAMP[i].map((a, k) => a + (RAMP[i + 1][k] - a) * (x - i)); };
  const lines = (g, c, x0, w, y0, y1) => { g.strokeStyle = C.radar; g.lineWidth = 1.5; for (const r of returns(c)) { const x = x0 + X(Math.log(r[2]), w); if (x < x0 || x > x0 + w) continue; g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y1); g.stroke(); } };
  function slice(cv, off) {
    const {g, w, h} = ctx(cv), H = h - 38, {s, r, c} = cell(), im = new ImageData(128, s.rows);
    for (let y = 0; y < s.rows; y++) for (let k = 0; k < 128; k++) { const q = raw[off + (y * s.cols + c) * 128 + k] / 255, i = (y * 128 + k) * 4; im.data.set(gold(q / .6), i); im.data[i + 3] = 255; }
    const t = html('canvas', {width: 128, height: s.rows}); t.getContext('2d').putImageData(im, 0, 0);
    const step = (logz[127] - logz[0]) / 127, a = X(logz[0] - step / 2, w), b = X(logz[127] + step / 2, w), sy = H / 300;
    g.save(); g.beginPath(); g.rect(0, 0, w, H); g.clip(); g.imageSmoothingEnabled = false; g.drawImage(t, a, 0, b - a, s.rows * stride * sy); g.restore();
    axis(g, 0, w, H, H); g.strokeStyle = '#b9c0c9'; g.strokeRect(.5, .5, w - 1, H - 1);
    lines(g, c, 0, w, 0, H); g.fillStyle = C.ink;
    for (let y = 0; y < 300; y++) for (let x = c * stride; x < (c + 1) * stride; x++) { const d = lidar[y * 1280 + x]; if (d) { const q = X(Math.log(d / 100), w); if (q > 0 && q < w) { g.beginPath(); g.arc(q, (y + .5) * sy, 1.6, 0, 7); g.fill(); } } }
    g.strokeStyle = C.ink; g.lineWidth = 1.5; g.strokeRect(1, r * stride * sy, w - 2, Math.max(4, stride * sy));
  }
  function nearestLidar() {
    let best = 0, bd = 82;
    for (let y = Math.max(0, v - 9); y <= Math.min(299, v + 9); y++) for (let x = Math.max(0, u - 9); x <= Math.min(1279, u + 9); x++) { const d = lidar[y * 1280 + x], q = (x - u) ** 2 + (y - v) ** 2; if (d && q < bd) { bd = q; best = d / 100; } }
    return best;
  }
  function curve(cv, a, b, ref) {
    const {g, w, h} = ctx(cv), H = h - 38, L = 34, W = w - L, top = 8, peak = Math.max(...a, ...b), ymax = peak > .72 ? 1 : peak > .36 ? .75 : .375, Y = p => H - p / ymax * (H - top);
    axis(g, L, W, H, top); g.textAlign = 'right'; g.fillStyle = C.ink2;
    for (const t of ymax === 1 ? [0, .5, 1] : ymax === .75 ? [0, .25, .5, .75] : [0, .1, .2, .3]) { const y = Math.round(Y(t)) + .5; g.strokeStyle = t ? C.line : C.ink2; g.lineWidth = 1; g.beginPath(); g.moveTo(L, y); g.lineTo(w, y); g.stroke(); g.fillText(t, L - 7, y + 4); }
    g.save(); g.beginPath(); g.rect(L, 0, W, H + 1); g.clip();
    const path = p => { g.beginPath(); p.forEach((q, k) => g[k ? 'lineTo' : 'moveTo'](L + X(logz[k], W), Y(q))); };
    path(b); g.lineTo(L + X(logz[127], W), H); g.lineTo(L + X(logz[0], W), H); g.fillStyle = 'rgba(211,155,31,.16)'; g.fill();
    g.lineJoin = 'round'; path(b); g.strokeStyle = C.belief; g.lineWidth = 2.5; g.stroke();
    path(a); g.strokeStyle = C.grey; g.lineWidth = 2; g.setLineDash([5, 4]); g.stroke(); g.setLineDash([]);
    lines(g, cell().c, L, W, top, H); g.restore();
    if (ref) { const x = L + X(Math.log(ref), W); if (x > L && x < w) { g.fillStyle = '#fff'; g.beginPath(); g.arc(x, H, 7, 0, 7); g.fill(); g.fillStyle = C.ink; g.beginPath(); g.arc(x, H, 5, 0, 7); g.fill(); } }
  }
  function overlay() {
    over.replaceChildren(); const k = 1280 / (img.getBoundingClientRect().width || 1280), {r, c} = cell();
    el('rect', {x: c * stride, y: 0, width: stride, height: 300, fill: 'rgba(255,255,255,.34)'}, over);
    for (const p of f.radar) { const on = Math.floor(p[0] / stride) === c; el('circle', {cx: p[0], cy: p[1], r: (on ? 5 : 2.6) * k, fill: C.radar, stroke: '#fff', 'stroke-width': (on ? 1.8 : .8) * k, opacity: on ? 1 : .75}, over); }
    el('rect', {x: c * stride - k, y: r * stride - k, width: stride + 2 * k, height: stride + 2 * k, fill: 'none', stroke: '#fff', 'stroke-width': 4.5 * k}, over);
    el('rect', {x: c * stride - k, y: r * stride - k, width: stride + 2 * k, height: stride + 2 * k, fill: C.belief, 'fill-opacity': .5, stroke: C.ink, 'stroke-width': 1.8 * k}, over);
    for (const n in PRE) { const [x, y] = PRE[n]; el('path', {d: `M${x + 7 * k} ${y}H${x + 22 * k}`, stroke: '#fff', 'stroke-width': 2 * k}, over); el('circle', {cx: x + 31 * k, cy: y, r: 11 * k, fill: C.ink, stroke: '#fff', 'stroke-width': 1.8 * k}, over); el('text', {x: x + 31 * k, y: y + 4.8 * k, 'text-anchor': 'middle', fill: '#fff', 'font-size': 14 * k, 'font-weight': 700, 'font-family': 'inherit'}, over, n); }
  }
  function draw() {
    overlay(); if (!raw) return;
    const {s, r, c} = cell(), a = dist(s, s.before, r, c), b = dist(s, s.after, r, c), ref = nearestLidar(), ret = returns(c), m = x => x.toFixed(1) + '\u00a0m';
    slice($('#xp-before'), s.before); slice($('#xp-after'), s.after); curve($('#xp-curve'), a, b, ref);
    const bold = t => html('b', {textContent: t}), out = ['Mean depth ', bold(`${m(mean(a))} before, ${m(mean(b))} after`), ref ? '; LiDAR ' : '; no LiDAR reference here', ...(ref ? [bold(m(ref))] : []), '. '];
    if (ret.length) {
      const z = ret.reduce((p, q) => Math.abs(Math.log(q[2]) - Math.log(ref || mean(b))) < Math.abs(Math.log(p[2]) - Math.log(ref || mean(b))) ? q : p)[2];
      const mass = p => p.reduce((t, x, k) => t + (Math.abs(logz[k] - Math.log(z)) < Math.log(1.1) ? x : 0), 0), pc = x => x < .005 ? '<1%' : Math.round(x * 100) + '%';
      out.push(`Probability within 10% of the ${ret.length > 1 ? 'closest of ' + ret.length + ' returns' : 'return'} (${m(z)}): `, bold(`${pc(mass(a))} before, ${pc(mass(b))} after`), '.');
    } else out.push('No radar return falls in this column.');
    read.replaceChildren(...out);
  }
  let queued = 0; const later = () => { cancelAnimationFrame(queued); queued = requestAnimationFrame(draw); };
  function pick(x, y) { u = clamp(Math.round(x), 0, 1279); v = clamp(Math.round(y), 0, 299); preset = Object.keys(PRE).find(n => PRE[n][0] === u && PRE[n][1] === v); press($('#xp-presets'), preset && $(`#xp-presets [data-p=${preset}]`)); later(); }
  const at = e => { const r = img.getBoundingClientRect(); pick((e.clientX - r.left) / r.width * 1280, (e.clientY - r.top) / r.height * 300); };
  stage.addEventListener('pointerdown', at); stage.addEventListener('pointermove', e => { if (e.buttons) at(e); });
  stage.addEventListener('keydown', e => { const m = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[e.key]; if (m) { e.preventDefault(); pick(u + m[0] * stride, v + m[1] * stride); } });
  for (const id of ['#xp-before', '#xp-after']) { const row = e => { const r = e.target.getBoundingClientRect(); pick(u, (e.clientY - r.top) / (r.height - 38) * 300); }; $(id).addEventListener('pointerdown', row); $(id).addEventListener('pointermove', e => { if (e.buttons) row(e); }); }
  onButton($('#xp-presets'), b => pick(...PRE[b.dataset.p]));
  onButton($('#xp-stride'), b => { stride = +b.dataset.s; press($('#xp-stride'), b); later(); });
  new ResizeObserver(later).observe(stage);
  near(stage, () => unpack('static/data/belief.bin').then(b => { raw = b; lidar = d16(b, B.lidar, 1280, 300); draw(); document.fonts.ready.then(draw); }, () => { read.textContent = 'The belief data could not be loaded. Panel (c) of the method figure shows the same two pixels.'; }));
})();

/* ---------- charts ---------- */
const DS = {nuscenes: 'nuScenes', zju: 'ZJU-4DRadarCam', vod: 'View-of-Delft'};
const LEGEND = {
  shuffle: [['SemoDepth', C.image], ['VeroDepth', C.radar]], fusion: [['Raster fusion', C.grey], ['Column-wise verification', C.belief], ['Grid feature fusion', C.grid], ['VeroDepth', C.radar]],
  robust: [['SemoDepth', C.image], ['VeroDepth', C.radar]],
  latency: [['JustDepth', C.grey], ['SemoDepth', C.image], ['VeroDepth and VeroDepth-Lite', C.radar]],
};
$$('[data-legend]').forEach(n => n.append(...LEGEND[n.dataset.legend].map(([t, c]) => { const k = html('i', {className: 'k'}); k.style.background = c; return html('span', {}, k, t); })));
$('[data-legend=robust]').append(html('span', {}, html('i', {className: 'k ln blue dash'}), 'SemoDepth with the full, clean scan'));
const num = (x, d = 1) => x.toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d}), signed = (x, d = 1) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(d) + '%';
const table = (head, rows) => html('details', {}, html('summary', {textContent: 'Show values'}), html('div', {className: 'scrollx'}, html('table', {}, html('thead', {}, html('tr', {}, ...head.map(t => html('th', {scope: 'col', textContent: t})))), html('tbody', {}, ...rows.map(r => html('tr', {}, ...r.map((t, i) => html(i ? 'td' : 'th', {textContent: t}))))))));
const live = (host, draw) => { const plot = host; let w = 0; new ResizeObserver(() => { const n = Math.round(plot.clientWidth); if (n && n !== w) { w = n; draw(n); } }).observe(plot); };

function bars(id, series, groups, [lo, hi], ticks, digits) {
  const host = $(id), body = html('div'); host.append(body, table(['Dataset', ...series.map(s => s[0])], groups.map(g => [g[0], ...g[1].map(v => signed(v, 2))])));
  live(body, W => {
    const L = 118, R = hi > 5 ? 52 : 12, bh = 17, gap = 2, gg = 24, H = groups.length * (series.length * (bh + gap) + gg), x = v => L + (v - lo) / (hi - lo) * (W - L - R);
    const svg = el('svg', {width: W, height: H + 24, viewBox: `0 0 ${W} ${H + 24}`});
    for (const t of ticks) { el('path', {d: `M${Math.round(x(t)) + .5} 0V${H}`, stroke: t ? C.line : C.ink2}, svg); el('text', {x: x(t), y: H + 18, 'text-anchor': 'middle'}, svg, t < 0 ? `−${-t}%` : t + '%'); }
    groups.forEach(([name, vals], i) => {
      const y0 = gg / 2 + i * (series.length * (bh + gap) + gg); el('text', {x: L - 14, y: y0 + series.length * (bh + gap) / 2 + 4, 'text-anchor': 'end'}, svg, name);
      vals.forEach((v, j) => {
        const y = y0 + j * (bh + gap), a = x(0), b = x(v), s = Math.sign(b - a) || 1, len = Math.max(1.5, Math.abs(b - a)), r = Math.min(4, len / 2), g = el('g', {}, svg);
        el('rect', {x: L - 6, y: y - 1, width: W - L, height: bh + 2, fill: 'transparent'}, g);
        el('path', {d: `M${a} ${y}h${s * (len - r)}q${s * r} 0 ${s * r} ${r}v${bh - 2 * r}q0 ${r} ${-s * r} ${r}h${-s * (len - r)}z`, fill: series[j][1]}, g);
        const out = s < 0 && b - 48 < L - 6;
        el('text', {class: 'v', x: a + s * (len + 7), y: y + bh / 2 + 4.6, 'text-anchor': s < 0 && !out ? 'end' : 'start'}, g, signed(v, Math.abs(v) < .1 ? 2 : 1));
        hint(g, `${name}\n${series[j][0]}: ${signed(v, 2)}`);
      });
    });
    body.replaceChildren(svg);
  });
}
bars('#chart-shuffle', LEGEND.shuffle, [['nuScenes', [.04, 18.47]], ['ZJU', [.04, 7.21]], ['View-of-Delft', [.07, 16.94]]], [0, 20], [0, 5, 10, 15, 20]);
const MAE = {nuScenes: [957.3, 948.5, 885.0, 872.1, 862.5], ZJU: [1069.0, 1073.0, 1042.6, 1040.4, 1026.2], 'View-of-Delft': [2832.2, 2830.5, 2755.5, 2717.1, 2568.8]};
bars('#chart-fusion', LEGEND.fusion, Object.entries(MAE).map(([k, [c, ...v]]) => [k, v.map(x => (x / c - 1) * 100)]), [-13, 3], [-12, -9, -6, -3, 0, 3]);

const LAT = {
  nuscenes: [[0, 80], [0, 20, 40, 60, 80], [700, 2000], [800, 1200, 1600, 2000], [[9.37, 1800.6], [22.50, 1284.6], [73.28, 862.5], [22.74, 876.2]]],
  zju: [[0, 25], [0, 5, 10, 15, 20, 25], [980, 1240], [1000, 1100, 1200], [[7.61, 1198.5], [16.65, 1137.2], [20.10, 1026.2], [11.23, 1020.2]]],
  vod: [[0, 70], [0, 20, 40, 60], [2500, 2900], [2500, 2600, 2700, 2800, 2900], [[8.99, 2825.3], [21.74, 2741.4], [59.98, 2568.8], [19.13, 2581.0]]],
};
const MODELS = [['JustDepth', C.grey], ['SemoDepth', C.image], ['VeroDepth', C.radar], ['VeroDepth-Lite', C.radar]];
function frameAxes(W, H, X, xt, Y, yt, xlab, xf = t => t) {
  const L = 46, T = 22, svg = el('svg', {width: W, height: H + 62, viewBox: `0 0 ${W} ${H + 62}`}), x = v => L + (v - X[0]) / (X[1] - X[0]) * (W - L - 14), y = v => T + H - (v - Y[0]) / (Y[1] - Y[0]) * H;
  for (const t of yt) { el('path', {d: `M${L} ${Math.round(y(t)) + .5}H${W}`, stroke: C.line}, svg); el('text', {x: L - 8, y: y(t) + 4.5, 'text-anchor': 'end'}, svg, num(t, 0)); }
  el('path', {d: `M${L} ${T + H + .5}H${W}`, stroke: C.ink2}, svg);
  for (const t of xt) el('text', {x: x(t), y: T + H + 18, 'text-anchor': 'middle'}, svg, xf(t));
  el('text', {x: W, y: T + H + 36, 'text-anchor': 'end'}, svg, xlab); el('text', {x: 0, y: 10}, svg, 'MAE (mm)');
  return {svg, x, y, L, T};
}
for (const k in LAT) {
  const [X, xt, Y, yt, pts] = LAT[k], body = html('div', {className: 'plot'}), fig = html('figure', {className: 'chart'}, html('h3', {textContent: DS[k]}), body); $('#chart-latency').append(fig);
  live(body, W => {
    const {svg, x, y} = frameAxes(W, 190, X, xt, Y, yt, 'Latency (ms)');
    pts.forEach(([a, b], i) => {
      const g = el('g', {}, svg), px = x(a), py = y(b); el('circle', {cx: px, cy: py, r: 14, fill: 'transparent'}, g); el('circle', {cx: px, cy: py, r: 6, fill: MODELS[i][1], stroke: '#fff', 'stroke-width': 2}, g);
      const lite = i === 3, right = !lite && px < W * .62; el('text', {class: i > 1 ? 'v' : '', x: right ? px + 11 : px, y: right ? py + 4.5 : lite ? py + 21 : py - 13, 'text-anchor': right ? 'start' : px > W - 50 ? 'end' : 'middle'}, g, MODELS[i][0]);
      hint(g, `${MODELS[i][0]}, ${DS[k]}\n${a.toFixed(2)} ms\nMAE ${num(b)} mm`);
    });
    body.replaceChildren(svg);
  });
}
$('#chart-latency').after(table(['Model', ...Object.values(DS).flatMap(d => [d + ' ms', 'MAE (mm)'])], MODELS.map(([n], i) => [n, ...Object.values(LAT).flatMap(v => [v[4][i][0].toFixed(2), num(v[4][i][1])])])));

const ROB = {"nuscenes":{"retained":{"x":[0,10,25,50,75,100],"semo":[1327.4,1296.6,1290.4,1286.7,1285.4,1284.6],"vero":[1125.8,1044.8,979.3,918.7,885.4,862.5]},"noise":{"x":[0,0.5,1,2,3,5],"semo":[1284.6,1284.6,1284.6,1284.6,1284.6,1284.6],"vero":[862.5,864.1,868.7,882.3,898.4,928.9]}},"zju":{"retained":{"x":[0,10,25,50,75,100],"semo":[1028.0,890.3,889.9,889.7,889.6,889.6],"vero":[860.7,834.2,819.9,810.6,806.9,805.3]},"noise":{"x":[0,0.5,1,2,3,5],"semo":[889.6,889.6,889.6,889.7,889.7,889.7],"vero":[805.3,817.3,830.6,845.6,853.7,863.3]}},"vod":{"retained":{"x":[0,10,25,50,75,100],"semo":[2878.8,2834.4,2798.4,2771.1,2757.9,2749.4],"vero":[2849.3,2710.4,2609.7,2528.8,2487.4,2460.1]},"noise":{"x":[0,0.5,1,2,3,5],"semo":[2749.4,2749.4,2749.4,2749.4,2749.5,2749.5],"vero":[2460.1,2472.3,2495.3,2544.0,2588.4,2662.0]}}};
const ROBY = {nuscenes: [[800, 1400], [800, 1000, 1200, 1400]], zju: [[780, 1060], [800, 900, 1000]], vod: [[2400, 2900], [2400, 2600, 2800]]};
let rob = 'retained'; const redraw = [];
for (const k in ROB) {
  const body = html('div', {className: 'plot'}); $('#chart-robust').append(html('figure', {className: 'chart'}, html('h3', {textContent: DS[k]}), body)); let W = 0;
  const draw = () => {
    if (!W) return; const d = ROB[k][rob], ret = rob === 'retained', {svg, x, y, L, T} = frameAxes(W, 190, ret ? [0, 100] : [0, 5], ret ? [0, 25, 50, 75, 100] : [0, 1, 2, 3, 4, 5], ...ROBY[k], ret ? 'Returns kept (%)' : 'Noise standard deviation (m)');
    const full = y(ROB[k].retained.semo[5]); el('path', {d: `M${L} ${full}H${W}`, stroke: C.image, 'stroke-width': 1.5, 'stroke-dasharray': '6 5'}, svg);
    for (const [key, c] of [['semo', C.image], ['vero', C.radar]]) { el('path', {d: 'M' + d.x.map((a, i) => `${x(a)} ${y(d[key][i])}`).join('L'), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-linejoin': 'round'}, svg); d.x.forEach((a, i) => el('circle', {cx: x(a), cy: y(d[key][i]), r: 4, fill: c, stroke: '#fff', 'stroke-width': 1.5}, svg)); }
    d.x.forEach((a, i) => { const l = i ? (x(d.x[i - 1]) + x(a)) / 2 : L, r = i < 5 ? (x(a) + x(d.x[i + 1])) / 2 : W, g = el('g', {}, svg); el('rect', {x: l, y: T, width: r - l, height: 190, fill: 'transparent'}, g); hint(g, `${ret ? a + '% of returns kept' : a + ' m noise'}\nSemoDepth ${num(d.semo[i])} mm\nVeroDepth ${num(d.vero[i])} mm`); });
    body.replaceChildren(svg);
  };
  redraw.push(draw); live(body, w => { W = w; draw(); });
}
const robTable = html('div'); $('#chart-robust').after(robTable);
function robust() { redraw.forEach(f => f()); robTable.replaceChildren(table([rob === 'retained' ? 'Returns kept (%)' : 'Noise (m)', ...Object.values(DS).flatMap(d => [d + ' SemoDepth', 'VeroDepth'])], ROB.zju[rob].x.map((a, i) => [String(a), ...Object.values(ROB).flatMap(d => [num(d[rob].semo[i]), num(d[rob].vero[i])])]))); }
robust(); onButton($('#rob-sets'), b => { rob = b.dataset.r; press($('#rob-sets'), b); hideTip(); robust(); });

/* ---------- all methods as bars, tables, video, BibTeX ---------- */
(() => {
  const race = $('#race'), sets = $('#tbl-sets'), caps = $('#race-cap'); let set = 'nuscenes', cap = 2, started = reduced.matches || !!TEST;
  function draw() {
    $$('[data-table]').forEach(t => { t.hidden = t.dataset.table !== set; });
    const rows = $$(`[data-table=${set}] tbody tr`).map(r => { const c = [...r.children].map(x => x.textContent); return {name: c[0].replace(/[†‡§]/, ''), venue: c[1], v: +c[2 + cap * 2], ours: r.classList.contains('ours')}; });
    const max = Math.max(...rows.map(r => r.v)), semo = rows.find(r => r.name === 'SemoDepth').v;
    while (race.children.length > rows.length) race.lastChild.remove();
    while (race.children.length < rows.length) race.append(html('div', {}, html('span', {className: 'who'}), html('span', {className: 'track'}, html('i'), html('b'), html('em'))));
    rows.forEach((r, i) => {
      const n = race.children[i], [bar, val, gain] = $('.track', n).children; n.className = 'lane' + (r.ours ? ' ours' : r.name === 'SemoDepth' ? ' semo' : '');
      $('.who', n).replaceChildren(r.name, html('small', {textContent: r.venue})); val.textContent = num(r.v) + ' mm'; gain.textContent = r.ours ? `${signed((r.v / semo - 1) * 100)} vs. SemoDepth` : '';
      bar.style.setProperty('--v', started ? r.v / max : 0);
    });
  }
  draw(); near(race, () => { started = true; requestAnimationFrame(() => requestAnimationFrame(draw)); }, '0px 0px -15% 0px');
  onButton(sets, b => { press(sets, b); set = b.dataset.t; draw(); });
  onButton(caps, b => { press(caps, b); cap = +b.dataset.c; draw(); });
})();
$('#copy').addEventListener('click', async e => {
  const b = e.currentTarget;
  try { await navigator.clipboard.writeText($('#bib').textContent); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren($('#bib')); b.textContent = 'Selected'; }
  setTimeout(() => { b.textContent = 'Copy'; }, 1800);
});

/* ---------- looping clip: loaded near the viewport, played only while visible ---------- */
(() => {
  const v = $('#clip'), btn = $('#clip-play'); let want = !reduced.matches, seen = false;
  const sync = () => { btn.textContent = want ? 'Pause' : 'Play'; if (want && seen) { if (!v.getAttribute('src')) v.src = 'static/video/forest-walk.mp4'; v.play().catch(e => { if (e.name === 'NotAllowedError') { want = false; btn.textContent = 'Play'; } }); } else v.pause(); };
  btn.addEventListener('click', () => { want = !want; sync(); });
  new IntersectionObserver(es => { seen = es[es.length - 1].isIntersecting; sync(); }, {threshold: .15}).observe(v);
})();
})();
