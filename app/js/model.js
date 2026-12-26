// The model runs here, in the visitor's browser. No photo is ever sent anywhere.
const here = new URL('..', import.meta.url);
let session, meta, ort, loading;

async function bytes(path, onPart) {
  const r = await fetch(new URL(path, here));
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  const reader = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; onPart?.(n); }
  let blob = new Blob(parts);
  // Some hosts unpack .gz by themselves: look at the first two bytes instead of trusting headers.
  const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  if (head[0] === 0x1f && head[1] === 0x8b) blob = await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).blob();
  return blob.arrayBuffer();
}

export function load(onProgress = () => {}) {
  loading ??= (async () => {
    const got = [0, 0];
    const tell = (i) => (n) => { got[i] = n; onProgress(Math.min(1, (got[0] + got[1]) / meta.download)); };
    meta = await (await fetch(new URL('model/meta.json', here))).json();
    ort = await import('../vendor/ort.wasm.min.mjs');
    const [wasm, net] = await Promise.all([bytes('vendor/ort-wasm-simd-threaded.wasm.gz', tell(0)), bytes('model/kembar.onnx.gz', tell(1))]);
    ort.env.wasm.wasmBinary = wasm;
    ort.env.wasm.wasmPaths = { mjs: new URL('vendor/ort-wasm-simd-threaded.mjs', here).href };
    ort.env.wasm.numThreads = 1; // static hosts do not send the headers that threads need
    session = await ort.InferenceSession.create(new Uint8Array(net), { executionProviders: ['wasm'] });
    onProgress(1);
    return meta;
  })().catch((e) => { loading = undefined; throw e; });
  return loading;
}

export async function open(file) {
  try { return await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch { throw Object.assign(new Error('unreadable'), { code: 'unreadable' }); }
}

/** Shrinks in halves, so that large phone photos do not turn into noise. */
export function shrink(src, x, y, w, h, tw, th = tw) {
  let c = document.createElement('canvas'), cw = Math.max(tw, Math.min(w, 1800)), ch = Math.max(th, Math.round(h * cw / w));
  c.width = cw; c.height = ch;
  let g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high'; g.drawImage(src, x, y, w, h, 0, 0, cw, ch);
  while (cw !== tw || ch !== th) {
    const nw = Math.max(tw, cw >> 1), nh = Math.max(th, ch >> 1), d = document.createElement('canvas');
    d.width = nw; d.height = nh; g = d.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high';
    g.drawImage(c, 0, 0, cw, ch, 0, 0, nw, nh); c = d; cw = nw; ch = nh;
  }
  return c;
}

async function run(src, x, y, w, h) {
  const px = shrink(src, x, y, w, h, 224).getContext('2d').getImageData(0, 0, 224, 224).data, t = new Float32Array(3 * 224 * 224), N = 224 * 224;
  for (let i = 0; i < N; i++) { t[i] = px[i * 4] / 255; t[N + i] = px[i * 4 + 1] / 255; t[2 * N + i] = px[i * 4 + 2] / 255; }
  const o = await session.run({ photo: new ort.Tensor('float32', t, [1, 3, 224, 224]) });
  return { looks: unit(o.looks.data), where: Array.from(o.where.data, (v) => 1 / (1 + Math.exp(-v))), kind: Array.from(o.kind.data) };
}
const unit = (v) => { const n = Math.hypot(...v) || 1; return Float32Array.from(v, (x) => x / n); };

/** Two looks: first the whole photo to find the pet, then only the part with the pet. */
export async function see(src) {
  await load();
  const W = src.width, H = src.height, a = await run(src, 0, 0, W, H), top = Math.max(...a.where);
  let box = { x: 0, y: 0, w: W, h: H };
  if (top >= .3) {
    let x0 = 7, y0 = 7, x1 = 0, y1 = 0;
    a.where.forEach((v, i) => { if (v > .5 * top) { const x = i % 7, y = i / 7 | 0; x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1); y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1); } });
    const s = Math.min(Math.max((x1 - x0) / 7 * W, (y1 - y0) / 7 * H) * 1.15, Math.max(W, H)), w = Math.min(s, W), h = Math.min(s, H);
    const cx = (x0 + x1) / 14 * W, cy = (y0 + y1) / 14 * H;
    box = { x: Math.min(Math.max(cx - w / 2, 0), W - w), y: Math.min(Math.max(cy - h / 2, 0), H - h), w, h };
  }
  const b = await run(src, box.x, box.y, box.w, box.h);
  const kind = a.kind.map((v, i) => (v + b.kind[i]) / 2), pet = kind[0] + kind[1];
  return { looks: b.looks, box, map: a.where, species: kind[0] >= kind[1] ? 'cat' : 'dog', pet, isPet: pet >= meta.petThreshold };
}

const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
export const unpack = (s) => unit(new Int8Array(b64(s).buffer));
export const pack = (v) => btoa(String.fromCharCode(...new Uint8Array(Int8Array.from(v, (x) => Math.round(x * 127)).buffer)));
export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/** Of 100 random pairs of different animals of this kind, how many look less alike? */
export function closeness(cos, species) {
  const q = meta.quantiles[species]; let i = 0;
  while (i < 100 && cos > q[i]) i++;
  return Math.min(99, i);
}
/** Closest first; when two are nearly equal, the one with the bigger open need. Animals whose goal is reached step back. */
export function rank(me, species, animals) {
  return animals.filter((a) => a.species === species && (a.goal <= 0 || a.raised < a.goal)).map((a) => {
    const cos = dot(me, a.vec ??= unpack(a.looks)), open = a.goal > 0 ? 1 - Math.min(1, a.raised / a.goal) : 0;
    return { a, cos, score: cos + meta.needWeight * open };
  }).sort((p, q) => q.score - p.score);
}
