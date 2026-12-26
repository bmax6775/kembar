import { load, open, see, pack, shrink } from './model.js';
import { save, read, clear, payLink, zip } from './store.js';
const $ = (id) => document.getElementById(id), f = $('shop');
let S = (await read().catch(() => null)) ?? { version: 1, demo: false, shelter: { name: '', place: '', currency: 'RM', pay: '', gifts: [[5, 'one day of food'], [15, 'three days of food']] }, animals: [] };
const s = S.shelter;
f.name.value = s.name; f.currency.value = s.currency; f.pay.value = s.pay; [f.g1.value, f.w1.value] = s.gifts[0]; [f.g2.value, f.w2.value] = s.gifts[1] ?? ['', ''];

const FILES = ['index.html', 'credits.html', 'icon.svg', 'sw.js', 'css/style.css', 'js/app.js', 'js/model.js', 'js/i18n.js', 'js/store.js', 'model/meta.json', 'model/kembar.onnx.gz', 'vendor/ort.wasm.min.mjs', 'vendor/ort-wasm-simd-threaded.mjs', 'vendor/ort-wasm-simd-threaded.wasm.gz', 'vendor/bricolage.woff2', ...['657', '1077', '507', '1180', '1365', '1400'].map((n) => `demo/try/${n}.webp`)];
let timer;
function keep() {
  s.name = f.name.value.trim(); s.currency = f.currency.value; s.pay = f.pay.value.trim();
  s.gifts = [[+f.g1.value, f.w1.value.trim()], [+f.g2.value, f.w2.value.trim()]].filter(([v]) => v > 0);
  const badPay = s.pay && !payLink(s.pay), usable = S.animals.filter((a) => a.name.trim()), todo = [!s.name && 'a shelter name', !s.gifts.length && 'a gift amount', !usable.length && 'one animal with a name', badPay && 'a complete payment address'].filter(Boolean);
  $('payErr').hidden = !badPay; $('test').disabled = $('zip').disabled = todo.length > 0; $('todo').textContent = todo.length ? `Still needed: ${todo.join(', ')}.` : s.pay ? '' : 'Without a payment page, gifts are only simulated.';
  clearTimeout(timer); timer = setTimeout(() => save(S).catch(() => { $('todo').textContent = 'This browser does not allow saving. Download the folder before you close the page.'; }), 250);
}
f.oninput = keep; f.onsubmit = (e) => e.preventDefault();

function row(a) {
  const d = document.createElement('article'); d.className = 'pet';
  const i = new Image(); i.src = URL.createObjectURL(a.blob); i.alt = ''; i.style.objectPosition = `${a.focus[0] * 100}% ${a.focus[1] * 100}%`;
  const box = document.createElement('div'); box.className = 'fields';
  const add = (label, key, type, cls, extra = {}) => { const l = document.createElement('label'); l.className = cls; l.textContent = label; const e = Object.assign(document.createElement('input'), { type, value: a[key], ...extra }); e.oninput = () => { a[key] = type === 'number' ? Math.max(0, +e.value || 0) : e.value; keep(); }; l.append(e); box.append(l); return e; };
  const p = document.createElement('p'); p.className = `wide ${a.sure ? 'ok' : 'bad'}`; p.textContent = a.sure ? `Looks good: a ${a.species}` : `No clear ${a.species} found. A closer photo will match better.`; box.append(p);
  add('Name', 'name', 'text', 's2', { maxLength: 30 });
  const l = document.createElement('label'), k = document.createElement('select'); l.className = 's2'; l.textContent = 'Kind'; for (const v of ['cat', 'dog']) k.append(new Option(v, v, false, v === a.species)); k.onchange = () => { a.species = k.value; keep(); }; l.append(k); box.append(l);
  add('One line about them', 'story', 'text', 'wide', { maxLength: 120 }); add('Needs money for', 'need', 'text', 's2', { maxLength: 50 }); add('Goal', 'goal', 'number', '', { min: 1 }); add('Raised', 'raised', 'number', '', { min: 0 });
  const x = document.createElement('button'); x.className = 'quiet'; x.textContent = 'Remove'; x.onclick = () => { S.animals.splice(S.animals.indexOf(a), 1); d.remove(); keep(); }; box.append(x);
  d.append(i, box); $('pets').append(d);
}
async function take(list) {
  const all = [...list].filter((x) => x.type.startsWith('image/')); let bad = [], n = 0; if (!all.length) return;
  $('status').textContent = 'Fetching the matcher, once only';
  try { await load((v) => { $('status').textContent = `Fetching the matcher, once only: ${Math.round(v * 100)}%`; }); } catch { $('status').textContent = 'The matcher could not load. Check the connection and add the photos again.'; return; }
  for (const file of all) {
    $('status').textContent = `Reading photo ${++n} of ${all.length}`;
    try {
      const im = await open(file), r = await see(im), k = Math.min(1, 900 / Math.max(im.width, im.height)), c = shrink(im, 0, 0, im.width, im.height, Math.round(im.width * k), Math.round(im.height * k));
      const blob = await new Promise((ok) => c.toBlob(ok, 'image/jpeg', .84)); // re-encoding also removes the place where the photo was taken
      const a = { id: crypto.randomUUID().slice(0, 8), name: file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').replace(/^(img|dsc|pxl|photo|whatsapp image).*$/i, '').slice(0, 30), species: r.species, sure: r.isPet, story: '', need: 'Food for a month', goal: 100, raised: 0, focus: [(r.box.x + r.box.w / 2) / im.width, (r.box.y + r.box.h / 2) / im.height].map((v) => +v.toFixed(3)), size: +(Math.max(r.box.w, r.box.h) / Math.min(im.width, im.height)).toFixed(3), looks: pack(r.looks), blob };
      S.animals.push(a); row(a);
    } catch { bad.push(file.name); }
    await new Promise((ok) => setTimeout(ok));
  }
  $('status').textContent = bad.length ? `Could not open: ${bad.join(', ')}` : `${all.length} photo${all.length > 1 ? 's' : ''} ready. Give each animal a name.`; $('files').value = ''; keep();
}
$('files').onchange = (e) => take(e.target.files);
$('slot').onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('files').click(); } };
for (const n of ['dragover', 'dragleave', 'drop']) addEventListener(n, (e) => { e.preventDefault(); $('slot').classList.toggle('over', n === 'dragover'); if (n === 'drop') take(e.dataTransfer.files); });
$('test').onclick = async () => { await save(S); location.href = './?shelter=mine'; };
$('wipe').onclick = async () => { if (confirm('Delete the shelter and all animals from this browser? A folder you downloaded stays.')) { await clear(); location.reload(); } };
$('zip').onclick = async () => {
  $('zip').disabled = true; $('todo').textContent = 'Packing the folder';
  try {
    const files = await Promise.all(FILES.map(async (p) => { const r = await fetch(p); if (!r.ok) throw new Error(p); return [p, new Uint8Array(await r.arrayBuffer())]; })), animals = [];
    for (const { blob, sure, src, vec, ...a } of S.animals) if (a.name.trim()) { a.photo = `photos/${a.id}.jpg`; animals.push(a); files.push([`demo/${a.photo}`, new Uint8Array(await blob.arrayBuffer())]); }
    files.push(['demo/shelter.json', new TextEncoder().encode(JSON.stringify({ ...S, animals }, null, 1))]);
    const u = URL.createObjectURL(zip(files)); Object.assign(document.createElement('a'), { href: u, download: 'kembar-page.zip' }).click(); setTimeout(() => URL.revokeObjectURL(u), 9000); $('todo').textContent = '';
  } catch { $('todo').textContent = 'The folder could not be packed. Reload the page and try again.'; }
  keep();
};
S.animals.forEach(row); keep();
