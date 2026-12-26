import { load, open, see, rank, closeness, unpack, shrink } from './model.js';
import { T } from './i18n.js';
import { read, payLink } from './store.js';

const $ = (id) => document.getElementById(id), q = new URLSearchParams(location.search);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, wait = (ms) => new Promise((r) => setTimeout(r, calm ? 0 : ms));
let lang = localStorage.kembarLang === 'ms' ? 'ms' : 'en', shop, mine, now, busy = 0, photo, seen;
const t = (k, v = {}) => T[lang][k].replace(/\{(\w)\}/g, (_, x) => v[x] ?? '');
const money = (n) => `${shop.shelter.currency} ${Number(n).toLocaleString('en')}`;
if (q.has('embed')) document.documentElement.classList.add('embed');

async function shelter() {
  if (q.get('shelter') === 'mine') {
    const s = await read();
    if (s?.animals?.length) { mine = true; for (const a of s.animals) a.src = URL.createObjectURL(a.blob); return s; }
  }
  const base = new URL(q.has('herd') && /^[\w-]+$/.test(q.get('herd')) ? `${q.get('herd')}/` : 'demo/', document.baseURI);
  const r = await fetch(new URL('shelter.json', base)), s = await r.json();
  for (const a of s.animals) a.src = new URL(a.photo, base).href;
  return s;
}

function words() {
  document.documentElement.lang = lang; $('lang').textContent = t('lang'); $('lang').setAttribute('aria-label', lang === 'en' ? 'Bahasa Melayu' : 'English');
  for (const e of document.querySelectorAll('[data-t]')) e.textContent = t(e.dataset.t);
  $('demoNote').textContent = shop?.demo ? t('demo') : shop?.shelter.name ?? '';
  if (now) show(now, true);
}
$('lang').onclick = () => { lang = lang === 'en' ? 'ms' : 'en'; localStorage.kembarLang = lang; if (!now) { reset(); say(''); } words(); };

const say = (s, state) => { $('status').textContent = s; if (state) $('stage').dataset.state = state; };
/** Shows the animal, not the street: moves and enlarges the photo around it. `size` is the animal's share of the shorter side. */
const zoom = (a) => Math.min(1.8, Math.max(1, .95 / (a.size || 1)));
const focus = (img, a) => { const p = `${a.focus[0] * 100}% ${a.focus[1] * 100}%`; img.src = a.src; img.style.objectPosition = p; img.style.transformOrigin = p; img.style.transform = `scale(${zoom(a)})`; };

async function take(file) {
  const me = ++busy; $('fix').hidden = true; $('result').hidden = true; now = null;
  let src;
  try { src = await open(file); } catch { say(t('bad'), 'start'); reset(); return; }
  if (me !== busy) return;
  // The whole photo first, so that the visitor sees where the pet was found.
  const side = Math.min(src.width, src.height), view = shrink(src, (src.width - side) / 2, (src.height - side) / 2, side, side, 720);
  const c = $('me'); c.width = c.height = 720; c.getContext('2d').drawImage(view, 0, 0); c.hidden = false; $('slot').hidden = true;
  say(t('load'), 'look'); $('prog').hidden = false;
  try { await load((v) => { $('prog').value = v; }); } catch { if (me === busy) { $('prog').hidden = true; say(t('fail'), 'start'); retry(file); } return; }
  if (me !== busy) return;
  $('prog').hidden = true; say(t('look')); await wait(60);
  const r = await see(src); if (me !== busy) return;
  cells(r, src, side); await wait(700); if (me !== busy) return;
  if (!r.isPet) { say(t('nopet')); offer(() => match(r, src, me)); return; }
  await match(r, src, me);
}
function cells(r, src, side) {
  const top = Math.max(...r.map), ox = (src.width - side) / 2, oy = (src.height - side) / 2;
  $('cells').replaceChildren(...Array.from({ length: 49 }, (_, i) => {
    const e = document.createElement('i'), x = Math.floor((ox + (i % 7 + .5) / 7 * side) / src.width * 7), y = Math.floor((oy + ((i / 7 | 0) + .5) / 7 * side) / src.height * 7);
    requestAnimationFrame(() => { e.style.opacity = r.isPet ? Math.min(.85, r.map[y * 7 + x] / top) : 0; }); return e;
  }));
}
async function match(r, src, me) {
  $('fix').hidden = true;
  const best = rank(r.looks, r.species, shop.animals), kind = t(r.species);
  if (!best.length) { say(t('none', { s: kind })); offer(); return; }
  say(t('found', { s: kind }));
  photo = shrink(src, ...cut(r.box, src), 720); seen = r;
  // a short look through the others, ending on the twin
  const others = best.slice(1).sort(() => Math.random() - .5).slice(0, 9);
  await Promise.all([best[0], ...others].map(({ a }) => { const i = new Image(); i.src = a.src; return i.decode().catch(() => {}); }));
  for (const [i, o] of others.entries()) { if (me !== busy) return; focus($('twin'), o.a); await wait(90 + i * 22); }
  if (me !== busy) return;
  $('cells').replaceChildren(); $('me').getContext('2d').drawImage(photo, 0, 0);
  show({ pick: best[0], best, species: r.species }); $('stage').dataset.state = 'done'; say(''); $('meet').focus({ preventScroll: true });
}
/** a square inside the photo around the pet */
function cut(b, src) { const s = Math.min(Math.max(b.w, b.h), src.width, src.height), x = Math.min(Math.max(b.x + (b.w - s) / 2, 0), src.width - s), y = Math.min(Math.max(b.y + (b.h - s) / 2, 0), src.height - s); return [x, y, s, s]; }

function show(n, textOnly) {
  now = n; const { a, cos } = n.pick, kind = t(n.species), s = shop.shelter;
  if (!textOnly) focus($('twin'), a);
  $('twin').alt = a.name; $('twinTag').replaceChildren(a.name, Object.assign(document.createElement('span'), { textContent: t('twin') })); $('meet').textContent = t('meet', { n: a.name, s: kind });
  $('close').textContent = t('close', { p: closeness(cos, n.species) }); $('story').textContent = a.story;
  $('need').textContent = `${t('needs', { n: a.name })}: ${a.need}`; $('raised').textContent = t('of', { r: money(a.raised), g: money(a.goal) }); $('fill').style.width = `${Math.min(100, a.raised / a.goal * 100)}%`;
  $('giveT').textContent = t('give', { n: a.name }); $('goes').textContent = t('goes', { s: s.name });
  const old = document.querySelector('[name=gift]:checked')?.value;
  $('gifts').replaceChildren(...s.gifts.map(([v, what], i) => { const l = document.createElement('label'), inp = Object.assign(document.createElement('input'), { type: 'radio', name: 'gift', value: v, checked: old ? old == v : i === 1 || s.gifts.length === 1 }), sp = document.createElement('span'), b = document.createElement('b'), e = document.createElement('em'); b.textContent = money(v); e.textContent = what; sp.append(b, e); l.append(inp, sp); return l; }));
  button();
  $('more').replaceChildren(...n.best.filter((o) => o !== n.pick).slice(0, 3).map((o) => { const b = document.createElement('button'), i = new Image(); b.type = 'button'; focus(i, o.a); i.alt = ''; const f = document.createElement('span'); f.append(i); b.append(f, o.a.name); b.onclick = () => { show({ ...now, pick: o }); scrollTo({ top: 0, behavior: 'smooth' }); }; return b; }));
  $('result').hidden = false;
}
const gift = () => Number(document.querySelector('[name=gift]:checked')?.value ?? 0), often = () => document.querySelector('[name=often]:checked').value;
function button() { $('go').textContent = t('go', { a: money(gift()), n: now.pick.a.name }) + (often() === 'month' ? ` · ${t('month').toLowerCase()}` : ''); }
$('give').oninput = button;

function offer(anyway) {
  const row = [[t('again'), () => { reset(); $('file').click(); }]]; if (anyway) row.push([t('anyway'), anyway]);
  buttons(row);
}
const retry = (file) => buttons([[lang === 'en' ? 'Try again' : 'Cuba lagi', () => take(file)]]);
function buttons(row) { $('fix').replaceChildren(...row.map(([s, f]) => { const b = document.createElement('button'); b.className = 'quiet'; b.type = 'button'; b.textContent = s; b.onclick = f; return b; })); $('fix').hidden = false; }
function reset() { busy++; now = null; $('me').hidden = true; $('slot').hidden = false; $('cells').replaceChildren(); $('fix').hidden = true; $('prog').hidden = true; $('result').hidden = true; $('stage').dataset.state = 'start'; $('file').value = ''; $('twinTag').textContent = ''; }
$('again').onclick = () => { reset(); say(''); scrollTo({ top: 0 }); };

$('give').onsubmit = (e) => {
  e.preventDefault(); const link = payLink(shop.shelter.pay), a = money(gift());
  $('payH').textContent = link ? shop.shelter.name : t('payh'); $('payP').textContent = link ? t('leave', { d: link.hostname }) : t('payp'); $('payGo').textContent = link ? t('open') : t('paygo', { a });
  $('payGo').onclick = () => { $('pay').close(); if (link) window.open(link, '_blank', 'noopener'); else thanks(a); }; $('pay').showModal();
};
$('payNo').onclick = () => $('pay').close(); $('thNo').onclick = () => $('thanks').close();

async function thanks(a) {
  const n = now.pick.a; $('thH').textContent = t('thanks', { n: n.name }); $('thP').textContent = t('thanksp', { a });
  $('share').textContent = navigator.canShare ? t('share') : t('save'); $('thanks').showModal(); await card(n);
}
async function card(n) {
  const c = $('card'), g = c.getContext('2d'), i = new Image(); i.src = n.src; await i.decode();
  g.fillStyle = '#2a1650'; g.fillRect(0, 0, 1080, 1350);
  g.save(); g.beginPath(); g.rect(540, 250, 540, 720); g.clip();
  const k = Math.max(540 / i.width, 720 / i.height) * Math.min(1.3, zoom(n)), w = i.width * k, h = i.height * k; g.drawImage(i, 540 + (540 - w) * n.focus[0], 250 + (720 - h) * n.focus[1], w, h); g.restore();
  // the visitor's half keeps its proportions
  g.save(); g.beginPath(); g.rect(0, 250, 540, 720); g.clip(); g.drawImage(photo, -90, 250, 720, 720); g.restore();
  await document.fonts.load('800 80px Bric'); g.textBaseline = 'top'; g.fillStyle = '#fff'; g.font = '800 84px Bric, sans-serif'; g.fillText(t('card1', { s: t(now.species) }).replace(/^./, (x) => x.toUpperCase()), 60, 90, 960);
  g.fillStyle = '#ffb21a'; g.font = '700 50px Bric, sans-serif'; g.fillText(n.name, 60, 1015); g.fillStyle = '#fff'; g.font = '500 44px Bric, sans-serif'; g.fillText(t('card2'), 60, 1080, 960);
  g.fillStyle = '#cbb8ef'; g.font = '500 34px Bric, sans-serif'; g.fillText(t('find') + (/^(localhost|127\.)/.test(location.host) ? '' : `: ${location.host}${location.pathname.replace(/index\.html$/, '')}`), 60, 1220, 960);
}
const save = (blob, name) => { const u = URL.createObjectURL(blob), l = Object.assign(document.createElement('a'), { href: u, download: name }); l.click(); setTimeout(() => URL.revokeObjectURL(u), 5000); };
$('share').onclick = () => $('card').toBlob(async (b) => {
  const f = new File([b], 'twins.png', { type: 'image/png' });
  if (navigator.canShare?.({ files: [f] })) { try { await navigator.share({ files: [f], text: t('card1', { s: t(now.species) }), url: location.href.split('?')[0] }); return; } catch (e) { if (e.name === 'AbortError') return; } }
  save(f, f.name);
});
$('remind').onclick = () => {
  const d = new Date(); d.setMonth(d.getMonth() + 1); const s = d.toISOString().slice(0, 10).replaceAll('-', ''), n = now.pick.a.name.replace(/[\\;,\n]/g, ' ');
  save(new Blob([['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//Kembar//EN', 'BEGIN:VEVENT', `UID:${Date.now()}@kembar`, `DTSTAMP:${s}T080000Z`, `DTSTART;VALUE=DATE:${s}`, 'RRULE:FREQ=MONTHLY', `SUMMARY:${t('give', { n })}`, `DESCRIPTION:${location.href.split('?')[0]}`, 'END:VEVENT', 'END:VCALENDAR'].join('\r\n')], { type: 'text/calendar' }), 'twin.ics');
};

const slot = $('slot');
$('file').onchange = (e) => e.target.files[0] && take(e.target.files[0]);
slot.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } };
for (const n of ['dragover', 'dragleave', 'drop']) addEventListener(n, (e) => { e.preventDefault(); slot.classList.toggle('over', n === 'dragover'); if (n === 'drop' && e.dataTransfer.files[0]) take(e.dataTransfer.files[0]); });

try {
  shop = await shelter(); words();
  const idle = shop.animals.slice().sort(() => Math.random() - .5); let k = 0;
  focus($('twin'), idle[0]);
  if (!calm) setInterval(() => { if ($('stage').dataset.state !== 'start' || document.hidden) return; const n = idle[++k % idle.length], i = new Image(); i.src = n.src; i.decode().then(() => { if ($('stage').dataset.state === 'start') focus($('twin'), n); }).catch(() => {}); }, 1900);
  $('samples').append(...['657', '1077', '507', '1180', '1365', '1400'].map((n, i) => { const b = document.createElement('button'), m = new Image(); b.type = 'button'; b.setAttribute('aria-label', `${t(i < 3 ? 'cat' : 'dog')} ${i % 3 + 1}`); m.src = `demo/try/${n}.webp`; m.alt = ''; b.append(m); b.onclick = async () => take(await (await fetch(m.src)).blob()); return b; }));
} catch { say(lang === 'en' ? 'The shelter list could not be loaded. Please reload the page.' : 'Senarai pusat perlindungan gagal dimuatkan. Sila muat semula.'); }
if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js');
