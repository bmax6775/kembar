// Keeps the matcher on the device, so a second visit costs no data and works without a connection.
const C = 'kembar-2'; // raise this number whenever app/model changes, so that nobody mixes an old model with new animals
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(caches.keys().then((k) => Promise.all(k.filter((x) => x !== C).map((x) => caches.delete(x)))).then(() => clients.claim())));
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url); if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  const keep = async () => { const r = await fetch(e.request); if (r.ok) (await caches.open(C)).put(e.request, r.clone()); return r; };
  // big files: from the device first. Everything else: fresh first, so that amounts raised are current.
  e.respondWith(/\/(vendor|model|photos|try)\//.test(u.pathname) ? caches.match(e.request).then((r) => r || keep()) : keep().catch(() => caches.match(e.request)));
});
