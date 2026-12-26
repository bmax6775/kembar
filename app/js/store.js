// The shelter that was set up on this device. Kept in the browser only.
const db = () => new Promise((ok, no) => { const r = indexedDB.open('kembar', 1); r.onupgradeneeded = () => r.result.createObjectStore('s'); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
const act = async (mode, f) => { const d = await db(); return new Promise((ok, no) => { const q = f(d.transaction('s', mode).objectStore('s')); q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); }); };
export const save = (v) => act('readwrite', (s) => s.put(v, 'mine'));
export const read = () => act('readonly', (s) => s.get('mine'));
export const clear = () => act('readwrite', (s) => s.delete('mine'));

/** Only https links, and the visitor always sees where they lead. */
export function payLink(s) { try { const u = new URL(s); return u.protocol === 'https:' && u.hostname.includes('.') ? u : null; } catch { return null; } }

/** A plain ZIP without compression (photos are compressed already). */
export function zip(files) {
  const T = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n; });
  const crc = (b) => { let c = -1; for (const x of b) c = T[(c ^ x) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; };
  const out = [], dir = []; let at = 0;
  for (const [name, data] of files) {
    const n = new TextEncoder().encode(name), c = crc(data), h = new DataView(new ArrayBuffer(30)), d = new DataView(new ArrayBuffer(46));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x800, true); h.setUint16(12, 33, true); h.setUint32(14, c, true); h.setUint32(18, data.length, true); h.setUint32(22, data.length, true); h.setUint16(26, n.length, true);
    d.setUint32(0, 0x02014b50, true); d.setUint16(4, 20, true); d.setUint16(6, 20, true); d.setUint16(8, 0x800, true); d.setUint16(14, 33, true); d.setUint32(16, c, true); d.setUint32(20, data.length, true); d.setUint32(24, data.length, true); d.setUint16(28, n.length, true); d.setUint32(42, at, true);
    out.push(h.buffer, n, data); dir.push(d.buffer, n); at += 30 + n.length + data.length;
  }
  const size = dir.reduce((s, x) => s + x.byteLength, 0), e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, size, true); e.setUint32(16, at, true);
  return new Blob([...out, ...dir, e.buffer], { type: 'application/zip' });
}
