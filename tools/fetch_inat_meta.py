"""Ask the public iNaturalist API which cat and dog photos carry an open licence (CC0 or CC BY).
Writes one row per photo. About 1 request a second, as iNaturalist asks."""
import json, time, sys, requests
out = sys.argv[1]
rows = []
s = requests.Session(); s.headers['User-Agent'] = 'open-licence-photo-list/1.0'
for species, taxon in (('cat', 118552), ('dog', 47144)):
    for lic in ('cc0', 'cc-by'):
        above, n = 0, 0
        while True:
            r = s.get('https://api.inaturalist.org/v1/observations', params=dict(
                taxon_id=taxon, photo_license=lic, per_page=200, order='asc', order_by='id', id_above=above), timeout=60)
            if r.status_code == 429: time.sleep(20); continue
            r.raise_for_status(); res = r.json()['results']
            if not res: break
            for o in res:
                above = o['id']
                ann = {a['controlled_attribute_id']: a['controlled_value_id'] for a in o.get('annotations', [])}
                for p in o['photos']:
                    if p.get('license_code') not in ('cc0', 'cc-by'): continue
                    d = p.get('original_dimensions') or {}
                    rows.append(dict(obs=o['id'], photo=p['id'], species=species, licence=p['license_code'],
                        by=p.get('attribution', ''), user=o['user']['id'], url=p['url'], w=d.get('width'), h=d.get('height'),
                        dead=ann.get(17) == 19, alive=ann.get(17) == 18, evidence=ann.get(22), place=(o.get('place_guess') or '')[-40:]))
            n += len(res); time.sleep(0.6)
        print(species, lic, n, len(rows), flush=True)
seen = {}
for r in rows: seen[r['photo']] = r
json.dump(list(seen.values()), open(out, 'w'))
print('photos', len(seen))
