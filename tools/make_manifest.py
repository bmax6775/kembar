"""Choose the photos: two per animal for training and testing, single CC0 photos as candidates for the demo shelter."""
import json, csv, collections, random
rows = [r for r in json.load(open('.cache/inat/meta.json')) if not r['dead'] and r['evidence'] in (None, 24)]
by = collections.defaultdict(list)
for r in rows: by[r['obs']].append(r)
rng = random.Random(7); users = collections.Counter(); pairs = []; demo = []
obs = sorted(by); rng.shuffle(obs)
for o in obs:
    g = by[o]; u = g[0]['user']
    if len(g) >= 2 and users[u] < 25:            # nobody's photos may dominate
        users[u] += 1; pairs += [g[0], g[-1]]
    elif len(g) == 1 and g[0]['licence'] == 'cc0' and users[('d', u)] < 30:
        users[('d', u)] += 1; demo.append(g[0])
def split(u):                                     # by photographer, so no home or street is in two parts
    x = random.Random(f'kembar{u}').random(); return 'train' if x < .5 else 'val' if x < .65 else 'test'
import os; os.makedirs('notebook/data', exist_ok=True)
with open('.cache/inat_pairs.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow('animal photo species licence photographer credit split'.split())
    for r in pairs: w.writerow([r['obs'], r['photo'], r['species'], r['licence'], r['user'], r['by'], split(r['user'])])
json.dump(demo, open('.cache/inat/demo_candidates.json', 'w'))
ext = {r['photo']: r['url'].rsplit('.', 1)[1] for r in pairs + demo}
json.dump(ext, open('.cache/inat/ext.json', 'w'))
print(len(pairs)//2, 'animals', len(demo), 'demo candidates', collections.Counter(split(r['user']) for r in pairs[::2]), collections.Counter(ext.values()))
