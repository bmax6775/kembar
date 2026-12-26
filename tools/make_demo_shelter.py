"""Build the demo shelter: 64 CC0 photos of real street and home animals, with INVENTED names and needs."""
import json, random, base64, sys
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image, ImageOps
CATS = [1131,598,227,824,147,826,921,1590,1212,39,719,1655,591,498,1103,66,1369,765,1640,831,1165,1471,925,971,1373,257,478,1342,1209,768,1544,668]
DOGS = [1116,770,544,1650,139,7,1260,1005,1307,1411,316,1273,1585,930,1353,456,1331,1051,1109,648,1277,993,1253,1185,1434,1490,1491,301,1188,639,662,545]
TRY = [(657,'cat'),(1077,'cat'),(507,'cat'),(1180,'dog'),(1365,'dog'),(1400,'dog')]
CN = 'Kelabu Mendung Belang Salji Cendol Tompok Teh Oyen Kopi Mango Vanilla Arang Pasir Sago Domino Kunyit Kuih Satay Daun Malam Susu Harimau Batik Lada Rotan Bulan Asap Halia Melati Bintang Kicap Oren'.split()
DN = 'Butter Singa Serigala Kabus Roti Beruang Awan Milo Lemang Joget Gelap Karamel Senyum Boba Rambut Hitam Gebu Komet Kancil Mata Pandan Kacang Riang Titik Senja Biskut Jagung Gula Ranger Tango Emas Hujan'.split()
NEED = [('Food for a month', 90), ('Food for two months', 180), ('Soft food while recovering', 120), ('Special diet for a month', 150)]
CS = ['Sleeps in the food bowl if you let it happen.', 'Hides for ten minutes, then sits on your foot.', 'Talks back. Always.', 'Will trade a head bump for a biscuit.', 'Watches rain like television.', 'Has one favourite box and defends it.', 'Purrs before you even touch.', 'Greets every visitor at the gate.']
DS = ['Carries a stick everywhere, just in case.', 'Leans on people. Heavily.', 'Knows the sound of the biscuit tin from anywhere.', 'Slow to trust, then never leaves your side.', 'Runs in circles when the leash comes out.', 'Sits politely and stares at your lunch.', 'Sings along with ambulances.', 'Thinks every puddle is a pool.']
D = json.load(open('.cache/inat/demo_candidates.json')); out = Path('app/demo'); (out / 'photos').mkdir(parents=True, exist_ok=True)
s = ort.InferenceSession('app/model/kembar.onnx'); r = random.Random(11)
def run(im): return s.run(None, {'photo': (np.asarray(im.resize((224, 224), Image.BICUBIC), dtype='float32') / 255).transpose(2, 0, 1)[None]})
def box(w):
    p = 1 / (1 + np.exp(-w)); 
    if p.max() < .3: return 0, 0, 1, 1
    ys, xs = np.where(p > .5 * p.max()); return xs.min() / 7, ys.min() / 7, (xs.max() + 1) / 7, (ys.max() + 1) / 7
def view(im):
    b = box(run(im)[1][0]); w, h = im.size; q = min(max((b[2] - b[0]) * w, (b[3] - b[1]) * h) * 1.15, max(w, h)); sx, sy = min(q, w), min(q, h)
    x = min(max((b[0] + b[2]) / 2 * w - sx / 2, 0), w - sx); y = min(max((b[1] + b[3]) / 2 * h - sy / 2, 0), h - sy); return (x, y, sx, sy), run(im.crop((int(x), int(y), int(x + sx), int(y + sy))))
an = []; tiles = []
for ids, names, stories, sp in ((CATS, CN, CS, 'cat'), (DOGS, DN, DS, 'dog')):
    for i, n in zip(ids, names):
        im = ImageOps.exif_transpose(Image.open(f".cache/inat/img/{D[i]['photo']}.jpg")).convert('RGB'); v, (e, w, k) = view(im); e = e[0] / np.linalg.norm(e[0])
        q = np.round(e * 127).astype('int8'); f = f'{n.lower()}.webp'; im.save(out / 'photos' / f, quality=80); t, g = r.choice(NEED)
        if k[0].argmax() != (sp == 'dog'): print('check', n, sp, k)
        an.append(dict(id=n.lower(), name=n, species=sp, photo=f'photos/{f}', focus=[round((v[0] + v[2] / 2) / im.size[0], 3), round((v[1] + v[3] / 2) / im.size[1], 3)], size=round(max(v[2], v[3]) / min(im.size), 3), story=r.choice(stories), need=t, goal=g, raised=int(g * r.choice([0, .1, .2, .3, .45, .6, .75, .85])), looks=base64.b64encode(q.tobytes()).decode(), credit=f"iNaturalist photo {D[i]['photo']}, CC0")); tiles.append((im, n))
json.dump(dict(version=1, demo=True, shelter=dict(name='Rumah Ekor', place='Demo shelter', about='An invented shelter for this demo.', currency='RM', pay='', gifts=[[5, "one day of food"], [15, "three days of food"], [50, "a big step to the goal"]]), animals=an), open(out / 'shelter.json', 'w'), indent=1)
(out / 'try').mkdir(exist_ok=True); tr = []
for i, sp in TRY:
    im = ImageOps.exif_transpose(Image.open(f".cache/inat/img/{D[i]['photo']}.jpg")).convert('RGB'); im.save(out / f'try/{i}.webp', quality=80); tr.append(f'demo/try/{i}.webp')
print(len(an), tr)
