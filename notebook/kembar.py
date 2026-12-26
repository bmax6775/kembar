# %% [markdown]
# # Kembar: which shelter animal looks like *your* pet?
#
# This notebook trains and tests the model behind **Kembar** ("twin" in Malay), a fundraising page that runs entirely in the visitor's browser. The visitor shows a photo of their own cat or dog; the model finds the shelter animal that looks most like it; the visitor buys their pet's twin a meal.
#
# **What you will see**
# 1. A trap: an untouched network seems to recognise the same animal in two photos. Hide the animal, and it still "recognises" it. It was looking at the street.
# 2. A fair test, where the place cannot help.
# 3. One small network, trained for three jobs: find the pet, tell cat / dog / neither, and describe its looks in 128 numbers.
# 4. Results on photographers and breeds the model has never seen, against four baselines, with confidence intervals.
# 5. Does matching spread attention over many shelter animals, or do a few win everything?
# 6. Where it fails.
#
# **Data** (all allow commercial use): photos of real street and home animals from iNaturalist under CC0 or CC BY (credits per photo in `photos.csv`), the Oxford-IIIT Pet Dataset (CC BY-SA 4.0), Caltech-101 (CC BY 4.0). No PetFinder.my data is used, and PetFinder.my was never queried.

# %%
import os, sys, json, math, time, random, pickle, tarfile, zipfile, io, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageEnhance, ImageFile
from scipy import ndimage
for pkg in ('timm', 'onnx', 'onnxruntime', 'onnxscript'):
    try: __import__(pkg)
    except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)
import timm, torchvision, onnx, onnxruntime as ort
ImageFile.LOAD_TRUNCATED_IMAGES = True
T0 = time.time()
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
WORK = Path(os.environ.get('KEMBAR_CACHE') or ('/kaggle/temp/kembar_cache' if Path('/kaggle/working').exists() else 'kembar_cache')); WORK.mkdir(parents=True, exist_ok=True)   # downloads stay out of Kaggle's saved output
OUT = Path(os.environ.get('KEMBAR_OUT', 'kembar_out')); OUT.mkdir(exist_ok=True)
LIST = next(p for p in [Path('data/photos.csv'), *Path('/kaggle/input').glob('**/photos.csv')] if p.exists())
POOL = ThreadPoolExecutor(5); R = {}          # R collects every number quoted in the writeup
random.seed(0); np.random.seed(0); torch.manual_seed(0)
print(DEV, torch.__version__, LIST)

# %% [markdown]
# ## 1. The photos
# `photos.csv` lists 1,364 animals with **two different photos each**, taken by many photographers, plus 608 outdoor photos without a visible pet that serve as new backgrounds. How the list was made (scripts in `tools/`): all open-licence cat and dog observations on iNaturalist; dead animals, tracks and near-identical burst photos removed; at most 25 animals per photographer; kept only when a segmentation network found the right kind of animal in both photos.
#
# The split is **by photographer**, so no garden or street appears in two parts.

# %%
df = pd.read_csv(LIST); pairs = df[df.role == 'pair'].reset_index(drop=True)
A = pairs.iloc[::2].reset_index(drop=True); assert (A.animal.values == pairs.animal.values[1::2]).all()
SPLIT = A.split.to_numpy(object); DOG = (A.species == 'dog').to_numpy()
who = {s: set(A.photographer[A.split == s]) for s in ('train', 'val', 'test')}
assert not (who['train'] & who['test'] or who['train'] & who['val'] or who['val'] & who['test'])
display(A.groupby(['split', 'species']).size().unstack())
R['animals'] = {s: int((SPLIT == s).sum()) for s in who}; R['photographers'] = {s: len(who[s]) for s in who}

(WORK / 'inat/img').mkdir(parents=True, exist_ok=True)
def fetch(k, ext):
    p = WORK / f'inat/img/{k}.jpg'
    for t in range(4):
        if p.exists(): return p
        try:
            r = requests.get(f'https://inaturalist-open-data.s3.amazonaws.com/photos/{k}/medium.{ext}', timeout=30)
            if r.ok: p.write_bytes(r.content)
        except requests.RequestException: time.sleep(1 + t)
    raise RuntimeError(f'photo {k} could not be loaded')
with ThreadPoolExecutor(24) as ex: list(ex.map(fetch, df.photo, df.ext))
def big(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for t in range(4):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(path, 'wb') as f:
                    for c in r.iter_content(1 << 20): f.write(c)
            return
        except requests.RequestException:
            if t == 3: raise
            time.sleep(5 * (t + 1))
for n in ('images', 'annotations'):
    if not (WORK / f'oxford/{n}').exists():
        big(f'https://thor.robots.ox.ac.uk/pets/{n}.tar.gz', WORK / f'oxford/{n}.tar.gz')
        tarfile.open(WORK / f'oxford/{n}.tar.gz').extractall(WORK / 'oxford', filter='data')
if not (WORK / 'caltech/101_ObjectCategories').exists():
    big('https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1', WORK / 'caltech/c.zip')
    z = zipfile.ZipFile(WORK / 'caltech/c.zip')
    tarfile.open(fileobj=io.BytesIO(z.read('caltech-101/101_ObjectCategories.tar.gz'))).extractall(WORK / 'caltech', filter='data')
print('photos ready', round(time.time() - T0), 's')

# %% [markdown]
# ## 2. Cutting the animals out
# An independent segmentation network (torchvision DeepLabV3) cuts every animal out of its photo. It is used only to build training pictures and the fair test; the app does not need it.

# %%
def rgb(p): return ImageOps.exif_transpose(Image.open(p)).convert('RGB')
def photo(i): return rgb(WORK / f'inat/img/{pairs.photo[i]}.jpg')
cf = WORK / 'cutouts.pkl'
if not cf.exists():
    seg = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT').eval().to(DEV)
    mu, sd = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)
    def rd(i): im = photo(i); return im, (torch.tensor(np.asarray(im.resize((320, 320), Image.BILINEAR))).permute(2, 0, 1) / 255 - mu) / sd
    cut = {}
    for s in range(0, len(pairs), 16):
        b = list(range(s, min(s + 16, len(pairs)))); r = list(POOL.map(rd, b))
        with torch.no_grad(): o = seg(torch.stack([q[1] for q in r]).to(DEV))['out'].softmax(1)
        for i, (im, _), q in zip(b, r, (o[:, 8] + o[:, 12]).cpu().numpy()):
            lab, n = ndimage.label(q > .5); size = np.bincount(lab.ravel(), minlength=2); size[0] = 0; k = lab == size.argmax()
            ys, xs = np.where(k); w, h = im.size
            box = (int(xs.min() / 320 * w), int(ys.min() / 320 * h), int((xs.max() + 1) / 320 * w), int((ys.max() + 1) / 320 * h))
            a = Image.fromarray((np.where(k, q, 0) * 255).astype('uint8')).resize(im.size, Image.BILINEAR).crop(box); c = im.crop(box); f = min(1, 224 / max(c.size))
            c, a = [x.resize((max(1, round(c.size[0] * f)), max(1, round(c.size[1] * f))), Image.BICUBIC) for x in (c, a)]
            cut[i] = (np.dstack([np.asarray(c), np.asarray(a)]), box, im.size)
    pickle.dump(cut, open(cf, 'wb')); del seg
CUT = pickle.load(open(cf, 'rb'))

rows = [l.split() for l in open(WORK / 'oxford/annotations/list.txt') if l[0] != '#']
OX = pd.DataFrame([(a, int(b) - 1, int(c) - 1) for a, b, c, _ in rows], columns=['name', 'breed', 'species'])
rng = random.Random(5); HELD = set(rng.sample(sorted(OX.breed[OX.species == 0].unique()), 4) + rng.sample(sorted(OX.breed[OX.species == 1].unique()), 8))
def oxcut(n):
    try:
        im = Image.open(WORK / f'oxford/images/{n}.jpg').convert('RGB'); t = np.asarray(Image.open(WORK / f'oxford/annotations/trimaps/{n}.png'))
        m = t != 2; ys, xs = np.where(m)
        if t.shape != im.size[::-1] or len(ys) < 400: return None
        b = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; c = im.crop(b); a = Image.fromarray((m * 255).astype('uint8')).crop(b); f = min(1, 224 / max(c.size))
        c, a = [x.resize((max(1, round(c.size[0] * f)), max(1, round(c.size[1] * f))), Image.BICUBIC) for x in (c, a)]
        return np.dstack([np.asarray(c), np.asarray(a)]), b
    except OSError: return None
def square(im, b, pad=1.15):
    """square cut around a box, kept inside the photo"""
    w, h = im.size; s = min(max(b[2] - b[0], b[3] - b[1]) * pad, max(w, h)); sx, sy = min(s, w), min(s, h)
    x = min(max((b[0] + b[2]) / 2 - sx / 2, 0), w - sx); y = min(max((b[1] + b[3]) / 2 - sy / 2, 0), h - sy)
    return im.crop((int(x), int(y), int(x + sx), int(y + sy))).resize((224, 224), Image.BICUBIC)
oc = list(POOL.map(oxcut, OX.name)); keep = [i for i, x in enumerate(oc) if x]; OX = OX.iloc[keep].reset_index(drop=True)
OXC = [oc[i][0] for i in keep]; OXB = [oc[i][1] for i in keep]; del oc
def oxsq(i): return np.asarray(square(Image.open(WORK / f'oxford/images/{OX.name[i]}.jpg').convert('RGB'), OXB[i]))   # the original photo, cut square around the pet
rest = OX[~OX.breed.isin(HELD)]; HELDV = set(rng.sample(sorted(rest.breed[rest.species == 0].unique()), 2) + rng.sample(sorted(rest.breed[rest.species == 1].unique()), 3))
OTE, OV = np.where(OX.breed.isin(HELD))[0], np.where(OX.breed.isin(HELDV))[0]; OTR = np.where(~OX.breed.isin(HELD | HELDV))[0]
R['oxford'] = dict(train=len(OTR), val=len(OV), test=len(OTE), val_breeds=sorted({n.rsplit('_', 1)[0] for n in OX.name[OV]}), held_breeds=sorted({n.rsplit('_', 1)[0] for n in OX.name[OTE]})); print(R['oxford'])

fit = lambda p: np.asarray(ImageOps.fit(rgb(p), (224, 224), Image.BICUBIC))
PLACE = {s: np.stack(list(POOL.map(fit, [WORK / f'inat/img/{k}.jpg' for k in df.photo[(df.role == 'place') & (df.split == s)]]))) for s in who}
objs = sorted(d for d in (WORK / 'caltech/101_ObjectCategories').iterdir() if d.name not in ('dalmatian', 'wild_cat', 'leopards', 'Leopards', 'cougar_body', 'cougar_face', 'BACKGROUND_Google'))
random.Random(1).shuffle(objs); cut_ = len(objs) * 2 // 3
OBJ = {s: np.stack(list(POOL.map(fit, [f for d in ds for f in sorted(d.glob('*.jpg'))[:n]]))) for s, ds, n in (('train', objs[:cut_], 25), ('test', objs[cut_:], 20))}
print({k: len(v) for k, v in OBJ.items()}, 'object photos, test categories never seen in training;', round(time.time() - T0), 's')

# %% [markdown]
# ## 3. The trap
# Same-animal search: photo 1 of each validation animal is the question, photo 2 of every animal is a possible answer (cats against cats, dogs against dogs). **R@1** is how often the right animal comes first. The network is MobileNetV3-large as published (ImageNet weights, Apache 2.0).

# %%
MEAN, STD = [torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225])]
def embed(net, X, bs=128):
    o = []
    for i in range(0, len(X), bs):
        with torch.no_grad(): o.append(F.normalize(net(torch.tensor(np.stack(X[i:i + bs])).to(DEV).permute(0, 3, 1, 2).float() / 255)).float().cpu())
    return torch.cat(o)
def ranks(a, b, dog):
    s = (a @ b.T).numpy().copy(); s[dog[:, None] != dog[None]] = -9; t = np.diag(s)[:, None]
    return np.stack([(s > t).sum(1), (s.T > t).sum(1)])          # both directions
def score(r): r = r.ravel(); return dict(R1=round(float((r < 1).mean()), 3), R5=round(float((r < 5).mean()), 3), MRR=round(float((1 / (r + 1)).mean()), 3))
def relight(cut, r):
    """another lamp, another hour, another camera: brightness, contrast, colour strength and colour cast"""
    c = Image.fromarray(cut[..., :3])
    for E, q in ((ImageEnhance.Brightness, .3), (ImageEnhance.Color, .25), (ImageEnhance.Contrast, .25)): c = E(c).enhance(r.uniform(1 - q, 1 + q))
    return np.dstack([np.clip(np.asarray(c) * np.array([r.uniform(.88, 1.12) for _ in range(3)]), 0, 255).astype('uint8'), cut[..., 3]])
def paste(cut, bg, r, lo=.5, hi=1., mirror=False):
    """put a cut-out on another background; also returns where it is"""
    f = 224 * r.uniform(lo, hi) / max(cut.shape[:2]); w, h = max(8, int(cut.shape[1] * f)), max(8, int(cut.shape[0] * f))
    im = Image.fromarray(cut).resize((min(w, 224), min(h, 224)), Image.BICUBIC); c, a = im.convert('RGB'), im.getchannel('A'); w, h = im.size
    if mirror and r.random() < .5: c, a = ImageOps.mirror(c), ImageOps.mirror(a)
    x, y = r.randint(0, 224 - w), r.randint(0, 224 - h); o = Image.fromarray(bg); o.paste(c, (x, y), a); m = Image.new('L', (224, 224)); m.paste(a, (x, y))
    return np.asarray(o), np.asarray(m.resize((7, 7), Image.BOX), dtype='float32') / 255
def moved(ix, places, seed, light=True):
    """two photos of each animal, each in its own new place and, unless light=False, in its own new light"""
    r = random.Random(seed); f = (lambda c: relight(c, r)) if light else (lambda c: c)
    return [[paste(f(CUT[i * 2 + z][0]), places[r.randrange(len(places))], r)[0] for i in ix] for z in (0, 1)]
def hidden(i):
    im = np.asarray(photo(i).resize((224, 224), Image.BICUBIC)).copy(); b, (w, h) = CUT[i][1], CUT[i][2]
    im[int(b[1] / h * 224):math.ceil(b[3] / h * 224), int(b[0] / w * 224):math.ceil(b[2] / w * 224)] = 124; return im
class Plain(nn.Module):
    def __init__(s, name, **k): super().__init__(); s.m = timm.create_model(name, pretrained=True, num_classes=0, **k)
    def forward(s, x): y = s.m.forward_features((x - MEAN) / STD); return y.mean((2, 3)) if y.ndim == 4 else y[:, 0]
plain = Plain('mobilenetv3_large_100.ra_in1k').eval().to(DEV)
V = np.where(SPLIT == 'val')[0]; full = lambda i: np.asarray(photo(i).resize((224, 224), Image.BICUBIC))
trap = {'original photos': [[full(i * 2 + z) for i in V] for z in (0, 1)], 'the pet is hidden': [[hidden(i * 2 + z) for i in V] for z in (0, 1)], 'new place for each photo': moved(V, PLACE['val'], 0, light=False), 'new place and new light': moved(V, PLACE['val'], 0)}
R['trap'] = {k: score(ranks(embed(plain, a), embed(plain, b), DOG[V])) for k, (a, b) in trap.items()}
display(pd.DataFrame(R['trap']).T)
fig, ax = plt.subplots(8, 9, figsize=(13, 11.6))
for q, (k, x) in enumerate(trap.items()):
    for z in (0, 1):
        for j in range(9): ax[q * 2 + z, j].imshow(x[z][j]); ax[q * 2 + z, j].set(xticks=[], yticks=[])
    ax[q * 2, 0].set_title(f'{k}: R@1 = {R["trap"][k]["R1"]:.0%}', loc='left', fontsize=11)
plt.tight_layout(); plt.show()

# %% [markdown]
# With the animal painted over, the network still finds "the same animal" most of the time: both photos show the same street. A model chosen on original photos would send a visitor to a cat on a similar sofa. Light is a second, quieter leak: two photos from one afternoon share its colours. From here on **every same-animal score changes the place and the light of each photo**.
#
# ## 4. One small network, three jobs
# The backbone is MobileNetV3-large. Three small heads sit on its last 7 x 7 feature map:
# * **where**: how much of each of the 49 cells is pet (learned from the cut-outs, whose position we know),
# * **kind**: cat, dog or neither (for wrong uploads),
# * **looks**: 128 numbers, pooled over the cells that contain pet.
#
# Only the last three of the seven stages are trained: with about 700 animals, the early layers are better left alone.
#
# Training pulls together two photos of the same animal in different places and light, and pushes apart all other animals (contrastive loss). A twin is a *different* animal, so the model must also keep a sense of type. Two things do that on the Oxford photos: a weak pull between animals of one breed, and a teacher (DINOv2-small, Apache 2.0, used only here) that shows which animals are alike in general.

# %%
class Kembar(nn.Module):
    def __init__(s, dim=128):
        super().__init__(); s.b = timm.create_model('mobilenetv3_large_100.ra_in1k', pretrained=True, num_classes=0); s.b.conv_head = s.b.norm_head = s.b.act2 = nn.Identity()
        s.where_, s.kind_, s.looks_ = nn.Conv2d(960, 1, 1), nn.Linear(960, 3), nn.Linear(960, dim)
        s.register_buffer('mean', MEAN.cpu().clone()); s.register_buffer('std', STD.cpu().clone())
    def forward(s, x):
        f = s.b.forward_features((x - s.mean) / s.std)            # 960 x 7 x 7
        w = s.where_(f); p = torch.sigmoid(w).detach() + .05
        return s.looks_((f * p).sum((2, 3)) / p.sum((2, 3))), w[:, 0], s.kind_(f.mean((2, 3)))
def batch(r, na=32, no=32, nn_=24):
    T = np.where(SPLIT == 'train')[0]; a = [int(i) for i in r.sample(list(T), na)]; o = [int(i) for i in r.sample(list(OTR), no)]; P = PLACE['train']; jobs = []
    for z in (0, 1):
        jobs += [(CUT[i * 2 + z][0], r.randrange(len(P)), r.random()) for i in a] + [(OXC[i], r.randrange(len(P)), r.random()) for i in o]
    def do(j):
        q = random.Random(j[2]); return paste(relight(j[0], q), P[j[1]], q, *((.7, 1.) if q.random() < .7 else (.25, .7)), mirror=True)
    x = list(POOL.map(do, jobs)); neg = [(P if r.random() < .4 else OBJ['train']) for _ in range(nn_)]; neg = [n[r.randrange(len(n))] for n in neg]
    X = np.stack([q[0] for q in x] + neg); M = np.stack([q[1] for q in x] + [np.zeros((7, 7), 'float32')] * nn_); sp = [int(DOG[i]) for i in a] + [int(OX.species[i]) for i in o]
    return X, M, np.array(sp * 2 + [2] * nn_), np.array([-1 - i for i in range(na)] + [int(OX.breed[i]) for i in o]), o
def looks(net): return lambda x: net(x)[0]
def breed5(e, ix):
    """share of the five nearest other photos that show the same breed"""
    b, sp = OX.breed.to_numpy()[ix], OX.species.to_numpy()[ix]; s = (e @ e.T).numpy().copy(); s[sp[:, None] != sp[None]] = -9; np.fill_diagonal(s, -9); return round(float((b[np.argsort(-s, 1)[:, :5]] == b[:, None]).mean()), 3)
STEPS = int(os.environ.get('KEMBAR_STEPS', 600)); wf = WORK / f'kembar_v2_{STEPS}.pt'; net = Kembar().to(DEV)
if not wf.exists():
    head = [p for n, p in net.named_parameters() if '_.' in n]; body = [p for n, p in net.named_parameters() if n.startswith('b.blocks.4') or n.startswith('b.blocks.5') or n.startswith('b.blocks.6')]
    for n, p in net.named_parameters(): p.requires_grad_(any(p is q for q in head + body))      # the early layers (edges, fur texture) stay as published
    opt = torch.optim.AdamW([dict(params=body, lr=4e-4), dict(params=head, lr=2e-3)], weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [4e-4, 2e-3], total_steps=STEPS, pct_start=.1)
    dino = Plain('vit_small_patch14_dinov2.lvd142m', img_size=224).eval().to(DEV); TEACH = torch.zeros(len(OX), 384); TEACH[OTR] = torch.cat([embed(dino, [oxsq(i) for i in OTR[k:k + 512]]) for k in range(0, len(OTR), 512)])
    sqv = [oxsq(i) for i in OV]; print('same breed among 5, validation breeds: published', breed5(embed(plain, sqv), OV), 'teacher', breed5(embed(dino, sqv), OV)); del dino
    for k in (0, 1): j = OTR[OX.species.to_numpy()[OTR] == k]; TEACH[j] = F.normalize(TEACH[j] - TEACH[j].mean(0))
    r = random.Random(0); log = []; va = moved(V, PLACE['val'], 1); POOL2 = ThreadPoolExecutor(1); nxt = POOL2.submit(batch, r)
    for step in range(STEPS):
        X, M, K, B, O = nxt.result(); nxt = POOL2.submit(batch, r); net.train()
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d): m.eval()           # keep the published statistics
        e, w, k = net(torch.tensor(X).to(DEV).permute(0, 3, 1, 2).float() / 255); n = len(B); e = F.normalize(e); L = e[:n] @ e[n:2 * n].T / .07; y = torch.arange(n, device=DEV); b = torch.tensor(B, device=DEV)
        same = (b[:, None] == b[None]).float(); same = same / same.sum(1, keepdim=True)
        loss = (F.cross_entropy(L, y) + F.cross_entropy(L.T, y)) / 2 - .2 * (same * F.log_softmax(L, 1)).sum(1).mean() + F.binary_cross_entropy_with_logits(w, torch.tensor(M).to(DEV)) + .5 * F.cross_entropy(k, torch.tensor(K).to(DEV), label_smoothing=.05)
        z = TEACH[O].to(DEV); loss = loss + .5 * F.kl_div(F.log_softmax(L[-len(O):, -len(O):], 1), F.softmax(z @ z.T / .1, 1), reduction='batchmean')
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sch.step()
        if step % 50 == 49:
            if DEV == 'mps': torch.mps.empty_cache()
            net.eval(); v = score(ranks(embed(looks(net), va[0]), embed(looks(net), va[1]), DOG[V])); q = breed5(embed(looks(net), sqv), OV); log.append((step + 1, loss.item(), v['R1'], q)); print(step + 1, 'loss %.2f' % loss.item(), v, 'same breed', q, round(time.time() - T0), 's', flush=True)
    torch.save(dict(net=net.state_dict(), log=log), wf)
else: print('weights loaded from the cache: this same cell trained them in an earlier run (its log is drawn below)')
S = torch.load(wf, map_location=DEV); net.load_state_dict(S['net']); net.eval(); log = np.array(S['log'])
plt.figure(figsize=(6, 2.6)); plt.plot(log[:, 0], log[:, 2], marker='o', color='#5b2bb0', label='same animal first (R@1)'); plt.plot(log[:, 0], log[:, 3], marker='s', color='#e8743b', label='same breed among 5'); plt.legend(); plt.xlabel('training step'); plt.ylabel('validation'); plt.title('Learning to look at the animal'); plt.grid(alpha=.3); plt.show()

# %% [markdown]
# ## 5. The file the browser loads
# The weights are stored as 8-bit numbers (one scale per channel) and the file is packed. **Every test number below is measured on this exact file**, not on the training network.

# %%
class Out(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x): e, w, k = s.n(x); return e, w, k.softmax(1)
net_cpu = Out(net).cpu().eval(); fp = OUT / 'float.onnx'
torch.onnx.export(net_cpu, (torch.rand(2, 3, 224, 224),), str(fp), input_names=['photo'], output_names=['looks', 'where', 'kind'], dynamic_axes={k: {0: 'n'} for k in ('photo', 'looks', 'where', 'kind')}, opset_version=17, dynamo=False)
m = onnx.load(fp); init = {i.name: i for i in m.graph.initializer}; used = {}
for n in m.graph.node:
    for j, x in enumerate(n.input): used.setdefault(x, []).append((n, j))
new = []
for name, t in list(init.items()):
    a = onnx.numpy_helper.to_array(t)
    if a.dtype != np.float32 or a.size < 600 or a.ndim < 2: continue
    s = np.maximum(np.abs(a.reshape(len(a), -1)).max(1), 1e-8) / 127; q = np.round(a / s.reshape(-1, *[1] * (a.ndim - 1))).astype('int8')
    m.graph.initializer.remove(t); m.graph.initializer.extend([onnx.numpy_helper.from_array(q, name + '_q'), onnx.numpy_helper.from_array(s.astype('float32'), name + '_s'), onnx.numpy_helper.from_array(np.zeros(len(a), 'int8'), name + '_z')])
    new.append(onnx.helper.make_node('DequantizeLinear', [name + '_q', name + '_s', name + '_z'], [name], axis=0))
for n in reversed(new): m.graph.node.insert(0, n)
onnx.checker.check_model(m); onnx.save(m, OUT / 'kembar.onnx')
import gzip; (OUT / 'kembar.onnx.gz').write_bytes(gzip.compress((OUT / 'kembar.onnx').read_bytes(), 9))
so = ort.SessionOptions(); so.intra_op_num_threads = 4; app = ort.InferenceSession(str(OUT / 'kembar.onnx'), so)
def raw(X, bs=32):
    o = [app.run(None, {'photo': np.stack(X[i:i + bs]).astype('float32').transpose(0, 3, 1, 2) / 255}) for i in range(0, len(X), bs)]; e, w, k = [np.concatenate(z) for z in zip(*o)]
    return torch.tensor(e / np.linalg.norm(e, axis=1, keepdims=True)), 1 / (1 + np.exp(-w)), k
def spot(p):
    """the 7 x 7 pet map as a box from 0 to 1"""
    if p.max() < .3: return 0, 0, 1, 1
    ys, xs = np.where(p > .5 * p.max()); return xs.min() / 7, ys.min() / 7, (xs.max() + 1) / 7, (ys.max() + 1) / 7
def see(ims):
    """what the app does: look at the whole photo, zoom to the pet, look again"""
    ims = [Image.fromarray(i) if isinstance(i, np.ndarray) else i for i in ims]; _, p, k1 = raw([np.asarray(i.resize((224, 224), Image.BICUBIC)) for i in ims])
    z = [np.asarray(square(i, (b[0] * i.size[0], b[1] * i.size[1], b[2] * i.size[0], b[3] * i.size[1]))) for i, b in zip(ims, map(spot, p))]; e, _, k2 = raw(z); return e, (k1 + k2) / 2
x = [np.asarray(photo(i).resize((224, 224))) for i in range(64)]
with torch.no_grad(): f = F.normalize(net_cpu(torch.tensor(np.stack(x)).permute(0, 3, 1, 2).float() / 255)[0])
R['file'] = dict(model_MB=round((OUT / 'kembar.onnx.gz').stat().st_size / 1e6, 2), agreement_with_float=round(float((f * raw(x)[0]).sum(1).mean()), 4))
s1 = ort.SessionOptions(); s1.intra_op_num_threads = 1; one = ort.InferenceSession(str(OUT / 'kembar.onnx'), s1); q = {'photo': np.random.rand(1, 3, 224, 224).astype('float32')}; one.run(None, q); t = time.time(); [one.run(None, q) for _ in range(20)]; R['file']['ms_per_look_one_thread'] = round((time.time() - t) / 20 * 1000, 1)
net.to(DEV); print(R['file'])

# %% [markdown]
# ## 6. The fair test
# 485 animals from photographers the model has never seen, in places it has never seen and in changed light, five random draws. The answer must be found among all test animals of the same kind (346 cats or 139 dogs). Baselines:
# * **chance**,
# * **coat colour**: a colour histogram of a *perfect* cut-out (an advantage the app does not have),
# * **MobileNetV3 as published**: our own starting point,
# * **DINOv2-small as published**: a stronger network with 5 times as many weights.

# %%
TE = np.where(SPLIT == 'test')[0]; dog = DOG[TE]; SEEDS = 5
def lab_px(c):
    """Lab colours of the pet's pixels; Pillow stores a and b as signed bytes"""
    k = c[..., 3] > 128; k = k if k.any() else np.ones_like(k); x = np.asarray(Image.fromarray(c[..., :3]).convert('LAB')).astype(int)[k]; x[:, 1:] = (x[:, 1:] + 128) % 256 - 128; return x * [100 / 255, 1, 1]
def lab(c): return lab_px(c).mean(0)
def hist(c): h = np.histogramdd(lab_px(c), bins=(8, 12, 12), range=((0, 100.01), (-48, 48), (-48, 48)))[0].ravel(); return np.sqrt(h / max(1, h.sum()))
dino = Plain('vit_small_patch14_dinov2.lvd142m', img_size=224).eval().to(DEV); RK = {}
def hists(seed, light):
    r = random.Random(seed); return [torch.tensor(np.stack([hist(relight(CUT[i * 2 + z][0], r) if light else CUT[i * 2 + z][0]) for i in TE])).float() for z in (0, 1)]
RK['coat colour, perfect cut-out'] = np.stack([ranks(*hists(100 + s, True), dog) for s in range(SEEDS)])
sets = [moved(TE, PLACE['test'], 100 + s) for s in range(SEEDS)]
RK['MobileNetV3 as published'] = np.stack([ranks(embed(plain, a), embed(plain, b), dog) for a, b in sets])
RK['DINOv2-small as published'] = np.stack([ranks(embed(dino, a), embed(dino, b), dog) for a, b in sets]); del dino
RK['Kembar without zoom'] = np.stack([ranks(raw(a)[0], raw(b)[0], dog) for a, b in sets])
RK['Kembar (as in the app)'] = np.stack([ranks(see(a)[0], see(b)[0], dog) for a, b in sets])
def ci(r):
    v = (r < 1).mean((0, 1)); b = np.random.RandomState(0).randint(0, len(v), (2000, len(v))); return [round(float(x), 3) for x in np.percentile(v[b].mean(1), [2.5, 97.5])]
ch = [1 / (dog == d).sum() for d in dog]; R['fair_test'] = {'chance': dict(R1=round(float(np.mean(ch)), 3), R5=round(float(np.mean(ch)) * 5, 3))}
R['fair_test'].update({k: dict(**score(r), R1_95=ci(r)) for k, r in RK.items()})
u, w = (RK['Kembar (as in the app)'] < 1).mean((0, 1)), (RK['MobileNetV3 as published'] < 1).mean((0, 1)); b = np.random.RandomState(1).randint(0, len(u), (2000, len(u))); R['gain_over_start_95'] = [round(float(x), 3) for x in np.percentile((u - w)[b].mean(1), [2.5, 97.5])]
old = moved(TE, PLACE['test'], 100, light=False); R['same_light'] = {'coat colour, perfect cut-out': score(ranks(*hists(0, False), dog)), 'MobileNetV3 as published': score(ranks(embed(plain, old[0]), embed(plain, old[1]), dog)), 'Kembar (as in the app)': score(ranks(see(old[0])[0], see(old[1])[0], dog))}
display(pd.DataFrame(R['fair_test']).T); print('New place but the SAME light (easier, and flattering for colour):'); display(pd.DataFrame(R['same_light']).T); print('gain over the published network, 95% interval:', R['gain_over_start_95']); print(round(time.time() - T0), 's')

# %% [markdown]
# ### Does "same animal" also mean "same type"?
# A twin is a *different* animal, so being good at finding the same one is not enough. On 12 breeds that were kept out of training (2,383 ordinary, unedited photos): how many of the five nearest other photos show the same breed, and how close is the coat colour of the nearest one (distance in Lab units, smaller is closer)?

# %%
SQ = [oxsq(i) for i in OTE]; eo, ko = see(SQ); ep = embed(plain, SQ); del SQ; br, spc = OX.breed.to_numpy()[OTE], OX.species.to_numpy()[OTE]
coat = np.stack([lab(OXC[i]) for i in OTE]); R['unseen_breeds'] = {}
for n, e in (('random photo of the same kind', None), ('MobileNetV3 as published', ep), ('Kembar (as in the app)', eo)):
    s = (e @ e.T).numpy().copy() if e is not None else np.random.RandomState(0).rand(len(OTE), len(OTE)); s[spc[:, None] != spc[None]] = -9; np.fill_diagonal(s, -9); t = np.argsort(-s, 1)[:, :5]
    R['unseen_breeds'][n] = dict(same_breed_of_5=round(float((br[t] == br[:, None]).mean()), 3), coat_distance=round(float(np.linalg.norm(coat - coat[t[:, 0]], axis=1).mean()), 1))
display(pd.DataFrame(R['unseen_breeds']).T)

# %% [markdown]
# ### Cat, dog or neither
# The limit is set on validation photos so that about 98% of real pets pass, then tested on unseen photographers, unseen breeds and object categories that were not in training.

# %%
kv = see([photo(int(i) * 2) for i in V])[1]; thr = float(np.quantile(kv[:, :2].sum(1), .02)); thr = round(min(max(thr, .3), .9), 3)
kt = see([photo(int(i) * 2) for i in TE])[1]; kn = see(list(OBJ['test']))[1]; kp = see(list(PLACE['test']))[1]; g = lambda k: k[:, :2].sum(1) >= thr
R['kind'] = dict(limit=thr, street_pets_accepted=round(float(g(kt).mean()), 3), home_pets_accepted=round(float(g(ko).mean()), 3), objects_refused=round(float(1 - g(kn).mean()), 3), empty_places_refused=round(float(1 - g(kp).mean()), 3),
    cat_or_dog_right_street=round(float(((kt[:, 1] > kt[:, 0]) == dog).mean()), 3), cat_or_dog_right_home=round(float(((ko[:, 1] > ko[:, 0]) == (spc == 1)).mean()), 3)); print(R['kind'])

# %% [markdown]
# ## 7. Does every animal get a turn?
# Nearest-neighbour search has a known flaw: some items are "a bit like everybody" and win too often (hubness). We simulate shelters of 64 test animals and send every photo of the 12 unseen breeds as a visitor. Three rules:
# 1. **closest**: the most similar animal wins;
# 2. **hub correction**: the textbook remedy, minus how close that animal is to pets in general;
# 3. **need bonus**: a small bonus for the part of the goal that is still open (goals here are random).
#
# Weights are chosen on validation animals. For the need bonus the limit is an average loss of 0.03 similarity.

# %%
def emb_o(ix, z): return see([photo(int(i) * 2 + z) for i in ix])[0].numpy()
G = {'val': (emb_o(V, 0), emb_o(V, 1), DOG[V]), 'test': (emb_o(TE, 0), emb_o(TE, 1), dog)}; REF = {k: G['val'][0][DOG[V] == k] for k in (False, True)}
hubs = lambda e, d: np.array([np.sort(REF[bool(k)] @ x)[-10:].mean() for x, k in zip(e, d)])
vis_v = see([oxsq(i) for i in random.Random(2).sample(list(OTR), 800)])[0].numpy(), None
vd = OX.species.to_numpy()[random.Random(2).sample(list(OTR), 800)] == 1
def spread(gal, gd, vis, vdog, hw, nw, size, reps, seed=0):
    r = np.random.RandomState(seed); o = []; hb = hubs(gal, gd)
    for _ in range(reps):
        p = r.choice(len(gal), min(size, len(gal)), False); need = r.rand(len(p)); s = vis @ gal[p].T; ok = vdog[:, None] == gd[p][None]; s = np.where(ok, s, -9); best = s.max(1); w = np.argmax(s - hw * hb[p] + nw * need, 1); c = np.bincount(w, minlength=len(p)); top = np.sort(c)[::-1]
        o.append(((c > 0).mean(), top[:max(1, round(len(p) * .1))].sum() / c.sum(), (best - s[np.arange(len(w)), w]).mean(), (need[w] > .5).mean() / max((need > .5).mean(), 1e-9)))
    return np.mean(o, 0)
grid = [(h, n, *spread(G['val'][1], G['val'][2], vis_v[0], vd, h, n, 64, 10)) for h in (0, .5, 1, 1.5) for n in (0, .05, .1, .15, .2)]; GR = pd.DataFrame(grid, columns=['hub', 'need', 'shown', 'top10', 'lost', 'toNeed'])
HW = float(GR[(GR.need == 0) & (GR.lost <= .05)].sort_values('top10').hub.iloc[0]); NW = float(GR[(GR.hub == 0) & (GR.lost <= .03)].need.max()); R['spread'] = dict(hub_weight_tested=HW, need_weight=NW)
for n, h, k in (('closest', 0, 0), ('hub correction', HW, 0), ('need bonus (used in the app)', 0, NW)):
    v = spread(G['test'][1], dog, eo.numpy(), spc == 1, h, k, 64, 40, 1); R['spread'][n] = dict(animals_shown=round(v[0], 3), share_of_top_tenth=round(v[1], 3), similarity_lost=round(v[2], 3), visits_to_needier_half_vs_even=round(v[3], 2))
print(HW, NW); display(pd.DataFrame({k: v for k, v in R['spread'].items() if isinstance(v, dict)}).T)

# %% [markdown]
# ## 8. Where it fails

# %%
hit = (RK['Kembar (as in the app)'] < 1).mean((0, 1)); light = np.array([lab(CUT[i * 2][0])[0] for i in TE]); area = np.array([(CUT[i * 2][1][2] - CUT[i * 2][1][0]) * (CUT[i * 2][1][3] - CUT[i * 2][1][1]) / np.prod(CUT[i * 2][2]) for i in TE]); d3 = np.quantile(light, [1 / 3, 2 / 3])
R['by_group'] = {'cats': hit[~dog].mean(), 'dogs': hit[dog].mean(), 'dark coats': hit[light < d3[0]].mean(), 'middle coats': hit[(light >= d3[0]) & (light < d3[1])].mean(), 'light coats': hit[light >= d3[1]].mean(), 'pet fills under 20% of the photo': hit[area < .2].mean(), 'pet fills over 50% of the photo': hit[area > .5].mean()}
R['by_group'] = {k: round(float(v), 3) for k, v in R['by_group'].items()}; display(pd.Series(R['by_group'], name='R@1'))
a, b = sets[0]; ea, eb = see(a)[0], see(b)[0]; s = (ea @ eb.T).numpy().copy(); s[dog[:, None] != dog[None]] = -9; r0 = (s > np.diag(s)[:, None]).sum(1); worst = np.argsort(-r0)[:8]
fig, ax = plt.subplots(3, 8, figsize=(13, 5))
for j, i in enumerate(worst):
    for q, im in enumerate((a[i], b[i], b[s[i].argmax()])): ax[q, j].imshow(im); ax[q, j].set(xticks=[], yticks=[])
for q, n in enumerate(('photo 1', 'photo 2, same animal', 'chosen instead')): ax[q, 0].set_ylabel(n)
plt.suptitle('The eight worst misses'); plt.tight_layout(); plt.show()
real = (G['test'][0], G['test'][1]); st = real[0][~dog] @ real[1][~dog].T
fig, ax = plt.subplots(3, 8, figsize=(13, 5.2)); pick = random.Random(4).sample(range(int((~dog).sum())), 8); cats = TE[~dog]; np.fill_diagonal(st, -9)
for j, i in enumerate(pick):
    o = np.argsort(-st[i])[:2]
    for q, im in enumerate((photo(cats[i] * 2), photo(cats[o[0]] * 2 + 1), photo(cats[o[1]] * 2 + 1))): ax[q, j].imshow(ImageOps.fit(im, (224, 224))); ax[q, j].set(xticks=[], yticks=[])
for q, n in enumerate(('visitor', 'twin', 'second')): ax[q, 0].set_ylabel(n)
plt.suptitle('Eight random twins among real, unedited cat photos (never the same animal)'); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9. Cost and money per 1,000 visitors
# **Cost** is counted, not guessed: the size of the files a first visit loads. Inference costs nothing because it runs on the visitor's device.
#
# **Money raised is an assumption, not a result.** Nobody has used Kembar yet. The middle case takes the share of visitors who give on animal-welfare sites, 1.3%, from the M+R Benchmarks 2026 (mostly large US organisations; they raise $0.94 per visitor), with a much smaller gift.

# %%
WASM, PAGE = 3.79, .25                      # MB: packed ONNX Runtime; page, script, font, shelter list and about ten photos are added in PHOTOS
PHOTOS = .6; mb = R['file']['model_MB'] + WASM + PAGE + PHOTOS; R['cost'] = dict(first_visit_MB=round(mb, 1), GB_per_1000=round(mb, 1), usd_static_host=0.0, usd_if_10_cents_per_GB=round(mb * .1, 2))
R['money'] = {n: dict(givers=g, gift_RM=a, raised_RM=g * a) for n, g, a in (('low', 4, 10), ('middle', 13, 15), ('high', 20, 25))}; print(R['cost']); display(pd.DataFrame(R['money']).T)

# %%
def quant(k): e, f, d = G['val']; s = e[d == k] @ f[d == k].T; s = s[~np.eye(len(s), dtype=bool)]; return [round(float(x), 4) for x in np.quantile(s, np.arange(100) / 100)]
meta = dict(version=1, petThreshold=thr, needWeight=NW, quantiles=dict(cat=quant(False), dog=quant(True)), download=(OUT / 'kembar.onnx.gz').stat().st_size + 3792507)
json.dump(meta, open(OUT / 'meta.json', 'w')); json.dump(R, open(OUT / 'results.json', 'w'), indent=1); print(json.dumps(R, indent=1)); print('finished in', round(time.time() - T0), 's')

# %% [markdown]
# ## 10. What this does and does not show
# * It shows that the model recognises *animals* instead of places, on people and breeds it has never seen, and that it does so in a file small enough for a phone.
# * The test pictures are cut-outs in new places with computed light. They remove the place, but their edges look slightly artificial, for all models alike, and our model was trained with the same kind of change.
# * The test photos were used twice: a first version of the model was tested, found weak on breeds and light, and trained again. All choices were made on validation data.
# * The "empty places" come from observations of cats and dogs. Some show a tiny animal far away, so accepting them is not always wrong.
# * "Looks alike" was tested through same animal, same breed and coat colour. **No people were asked** whether the twins convince them.
# * **Breed got weaker.** On 12 unseen breeds the published network finds more neighbours of the same breed than ours (section 6). Training against the background cost some knowledge of breeds, and neither the teacher nor the weak breed pull fully repaired it.
# * The hub correction did not help: the best weight on validation was 0, so the app does not use it. The need bonus sends more visits to animals with a larger open goal, but a few more animals are then never shown (section 7).
# * Test results are lower than validation results. The test has more animals to choose from, and validation was used to make choices.
# * No donation has been measured. The money table is an assumption.
# * Most training photos are street cats from a few countries; the real animals of a shelter in Malaysia may look different.
#
# ### Optional: PetFinder.my starter data
# The next cell runs only where the competition data is attached. Listings there have several photos of the same animal, a natural extra test. **It has not been run yet.**

# %%
root = next(iter(Path('/kaggle/input').glob('**/petfinder-adoption-prediction/train_images')), None)
if root is None: print('PetFinder.my starter data not attached: skipped')
else:
    by = {}
    for p in sorted(root.glob('*.jpg')): by.setdefault(p.stem.rsplit('-', 1)[0], []).append(p)
    tab = pd.read_csv(next(root.parent.glob('**/train.csv'))).set_index('PetID'); ids = [k for k, v in by.items() if len(v) > 1 and k in tab.index and tab.Quantity[k] == 1]; ids = random.Random(0).sample(ids, min(1000, len(ids)))
    x, y = [see([rgb(by[k][z]) for k in ids])[0] for z in (0, 1)]; print('same animal, original photos (the place can help here):', score(ranks(x, y, (tab.Type[ids] == 1).to_numpy())))
