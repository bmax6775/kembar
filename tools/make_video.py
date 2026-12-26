"""Makes media/kembar-video.mp4: real recordings of the running page, slides with measured numbers, captions and a
synthetic voice (Kokoro, Apache 2.0). Needs the page on http://127.0.0.1:8765 and .cache/out/results.json.
  python tools/make_video.py voice|record|slides|cut   (one part at a time, or nothing for all)"""
import base64, json, subprocess, sys, time, shutil
from pathlib import Path
import imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe(); W = Path('.cache/video'); W.mkdir(parents=True, exist_ok=True); URL = 'http://127.0.0.1:8765/'
R = json.load(open('.cache/out/results.json')); pc = lambda x: f'{x * 100:.0f}'; T, F = R['trap'], R['fair_test']; O, B, C, D = [F[k] for k in ('Kembar (as in the app)', 'MobileNetV3 as published', 'coat colour, perfect cut-out', 'DINOv2-small as published')]
S = [  # name, picture, heading, voice
 ('01', 'phone:twin', 'Your pet has a twin in a shelter.', "This is a pet at home. And this is its twin, in a shelter. Only one of them has a family."),
 ('02', 'slide:pair', 'Kembar means “twin” in Malay.', "Kembar means twin, in Malay. A donate button asks for help for strangers. Kembar starts with an animal people already love: their own."),
 ('03', 'phone:give', 'Buy the twin a meal.', "You choose a gift, and the money goes straight to the shelter's own payment page. In this demo, the checkout is simulated. Then you share the twins, and your friends look for theirs."),
 ('04', 'phone:dog', 'The model runs on the phone.', "The matching happens on the visitor's phone. The photo is never uploaded. While this dog was matched, the page uploaded nothing. It only downloaded pictures. So there is no A.I. server to pay for."),
 ('05', 'phone:cup', 'Not a pet? It says so.', "Wrong photo? The page says so, politely."),
 ('06', 'slide:trap', 'What we almost got wrong', f"Here is what we almost got wrong. A standard network seemed good at finding the same animal in two photos: {pc(T['original photos']['R1'])} percent. Then we hid the animal, and it still scored {pc(T['the pet is hidden']['R1'])}. It was recognising the street."),
 ('07', 'slide:fair', 'So we test the animal, not the street', f"So our test moves every animal to a new place, in new light, with photographers the model has never seen. The standard network finds {pc(B['R1'])} percent. Ours finds {pc(O['R1'])}, in a file of {R['file']['model_MB']:.0f} megabytes."),
 ('08', 'slide:need', 'More help for those who need it', f"When two animals look almost equally close, the one with the bigger need comes first. In our simulation, the needier half gets {pc(R['spread']['need bonus (used in the app)']['visits_to_needier_half_vs_even'] - 1)} percent more visits than an even share."),
 ('09', 'desk:shelter', 'A shelter sets it up alone', "A shelter drops in its photos. The same model checks each one. Type the names, try the page, and download the finished folder. It runs on free hosting: no programmer, and no monthly fee."),
 ('10', 'slide:end', '', "Nobody has donated through Kembar yet. That is the next test. It is open source, and ready for its first shelter. Kembar. Your pet has a twin in a shelter.")]
LEAST = {'01': 10.5, '03': 14.5, '05': 5.5, '09': 15}  # seconds a scene needs to be understood, even if the voice is done
def run(*a): subprocess.run([FF, '-y', '-loglevel', 'error', *map(str, a)], check=True)

def voice():
    import numpy as np, soundfile as sf; from kokoro_onnx import Kokoro
    k = Kokoro('.cache/tts/kokoro.onnx', '.cache/tts/voices.bin'); tot = 0
    for n, _, _, t in S:
        a, sr = k.create(t.replace('Kembar', 'Kembahr'), voice='af_heart', speed=1.0, lang='en-us'); a = a * .9 / abs(a).max(); lead = 2.6 if n == '01' else .35
        a = np.concatenate([np.zeros(int(sr * lead)), a, np.zeros(int(sr * (1.8 if n == "10" else .9)))]); a = np.concatenate([a, np.zeros(max(0, int(sr * LEAST.get(n, 0)) - len(a)))]); sf.write(W / f'{n}.wav', a, sr); tot += len(a) / sr
    print('voice', round(tot, 1), 's')

def real_time(name):
    """30 pictures per second, each the last one the browser had drawn by then, so the clip runs at true speed"""
    t = json.loads((W / f'{name}.json').read_text()); q = W / f'q_{name}'; shutil.rmtree(q, ignore_errors=True); q.mkdir(); k = 0
    for i in range(int((t[-1] - t[0]) * 30)):
        while k + 2 < len(t) and t[k + 1] <= t[0] + i / 30: k += 1
        (q / f'{i:05}.jpg').symlink_to((W / f'f_{name}' / f'{k:05}.jpg').resolve())
    run('-framerate', 30, '-i', q / '%05d.jpg', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2:in_range=pc:out_range=tv,format=yuv420p', '-color_range', 'tv', '-c:v', 'libx264', '-crf', 14, '-pix_fmt', 'yuv420p', W / f'{name}.mp4'); shutil.rmtree(q)

class Cam:
    """records what the browser really draws, with its own time stamps"""
    def __init__(s, page, name): s.p, s.d = page, W / f'f_{name}'; shutil.rmtree(s.d, ignore_errors=True); s.d.mkdir(); s.c = page.context.new_cdp_session(page); s.t = []; s.c.on('Page.screencastFrame', s.on)
    def on(s, e): (s.d / f'{len(s.t):05}.jpg').write_bytes(base64.b64decode(e['data'])); s.t.append(e['metadata']['timestamp']); s.c.send('Page.screencastFrameAck', dict(sessionId=e['sessionId']))
    def start(s): s.c.send('Page.startScreencast', dict(format='jpeg', quality=93, everyNthFrame=1)); s.t0 = time.time()
    def stop(s, name):
        s.p.wait_for_timeout(200); s.c.send('Page.stopScreencast'); end = time.time(); s.t.append(end); (W / f'{name}.json').write_text(json.dumps(s.t)); real_time(name); print(name, len(s.t) - 1, 'frames', round(end - s.t[0], 1), 's')
TAP = """(()=>{const d=document.createElement('div');d.style.cssText='position:fixed;z-index:2147483647;width:46px;height:46px;margin:-23px;border-radius:50%;background:#fff9;border:3px solid #ffb21a;pointer-events:none;opacity:0;transition:opacity .25s';document.documentElement.append(d);addEventListener('pointerdown',e=>{const o=document.querySelector('dialog[open]');(o||document.documentElement).append(d);d.style.left=e.clientX-(o?o.getBoundingClientRect().x:0)*0+'px';d.style.top=e.clientY+'px';d.style.opacity=1;setTimeout(()=>d.style.opacity=0,450)},true)})()"""
def record():
    from playwright.sync_api import sync_playwright
    demo = json.load(open('.cache/inat/demo_candidates.json')); files = [f".cache/inat/img/{demo[i]['photo']}.jpg" for i in (971, 1590, 1004)]
    names = [('Miso', 'Hides, then sits on your foot.'), ('Tofu', 'Watches rain like television.'), ('Rex', 'Carries a stick, just in case.')]; up = []
    for f, (n, _) in zip(files, names): shutil.copy(f, W / f'{n}.jpg'); up.append(str(W / f'{n}.jpg'))
    cup = sorted(Path('.cache/caltech/101_ObjectCategories/cup').glob('*.jpg'))[3]; log = {}
    with sync_playwright() as p:
        b = p.chromium.launch(channel='chrome', headless=True); c = b.new_context(viewport=dict(width=390, height=844), device_scale_factor=2, is_mobile=True, has_touch=True); g = c.new_page(); req = []; g.on('request', lambda r: req.append((r.method, r.url.replace(URL, ''))))
        g.goto(URL); g.wait_for_selector('#samples img'); g.evaluate('import("/js/model.js").then(m=>m.load())'); g.evaluate(TAP); g.wait_for_timeout(1200)
        down = lambda sel, y=130: (g.evaluate("([s,y])=>scrollTo({top:document.querySelector(s).getBoundingClientRect().top+scrollY-y,behavior:'smooth'})", [sel, y]), g.wait_for_timeout(1000))
        k = Cam(g, 'twin'); k.start(); g.wait_for_timeout(900); g.click('#samples button:nth-child(2)'); g.wait_for_selector('[data-state=done]'); g.wait_for_timeout(6000); k.stop('twin')
        k = Cam(g, 'give'); k.start(); down('#give', 40); g.click('#gifts label:nth-child(3)'); g.wait_for_timeout(1300); g.click('#gifts label:nth-child(2)'); g.wait_for_timeout(1300); g.click('#go'); g.wait_for_timeout(3600); g.click('#payGo'); g.wait_for_timeout(9000); k.stop('give'); g.click('#thNo')
        g.click('#again'); g.wait_for_timeout(900); req.clear(); k = Cam(g, 'dog'); k.start(); g.wait_for_timeout(1500); g.click('#samples button:nth-child(5)'); g.wait_for_selector('[data-state=done]'); g.wait_for_timeout(2500); log['dog'] = list(req); g.wait_for_timeout(9000); k.stop('dog')
        g.click('#again'); g.wait_for_timeout(900); k = Cam(g, 'cup'); k.start(); g.wait_for_timeout(700); g.set_input_files('#file', str(cup)); g.wait_for_selector('#fix button'); g.wait_for_timeout(5000); k.stop('cup'); c.close()
        c = b.new_context(viewport=dict(width=1280, height=720), device_scale_factor=1.5, accept_downloads=True); g = c.new_page(); g.goto(URL + 'shelter.html'); g.evaluate('import("/js/model.js").then(m=>m.load())'); g.evaluate(TAP); g.wait_for_timeout(800)
        k = Cam(g, 'shelter'); k.start(); down = lambda sel, y: (g.evaluate("([s,y])=>scrollTo({top:document.querySelector(s).getBoundingClientRect().top+scrollY-y,behavior:'smooth'})", [sel, y]), g.wait_for_timeout(700))
        g.wait_for_timeout(500); g.type('[name=name]', 'Happy Tails', delay=45); down('#slot', 60); g.set_input_files('#files', up); g.wait_for_function("document.querySelectorAll('.pet').length===3"); g.wait_for_timeout(700); down('#pets', 60)
        for i, (_, line) in enumerate(names):
            if i < 2: g.type(f'.pet:nth-child({i + 1}) .wide input', line, delay=22)
        down('#test', 520); g.wait_for_timeout(500); g.click('#zip'); g.wait_for_timeout(1500); g.click('#test'); g.wait_for_selector('#samples img'); g.evaluate(TAP); g.wait_for_timeout(600); g.click('#samples button:nth-child(2)'); g.wait_for_selector('[data-state=done]'); g.wait_for_timeout(4500); k.stop('shelter'); b.close()
    json.dump(log, open(W / 'requests.json', 'w')); print('requests during the match:', log['dog'])

TALL = {'give'}  # the only phone scene that needs the whole screen; the others show the upper part, larger
def place(k):
    a, x = k.split(':'); return None if a == 'slide' else (258, 140, 1404, 790) if a == 'desk' else (1320, 48, 455, 984) if x in TALL else (1210, 48, 620, 984)
def hole(png, box):
    from PIL import Image, ImageDraw
    x, y, w, h = box; im = Image.open(png).convert('RGB'); m = Image.new('L', (3840, 2160), 255); ImageDraw.Draw(m).rounded_rectangle([v * 2 for v in (x + 2, y + 2, x + w - 2, y + h - 2)], 72, fill=0); im.putalpha(m.resize((1920, 1080), Image.LANCZOS)); im.save(png)
LATE = {'06': .6, '07': .69}  # when the second half of a slide appears, as a share of the scene
CSS = """@font-face{font-family:B;src:url(URLvendor/bricolage.woff2);font-weight:200 800}*{box-sizing:border-box;margin:0}body{width:1920px;height:1080px;background:radial-gradient(90% 70% at 50% 108%,#6b3bb8 0,#3b1f70 45%,transparent 75%),#2a1650;color:#fff;font:500 34px/1.4 B;letter-spacing:-.01em;overflow:hidden}
h1{font-size:92px;line-height:1.02;letter-spacing:-.04em;font-weight:800;text-wrap:balance}.cap{position:absolute;font-size:38px;line-height:1.38;color:#e6dbfa;text-wrap:pretty}.logo{position:absolute;left:90px;top:64px;display:flex;gap:14px;align-items:center;font-weight:800;font-size:38px}.logo svg{width:58px}
.bar{display:grid;grid-template-columns:560px 1fr;align-items:center;gap:26px;margin:20px 0;font-size:36px}.bar i{display:block;height:58px;border-radius:14px;background:#8c6fc4}.bar b{font-size:44px}.bar div{display:flex;align-items:center;gap:20px}.bar.us i{background:#ffb21a}.bar.us{font-weight:750}.late{transition:none}small{color:#cbb8ef;font-size:27px}table{font:500 26px/1.7 ui-monospace,monospace;color:#d9ccf4}"""
LOGO = '<div class="logo"><svg viewBox="0 0 44 26"><path fill="#ffb21a" d="M2 25V6l6 5h6l6-5v19z"/><path fill="#ff7a59" d="M24 25V6l6 5h6l6-5v19z"/></svg>Kembar</div>'
def bar(n, v, us=0, top=60): return f'<div class="bar {"us late" if us else ""}"><span>{n}</span><div><i style="width:{v * 1000 / top * 100:.0f}px"></i><b>{v * 100:.{0 if v > .01 else 1}f}%</b></div></div>'
def body(n, kind, h, t):
    a, x = kind.split(':'); cap = lambda s: f'<p class="cap" style="{s}">{t}</p>'
    if a == 'phone':
        extra = '<small style="position:absolute;left:90px;top:985px">Cup photo: Caltech-101 (Li, Andreeto, Ranzato, Perona), CC BY 4.0</small>' if x == 'cup' else ''
        if x == 'dog':
            q = json.load(open(W / 'requests.json'))['dog']; assert all(m == 'GET' for m, _ in q)
            extra = '<table style="position:absolute;left:90px;top:800px"><tr><td>Requests during this match</td></tr><tr><td>Pictures downloaded: %d</td></tr><tr><td style="color:#ffb21a">Uploads: 0</td></tr></table>' % len(q)
        return LOGO + f'<h1 style="position:absolute;left:90px;top:230px;width:1050px">{h}</h1>' + cap('left:90px;top:%dpx;width:1000px' % (480 if len(h) > 22 else 400)) + extra
    if a == 'desk': return f'<h1 style="position:absolute;left:90px;top:44px;font-size:64px">{h}</h1>' + cap('left:90px;right:90px;top:948px;font-size:33px')
    if x == 'trap':
        q = lambda k: (base64.b64encode(open(W / k, 'rb').read()).decode()); rows = [('Two photos, one animal', 'original photos', 'trap0.png'), ('The same photos, animal hidden', 'the pet is hidden', 'trap1.png')]
        return f'<h1 style="position:absolute;left:90px;top:60px;font-size:76px">{h}</h1>' + ''.join(f'<div class="{"late" if i else ""}"><div style="position:absolute;left:90px;top:{170 + i * 388}px"><img src="data:image/png;base64,{q(f)}" style="height:370px;border-radius:18px"></div><div style="position:absolute;left:1290px;top:{250 + i * 388}px"><b style="font-size:130px;line-height:1;color:{"#ffb21a" if i else "#fff"}">{pc(T[k]["R1"])}%</b><br>{l}<br><small>{R["animals"]["val"]} validation animals</small></div></div>' for i, (l, k, f) in enumerate(rows)) + cap('left:90px;right:90px;top:954px;font-size:32px')
    if x == 'fair': return f'<h1 style="position:absolute;left:90px;top:60px;font-size:76px">{h}</h1><div style="position:absolute;left:90px;top:220px;right:90px">' + bar('Chance', F['chance']['R1']) + bar('Coat colour, perfect cut-out', C['R1']) + bar('Standard small network', B['R1']) + bar('DINOv2, 7 times larger', D['R1']) + bar('Kembar', O['R1'], 1) + f'<small>Right animal first among 346 cats or 139 dogs. {R["animals"]["test"]} test animals, {R["photographers"]["test"]} unseen photographers, new place and light, five draws. 95% interval for Kembar: {pc(O["R1_95"][0])} to {pc(O["R1_95"][1])}%.</small></div>' + cap('left:90px;right:90px;top:850px;font-size:34px')
    if x == 'need':
        P = R['spread']; e, u = P['closest'], P['need bonus (used in the app)']; line = lambda l, v, us=0: f'<div class="bar {"us" if us else ""}"><span>{l}</span><div><i style="width:{v * 560:.0f}px"></i><b>{v:.2f}×</b></div></div>'
        return f'<h1 style="position:absolute;left:90px;top:60px;font-size:76px">{h}</h1><div style="position:absolute;left:90px;top:250px;right:90px"><p style="margin-bottom:20px">Visits to the needier half of the animals, against an even share</p>' + line('Closest animal only', e['visits_to_needier_half_vs_even']) + line('Kembar, with need', u['visits_to_needier_half_vs_even'], 1) + f'<small>Simulated shelters of 64 test animals, 2,383 visitor photos, random goals. Price: {u["similarity_lost"]:.2f} similarity on average. {pc(u["animals_shown"])}% of the animals are shown at least once, {pc(e["animals_shown"])}% without the rule.</small></div>' + cap('left:90px;right:90px;top:800px;font-size:36px')
    pair = base64.b64encode(open(W / 'pair.png', 'rb').read()).decode()
    if x == 'pair': return f'<img src="data:image/png;base64,{pair}" style="position:absolute;left:310px;top:56px;width:1300px;height:650px;object-fit:cover;border-radius:44px"><h1 style="position:absolute;left:0;right:0;top:744px;text-align:center">{h}</h1>' + cap('left:260px;right:260px;top:872px;text-align:center')
    return LOGO + f'<div style="position:absolute;inset:0;display:grid;place-content:center;justify-items:center;gap:30px;text-align:center;padding-top:60px"><img src="data:image/png;base64,{pair}" style="width:760px;border-radius:36px"><h1>Your pet has a twin in a shelter.</h1><p style="font-size:38px;max-width:1300px">{t}</p><p style="color:#cbb8ef;font-size:27px">Open source, Apache 2.0. Demo animals: real CC0 photos, invented names. Voice: synthetic.</p></div>'
def slides():
    from playwright.sync_api import sync_playwright; import nbformat
    from PIL import Image; import io
    with sync_playwright() as p:
        b = p.chromium.launch(channel='chrome', headless=True); c = b.new_context(viewport=dict(width=1366, height=860), device_scale_factor=2); g = c.new_page(); g.goto(URL); g.click('#samples button:nth-child(2)'); g.wait_for_selector('[data-state=done]', timeout=60000); g.wait_for_timeout(1300); g.locator('#pair').screenshot(path=W / 'pair.png'); c.close()
        g = b.new_page(viewport=dict(width=1920, height=1080)); g.goto(URL + 'credits.html')
        for n, k, h, t in S:
            g.set_content(f'<style>{CSS.replace("URL", URL)}</style>{body(n, k, h, t)}')
            g.wait_for_timeout(350); g.screenshot(path=W / f's{n}.png')
            if place(k): hole(W / f's{n}.png', place(k))
            if n in LATE: g.add_style_tag(content='.late{visibility:hidden}'); g.screenshot(path=W / f's{n}a.png')
        b.close()
def cut():
    import soundfile as sf; tot = 0
    for n, k, _, _ in S:
        a, x = k.split(':'); i = sf.info(W / f'{n}.wav'); d = i.frames / i.samplerate; tot += d; enc = ['-t', f'{d:.3f}', '-r', 30, '-c:v', 'libx264', '-crf', 17, '-preset', 'medium', '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-c:a', 'aac', '-b:a', '160k', '-ar', 48000, '-ac', 2, W / f'c{n}.mp4']
        if n in LATE: run('-loop', 1, '-framerate', 30, '-i', W / f's{n}a.png', '-loop', 1, '-framerate', 30, '-i', W / f's{n}.png', '-i', W / f'{n}.wav', '-filter_complex', f"[1:v]format=yuva420p,fade=t=in:st={d * LATE[n]:.2f}:d=0.4:alpha=1[v];[0:v][v]overlay[o]", '-map', '[o]', '-map', '2:a', *enc); continue
        if a == 'slide': run('-loop', 1, '-framerate', 30, '-i', W / f's{n}.png', '-i', W / f'{n}.wav', *enc); continue
        l = subprocess.run([FF, '-i', str(W / f'{x}.mp4')], capture_output=True, text=True).stderr; q = l.split('Duration: ')[1][:11].split(':'); L = int(q[0]) * 3600 + int(q[1]) * 60 + float(q[2]); sp = max(1, L / d) if x == 'shelter' else 1
        X, Y, w, h = place(k); crop = f'crop=iw:trunc(iw*{h / w:.5f}/2)*2:0:0,'
        run('-i', W / f'{x}.mp4', '-loop', 1, '-framerate', 30, '-i', W / f's{n}.png', '-i', W / f'{n}.wav', '-filter_complex', f'[0:v]setpts=PTS/{sp:.4f},{crop if a == "phone" else ""}scale={w}:{h},tpad=stop_mode=clone:stop_duration=30,pad=1920:1080:{X}:{Y},setsar=1[v];[v][1:v]overlay[o]', '-map', '[o]', '-map', '2:a', *enc); print(n, x, 'clip %.1f' % L, 'voice %.1f' % d, 'speed %.2f' % sp)
    (W / 'all.txt').write_text(''.join(f"file 'c{n}.mp4'\n" for n, *_ in S)); run('-f', 'concat', '-safe', 0, '-i', W / 'all.txt', '-c:v', 'copy', '-af', 'volume=4.5dB,alimiter=limit=0.82:level=disabled', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', 'media/kembar-video.mp4'); print('total %.1f s' % tot, round(Path('media/kembar-video.mp4').stat().st_size / 1e6, 1), 'MB')
for part in sys.argv[1:] or ['voice', 'record', 'slides', 'cut']: globals()[part]()
