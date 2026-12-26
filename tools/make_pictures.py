"""Cover and screenshots for the writeup, taken from the running page (http://127.0.0.1:8765). Only CC0 demo photos.
  python tools/make_pictures.py"""
import base64
from pathlib import Path
from playwright.sync_api import sync_playwright
U, M = 'http://127.0.0.1:8765/', Path('media'); M.mkdir(exist_ok=True)
CSS = """@font-face{font-family:B;src:url(%svendor/bricolage.woff2);font-weight:200 800}*{box-sizing:border-box;margin:0}body{width:1120px;height:560px;overflow:hidden;color:#fff;font:500 25px/1.35 B;letter-spacing:-.01em;background:radial-gradient(90%% 80%% at 74%% 112%%,#6b3bb8 0,#3b1f70 45%%,transparent 78%%),#2a1650}
h1{font-size:68px;line-height:.98;letter-spacing:-.045em;font-weight:800;text-wrap:balance}p{color:#e6dbfa;margin-top:22px}.l{position:absolute;left:56px;top:0;bottom:0;width:470px;display:flex;flex-direction:column;justify-content:center}.k{display:flex;gap:11px;align-items:center;font-weight:800;font-size:28px;margin-bottom:26px}.k svg{width:44px}img{position:absolute;right:48px;top:50%%;transform:translateY(-50%%);width:510px;border-radius:32px;box-shadow:0 24px 60px #0006}""" % U
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True)
    def ctx(w, h, s, mob=False): c = b.new_context(viewport=dict(width=w, height=h), device_scale_factor=s, is_mobile=mob, has_touch=mob); g = c.new_page(); g.goto(U); g.wait_for_selector('#samples img'); g.wait_for_timeout(600); return c, g
    def match(g, n): g.click(f'#samples button:nth-child({n})'); g.wait_for_selector('[data-state=done]', timeout=60000); g.wait_for_timeout(1500)
    c, g = ctx(1366, 768, 2); g.screenshot(path=M / '1-start.png'); match(g, 2); g.screenshot(path=M / '2-twin-desktop.png'); pair = base64.b64encode(g.locator('#pair').screenshot()).decode(); c.close()
    c, g = ctx(390, 844, 2, True); match(g, 5); g.screenshot(path=M / '3-twin-phone.png'); g.click('#go'); g.wait_for_timeout(500); g.click('#payGo'); g.wait_for_timeout(1500); g.screenshot(path=M / '4-share-phone.png'); c.close()
    c, g = ctx(1366, 900, 2); g.goto(U + 'shelter.html'); g.fill('[name=name]', 'Happy Tails'); g.set_input_files('#files', [f'app/demo/try/{i}.webp' for i in (1077, 1400, 657)]); g.wait_for_function("document.querySelectorAll('.pet').length===3", timeout=60000); g.wait_for_timeout(900)
    for i, (n, t) in enumerate((('Miso', 'Hides, then sits on your foot.'), ('Rex', 'Carries a stick, just in case.'), ('Tofu', 'Watches rain like television.'))): g.fill(f'.pet:nth-child({i + 1}) .wide input', t); g.locator(f'.pet:nth-child({i + 1}) input').first.fill(n)
    g.evaluate("scrollTo(0,document.querySelector('#pets').getBoundingClientRect().top+scrollY-120)"); g.wait_for_timeout(500); g.screenshot(path=M / '5-shelter.png'); c.close()
    c = b.new_context(viewport=dict(width=1120, height=560), device_scale_factor=2); g = c.new_page(); g.goto(U + 'credits.html')
    g.set_content(f'<style>{CSS}</style><div class="l"><div class="k"><svg viewBox="0 0 44 26"><path fill="#ffb21a" d="M2 25V6l6 5h6l6-5v19z"/><path fill="#ff7a59" d="M24 25V6l6 5h6l6-5v19z"/></svg>Kembar</div><h1>Your pet has a twin in a shelter.</h1><p>Find it. Buy it a meal.</p></div><img src="data:image/png;base64,{pair}">'); g.wait_for_timeout(500); g.screenshot(path=M / 'cover.png'); b.close()
from PIL import Image
for f in sorted(M.glob('*.png')): im = Image.open(f).convert('RGB'); im.save(f.with_suffix('.jpg'), quality=90, optimize=True); f.unlink(); print(f.stem, im.size, f.with_suffix('.jpg').stat().st_size // 1024, 'KB')
