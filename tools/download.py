import json, os, sys, requests
from concurrent.futures import ThreadPoolExecutor
ext = json.load(open('.cache/inat/ext.json')); d = '.cache/inat/img'; os.makedirs(d, exist_ok=True)
s = requests.Session(); s.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=3))
def get(k):
    p = f'{d}/{k}.jpg'
    if os.path.exists(p): return 1
    try:
        r = s.get(f'https://inaturalist-open-data.s3.amazonaws.com/photos/{k}/medium.{ext[k]}', timeout=30)
        if r.ok: open(p, 'wb').write(r.content); return 1
    except requests.RequestException: pass
    return 0
with ThreadPoolExecutor(32) as ex: print(sum(ex.map(get, ext)), 'of', len(ext))
