import numpy as np, pandas as pd, os
from PIL import Image, ImageOps, ImageFile
from concurrent.futures import ProcessPoolExecutor
ImageFile.LOAD_TRUNCATED_IMAGES=True
def load(k):
    try:
        im=ImageOps.exif_transpose(Image.open(f'.cache/inat/img/{k}.jpg')).convert('RGB')
        g=np.asarray(im.convert('L').resize((9,8),Image.BILINEAR)).astype(int)
        return np.asarray(ImageOps.fit(im,(224,224),Image.BICUBIC)),np.asarray(im.resize((224,224),Image.BICUBIC)),(g[:,1:]>g[:,:-1]).ravel()
    except Exception as e: return None
if __name__=='__main__':
    df=pd.read_csv('.cache/inat_pairs.csv')
    with ProcessPoolExecutor(8) as ex: out=list(ex.map(load,df.photo,chunksize=50))
    bad=[i for i,o in enumerate(out) if o is None]; print('bad',len(bad))
    z=(np.zeros((224,224,3),'uint8'),)*2+(np.zeros(64,bool),)
    out=[o or z for o in out]
    np.save('.cache/crop.npy',np.stack([o[0] for o in out])); np.save('.cache/squash.npy',np.stack([o[1] for o in out])); np.save('.cache/dhash.npy',np.stack([o[2] for o in out]))
    h=np.stack([o[2] for o in out]); d=(h[::2]!=h[1::2]).sum(1); print('burst pairs',(d<=10).sum(),np.percentile(d,[5,25,50,75]))
