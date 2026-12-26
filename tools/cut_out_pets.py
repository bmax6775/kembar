"""Cut the pets out with an independent segmentation network (torchvision DeepLabV3, BSD licence)."""
import numpy as np, pandas as pd, torch, torchvision, time, pickle
from PIL import Image, ImageOps, ImageFile
from concurrent.futures import ThreadPoolExecutor
ImageFile.LOAD_TRUNCATED_IMAGES=True
dev='mps';W=torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
m=torchvision.models.segmentation.deeplabv3_resnet50(weights=W).eval().to(dev)
df=pd.read_csv('.cache/inat_pairs.csv');p=np.load('.cache/petprob.npy').sum(1);h=np.load('.cache/dhash.npy');d=(h[::2]!=h[1::2]).sum(1)
an=np.where((p[::2]>.05)&(p[1::2]>.05)&(d>10))[0];ids=np.stack([an*2,an*2+1],1).ravel();print(len(an),'animals')
mean=torch.tensor([.485,.456,.406]).view(3,1,1);std=torch.tensor([.229,.224,.225]).view(3,1,1)
def rd(i):
    im=ImageOps.exif_transpose(Image.open(f'.cache/inat/img/{df.photo[i]}.jpg')).convert('RGB');return im,(torch.tensor(np.asarray(im.resize((320,320),Image.BILINEAR))).permute(2,0,1)/255-mean)/std
out={};t=time.time();ex=ThreadPoolExecutor(6)
for s in range(0,len(ids),16):
    b=ids[s:s+16];r=list(ex.map(rd,b));x=torch.stack([q[1] for q in r]).to(dev)
    with torch.no_grad():o=m(x)['out'].softmax(1);c=(o[:,8]+o[:,12]).cpu().numpy();dg=(o[:,12]>o[:,8]).float().cpu().numpy()
    for i,(im,_),q,g in zip(b,r,c,dg):
        k=q>.5
        if k.mean()<.02:continue
        lab,n=__import__('scipy.ndimage',fromlist=['x']).label(k);z=np.bincount(lab.ravel());z[0]=0;j=z.argmax();k2=lab==j   # largest animal only
        if k2.mean()<.02:continue
        ys,xs=np.where(k2);w,hh=im.size;bx=(int(xs.min()/320*w),int(ys.min()/320*hh),int((xs.max()+1)/320*w),int((ys.max()+1)/320*hh))
        edge=(xs.min()==0)+(ys.min()==0)+(xs.max()==319)+(ys.max()==319)
        a=Image.fromarray((np.where(k2,q,0)*255).astype('uint8')).resize(im.size,Image.BILINEAR).crop(bx);c2=im.crop(bx);f=224/max(c2.size)
        if f<1:c2=c2.resize((max(1,int(c2.size[0]*f)),max(1,int(c2.size[1]*f))),Image.BICUBIC);a=a.resize(c2.size,Image.BILINEAR)
        out[int(i)]=(np.dstack([np.asarray(c2),np.asarray(a)]),bx,im.size,float(k2.mean()),float(g[k2].mean()),int(edge))
    if s%800==0:print(s,round(time.time()-t),len(out),flush=True)
pickle.dump(out,open('.cache/v/cut.pkl','wb'));print('done',len(out),sum((a*2 in out)and(a*2+1 in out) for a in an))
