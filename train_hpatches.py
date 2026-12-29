import argparse,torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from hpatches import HPatchesPairs
from model import DTCWTFeatureNet
def warp(p,H):
 q=torch.cat([p,torch.ones_like(p[:,:1])],1)@H.T; return q[:,:2]/q[:,2:].clamp_min(1e-6)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--epochs',type=int,default=10); ap.add_argument('--size',type=int,default=256); ap.add_argument('--batch',type=int,default=2); ap.add_argument('--out',default='dtcwt_hpatches.pt'); a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'; ds=HPatchesPairs(a.data,a.size); dl=DataLoader(ds,a.batch,shuffle=True); net=DTCWTFeatureNet().to(dev); opt=torch.optim.AdamW(net.parameters(),2e-4)
 for ep in range(a.epochs):
  total=0
  for z in dl:
   x,y=z['image1'].to(dev),z['image2'].to(dev); H=z['H'].to(dev); o1,o2=net(x),net(y); B,_,hh,ww=o1['score'].shape; loss=0
   for n in range(B):
    yy,xx=torch.meshgrid(torch.arange(2,a.size,4,device=dev),torch.arange(2,a.size,4,device=dev),indexing='ij'); p=torch.stack([xx.flatten(),yy.flatten()],1).float(); q=warp(p,H[n]);
    def target(r):
     t=torch.zeros(1,1,hh,ww,device=dev); g=(r/4).round().long(); ok=(g[:,0]>=0)&(g[:,0]<ww)&(g[:,1]>=0)&(g[:,1]<hh); g=g[ok]; t[0,0,g[:,1],g[:,0]]=1; return t
    loss+=F.binary_cross_entropy(o1['score'][n:n+1],target(p))+F.binary_cross_entropy(o2['score'][n:n+1],target(q)); ok=(q[:,0]>=0)&(q[:,0]<a.size)&(q[:,1]>=0)&(q[:,1]<a.size); gx=p[ok,0]/(a.size-1)*2-1; gy=p[ok,1]/(a.size-1)*2-1; ux=q[ok,0]/(a.size-1)*2-1; uy=q[ok,1]/(a.size-1)*2-1
    if ok.any():
     d1=F.grid_sample(o1['desc'][n:n+1],torch.stack([gx,gy],1)[None,None],align_corners=True).squeeze().T; d2=F.grid_sample(o2['desc'][n:n+1],torch.stack([ux,uy],1)[None,None],align_corners=True).squeeze().T; loss+=.2*(1-(d1*d2).sum(1)).mean()
   opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()
  print(f'epoch {ep+1}/{a.epochs} loss={total/len(dl):.4f}')
 torch.save({'model':net.state_dict(),'config':vars(a)},a.out)
if __name__=='__main__': main()
