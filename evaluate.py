import argparse,torch,numpy as np
from hpatches import HPatchesPairs
from model import DTCWTFeatureNet
def warp(p,H):
 q=torch.cat([p,torch.ones_like(p[:,:1])],1)@H.T; return q[:,:2]/q[:,2:].clamp_min(1e-6)
def detect(o,k):
 s=o['score'][0,0]; d=o['desc'][0]; h,w=s.shape; v,ix=torch.topk(s.flatten(),min(k,s.numel())); y,x=torch.div(ix,w,rounding_mode='floor'),ix%w; p=torch.stack([x.float()*4+2,y.float()*4+2],1); gx=p[:,0]/(w*4-1)*2-1; gy=p[:,1]/(h*4-1)*2-1; z=torch.nn.functional.grid_sample(d[None],torch.stack([gx,gy],1)[None,None],align_corners=True).squeeze().T; return p,torch.nn.functional.normalize(z,dim=1)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--ckpt',required=True); ap.add_argument('--size',type=int,default=256); ap.add_argument('--topk',type=int,default=500); ap.add_argument('--tol',type=float,default=3); a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'; net=DTCWTFeatureNet().to(dev); net.load_state_dict(torch.load(a.ckpt,map_location=dev)['model']); net.eval(); ds=HPatchesPairs(a.data,a.size); R=[]; A=[]
 with torch.no_grad():
  for i in range(len(ds)):
   b=ds[i]; o1=net(b['image1'][None].to(dev)); o2=net(b['image2'][None].to(dev)); p1,d1=detect(o1,a.topk); p2,d2=detect(o2,a.topk); q=warp(p1,b['H'].to(dev)); valid=(q[:,0]>=0)&(q[:,0]<a.size)&(q[:,1]>=0)&(q[:,1]<a.size); D=((q[:,None]-p2[None])**2).sum(2).sqrt(); nn,mi=D.min(1); R.append((nn[valid]<a.tol).float().mean().item()); m=d1@d2.T; j=m.argmax(1); mutual=torch.arange(len(p1),device=dev)==m.argmax(0)[j]; A.append((((D[torch.arange(len(p1),device=dev),j]<a.tol)&mutual)[valid]).float().mean().item())
 print(f'pairs={len(ds)} repeatability={np.mean(R):.4f} matching_accuracy={np.mean(A):.4f}')
if __name__=='__main__': main()
