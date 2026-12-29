import argparse, torch
from PIL import Image, ImageDraw
from model import DTCWTFeatureNet
from hpatches import HPatchesPairs
from evaluate import detect, warp

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--ckpt',required=True); ap.add_argument('--out',default='matches.jpg'); ap.add_argument('--size',type=int,default=256); ap.add_argument('--pair',type=int,default=0); ap.add_argument('--topk',type=int,default=200); ap.add_argument('--tol',type=float,default=3); a=ap.parse_args()
 dev='cuda' if torch.cuda.is_available() else 'cpu'; net=DTCWTFeatureNet().to(dev); net.load_state_dict(torch.load(a.ckpt,map_location=dev)['model']); net.eval(); ds=HPatchesPairs(a.data,a.size); b=ds[a.pair]
 with torch.no_grad():
  o1=net(b['image1'][None].to(dev)); o2=net(b['image2'][None].to(dev)); p1,_,d1=detect(o1,a.topk); p2,_,d2=detect(o2,a.topk); H=b['H'].to(dev); q=warp(p1,H); dist=((q[:,None]-p2[None])**2).sum(-1).sqrt(); ix=dist.argmin(1); sim=d1@d2.T; mi=sim.argmax(1); mutual=torch.arange(len(p1),device=dev)==sim.argmax(0)[mi]; good=(dist[torch.arange(len(p1),device=dev),mi]<a.tol)&mutual
 im1=Image.fromarray((b['image1'].permute(1,2,0).numpy()*255).astype('uint8')); im2=Image.fromarray((b['image2'].permute(1,2,0).numpy()*255).astype('uint8')); canvas=Image.new('RGB',(a.size*2,a.size),'white'); canvas.paste(im1,(0,0)); canvas.paste(im2,(a.size,0)); dr=ImageDraw.Draw(canvas)
 for i in range(len(p1)):
  x,y=p1[i].tolist(); u,v=p2[mi[i]].tolist(); col=(0,190,0) if good[i] else (220,40,40); dr.ellipse((x-2,y-2,x+2,y+2),fill=col); dr.ellipse((a.size+u-2,v-2,a.size+u+2,v+2),fill=col); dr.line((x,y,a.size+u,v),fill=col,width=1)
 canvas.save(a.out); print('saved',a.out,'mutual_correct',int(good.sum()),'/',len(good))
if __name__=='__main__': main()
