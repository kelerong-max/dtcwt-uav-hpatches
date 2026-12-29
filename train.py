"""Minimal training demo using HPatches or any folder of images.
Each image gets a random perspective transform. This is a smoke-test baseline,
not a complete SuperPoint/LoFTR replacement.
"""
import argparse, random
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from model import DTCWTFeatureNet

class HomographyImages(Dataset):
    def __init__(self, root, size=256):
        self.files=[p for p in Path(root).rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}]
        if not self.files: raise FileNotFoundError(f'No images under {root}')
        self.size=size
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        im=Image.open(self.files[i]).convert('RGB').resize((self.size,self.size))
        x=TF.to_tensor(im)
        # random affine gives a stable first experiment without external labels
        angle=random.uniform(-15,15); trans=(random.uniform(-12,12),random.uniform(-12,12)); scale=random.uniform(.9,1.1)
        y=TF.affine(x, angle, trans, scale, [0,0], interpolation=TF.InterpolationMode.BILINEAR)
        return x,y

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--epochs',type=int,default=5)
    ap.add_argument('--batch',type=int,default=4); ap.add_argument('--size',type=int,default=256); ap.add_argument('--out',default='dtcwt_ckpt.pt')
    args=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'
    ds=HomographyImages(args.data,args.size); dl=DataLoader(ds,args.batch,shuffle=True,num_workers=0,pin_memory=True)
    net=DTCWTFeatureNet().to(dev); opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-4)
    for ep in range(args.epochs):
        net.train(); total=0
        for x,y in dl:
            x,y=x.to(dev),y.to(dev); a,b=net(x),net(y)
            # weak self-supervision: preserve detector maps and descriptors under augmentation
            da=F.interpolate(a['score'],size=b['score'].shape[-2:],mode='bilinear',align_corners=False)
            loss_map=F.smooth_l1_loss(da,b['score'])
            loss_desc=(1-(F.normalize(a['desc'],dim=1)*F.normalize(b['desc'],dim=1)).sum(1)).mean()
            loss=loss_map+0.2*loss_desc
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); total+=loss.item()
        print(f'epoch {ep+1}/{args.epochs} loss={total/len(dl):.4f}')
    torch.save({'model':net.state_dict(),'config':vars(args)},args.out); print('saved',args.out)
if __name__=='__main__': main()
