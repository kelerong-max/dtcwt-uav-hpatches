import torch, numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
from torchvision.transforms.functional import to_tensor
class HPatchesPairs(Dataset):
 def __init__(self,root,size=256):
  self.size=size; self.items=[]
  for s in sorted(Path(root).iterdir()):
   if not s.is_dir(): continue
   p1=s/'1.ppm'
   if not p1.exists(): continue
   for j in range(2,7):
    p2=s/f'{j}.ppm'; hf=s/f'H_1_{j}'
    if p2.exists() and hf.exists(): self.items.append((p1,p2,hf,s.name,j))
  if not self.items: raise FileNotFoundError('Expected sequence/1.ppm, 2.ppm, H_1_2')
 def __len__(self): return len(self.items)
 def __getitem__(self,i):
  p1,p2,hf,name,j=self.items[i]; a=Image.open(p1).convert('RGB'); b=Image.open(p2).convert('RGB'); w,h=a.size; w2,h2=b.size; a=a.resize((self.size,self.size)); b=b.resize((self.size,self.size)); H=np.loadtxt(hf).astype('float32'); S1=np.diag([self.size/w,self.size/h,1]); S2=np.diag([self.size/w2,self.size/h2,1]); H=S2@H@np.linalg.inv(S1); H/=H[2,2]; return {'image1':to_tensor(a),'image2':to_tensor(b),'H':torch.tensor(H,dtype=torch.float32),'name':name,'index':j}
