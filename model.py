"""DTCWT-guided detector/descriptor prototype for aerial image matching.
Input: grayscale or RGB image [B,3,H,W] in [0,1].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DTCWTForward

class DTCWTStructure(nn.Module):
    def __init__(self, levels=3, in_ch=3):
        super().__init__()
        self.levels = levels
        self.xfm = DTCWTForward(J=levels, biort='near_sym_a', qshift='qshift_a',
                                o_dim=2, ri_dim=-1, mode='symmetric')
        # six orientations x three scales, compressed into a trainable map
        self.compress = nn.Sequential(
            nn.Conv2d(in_ch * 6 * levels, 64, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.confidence = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1), nn.Sigmoid())

    def forward(self, x):
        _, yh = self.xfm(x)
        H, W = x.shape[-2:]
        mags = []
        for h in yh:
            # h: B,C,6,h,w,2 -> magnitude, then upsample to input size
            mag = torch.sqrt(h[..., 0].square() + h[..., 1].square() + 1e-8)
            mag = mag.permute(0, 1, 2, 3, 4).reshape(x.size(0), -1, mag.shape[-2], mag.shape[-1])
            mag = F.interpolate(mag, size=(H, W), mode='bilinear', align_corners=False)
            mags.append(mag)
        coeff = torch.cat(mags, dim=1)
        structure = self.compress(coeff)
        conf = self.confidence(structure)
        # orientation energy, useful for diagnostics and optional losses
        energy = coeff.view(x.size(0), self.levels, x.size(1), 6, H, W).mean(2)
        energy = energy.mean(1)  # B,6,H,W
        return structure, conf, energy

class DTCWTFeatureNet(nn.Module):
    def __init__(self, desc_dim=128, levels=3):
        super().__init__()
        self.dtcwt = DTCWTStructure(levels=levels, in_ch=3)
        self.visual = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(128 + 64 + 1, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True))
        self.detector = nn.Conv2d(128, 1, 1)
        self.descriptor = nn.Conv2d(128, desc_dim, 1)

    def forward(self, x):
        s, conf, energy = self.dtcwt(x)
        v = self.visual(x)
        s = F.interpolate(s, size=v.shape[-2:], mode='bilinear', align_corners=False)
        conf = F.interpolate(conf, size=v.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse(torch.cat([v, s, conf], dim=1))
        score = self.detector(f).sigmoid()
        desc = F.normalize(self.descriptor(f), p=2, dim=1)
        return {'score': score, 'desc': desc, 'confidence': conf, 'orientation_energy': energy}

def warp_points(points, H):
    # points [B,N,2] in pixel coordinates, H [B,3,3]
    ones = torch.ones_like(points[..., :1]); p = torch.cat([points, ones], -1)
    q = p @ H.transpose(1,2); return q[...,:2] / q[...,2:].clamp_min(1e-8)

def detector_loss(score, points, radius=2, reduction='mean'):
    # simple positive heatmap loss. points are x,y at score-map coordinates.
    B,_,h,w = score.shape
    target = torch.zeros_like(score)
    xy = points.round().long()
    for b in range(B):
        valid = (xy[b,:,0]>=0)&(xy[b,:,0]<w)&(xy[b,:,1]>=0)&(xy[b,:,1]<h)
        xx, yy = xy[b,valid,0], xy[b,valid,1]
        target[b,0,yy,xx] = 1.
    return F.binary_cross_entropy(score, target)

def descriptor_contrastive_loss(d1, d2, p1, p2, margin=0.2):
    # d1,d2 [B,D,H,W], p1,p2 [B,N,2] in descriptor-map coordinates
    B,D,H,W = d1.shape
    def sample(d,p):
        gx = (p[...,0]/max(W-1,1)*2-1); gy=(p[...,1]/max(H-1,1)*2-1)
        grid=torch.stack([gx,gy],-1).unsqueeze(2)
        return F.grid_sample(d,grid,align_corners=True).squeeze(-1).transpose(1,2)
    a,b=sample(d1,p1),sample(d2,p2)
    pos=(a-b).square().sum(-1)
    # negatives are shuffled within batch/point index
    neg=b.roll(1,dims=1)
    negdist=(a-neg).square().sum(-1)
    return pos.mean()+F.relu(margin-negdist).mean()
