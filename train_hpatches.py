"""HPatches training V2.1.
Uses bidirectional InfoNCE for descriptors and sparse gradient-based pseudo
keypoint labels with background supervision for the detector.
"""
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from hpatches import HPatchesPairs
from model import DTCWTFeatureNet

def warp(points, H):
    q = torch.cat([points, torch.ones_like(points[:, :1])], 1) @ H.T
    return q[:, :2] / q[:, 2:].clamp_min(1e-6)

def grid_points(size, device):
    yy, xx = torch.meshgrid(torch.arange(2, size, 4, device=device), torch.arange(2, size, 4, device=device), indexing='ij')
    return torch.stack([xx.flatten(), yy.flatten()], 1).float()

def pseudo_heatmap(image, h, w, max_points=256):
    """Sparse gradient/local-max pseudo labels at detector-map resolution."""
    gray = image.mean(1, keepdim=True)
    kx = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
    ky = image.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1); gy = F.conv2d(gray, ky, padding=1)
    energy = torch.sqrt(gx.square() + gy.square() + 1e-8)
    energy = F.interpolate(energy, size=(h, w), mode='bilinear', align_corners=False)
    local = energy == F.max_pool2d(energy, 3, 1, 1)
    score = energy.masked_fill(~local, -1)
    target = torch.zeros_like(score)
    k = min(max_points, h * w)
    val, idx = torch.topk(score.flatten(1), k, dim=1)
    valid = val > 0
    target.flatten(1).scatter_(1, idx, valid.float())
    return target

def sample_desc(desc, points, image_size):
    gx = points[:, 0] / (image_size - 1) * 2 - 1
    gy = points[:, 1] / (image_size - 1) * 2 - 1
    grid = torch.stack([gx, gy], 1)[None, None]
    # [1,C,1,N] -> [N,C]
    out = F.grid_sample(desc, grid, align_corners=True).squeeze(0).squeeze(1).T
    return F.normalize(out, p=2, dim=1)

def info_nce(d1, d2, temperature):
    logits = d1 @ d2.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

def balanced_detector_loss(pred, target):
    positives = target.sum().clamp_min(1.0)
    negatives = target.numel() - positives
    # balance sparse positive pseudo labels against background
    pos_weight = (negatives / positives).clamp(1.0, 20.0)
    return F.binary_cross_entropy(pred, target, weight=target * pos_weight + (1 - target))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--size', type=int, default=256); ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--out', default='dtcwt_hpatches_v21.pt'); ap.add_argument('--temperature', type=float, default=0.07)
    ap.add_argument('--desc-points', type=int, default=512); ap.add_argument('--pseudo-points', type=int, default=256)
    a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = HPatchesPairs(a.data, a.size); dl = DataLoader(ds, a.batch, shuffle=True, num_workers=0, pin_memory=(dev == 'cuda'))
    net = DTCWTFeatureNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    all_points = grid_points(a.size, dev)
    for ep in range(a.epochs):
        total = 0.0; net.train()
        for batch in dl:
            x, y = batch['image1'].to(dev), batch['image2'].to(dev); H = batch['H'].to(dev)
            o1, o2 = net(x), net(y); _, _, hh, ww = o1['score'].shape; loss = 0.0
            for n in range(x.shape[0]):
                # sparse detector labels in both images, with all other cells as background
                loss = loss + balanced_detector_loss(o1['score'][n:n+1], pseudo_heatmap(x[n:n+1], hh, ww, a.pseudo_points))
                loss = loss + balanced_detector_loss(o2['score'][n:n+1], pseudo_heatmap(y[n:n+1], hh, ww, a.pseudo_points))
                p = all_points; q = warp(p, H[n]); valid = ((q[:, 0] >= 0) & (q[:, 0] < a.size) & (q[:, 1] >= 0) & (q[:, 1] < a.size)); ids = torch.where(valid)[0]
                if ids.numel() > a.desc_points: ids = ids[torch.randperm(ids.numel(), device=dev)[:a.desc_points]]
                if ids.numel() >= 2:
                    loss = loss + 0.2 * info_nce(sample_desc(o1['desc'][n:n+1], p[ids], a.size), sample_desc(o2['desc'][n:n+1], q[ids], a.size), a.temperature)
            loss = loss / x.shape[0]; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); total += float(loss.detach())
        print(f'epoch {ep+1}/{a.epochs} loss={total / len(dl):.4f}')
    torch.save({'model': net.state_dict(), 'config': vars(a)}, a.out); print('saved', a.out)
if __name__ == '__main__': main()
