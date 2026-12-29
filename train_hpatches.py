"""HPatches training, V2.
V2 fixes descriptor collapse with bidirectional InfoNCE and fixes the
heatmap-cell label mapping by using floor instead of round().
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
    yy, xx = torch.meshgrid(
        torch.arange(0, size, 4, device=device),
        torch.arange(0, size, 4, device=device), indexing='ij')
    return torch.stack([xx.flatten() + 2.0, yy.flatten() + 2.0], 1)

def heatmap(points, h, w, stride=4):
    target = torch.zeros(1, 1, h, w, device=points.device)
    # V2: floor avoids PyTorch round-half-to-even and grid bias.
    cells = torch.floor(points / stride).long()
    valid = ((cells[:, 0] >= 0) & (cells[:, 0] < w) &
             (cells[:, 1] >= 0) & (cells[:, 1] < h))
    cells = cells[valid]
    target[0, 0, cells[:, 1], cells[:, 0]] = 1.0
    return target

def sample_desc(desc, points, image_size):
    gx = points[:, 0] / (image_size - 1) * 2 - 1
    gy = points[:, 1] / (image_size - 1) * 2 - 1
    grid = torch.stack([gx, gy], 1)[None, None]
    out = F.grid_sample(desc, grid, align_corners=True).squeeze(-1).squeeze(0).T
    return F.normalize(out, p=2, dim=1)

def info_nce(d1, d2, temperature):
    # Same index is the projected positive. Every other sampled point is a negative.
    logits = d1 @ d2.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--out', default='dtcwt_hpatches_v2.pt')
    ap.add_argument('--temperature', type=float, default=0.07)
    ap.add_argument('--desc-points', type=int, default=512)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = HPatchesPairs(a.data, a.size)
    dl = DataLoader(ds, a.batch, shuffle=True, num_workers=0, pin_memory=(dev == 'cuda'))
    net = DTCWTFeatureNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    all_points = grid_points(a.size, dev)
    for ep in range(a.epochs):
        total = 0.0
        net.train()
        for batch in dl:
            x, y = batch['image1'].to(dev), batch['image2'].to(dev)
            H = batch['H'].to(dev)
            o1, o2 = net(x), net(y)
            _, _, hh, ww = o1['score'].shape
            loss = 0.0
            for n in range(x.shape[0]):
                p = all_points
                q = warp(p, H[n])
                loss = loss + F.binary_cross_entropy(o1['score'][n:n+1], heatmap(p, hh, ww))
                loss = loss + F.binary_cross_entropy(o2['score'][n:n+1], heatmap(q, hh, ww))
                valid = ((q[:, 0] >= 0) & (q[:, 0] < a.size) &
                         (q[:, 1] >= 0) & (q[:, 1] < a.size))
                ids = torch.where(valid)[0]
                if ids.numel() > a.desc_points:
                    ids = ids[torch.randperm(ids.numel(), device=dev)[:a.desc_points]]
                if ids.numel() >= 2:
                    d1 = sample_desc(o1['desc'][n:n+1], p[ids], a.size)
                    d2 = sample_desc(o2['desc'][n:n+1], q[ids], a.size)
                    loss = loss + 0.2 * info_nce(d1, d2, a.temperature)
            loss = loss / x.shape[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            total += float(loss.detach())
        print(f'epoch {ep+1}/{a.epochs} loss={total / len(dl):.4f}')
    torch.save({'model': net.state_dict(), 'config': vars(a)}, a.out)
    print('saved', a.out)

if __name__ == '__main__':
    main()
