"""HPatches training V2.2.
Adds DTCWT orientation-energy pseudo labels and homography consistency for the detector.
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

def energy_heatmap(orientation_energy, h, w, max_points=256):
    """DTCWT six-direction energy -> sparse pseudo keypoint heatmap."""
    e = orientation_energy.mean(1, keepdim=True).detach()
    e = F.interpolate(e, size=(h, w), mode='bilinear', align_corners=False)
    local = e == F.max_pool2d(e, 3, 1, 1)
    score = e.masked_fill(~local, -1)
    target = torch.zeros_like(score)
    k = min(max_points, h * w)
    val, idx = torch.topk(score.flatten(1), k, dim=1)
    target.flatten(1).scatter_(1, idx, (val > 0).float())
    return target

def sample_desc(desc, points, image_size):
    gx = points[:, 0] / (image_size - 1) * 2 - 1; gy = points[:, 1] / (image_size - 1) * 2 - 1
    out = F.grid_sample(desc, torch.stack([gx, gy], 1)[None, None], align_corners=True).squeeze(0).squeeze(1).T
    return F.normalize(out, p=2, dim=1)

def info_nce(d1, d2, temperature):
    logits = d1 @ d2.T / temperature; labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

def balanced_detector_loss(pred, target):
    pos = target.sum().clamp_min(1.0); neg = target.numel() - pos; weight = target * (neg / pos).clamp(1., 20.) + (1 - target)
    return F.binary_cross_entropy(pred, target, weight=weight)

def homography_consistency(score1, score2, H, size):
    """Warp score1 into image2 coordinates and compare full-resolution score maps."""
    b, _, h, w = score1.shape
    s1 = F.interpolate(score1, size=(size, size), mode='bilinear', align_corners=True)
    s2 = F.interpolate(score2, size=(size, size), mode='bilinear', align_corners=True)
    yy, xx = torch.meshgrid(torch.arange(size, device=score1.device), torch.arange(size, device=score1.device), indexing='ij')
    p2 = torch.stack([xx, yy, torch.ones_like(xx)], -1).float().view(-1, 3).T.unsqueeze(0).expand(b, -1, -1)
    invH = torch.linalg.inv(H); p1 = invH @ p2; p1 = p1[:, :2] / p1[:, 2:].clamp_min(1e-6)
    gx = p1[:, 0].view(b, size, size) / (size - 1) * 2 - 1; gy = p1[:, 1].view(b, size, size) / (size - 1) * 2 - 1
    warped = F.grid_sample(s1, torch.stack([gx, gy], -1), align_corners=True, padding_mode='zeros')
    valid = ((gx >= -1) & (gx <= 1) & (gy >= -1) & (gy <= 1)).float().unsqueeze(1)
    return (F.smooth_l1_loss(warped * valid, s2 * valid, reduction='sum') / valid.sum().clamp_min(1.0))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--size', type=int, default=256); ap.add_argument('--batch', type=int, default=2); ap.add_argument('--out', default='dtcwt_hpatches_v22.pt'); ap.add_argument('--temperature', type=float, default=0.07); ap.add_argument('--desc-points', type=int, default=512); ap.add_argument('--pseudo-points', type=int, default=256); ap.add_argument('--geom-weight', type=float, default=0.25); ap.add_argument('--sparse-weight', type=float, default=0.02); ap.add_argument('--peak-weight', type=float, default=0.05); ap.add_argument('--competition-weight', type=float, default=0.1); ap.add_argument('--dnms-weight', type=float, default=0.1); ap.add_argument('--dnms-temperature', type=float, default=0.1)
    a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; ds = HPatchesPairs(a.data, a.size); dl = DataLoader(ds, a.batch, shuffle=True, num_workers=0, pin_memory=(dev == 'cuda')); net = DTCWTFeatureNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4); all_points = grid_points(a.size, dev)
    for ep in range(a.epochs):
        total = 0.; net.train()
        for batch in dl:
            x, y, H = batch['image1'].to(dev), batch['image2'].to(dev), batch['H'].to(dev); o1, o2 = net(x), net(y); _, _, hh, ww = o1['score'].shape; loss = 0.; sparse_total = 0.; peak_total = 0.; comp_total = 0.; dnms_total = 0.
            for n in range(x.shape[0]):
                t1 = energy_heatmap(o1['orientation_energy'][n:n+1], hh, ww, a.pseudo_points); t2 = energy_heatmap(o2['orientation_energy'][n:n+1], hh, ww, a.pseudo_points); loss += balanced_detector_loss(o1['score'][n:n+1], t1); loss += balanced_detector_loss(o2['score'][n:n+1], t2); comp_total += local_competition_loss(o1['score'][n:n+1], t1) + local_competition_loss(o2['score'][n:n+1], t2); dn1 = differentiable_nms(o1['score'][n:n+1], a.dnms_temperature); dn2 = differentiable_nms(o2['score'][n:n+1], a.dnms_temperature); dnms_total += (o1['score'][n:n+1] - dn1).abs().mean() + (o2['score'][n:n+1] - dn2).abs().mean()
                sp1, pk1 = response_regularization(o1['score'][n:n+1]); sp2, pk2 = response_regularization(o2['score'][n:n+1]); sparse_total += sp1 + sp2; peak_total += pk1 + pk2
                p = all_points; q = warp(p, H[n]); valid = ((q[:, 0] >= 0) & (q[:, 0] < a.size) & (q[:, 1] >= 0) & (q[:, 1] < a.size)); ids = torch.where(valid)[0]
                if ids.numel() > a.desc_points: ids = ids[torch.randperm(ids.numel(), device=dev)[:a.desc_points]]
                if ids.numel() >= 2: loss += 0.2 * info_nce(sample_desc(o1['desc'][n:n+1], p[ids], a.size), sample_desc(o2['desc'][n:n+1], q[ids], a.size), a.temperature)
            loss = loss / x.shape[0] + a.geom_weight * homography_consistency(differentiable_nms(o1['score'], a.dnms_temperature), differentiable_nms(o2['score'], a.dnms_temperature), H, a.size) + a.sparse_weight * sparse_total / x.shape[0] + a.peak_weight * peak_total / x.shape[0] + a.competition_weight * comp_total / x.shape[0] + a.dnms_weight * dnms_total / x.shape[0]; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); total += float(loss.detach())
        print(f'epoch {ep+1}/{a.epochs} loss={total / len(dl):.4f}')
    torch.save({'model': net.state_dict(), 'config': vars(a)}, a.out); print('saved', a.out)
if __name__ == '__main__': main()




