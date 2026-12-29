# DTCWT UAV HPatches V2.4

V2.4 adds detector local competition and differentiable NMS.

- `competition-weight` makes pseudo-positive responses exceed their 8-neighbour responses.
- `dnms-weight` and `dnms-temperature` add soft NMS regularization and use the soft-NMS response for homography consistency.
- V2.3 sparse, peakiness, DTCWT pseudo labels, and InfoNCE remain enabled.

Recommended run:

```bash
python train_hpatches.py --data /path/to/HPatches --epochs 10 --batch 2 --size 256 --geom-weight 0.25 --sparse-weight 0.02 --peak-weight 0.05 --competition-weight 0.1 --dnms-weight 0.1 --dnms-temperature 0.1 --out dtcwt_hpatches_v24.pt
python evaluate.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v24.pt --size 256 --topk 500 --tol 3
python visualize.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v24.pt --pair 0 --topk 200 --out matches_v24.jpg
```

Compare full-dataset matching accuracy, repeatability, NMS=3x3 results, detector cluster rate, and descriptor cosine separation against V2.3 g=0.25.
