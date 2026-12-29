# DTCWT UAV HPatches V2.3

V2.3 adds detector response regularization to V2.2:

- `sparse-weight` penalizes unnecessary high responses.
- `peak-weight` encourages confident binary responses instead of broad mid-level plateaus.
- `geom-weight` remains configurable for the homography detector-consistency loss.

Default training:

```bash
python train_hpatches.py --data /path/to/HPatches --epochs 10 --batch 2 --size 256 --geom-weight 0.25 --sparse-weight 0.02 --peak-weight 0.05 --out dtcwt_hpatches_v23_g025.pt
```

Run the requested geometry ablation:

```bash
for g in 0 0.1 0.25 0.5; do
  python train_hpatches.py --data /path/to/HPatches --epochs 10 --batch 2 --size 256 --geom-weight $g --sparse-weight 0.02 --peak-weight 0.05 --out dtcwt_hpatches_v23_g${g}.pt
  python evaluate.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v23_g${g}.pt --size 256 --topk 500 --tol 3
  python visualize.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v23_g${g}.pt --pair 0 --topk 200 --out matches_v23_g${g}.jpg
done
```

Compare full-dataset repeatability, matching accuracy, NMS=3x3 results, and detector clustering. Do not select a model from training loss alone.
