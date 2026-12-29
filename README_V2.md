# DTCWT UAV HPatches V2

V2 fixes two issues found in the first experiment.

- Descriptor training now uses bidirectional InfoNCE with projected positives and in-batch spatial negatives.
- Detector heatmap labels use `floor(points / stride)` instead of `round()`, avoiding the even-grid bias.

Train:

```bash
python train_hpatches.py --data /path/to/HPatches --epochs 10 --batch 2 --size 256 --out dtcwt_hpatches_v2.pt
```

Evaluate with the repository `evaluate.py`:

```bash
python evaluate.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v2.pt --size 256 --topk 500 --tol 3
```

The target is to check whether descriptor cosine similarity remains high for homography-projected positives while becoming lower for spatial negatives. Training loss alone is not a success criterion.
