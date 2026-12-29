# DTCWT UAV HPatches V2.2

V2.2 extends V2.1 with DTCWT six-direction orientation-energy pseudo labels and a homography-consistency loss for detector response maps.

```bash
python train_hpatches.py --data /path/to/HPatches --epochs 10 --batch 2 --size 256 --out dtcwt_hpatches_v22.pt
python evaluate.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v22.pt --size 256 --topk 500 --tol 3
python visualize.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v22.pt --pair 0 --topk 200 --out matches_v22.jpg
```

Important diagnostics are full-dataset matching accuracy, repeatability, descriptor cosine separation, and detector response clustering. The homography loss weight defaults to `0.5` and can be changed with `--geom-weight`.
