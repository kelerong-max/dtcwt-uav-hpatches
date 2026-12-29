# DTCWT UAV HPatches V2.1

V2.1 adds sparse gradient/local-maximum pseudo keypoint labels and balanced background supervision. It retains bidirectional InfoNCE descriptor training and fixes descriptor sampling and visualization unpacking.

```bash
python train_hpatches.py --data /path/to/HPatches --epochs 10 --batch 2 --size 256 --out dtcwt_hpatches_v21.pt
python evaluate.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v21.pt --size 256 --topk 500 --tol 3
python visualize.py --data /path/to/HPatches --ckpt dtcwt_hpatches_v21.pt --pair 0 --topk 200 --out matches_v21.jpg
```

Important checks after training are full-dataset matching accuracy, repeatability, and within-image descriptor cosine similarity. Do not judge success from training loss alone.
