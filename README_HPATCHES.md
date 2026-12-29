# HPatches complete pipeline
python train_hpatches.py --data D:\datasets\HPatches --epochs 10 --batch 2 --size 256 --out dtcwt_hpatches.pt
python evaluate.py --data D:\datasets\HPatches --ckpt dtcwt_hpatches.pt --size 256 --topk 500 --tol 3
python visualize.py --data D:\datasets\HPatches --ckpt dtcwt_hpatches.pt --pair 0 --out matches.jpg
