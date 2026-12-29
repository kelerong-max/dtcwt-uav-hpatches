# DTCWT UAV feature prototype
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install a CUDA build matching your NVIDIA driver from pytorch.org first if needed.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install pytorch_wavelets pillow numpy tqdm
# smoke test
python -c "import torch; from model import DTCWTFeatureNet; m=DTCWTFeatureNet(); x=torch.rand(1,3,256,256); print({k:tuple(v.shape) for k,v in m(x).items()})"
# train on an image folder
python train.py --data D:\datasets\HPatches\v_sequence --epochs 10 --batch 8 --size 256
