"""Fail-closed RTX 4050/PyTorch CUDA verification; no dataset/model inference."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone


def main():
    listing = subprocess.check_output(['nvidia-smi', '-L'], text=True)
    devices = re.findall(r'NVIDIA GeForce RTX 4050 Laptop GPU \(UUID: (GPU-[^)]+)\)', listing)
    if len(devices) != 1:
        raise RuntimeError('Exactly one RTX 4050 Laptop GPU is required')
    selected = os.environ.get('CUDA_VISIBLE_DEVICES')
    if selected and selected != devices[0]:
        raise RuntimeError('CUDA_VISIBLE_DEVICES does not select the detected RTX 4050 UUID')
    os.environ['CUDA_VISIBLE_DEVICES'] = devices[0]
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    import torch
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError('CUDA-enabled PyTorch with working NVIDIA driver is required; no CPU fallback')
    if torch.cuda.device_count() != 1 or 'RTX 4050 Laptop GPU' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Unexpected CUDA device mapping')
    device = torch.device('cuda:0')
    with torch.inference_mode():
        x = torch.ones((256, 256), dtype=torch.float16, device=device)
        y = x @ x
        torch.cuda.synchronize(device)
        if y.device != device or not torch.all(y == 256).item():
            raise RuntimeError('FP16 CUDA calculation verification failed')
    result = {
        'utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0), 'uuid': devices[0], 'device': str(device),
        'vram_bytes': torch.cuda.get_device_properties(0).total_memory,
        'fp16_cuda_matmul': 'passed',
        'research_inference_benchmark': False,
    }
    out = Path(__file__).resolve().parents[1] / 'logs' / 'cuda-verification.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    del x, y
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
