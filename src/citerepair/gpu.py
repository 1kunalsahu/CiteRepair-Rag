"""CUDA-only device selection, exclusive model ownership and telemetry."""
import gc
import os
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from .storage import ROOT


def initialize():
    output = subprocess.check_output(['nvidia-smi', '-L'], text=True)
    uuids = re.findall(r'NVIDIA GeForce RTX 4050 Laptop GPU \(UUID: (GPU-[^)]+)\)', output)
    if len(uuids) != 1:
        raise RuntimeError('Exactly one RTX 4050 Laptop GPU required')
    if os.environ.get('CUDA_VISIBLE_DEVICES', uuids[0]) != uuids[0]:
        raise RuntimeError('CUDA_VISIBLE_DEVICES must equal the RTX 4050 UUID')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuids[0]
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    import torch
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError('Working CUDA PyTorch required; CPU fallback forbidden')
    if torch.cuda.device_count() != 1 or 'RTX 4050' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Unexpected CUDA device')
    return uuids[0]


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


@contextmanager
def exclusive():
    from filelock import FileLock
    (ROOT / 'logs').mkdir(exist_ok=True)
    with FileLock(str(ROOT / 'logs' / 'gpu.lock'), timeout=0):
        initialize()
        yield


class Telemetry:
    def __init__(self, path):
        self.path = path
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        def sample():
            with self.path.open('w', encoding='utf-8') as f:
                f.write('timestamp, uuid, utilization_percent, used_MiB, total_MiB, temperature_C, power_W\n')
                while not self.stop.is_set():
                    try:
                        row = subprocess.check_output(['nvidia-smi', '--query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', '--format=csv,noheader,nounits'], text=True)
                        f.write(row)
                        f.flush()
                    except subprocess.SubprocessError as exc:
                        f.write('# telemetry error: ' + str(exc) + '\n')
                    self.stop.wait(1)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=10)
