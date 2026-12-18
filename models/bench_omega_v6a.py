"""Omega Big Batch sweep on TurboV6A (B=128, 192, 256 at T=256 M=64 & M=256)."""
import sys, torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from test_and_bench_v6a import bench_v6a

print("GPU:", torch.cuda.get_device_name())
for B in (128, 192, 256):
    bench_v6a(B, 256, force_m256=False, label=f"Omega_B{B}_M64")
for B in (128, 192):
    bench_v6a(B, 256, force_m256=True, label=f"Omega_B{B}_M256")
