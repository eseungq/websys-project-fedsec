"""ρ(노이즈/신호 비)마다 DLG 복원 MSE를 잰다. 이미지마다 σ = ρ·‖g‖/√d 로 역산해 FL 실험(fl_noise.py)과 같은 ρ 축에 맞춘다.

사용: python dlg_curve.py <repo> <out.csv> --rhos 0 0.04 0.12 0.4 1 3
레포 코드는 import만 한다. 설정(이미지·시드·반복 횟수)은 configs/dlg.yaml 그대로.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--rhos", type=float, nargs="+", required=True)
args = parser.parse_args()

REPO = args.repo.resolve()
sys.path.insert(0, str(REPO / "scripts"))
import torch
from run_dlg import load_dlg_config, load_images, run_case
from fedsec.attacks.dlg import victim_gradients
from fedsec.models.lenet import build_dlg_lenet

cfg = load_dlg_config(REPO / "configs/dlg.yaml")
model = build_dlg_lenet(cfg.model_seed)
d = sum(p.numel() for p in model.parameters())
iterations = cfg.iterations[-1]

rows = []
for index, label, image in load_images(cfg)[0]:
    grads = victim_gradients(model, image, torch.tensor([label]))
    norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads))
    for rho in args.rhos:
        sigma = rho * norm / math.sqrt(d)
        _, row = run_case(model, grads, image, label, sigma, iterations, cfg)
        rows.append({"image": index, "rho": rho, "sigma": round(sigma, 6), "grad_norm": round(norm, 3), **row})
        print(f"img{index} ρ={rho:g} σ={sigma:.4f} mse={row['mse']:.4f} diverged={row['diverged']} {row['seconds']}s", flush=True)

args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
