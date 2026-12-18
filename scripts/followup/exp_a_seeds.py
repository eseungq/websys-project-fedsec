"""실험 A (리뷰 Q2): DLG 복원의 더미 초기값 시드 민감도. 시드 하나를 돌려 CSV 한 개를 쓴다.

사용 (`저장소 루트`에서):
  PY=./.venv/bin/python
  $PY scripts/followup/exp_a_seeds.py . --dummy-seed 0
조건은 configs/dlg.yaml 그대로(LeNet sigmoid, model_seed 0, noise_seed 0, L-BFGS 300회, 이미지 5장)이고
더미 시드와 σ 목록만 바꾼다. 레포 코드는 import만 한다 (run_dlg.run_case가 기존 결과와 같은 행을 만든다).
"""
import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

SIGMAS = (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("--dummy-seed", type=int, required=True)
parser.add_argument("--out-dir", type=Path, default=Path("experiments/live/followup"))
args = parser.parse_args()

REPO = args.repo.resolve()
sys.path.insert(0, str(REPO / "scripts"))
import torch
from run_dlg import load_dlg_config, load_images, run_case
from torchvision.utils import save_image

from fedsec.attacks.dlg import victim_gradients
from fedsec.models.lenet import build_dlg_lenet

cfg = replace(load_dlg_config(REPO / "configs/dlg.yaml"), dummy_seed=args.dummy_seed)
assert cfg.model_seed == 0 and cfg.noise_seed == 0 and cfg.iterations == (300,), "기존 실험 조건과 다릅니다"
model = build_dlg_lenet(cfg.model_seed)
images, classes = load_images(cfg)

image_dir = args.out_dir / "exp_a_images"
image_dir.mkdir(parents=True, exist_ok=True)
out = args.out_dir / f"exp_a_seed{args.dummy_seed}.csv"
rows = []
for index, label, original in images:
    grads = victim_gradients(model, original, torch.tensor([label]))
    for sigma in SIGMAS:
        result, row = run_case(model, grads, original, label, sigma, 300, cfg)
        save_image(result.image.clamp(0, 1), image_dir / f"img{index}_sigma{sigma:g}_seed{args.dummy_seed}.png")
        rows.append({"dummy_seed": args.dummy_seed, "image_index": index, "class": classes[label], "sigma": sigma, **row})
        print(f"seed{args.dummy_seed} img{index} σ={sigma:g} mse={row['mse']:.4g} "
              f"gdn={row['grad_diff_over_noise']} max={row['max_abs_pixel']:.3g} {row['seconds']}s", flush=True)

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"결과: {out}")
