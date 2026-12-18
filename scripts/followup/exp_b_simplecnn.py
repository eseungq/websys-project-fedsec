"""실험 B (리뷰 Q4): 본 실험 모델(SimpleCNN)에서 ρ = ‖noise‖/‖g‖ 노이즈가 DLG 복원을 막는지 잰다.

조건 (하나씩 실행, 조건마다 CSV 한 개):
  B1  학습 전 SimpleCNN(round_000.pt), 이미지 1장 그래디언트
  B2  학습된 SimpleCNN(final_model.pt), 이미지 1장 그래디언트
  B3  학습 전 SimpleCNN, 이미지 4장 배치 1스텝 그래디언트 (더미도 4장)
  B4  학습 전 SimpleCNN, 클라이언트 0의 4,500장 1에폭 로컬 학습 후 가중치 차이 (ρ 0만)
사용 (`저장소 루트`에서):
  $PY scripts/followup/exp_b_simplecnn.py . --cond B1

LeNet 실험(dlg_curve.py)과 같게 맞춘 것: 대상 이미지 5장, noise_seed 0, L-BFGS lr 1 300회, σ = ρ·‖g‖/√d,
MSE는 [0, 1]로 자른 뒤. 다른 것: 모델 입력은 본 실험처럼 정규화(MEAN/STD)된 이미지라 더미도 정규화 공간에서
N(0,1)로 시작하고, 평가할 때만 픽셀 공간으로 되돌린다. 1장 조건은 저장소의 reconstruct를 그대로 쓴다.
"""
import argparse
import csv
import itertools
import math
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("--cond", choices=["B1", "B2", "B3", "B4"], required=True)
parser.add_argument("--rhos", type=float, nargs="+", default=[0, 0.04, 0.12, 0.4])
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--images", type=int, nargs="+", default=[1, 27, 38, 52, 61])
parser.add_argument("--iterations", type=int, default=300)
parser.add_argument("--out-dir", type=Path, default=Path("experiments/live/followup"))
args = parser.parse_args()

REPO = args.repo.resolve()
sys.path.insert(0, str(REPO / "scripts"))
import torch
import torch.nn.functional as F
import yaml
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image

from fedsec.attacks.dlg import LBFGS_LR, add_gaussian_noise, pixel_mse, reconstruct
from fedsec.client.local_train import TrainConfig, local_update
from fedsec.data.cifar10 import MEAN, STD, TensorData
from fedsec.data.split import load_split
from fedsec.models.cnn import SimpleCNN

RUN = Path(os.environ.get("FEDSEC_MAIN_DIR", REPO / "experiments/4_main")) / "baseline-normal-fedavg-s0"
NOISE_SEED = 0
SUCCESS_MSE = 0.01      # LeNet에서 σ 3e-3(형체 뚜렷)이 0.005~0.008. 이 아래를 "복원됨"으로 본다
STALL_RATIO, STALL_PIXEL = 10.0, 1e3
_mean, _std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)


def to_pixel(x: torch.Tensor) -> torch.Tensor:
    return x * _std + _mean


def load_model(name: str) -> SimpleCNN:
    model = SimpleCNN()
    model.load_state_dict(torch.load(RUN / "models" / name, map_location="cpu"))
    return model.eval()


def flat_sq(tensors) -> float:
    return float(sum((t.double() ** 2).sum() for t in tensors))


def batch_gradients(model, x, y) -> list[torch.Tensor]:
    loss = F.cross_entropy(model(x), y)  # 본 실험 로컬 학습과 같은 평균 손실
    return [g.detach() for g in torch.autograd.grad(loss, list(model.parameters()))]


def reconstruct_batch(model, grads, batch, iterations, seed):
    """레포 reconstruct와 같은 L-BFGS DLG를 배치로. 더미마다 soft label을 따로 두고 평균 손실을 맞춘다."""
    gen = torch.Generator().manual_seed(seed)
    dummy = torch.randn((batch, 3, 32, 32), generator=gen).requires_grad_(True)
    logits = torch.randn((batch, grads[-1].shape[0]), generator=gen).requires_grad_(True)
    opt = torch.optim.LBFGS([dummy, logits], lr=LBFGS_LR)
    params = list(model.parameters())

    def diff_fn():
        loss = torch.mean(torch.sum(-F.softmax(logits, -1) * F.log_softmax(model(dummy), -1), -1))
        dg = torch.autograd.grad(loss, params, create_graph=True)
        return sum(((d - g) ** 2).sum() for d, g in zip(dg, grads))

    def closure():
        opt.zero_grad()
        diff = diff_fn()
        dummy.grad, logits.grad = torch.autograd.grad(diff, [dummy, logits])
        return diff.detach()

    diff = math.inf
    for _ in range(iterations):
        opt.step(closure)
        diff = diff_fn().item()
        if not math.isfinite(diff):
            break
    return dummy.detach(), logits.detach(), diff


def best_match_mse(recon_pixel: torch.Tensor, originals: torch.Tensor) -> float:
    """배치 복원은 순서를 알 수 없으므로, 원본과 짝짓는 순열 중 평균 MSE가 가장 작은 값."""
    n = len(originals)
    cost = [[pixel_mse(recon_pixel[i:i + 1], originals[j:j + 1]) for j in range(n)] for i in range(n)]
    return min(sum(cost[i][p[i]] for i in range(n)) / n for p in itertools.permutations(range(n)))


def row_common(grads, noisy, diff, recon_pixel, seconds):
    noise_sq = flat_sq([n - g for n, g in zip(noisy, grads)])
    ratio = diff / noise_sq if noise_sq > 0 else ""
    max_abs = recon_pixel.abs().max().item()
    stalled = (not math.isfinite(diff)) or max_abs > STALL_PIXEL or (ratio != "" and ratio > STALL_RATIO)
    return {"grad_diff": diff, "noise_sq_norm": noise_sq, "grad_diff_over_noise": ratio,
            "max_abs_pixel": max_abs, "stalled": stalled, "seconds": round(seconds, 1)}


cifar = CIFAR10(root=str(REPO / "data"), train=True, download=False)
pixels = torch.from_numpy(cifar.data).permute(0, 3, 1, 2).float().div(255.0)  # (50000, 3, 32, 32) [0, 1]
targets = torch.as_tensor(cifar.targets)
client0 = load_split(REPO / "configs/splits/iid_seed0.json")["clients"][0]
assert all(i in set(client0) for i in args.images)

model = load_model("final_model.pt" if args.cond == "B2" else "round_000.pt")
d = sum(p.numel() for p in model.parameters())
image_dir = args.out_dir / "exp_b_images"
image_dir.mkdir(parents=True, exist_ok=True)
rows = []


def log(row):
    rows.append(row)
    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


if args.cond in ("B1", "B2"):
    for index in args.images:
        x_pix, y = pixels[index:index + 1], targets[index:index + 1]
        grads = batch_gradients(model, (x_pix - _mean) / _std, y)
        norm = math.sqrt(flat_sq(grads))
        for rho in args.rhos:
            sigma = rho * norm / math.sqrt(d)
            noisy = add_gaussian_noise(grads, sigma, NOISE_SEED)
            for seed in args.seeds:
                start = time.perf_counter()
                result = reconstruct(model, noisy, (1, 3, 32, 32), args.iterations, seed, record_every=args.iterations)
                recon = to_pixel(result.image)
                save_image(recon.clamp(0, 1), image_dir / f"{args.cond}_img{index}_rho{rho:g}_seed{seed}.png")
                pred = int(result.label_logits.argmax().item())
                log({"cond": args.cond, "image_index": index, "rho": rho, "sigma": sigma, "grad_norm": norm,
                     "dummy_seed": seed, "mse": pixel_mse(recon, x_pix), "pred_label": pred,
                     "label_correct": pred == int(y), **row_common(grads, noisy, result.grad_diff, recon,
                                                                   time.perf_counter() - start)})

elif args.cond == "B3":
    index = args.images[:4]
    x_pix, y = pixels[index], targets[index]
    grads = batch_gradients(model, (x_pix - _mean) / _std, y)
    norm = math.sqrt(flat_sq(grads))
    for rho in args.rhos:
        sigma = rho * norm / math.sqrt(d)
        noisy = add_gaussian_noise(grads, sigma, NOISE_SEED)
        for seed in args.seeds:
            start = time.perf_counter()
            dummy, logits, diff = reconstruct_batch(model, noisy, len(index), args.iterations, seed)
            recon = to_pixel(dummy)
            save_image(recon.clamp(0, 1), image_dir / f"B3_rho{rho:g}_seed{seed}.png", nrow=4)
            preds = sorted(logits.argmax(-1).tolist())
            log({"cond": "B3", "image_index": "+".join(map(str, index)), "rho": rho, "sigma": sigma,
                 "grad_norm": norm, "dummy_seed": seed, "mse": best_match_mse(recon, x_pix),
                 "pred_label": "+".join(map(str, preds)),
                 "label_correct": preds == sorted(y.tolist()),
                 **row_common(grads, noisy, diff, recon, time.perf_counter() - start)})

else:  # B4: 실제 클라이언트 업데이트(가중치 차이)를 lr로 나눈 의사 그래디언트, ρ 0
    train = yaml.safe_load((RUN / "config.yaml").read_text())["train"]
    cfg = TrainConfig(**{k: train[k] for k in ("lr", "momentum", "weight_decay", "local_ep", "local_bs")})
    data = TensorData((pixels[client0] - _mean) / _std, targets[client0].long())
    start = time.perf_counter()
    global_state = {k: v.clone() for k, v in model.state_dict().items()}
    result = local_update(SimpleCNN(), global_state, data, cfg, torch.Generator().manual_seed(0))
    pseudo = [-result.update[name] / cfg.lr for name, _ in model.named_parameters()]
    print(f"로컬 학습 {len(data)}장 {time.perf_counter() - start:.1f}s, ‖update/lr‖={math.sqrt(flat_sq(pseudo)):.3g}")
    client_pix = pixels[client0]
    for seed in args.seeds:
        start = time.perf_counter()
        rec = reconstruct(model, pseudo, (1, 3, 32, 32), args.iterations, seed, record_every=args.iterations)
        recon = to_pixel(rec.image).clamp(0, 1)
        save_image(recon, image_dir / f"B4_seed{seed}.png")
        mses = ((client_pix - recon) ** 2).mean(dim=(1, 2, 3))
        best = int(mses.argmin())
        log({"cond": "B4", "image_index": f"best_of_{len(client0)}:{client0[best]}", "rho": 0.0, "sigma": 0.0,
             "grad_norm": math.sqrt(flat_sq(pseudo)), "dummy_seed": seed, "mse": float(mses[best]),
             "mse_mean_over_client": float(mses.mean()), "pred_label": int(rec.label_logits.argmax()),
             "label_correct": "",
             **row_common(pseudo, pseudo, rec.grad_diff, to_pixel(rec.image), time.perf_counter() - start)})

for r in rows:
    r["recovered"] = (not r["stalled"]) and r["mse"] < SUCCESS_MSE
suffix = "" if args.iterations == 300 else f"_it{args.iterations}"
if args.cond in ("B1", "B2") and args.images != [1, 27, 38, 52, 61]:
    suffix += "_img" + "-".join(map(str, args.images))  # 이미지별 병렬 실행용.
if args.cond == "B3" and args.rhos != [0, 0.04, 0.12, 0.4]:
    suffix += "_rho" + "-".join(f"{r:g}" for r in args.rhos)
out = args.out_dir / f"exp_b_{args.cond}{suffix}.csv"
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
print(f"결과: {out}")
