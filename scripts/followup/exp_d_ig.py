"""실험 D (Q4 보강): 원 DLG보다 강한 Inverting Gradients 공격으로 SimpleCNN 복원과 노이즈 효과를 다시 잰다.

원 DLG(L-BFGS, 차이 제곱합)는 ReLU 모델·학습된 모델에서 약해서, "노이즈 없이도 실패"가 모델이 안전해서인지
공격이 약해서인지 가를 수 없다. 그래서 Geiping et al., "Inverting Gradients" (NeurIPS 2020)의 구성으로 평가한다.
- 목적: 1 − cos(더미 그래디언트, 받은 그래디언트) + α·TV(더미), 모든 층을 한 벡터로 보고 코사인
- Adam lr 0.1, 그래디언트 부호만 사용, 반복 3/8·5/8·7/8 지점에서 lr ×0.1, 매 스텝 픽셀 [0, 1] 범위로 자름
- 레이블은 공격자가 그래디언트에서 추정 (iDLG: 마지막 층 편향 그래디언트가 작은 순으로 배치 크기만큼 선택)
코드는 논문 설명을 보고 새로 작성했다 (공개 코드 복사 아님).

조건: B1 학습 전 1장, B2 학습 후 1장, B3 학습 전 4장 배치, B4 실제 업데이트(4,500장 1에폭, ρ 0~10).
사용 (`저장소 루트`에서):
  $PY scripts/followup/exp_d_ig.py . --cond B2 --images 27 --rhos 0
"""
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("--cond", choices=["B1", "B2", "B3", "B4"], required=True)
parser.add_argument("--rhos", type=float, nargs="+", default=[0, 0.12, 0.4, 1, 3])
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--images", type=int, nargs="+", default=[1, 27, 38, 52, 61])
parser.add_argument("--iterations", type=int, default=2000)
parser.add_argument("--tv", type=float, default=1e-2)
parser.add_argument("--out-dir", type=Path, default=Path("experiments/live/followup") / "ig")
parser.add_argument("--tag", default="", help="출력 파일 이름 뒤에 붙일 말 (병렬 실행 구분용)")
args = parser.parse_args()

REPO = args.repo.resolve()
sys.path.insert(0, str(HERE))
import torch
import torch.nn.functional as F
import yaml
from metrics import correlations, load_client, score
from torchvision.utils import save_image

from fedsec.attacks.dlg import add_gaussian_noise
from fedsec.client.local_train import TrainConfig, local_update
from fedsec.data.cifar10 import MEAN, STD, TensorData
from fedsec.models.cnn import SimpleCNN

RUN = Path(os.environ.get("FEDSEC_MAIN_DIR", REPO / "experiments/4_main")) / "baseline-normal-fedavg-s0"
NOISE_SEED, LR = 0, 0.1
_mean, _std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)


def load_model(name: str) -> SimpleCNN:
    model = SimpleCNN()
    model.load_state_dict(torch.load(RUN / "models" / name, map_location="cpu"))
    return model.eval()


def flat_norm(tensors) -> float:
    return math.sqrt(float(sum((t.double() ** 2).sum() for t in tensors)))


def gradients(model, x_pix, y) -> list[torch.Tensor]:
    loss = F.cross_entropy(model((x_pix - _mean) / _std), y)
    return [g.detach() for g in torch.autograd.grad(loss, list(model.parameters()))]


def infer_labels(grads, batch: int) -> torch.Tensor:
    """iDLG: 마지막 층 편향 그래디언트 = 평균(softmax − one-hot). 가장 작은(음수) 클래스부터 batch개."""
    return torch.argsort(grads[-1])[:batch]


def total_variation(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def invert(model, grads, labels, iterations, seed, tv) -> tuple[torch.Tensor, float]:
    """픽셀 공간 [0, 1]의 더미를 최적화해 (복원 (B, 3, 32, 32), 마지막 1 − cos)을 돌려준다."""
    params = list(model.parameters())
    target = torch.cat([g.flatten() for g in grads])
    target_norm = target.norm()
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand((len(labels), 3, 32, 32), generator=gen).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=LR)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[iterations * 3 // 8, iterations * 5 // 8, iterations * 7 // 8], gamma=0.1)
    dist = math.nan
    for _ in range(iterations):
        opt.zero_grad()
        loss = F.cross_entropy(model((x - _mean) / _std), labels)
        dummy = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params, create_graph=True)])
        cos_dist = 1 - (dummy @ target) / (dummy.norm() * target_norm + 1e-12)
        objective = cos_dist + tv * total_variation(x)
        x.grad = torch.autograd.grad(objective, x)[0].sign()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0, 1)
        dist = cos_dist.item()
    return x.detach(), dist


indices, pool = load_client(REPO)
model = load_model("final_model.pt" if args.cond == "B2" else "round_000.pt")
d = sum(p.numel() for p in model.parameters())
image_dir = args.out_dir / "images"
image_dir.mkdir(parents=True, exist_ok=True)
rows = []


def log(row: dict) -> None:
    rows.append(row)
    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


def attack(grads, truth: list[int], name: str) -> None:
    """ρ·시드마다 노이즈를 넣고 복원해 행을 남긴다. truth는 원본 학습 인덱스 (B4는 빈 목록)."""
    norm = flat_norm(grads)
    for rho in args.rhos:
        sigma = rho * norm / math.sqrt(d)
        noisy = add_gaussian_noise(grads, sigma, NOISE_SEED)
        labels = infer_labels(noisy, max(len(truth), 1))
        true_labels = sorted(int(pool_labels[indices.index(t)]) for t in truth)
        for seed in args.seeds:
            start = time.perf_counter()
            recon, dist = invert(model, noisy, labels, args.iterations, seed, args.tv)
            save_image(recon, image_dir / f"{name}_rho{rho:g}_seed{seed}.png", nrow=4)
            base = {"cond": args.cond, "image_index": "+".join(map(str, truth)) or "client0", "rho": rho,
                    "sigma": sigma, "grad_norm": norm, "dummy_seed": seed, "cos_dist": dist,
                    "labels_inferred": "+".join(map(str, sorted(labels.tolist()))),
                    "label_correct": sorted(labels.tolist()) == true_labels if truth else "",
                    "seconds": round(time.perf_counter() - start, 1)}
            if not truth:  # B4: 정답이 없으므로 4,500장 중 상관 1등
                c = correlations(recon[0], pool)
                log({**base, "pearson": float(c.max()), "rank": "", "top1_index": indices[int(c.argmax())],
                     "mse": float(((pool[int(c.argmax())] - recon[0]) ** 2).mean())})
                continue
            scores = [score(recon[i], indices, pool, t) for i, t in enumerate(match(recon, truth))]
            log({**base, "pearson": sum(s["pearson"] for s in scores) / len(scores),
                 "rank": max(s["rank"] for s in scores), "rank1": sum(s["rank"] == 1 for s in scores),
                 "mse": sum(float(((pool[indices.index(t)] - recon[i]) ** 2).mean())
                            for i, t in enumerate(match(recon, truth))) / len(truth)})


def match(recon: torch.Tensor, truth: list[int]) -> list[int]:
    """복원 칸 i에 대응하는 원본 인덱스. 1장이면 그대로, 배치면 상관 합이 가장 큰 순열."""
    if len(truth) == 1:
        return truth
    import itertools
    corr = [[float(correlations(recon[i], pool[[indices.index(t)]])[0]) for t in truth] for i in range(len(truth))]
    best = max(itertools.permutations(range(len(truth))), key=lambda p: sum(corr[i][p[i]] for i in range(len(truth))))
    return [truth[best[i]] for i in range(len(truth))]


from torchvision.datasets import CIFAR10

pool_labels = torch.as_tensor(CIFAR10(root=str(REPO / "data"), train=True, download=False).targets)[indices]

if args.cond in ("B1", "B2"):
    for index in args.images:
        x = pool[[indices.index(index)]]
        attack(gradients(model, x, pool_labels[[indices.index(index)]]), [index], f"{args.cond}_img{index}")
elif args.cond == "B3":
    truth = args.images[:4]
    pos = [indices.index(t) for t in truth]
    attack(gradients(model, pool[pos], pool_labels[pos]), truth, "B3")
else:
    train = yaml.safe_load((RUN / "config.yaml").read_text())["train"]
    cfg = TrainConfig(**{k: train[k] for k in ("lr", "momentum", "weight_decay", "local_ep", "local_bs")})
    data = TensorData((pool - _mean) / _std, pool_labels.long())
    state = {k: v.clone() for k, v in model.state_dict().items()}
    result = local_update(SimpleCNN(), state, data, cfg, torch.Generator().manual_seed(0))
    attack([-result.update[n] / cfg.lr for n, _ in model.named_parameters()], [], "B4")

args.out_dir.mkdir(parents=True, exist_ok=True)
out = args.out_dir / f"ig_{args.cond}{args.tag}.csv"
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
print(f"결과: {out}")
