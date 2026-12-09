"""클라이언트 업데이트에 노이즈를 넣었을 때의 정확도 (서버 없이, 레포 코드는 import만).

노이즈 크기는 DLG와 같은 축으로 맞춘다: 클라이언트 i의 σ_i = ρ · ‖Δ_i‖ / √d  (ρ = 노이즈 노름 / 업데이트 노름).
--defense clip: 정상 클라이언트가 clip_norm으로 자른 뒤 노이즈를 더하고(로컬 노이즈), 서버가 모든 제출을
다시 clip_norm으로 잘라 평균한다 (clipped_fedavg). 표준 DP-FedAvg(서버가 자른 뒤 노이즈)와 순서가 다르다.
--order central (clip 전용): 서버가 노이즈 없는 제출을 먼저 잘라 평균한 뒤, 로컬 방식과 같은 총량의 노이즈
(정상 클라이언트 σ_i의 가중 합)를 집계값에 더한다. 바뀌는 것은 "노이즈가 서버 재클리핑을 거치느냐" 하나다.
--attack: baseline 환경의 악성이 노이즈 없이 공모 벡터를 낸다.
사용: python fl_noise.py <repo> <out.csv> --rhos 0 0.12 0.4 1 3 [--rounds 40] [--seed 0] [--attack] [--defense clip] [--order central]
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--rhos", type=float, nargs="+", required=True)
parser.add_argument("--rounds", type=int, default=40)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--attack", action="store_true")
parser.add_argument("--defense", choices=("fedavg", "clip", "median"), default="fedavg")  # median: 정상은 노이즈만, 서버는 좌표별 중앙값
# central_fixed: 서버가 악성 ID·실제 노름을 모르는 현실 버전. 전원에 대해 고정 상한 C 기준 σ = ρ·C/√d
parser.add_argument("--order", choices=("local", "central", "central_fixed"), default="local")
args = parser.parse_args()
if args.order != "local" and args.defense != "clip":
    sys.exit("--order central은 --defense clip과 함께 써야 합니다")
if any(not math.isfinite(r) or r < 0 for r in args.rhos):
    sys.exit("ρ는 0 이상의 유한한 값이어야 합니다")
REPO = args.repo.resolve()

from fedsec.aggregation.fedavg import apply_update, weighted_average
from fedsec.aggregation.norms import update_norm
from fedsec.attacks.collusion import collusion_vectors
from fedsec.client.local_train import local_update
from fedsec.data.cifar10 import load_cifar10
from fedsec.data.split import load_split
from fedsec.defenses.clipping import clip_scale, clip_update, clipped_fedavg
from fedsec.defenses.median import coordinate_median
from fedsec.environments.config import load_env_config
from fedsec.environments.schedule import malicious_clients
from fedsec.experiment.config import load_attack_defense, load_config
from fedsec.experiment.evaluate import evaluate
from fedsec.experiment.runtime import client_generator, pick_device, set_seed
from fedsec.models.cnn import build_model

NOISE_SEED_OFFSET = 7_777_777  # 학습용 생성기와 겹치지 않게


def noisy(update: dict, rho: float, gen: torch.Generator) -> dict:
    if rho == 0:
        return update
    d = sum(t.numel() for t in update.values())
    sigma = rho * update_norm(update) / math.sqrt(d)
    return {k: t + sigma * torch.randn(t.shape, generator=gen).to(t) for k, t in update.items()}


def submissions(results, rho: float, gen, malicious, ad) -> list[dict]:
    """정상: (clip이면 자른 뒤) 노이즈. 악성(--attack): 노이즈 없이 공모 벡터."""
    normal = {cid: r.update for cid, r in enumerate(results)}
    if args.defense == "clip":
        normal = {cid: clip_update(u, ad.clip_norm) for cid, u in normal.items()}
    sent = {cid: noisy(u, rho, gen) for cid, u in normal.items()}
    if args.attack:
        raw = {cid: r.update for cid, r in enumerate(results)}
        sent = {**sent, **collusion_vectors(raw, malicious, ad.attack_scale)}
    return [sent[cid] for cid in range(len(results))]


def log_clip_share(rho, rnd, results, sent, malicious, clip_norm) -> None:
    """서버 클리핑 배율과, 클리핑 후 정상 신호(노이즈 제외) 대비 악성 노름의 비중을 기록한다 (결과에는 영향 없음)."""
    scales = [clip_scale(u, clip_norm) for u in sent]
    normal = [cid for cid in range(len(results)) if not (args.attack and cid in malicious)]
    bad = [cid for cid in range(len(results)) if cid not in normal]
    # 정상 신호 = 클라이언트 클리핑 후 노름 × 서버 배율 (노이즈 성분은 평균하면 줄어드므로 뺌)
    sig = sum(min(update_norm(results[c].update), clip_norm) * scales[c] for c in normal)
    mal = sum(update_norm(sent[c]) * scales[c] for c in bad)
    print(f"clipshare rho={rho} round={rnd} normal_scale={sum(scales[c] for c in normal) / len(normal):.3f} "
          f"mal_scale={(sum(scales[c] for c in bad) / len(bad)) if bad else float('nan'):.3f} "
          f"normal_signal={sig:.2f} mal_norm={mal:.2f} mal_share={mal / (mal + sig):.3f}", flush=True)


def flat(update: dict) -> torch.Tensor:
    return torch.cat([t.flatten().float() for t in update.values()])


def log_alignment(rho, rnd, results, sent, aggregated, malicious) -> None:
    """H5: 정상 평균 방향 h(노이즈·클리핑 전) 기준, 서버가 받은 정상 제출의 cos와 최종 집계의 진행률 ⟨agg,h⟩/‖h‖² (결과에 영향 없음)."""
    normal = [c for c in range(len(results)) if not (args.attack and c in malicious)]
    h = torch.stack([flat(results[c].update) for c in normal]).mean(0)
    hn = h.norm()
    cos = [float(torch.dot(flat(sent[c]), h) / (flat(sent[c]).norm() * hn)) for c in normal]
    progress = float(torch.dot(flat(aggregated), h) / hn ** 2)
    print(f"align rho={rho} round={rnd} cos_mean={sum(cos) / len(cos):.3f} cos_min={min(cos):.3f} "
          f"progress={progress:.3f}", flush=True)


def central_noise(aggregated: dict, results, weights, malicious, rho: float, clip_norm: float, gen) -> dict:
    """로컬 방식에서 정상 클라이언트들이 넣었을 노이즈와 같은 총분산을 집계값에 더한다 (재클리핑 없음)."""
    if rho == 0:
        return aggregated
    d = sum(t.numel() for t in aggregated.values())
    total = sum(weights)
    if args.order == "central_fixed":
        sigma = math.sqrt(sum((w / total) ** 2 for w in weights)) * rho * clip_norm / math.sqrt(d)
    else:
        normal = [c for c in range(len(results)) if not (args.attack and c in malicious)]
        sigma = math.sqrt(sum((weights[c] / total * rho * min(update_norm(results[c].update), clip_norm) / math.sqrt(d)) ** 2
                              for c in normal))
    return {k: t + sigma * torch.randn(t.shape, generator=gen).to(t) for k, t in aggregated.items()}


def run(rho: float, cfg, device, clients, val, test, malicious, ad) -> dict:
    set_seed(args.seed)
    model = build_model(cfg.model).to(device)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curve, diverged = [], None
    for rnd in range(1, args.rounds + 1):
        results = [local_update(model, state, data, cfg.train, client_generator(args.seed, rnd, cid))
                   for cid, data in enumerate(clients)]
        gen = torch.Generator().manual_seed(NOISE_SEED_OFFSET + args.seed * 1000 + rnd)
        central = args.order != "local"
        sent = submissions(results, 0 if central else rho, gen, malicious, ad)
        weights = [r.num_samples for r in results]
        if args.defense == "clip" and not central:
            log_clip_share(rho, rnd, results, sent, malicious, ad.clip_norm)
        if args.defense == "clip":
            aggregated = clipped_fedavg(sent, weights, ad.clip_norm)
        elif args.defense == "median":
            aggregated = coordinate_median(sent)
        else:
            aggregated = weighted_average(sent, weights)
        if central:
            aggregated = central_noise(aggregated, results, weights, malicious, rho, ad.clip_norm, gen)
        if args.defense == "clip":
            log_alignment(rho, rnd, results, sent, aggregated, malicious)
        new_state = apply_update(state, aggregated)
        if not all(torch.isfinite(v).all() for v in new_state.values()):
            diverged = rnd   # 발산: 직전 모델로 평가하고 멈춤 (본 실험과 같은 처리)
            break
        state = new_state
        model.load_state_dict(state)
        _, val_acc = evaluate(model, val, cfg.eval_bs)
        curve.append(val_acc)
        print(f"rho={rho} round={rnd} val_acc={val_acc:.4f}", flush=True)
    model.load_state_dict(state)
    _, test_acc = evaluate(model, test, cfg.eval_bs)
    tail = curve[-5:] or [math.nan]
    return {"rho": rho, "seed": args.seed, "rounds": args.rounds, "attack": args.attack, "defense": args.defense,
            "order": args.order, "diverged_round": diverged or "",
            "val_acc_last5": round(sum(tail) / len(tail), 4), "test_acc": round(test_acc, 4),
            "val_curve": " ".join(f"{a:.4f}" for a in curve)}


def main() -> None:
    cfg = load_config(REPO / "configs/base.yaml")
    device = pick_device()
    train_all, test = load_cifar10(REPO / cfg.data_root, device)
    split = load_split(REPO / cfg.split)
    val = train_all.subset(split["val"])
    clients = [train_all.subset(idx) for idx in split["clients"]]
    env = load_env_config(REPO / "configs/env/baseline.yaml")
    malicious = malicious_clients(args.seed, len(clients), env.num_malicious, env.malicious_ids)
    ad = load_attack_defense(REPO / "configs/attack_defense.yaml")
    print(f"attack={args.attack} defense={args.defense} malicious={list(malicious)} clip_norm={ad.clip_norm}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = None
        for rho in args.rhos:
            row = run(rho, cfg, device, clients, val, test, malicious, ad)
            writer = writer or csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
