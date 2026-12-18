"""대비에 영향받지 않는 복원 평가 지표. SimpleCNN 복원은 흐리고 대비가 낮아 MSE로는 형체 유무를 가르지 못한다.

- pearson: 복원과 원본 픽셀(3×32×32)의 피어슨 상관계수. 밝기·대비를 바꿔도 같다
- rank: 클라이언트 0의 4,500장 중 복원과 상관이 높은 순서로 원본이 몇 등인지 (1 = 복원만 보고 원본을 찾아냄).
  무작위 이미지라면 평균 2,250등, 1등일 확률 1/4,500
"""
from pathlib import Path

import torch
from torchvision.datasets import CIFAR10

from fedsec.data.split import load_split


def load_client(repo: Path, client: int = 0) -> tuple[list[int], torch.Tensor]:
    """(클라이언트의 학습 인덱스 목록, 그 이미지들 [0, 1] (N, 3, 32, 32))."""
    indices = load_split(repo / "configs/splits/iid_seed0.json")["clients"][client]
    data = CIFAR10(root=str(repo / "data"), train=True, download=False).data
    return indices, torch.from_numpy(data[indices]).permute(0, 3, 1, 2).float().div(255.0)


def _standardize(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1).double()
    flat = flat - flat.mean(dim=1, keepdim=True)
    return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)


def correlations(recon: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """recon (3, 32, 32) 한 장과 pool (N, 3, 32, 32) 각각의 피어슨 상관계수 (N,)."""
    return _standardize(pool) @ _standardize(recon.unsqueeze(0)).squeeze(0)


def score(recon: torch.Tensor, indices: list[int], pool: torch.Tensor, true_index: int) -> dict:
    """복원 한 장의 원본 상관, 원본 식별 순위, 상관 1등 이미지."""
    r = correlations(recon.clamp(0, 1), pool)
    pos = indices.index(true_index)
    rank = int((r > r[pos]).sum()) + 1
    return {"pearson": float(r[pos]), "rank": rank, "top1_index": indices[int(r.argmax())]}


if __name__ == "__main__":  # 자체 점검: 원본은 1등, 무작위는 원본과 상관 약 0
    import sys
    repo = Path(sys.argv[1]).resolve()
    idx, pool = load_client(repo)
    s = score(pool[idx.index(27)], idx, pool, 27)
    assert s["rank"] == 1 and abs(s["pearson"] - 1) < 1e-9, s
    noise = score(torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(0)), idx, pool, 27)
    assert abs(noise["pearson"]) < 0.1 and noise["rank"] > 100, noise
    print("metrics 점검 통과", s, noise)
