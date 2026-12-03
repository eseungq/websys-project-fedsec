"""대시보드 시연용 모델 역추적(DLG): 연합학습 라운드마다 서버(공격자)가 채택된 클라이언트 1명을 골라 복원한다.

명세·보고서의 DLG 실험(scripts/run_dlg.py)은 학습 성능 비교와 분리되어 있다. 이 모듈은 시연용 확장으로,
운영 환경이 "누가 노출되는가"(그 라운드에 채택된 클라이언트)를 바꾸는 효과만 연결한다. 복원은 run_dlg.py와 같은
구성(학습 전 LeNet, 이미지 한 장의 그래디언트, L-BFGS)이며 연합학습 모델(SimpleCNN)과는 별개다.

- 피해자: 그 라운드에 채택된 클라이언트 중 (시드, 라운드)로 1명
- 이미지: 피해자 데이터에서 (시드, 라운드)로 1장 (픽셀 [0, 1], 정규화 없음)
- 노이즈: σ 0 / 1e-2 / 1e-1을 모두 같은 그래디언트에 적용해 각각 복원 (반복 100회 고정)
- 원본 이미지와 정답 레이블은 피해자 그래디언트 계산과 평가에만 쓰고 복원 함수에는 주지 않는다
- 최적화 정체 대응: 더미 시작값이 나쁘면 L-BFGS가 처음에 크게 튀어 픽셀이 폭주하고 Sigmoid가 포화되어 멈춘다
  (노이즈와 무관, docs/stages/3_DLG-결과.md 실험 4). 공격자가 볼 수 있는 그래디언트 차이를 노이즈 바닥
  (σ² × 파라미터 수, 방어 설정 σ는 공개된 값으로 가정)과 비교해 정체를 알아보고, 더미 시드를 바꿔 최대
  MAX_ATTEMPTS번 다시 복원한 뒤 그래디언트 차이가 가장 작은 결과를 쓴다
결과: <실행 폴더>/dlg/dlg_rounds.csv (라운드 × σ 한 줄), 원본·복원 PNG
"""

import math
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.utils import save_image

from fedsec.attacks.dlg import Reconstruction, add_gaussian_noise, pixel_mse, reconstruct, victim_gradients
from fedsec.data.split import load_split
from fedsec.logger.progress import no_progress
from fedsec.logger.run_log import _append_rows
from fedsec.models.lenet import build_dlg_lenet

SIGMAS = (0.0, 1e-2, 1e-1)   # configs/dlg.yaml의 기본 σ: 방어 없음 / 작음 / 큼 (docs/stages/3_DLG-결과.md)
ITERATIONS = 100             # σ 0은 80~130회면 복원된다. 시연 시간을 줄이려고 300회 대신 100회
MAX_ATTEMPTS = 8             # 정체하면 더미 시드를 바꿔 다시 복원하는 최대 횟수 (정체는 1~5초 만에 끝나 비용이 작다)
# 정체 판정: 그래디언트 차이 > max(STALL_DIFF, STALL_RATIO × σ² × 파라미터 수). 측정값 (CIFAR-10, 100회)
# - σ 0: 수렴 ≤ 0.007, 정체 ≥ 11
# - σ 0.01·0.1: 수렴하면 노이즈 바닥의 0.81~1.22배, 정체하면 4~1,200배
# (더미 픽셀 크기는 σ 0.1에서 수렴해도 20~30까지 커져 기준으로 쓰지 않는다)
STALL_DIFF = 1.0
STALL_RATIO = 2.0
DLG_DIR = "dlg"
ROUNDS_CSV = "dlg_rounds.csv"


def is_stalled(result: Reconstruction, sigma: float, num_params: int) -> bool:
    """공격자가 볼 수 있는 값만 쓴다: 발산했거나, 그래디언트 차이가 노이즈 바닥보다 훨씬 크면 정체."""
    if result.diverged or not math.isfinite(result.grad_diff):
        return True
    return result.grad_diff > max(STALL_DIFF, STALL_RATIO * sigma ** 2 * num_params)


def original_name(round_idx: int, victim: int, index: int) -> str:
    return f"r{round_idx:03d}_c{victim}_img{index}_original.png"


def reconstructed_name(round_idx: int, victim: int, index: int, sigma: float) -> str:
    return f"r{round_idx:03d}_c{victim}_img{index}_sigma{sigma:g}.png"


def pick(purpose: str, seed: int, round_idx: int, choices: Sequence[int]) -> int:
    """문자열 시드(SHA-512)로 고른다: 같은 시드·라운드·후보면 기기와 상관없이 같은 값 (environments/schedule.py와 같은 방식)."""
    if not choices:
        raise ValueError("고를 후보가 없습니다.")
    return random.Random(f"{purpose}:{seed}:{round_idx}").choice(sorted(choices))


class LiveDLG:
    """run_clients(round_hook=...)에 넘기는 라운드 훅. 부를 때마다 한 라운드의 복원 결과 행을 돌려준다."""

    def __init__(self, out_dir: Path, seed: int, client_indices: Sequence[Sequence[int]], images: np.ndarray,
                 labels: Sequence[int], classes: Sequence[str], model_seed: int = 0, noise_seed: int = 0,
                 dummy_seed: int = 0, sigmas: Sequence[float] = SIGMAS, iterations: int = ITERATIONS):
        """images: CIFAR-10 학습 이미지 전체 (N, 32, 32, 3) uint8, labels: 정답 클래스, client_indices: 분할 파일의 clients."""
        if iterations <= 0 or not sigmas:
            raise ValueError("iterations는 1 이상, sigmas는 1개 이상이어야 합니다.")
        self.out_dir = out_dir / DLG_DIR
        self.seed = seed
        self.client_indices = [list(indices) for indices in client_indices]
        self.images = images
        self.labels = labels
        self.classes = classes
        self.noise_seed = noise_seed
        self.dummy_seed = dummy_seed
        self.sigmas = tuple(sigmas)
        self.iterations = iterations
        self.model = build_dlg_lenet(model_seed)   # CPU, 학습하지 않은 LeNet (run_dlg.py와 같은 구성)
        self.num_params = sum(p.numel() for p in self.model.parameters())
        self.progress = no_progress   # 대시보드 실시간 표시: 피해자·복원 중인 σ·시도 (logger/progress.py)
        self._dlg_state: dict = {}

    def _report(self, **changes) -> None:
        self._dlg_state = {**self._dlg_state, **changes}
        self.progress(phase="dlg", dlg=self._dlg_state)

    def _original(self, index: int) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.images[index])).permute(2, 0, 1).float().div(255.0).unsqueeze(0)

    def _reconstruct(self, noisy: list[torch.Tensor], shape: tuple[int, ...],
                     sigma: float) -> tuple[Reconstruction, int, int]:
        """공격자 쪽 복원. 정체하면 더미 시드를 바꿔 다시 하고, 그래디언트 차이가 가장 작은 결과를 고른다.

        반환: (고른 결과, 그 결과의 더미 시드, 시도 횟수). 원본·정답은 쓰지 않는다 (σ는 공개된 방어 설정).
        """
        tried = []
        for attempt in range(MAX_ATTEMPTS):
            seed = self.dummy_seed + attempt
            self._report(attempt=attempt + 1)
            result = reconstruct(self.model, noisy, shape, self.iterations, seed, record_every=self.iterations)
            tried.append((result, seed))
            if not is_stalled(result, sigma, self.num_params):
                break
        finite = [(r, s) for r, s in tried if math.isfinite(r.grad_diff)] or tried
        best, seed = min(finite, key=lambda pair: pair[0].grad_diff if math.isfinite(pair[0].grad_diff) else math.inf)
        return best, seed, len(tried)

    def __call__(self, round_idx: int, accepted: Sequence[int]) -> list[dict]:
        """채택된 클라이언트가 없으면(그 라운드에 서버가 받은 업데이트가 없음) 공격하지 않는다."""
        if not accepted:
            print(f"DLG 라운드 {round_idx}: 채택된 클라이언트가 없어 공격하지 않음", flush=True)
            return []
        victim = pick("dlg-victim", self.seed, round_idx, accepted)
        index = pick("dlg-image", self.seed, round_idx, self.client_indices[victim])
        label = int(self.labels[index])
        self._dlg_state = {}
        self._report(round=round_idx, victim=victim, sigma=None, attempt=None, done=[])
        original = self._original(index)
        clean = victim_gradients(self.model, original, torch.tensor([label]))   # 피해자 쪽 (정답 레이블 사용)

        self.out_dir.mkdir(parents=True, exist_ok=True)
        save_image(original, self.out_dir / original_name(round_idx, victim, index))
        rows = []
        for sigma in self.sigmas:
            noisy = add_gaussian_noise(clean, sigma, self.noise_seed)   # 방어: 전송 전에 노이즈
            self._report(sigma=sigma, attempt=None)
            start = time.perf_counter()
            # 공격자 쪽: 모델과 받은 그래디언트만 입력 (원본·정답 없음)
            result, dummy_seed, attempts = self._reconstruct(noisy, tuple(original.shape), sigma)
            seconds = time.perf_counter() - start
            pred = int(result.label_logits.argmax(dim=-1).item())
            name = reconstructed_name(round_idx, victim, index, sigma)
            save_image(result.image.clamp(0.0, 1.0), self.out_dir / name)
            rows.append({
                "round": round_idx, "victim": victim, "image_index": index, "label": label,
                "class": self.classes[label], "sigma": sigma, "iterations": result.iterations,
                "diverged": result.diverged, "mse": pixel_mse(result.image, original),   # 평가에서만 원본 사용
                "pred_label": pred, "label_correct": pred == label, "seconds": round(seconds, 2),
                "attempts": attempts, "dummy_seed": dummy_seed, "grad_diff": result.grad_diff,
                "max_abs_pixel": result.image.abs().max().item(),
                "stalled": is_stalled(result, sigma, self.num_params),   # 모든 시도가 정체 (방어 효과로 세면 안 됨)
                "original": original_name(round_idx, victim, index), "reconstructed": name,
            })
            self._report(attempt=None, done=[*self._dlg_state.get("done", []), sigma])
        _append_rows(self.out_dir / ROUNDS_CSV, rows)
        self._report(sigma=None, finished=True)
        shown = ", ".join(f"σ={r['sigma']:g} MSE {r['mse']:.4f}"
                          + (f" (시도 {r['attempts']}회{', 정체' if r['stalled'] else ''})" if r["attempts"] > 1 else "")
                          for r in rows)
        print(f"DLG 라운드 {round_idx}: 피해자 클라이언트 {victim}, 이미지 {index}({self.classes[label]}) → {shown}",
              flush=True)
        return rows


def load_live_dlg(out_dir: Path, seed: int, split_path: Path, repo_root: Path, dlg_config: Path) -> LiveDLG:
    """configs/dlg.yaml의 시드·데이터 위치와 환경의 분할 파일로 훅을 만든다. 데이터는 내려받지 않는다."""
    from torchvision.datasets import CIFAR10   # 시험에서 가짜 데이터로 LiveDLG만 쓸 때 불러오지 않게

    cfg = yaml.safe_load(dlg_config.read_text(encoding="utf-8"))
    try:
        dataset = CIFAR10(root=str(repo_root / cfg["data_root"]), train=True, download=False)
    except RuntimeError as error:
        raise FileNotFoundError(f"CIFAR-10 데이터가 없습니다: {repo_root / cfg['data_root']} (내려받지 않습니다)") from error
    return LiveDLG(out_dir, seed, load_split(split_path)["clients"], dataset.data, dataset.targets, dataset.classes,
                   model_seed=int(cfg["model_seed"]), noise_seed=int(cfg["noise_seed"]),
                   dummy_seed=int(cfg["dummy_seed"]))
