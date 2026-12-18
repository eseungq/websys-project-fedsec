"""B4(정답 없음)의 "4,500장 중 최대 상관" 기준선: 클라이언트 0에 없는 이미지(클라이언트 1의 앞 200장)가
클라이언트 0의 4,500장과 우연히 갖는 최대 상관의 분포. B4 복원의 최대 상관이 이 범위 안이면 특정 이미지를 복원했다는 증거가 아니다.
사용: $PY scripts/followup/null_baseline.py .
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import correlations, load_client

repo = Path(sys.argv[1]).resolve()
_, pool = load_client(repo, 0)
_, other = load_client(repo, 1)
best = torch.tensor([float(correlations(x, pool).max()) for x in other[:200]])
q = torch.quantile(best, torch.tensor([0.05, 0.5, 0.95])).tolist()
print(f"다른 클라이언트 이미지 200장의 최대 상관: 5% {q[0]:.3f}, 중앙값 {q[1]:.3f}, 95% {q[2]:.3f}, 최대 {best.max():.3f}")
