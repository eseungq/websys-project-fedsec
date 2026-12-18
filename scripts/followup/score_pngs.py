"""실험 B(DLG)의 복원 PNG에 metrics.py 지표(원본 상관, 4,500장 중 원본 식별 순위)를 매겨 results/scores_b.csv로 쓴다.

사용 (`저장소 루트`에서): $PY scripts/followup/score_pngs.py .
PNG는 [0, 1]로 잘라 8비트로 저장된 값이라 원본 텐서와 1/255 이내로 다르다 (상관에는 영향이 거의 없음).
"""
import csv
import itertools
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import correlations, load_client, score

REPO = Path(sys.argv[1]).resolve()
RES = Path("experiments/live/followup")
DIRS = (RES, RES / "b_high_rho")
PAD, SIZE = 2, 32  # torchvision save_image 격자 (B3: 4칸 한 줄)


def load_png(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        return torch.from_numpy(__import__("numpy").array(im.convert("RGB"))).permute(2, 0, 1).float().div(255.0)


indices, pool = load_client(REPO)
out = []
for d in DIRS:
    for csv_path in sorted(d.glob("exp_b_B*.csv")):
        for r in csv.DictReader(csv_path.open()):
            rho, seed, cond = float(r["rho"]), r["dummy_seed"], r["cond"]
            base = {"source": csv_path.relative_to(RES).as_posix(), "cond": cond, "image_index": r["image_index"],
                    "rho": rho, "dummy_seed": seed, "mse": r["mse"], "grad_diff": r["grad_diff"],
                    "label_correct": r["label_correct"]}
            if cond in ("B1", "B2"):
                img = load_png(d / "exp_b_images" / f"{cond}_img{r['image_index']}_rho{rho:g}_seed{seed}.png")
                out.append({**base, **score(img, indices, pool, int(r["image_index"]))})
            elif cond == "B3":
                grid = load_png(d / "exp_b_images" / f"B3_rho{rho:g}_seed{seed}.png")
                tiles = [grid[:, PAD:PAD + SIZE, PAD + i * (SIZE + PAD):PAD + i * (SIZE + PAD) + SIZE] for i in range(4)]
                truth = [int(t) for t in r["image_index"].split("+")]
                pos = [indices.index(t) for t in truth]
                corr = [correlations(t, pool) for t in tiles]
                # 복원 칸과 원본의 짝: 상관 합이 가장 큰 순열
                perm = max(itertools.permutations(range(4)), key=lambda p: sum(corr[i][pos[p[i]]] for i in range(4)))
                ranks = [int((corr[i] > corr[i][pos[perm[i]]]).sum()) + 1 for i in range(4)]
                out.append({**base, "pearson": sum(float(corr[i][pos[perm[i]]]) for i in range(4)) / 4,
                            "rank": max(ranks), "top1_index": f"rank1 {sum(k == 1 for k in ranks)}/4, ranks {ranks}"})
            else:  # B4: 정답 이미지가 없으므로 4,500장 중 상관 1등과의 상관
                img = load_png(d / "exp_b_images" / f"B4_seed{seed}.png")
                c = correlations(img, pool)
                out.append({**base, "pearson": float(c.max()), "rank": "", "top1_index": indices[int(c.argmax())]})

with (RES / "scores_b.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
print(f"{len(out)}행 → {RES / 'scores_b.csv'}")
