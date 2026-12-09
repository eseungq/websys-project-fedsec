"""ρ축 위의 프라이버시(DLG MSE)와 성능(FL 테스트 정확도)을 위아래 두 패널로 그린다 (두 축을 겹치지 않음).

사용: python plot_curve.py <results 폴더>  → <results>/privacy_accuracy.png
입력: dlg_curve.csv (이미지별), fl_noise_s*.csv (시드별)
"""
import csv
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(sys.argv[1])
BLUE, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams["font.family"] = ["AppleGothic", "sans-serif"]
X_ZERO = 0.01   # 로그 축에 ρ=0을 놓을 자리 ("0"으로 표시)


def grouped(paths, key):
    out = {}
    for path in paths:
        for row in csv.DictReader(path.open()):
            out.setdefault(float(row["rho"]), []).append(float(row[key]))
    return dict(sorted(out.items()))


def xs(rhos):
    return [r if r > 0 else X_ZERO for r in rhos]


mse = grouped([RESULTS / "dlg_curve.csv"], "mse")
acc = {r: [a * 100 for a in v] for r, v in grouped(sorted(RESULTS.glob("fl_noise_s*.csv")), "test_acc").items()}

fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True)
for rho, values in mse.items():
    top.scatter([xs([rho])[0]] * len(values), values, s=14, color=BLUE, alpha=0.3, linewidths=0)
top.plot(xs(mse), [st.median(v) for v in mse.values()], color=BLUE, lw=2, marker="o", ms=6)
top.set_ylabel("DLG 복원 MSE (높을수록 안전)", color=TEXT)
top.set_title("DLG 복원 MSE — 이미지 5장 (점), 중앙값 (선)", loc="left", fontsize=11, color=TEXT)

means = [st.mean(v) for v in acc.values()]
sds = [st.stdev(v) for v in acc.values()]
bottom.errorbar(xs(acc), means, yerr=sds, color=BLUE, lw=2, marker="o", ms=6, capsize=3)
bottom.set_ylabel("FL 테스트 정확도 (%)", color=TEXT)
bottom.set_title("FL 테스트 정확도 — 시드 3개 평균 ± 표준편차", loc="left", fontsize=11, color=TEXT)
bottom.set_xlabel("ρ = 노이즈 노름 ÷ 신호 노름", color=TEXT)
bottom.set_xscale("log")
ticks = sorted(set(mse) | set(acc))
bottom.set_xticks(xs(ticks), ["0" if t == 0 else f"{t:g}" for t in ticks])
bottom.minorticks_off()

for ax in (top, bottom):
    ax.axvspan(0.1, 0.14, color=GRID, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
top.text(0.145, 0.02, "ρ≈0.12: DLG 무너짐", color=MUTED, fontsize=9)

fig.tight_layout()
fig.savefig(RESULTS / "privacy_accuracy.png", dpi=150)
print(RESULTS / "privacy_accuracy.png")
