"""결론 추가 슬라이드 그림: 공격 + 클리핑에서 노이즈 위치(클라이언트 vs 서버)에 따른 테스트 정확도.

사용: python plot_defense_clash.py <results 폴더>  → <results>/defense_clash.png (matplotlib 필요)
선: ① 로컬 노이즈 → 서버 재클리핑, ② 서버 클리핑 → 노이즈(현실 버전 central_fixed), 회색 점선 = 공격 없음(①).
②의 ρ 0은 노이즈가 없어 ①과 같은 조건이므로 ① 값을 쓴다.
"""
import csv
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(sys.argv[1])
BLUE, ORANGE, TEXT, MUTED, GRID, SHADE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#f2f2f2"
plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "sans-serif"]
DLG_RHO = 0.12   # DLG 복원이 무너지는 지점 (dlg_curve.csv)


def grouped(patterns: list[str]) -> dict[float, list[float]]:
    out: dict[float, list[float]] = {}
    for pattern in patterns:
        for path in sorted(RESULTS.glob(pattern)):
            for row in csv.DictReader(path.open()):
                out.setdefault(float(row["rho"]), []).append(float(row["test_acc"]) * 100)
    return dict(sorted(out.items()))


local = grouped(["fl_clip_attack_s[012].csv", "fl_clip_attack_mid_s[012].csv"])
fixed = {0.0: local[0.0], **grouped(["fl_clip_attack_cfixed_s[012].csv", "fl_clip_attack_cfixed2_s[012].csv"])}
normal = grouped(["fl_clip_normal_s[012].csv", "fl_clip_normal_mid_s[012].csv"])
assert all(len(v) == 3 for d in (local, fixed, normal) for v in d.values()), "시드 3개가 아닌 ρ가 있습니다"

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.axvspan(DLG_RHO, 3.15, color=SHADE, zorder=0)
ax.text(DLG_RHO + 0.08, 45, "DLG 복원 실패 구간 (ρ ≥ 0.12,\n학습 전 LeNet · 이미지 1장)", color=MUTED, fontsize=8, va="bottom")


def line(data: dict[float, list[float]], color: str, label: str, gap_before: float | None = None, **style) -> None:
    """gap_before: 이 ρ 앞 구간은 측정하지 않았으므로 점선으로 잇는다 (②는 ρ 0·2·3만 측정)."""
    rhos = list(data)
    means = [st.mean(v) for v in data.values()]
    err = [[m - min(v) for m, v in zip(means, data.values())], [max(v) - m for m, v in zip(means, data.values())]]
    if gap_before is None:
        ax.errorbar(rhos, means, yerr=err, color=color, lw=2, marker="o", ms=6, capsize=3, elinewidth=1, label=label,
                    markeredgecolor="white", markeredgewidth=1.5, **style)
    else:
        k = rhos.index(gap_before)
        ax.plot(rhos[k - 1:k + 1], means[k - 1:k + 1], color=color, lw=2, ls=(0, (3, 2.5)))
        ax.plot(rhos[k:], means[k:], color=color, lw=2)
        ax.errorbar(rhos, means, yerr=err, color=color, lw=2, ls="none", marker="o", ms=6, capsize=3, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.plot([], [], color=color, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.annotate(f"{means[-1]:.1f}%", (rhos[-1], means[-1]), xytext=(8, 0), textcoords="offset points",
                color=TEXT, fontsize=9, va="center")


line(normal, "#9c9c9c", "공격 없음 (①)", ls="--")
line(fixed, ORANGE, "② 서버가 자른 뒤 노이즈 (ρ 0·2·3 측정, 점선은 미측정)", gap_before=2.0)
line(local, BLUE, "① 클라이언트 노이즈 → 서버가 다시 자름")

ax.set_xlim(-0.1, 3.4)
ax.set_ylim(20, 80)
ax.set_xlabel("노이즈 크기 ρ (노이즈 노름 ÷ 업데이트 노름)", color=TEXT)
ax.set_ylabel("테스트 정확도 (%)", color=TEXT)
ax.set_title("공격(악성 2명) + 클리핑: 노이즈를 어디서 넣느냐에 따라 갈린다", color=TEXT, fontsize=11, loc="left")
ax.grid(axis="y", color=GRID, lw=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
ax.tick_params(colors=MUTED)
handles, labels = ax.get_legend_handles_labels()
order = sorted(range(len(labels)), key=lambda i: ("공격 없음" not in labels[i], not labels[i].startswith("②")))
ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=9, loc="lower left", labelcolor=TEXT)
fig.text(0.01, 0.01, "시드 3개 평균, 막대는 시드 간 최소~최대. 기준 환경, C=3.5, 서버 없는 시뮬레이션. ② ρ 0은 노이즈가 없어 ①과 같음.",
         color=MUTED, fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = RESULTS / "defense_clash.png"
fig.savefig(out, dpi=200)
print(out)
