"""공개 CSV에서 일곱 실험의 결과를 집계한다. 모델과 CIFAR-10은 필요 없다."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

EX = Path(__file__).resolve().parents[2] / "experiments"
OUT = EX / "8_followup"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bounds(values):
    return f"{min(values):.5g}~{max(values):.5g}"


def mse(rows, sigma):
    return [float(r["mse"]) for r in rows if float(r["sigma"]) == sigma
            and float(r["grad_diff_over_noise"] or 0) <= 10 and float(r["max_abs_pixel"]) <= 1000]


def lenet():
    runs = [r for seed in range(5) for r in read(OUT / f"exp_a_seed{seed}.csv")]
    assert len(runs) == 175
    for sigma in [0, .0001, .001, .003, .01, .03, .1]:
        scores = mse(runs, sigma)
        print("01", sigma, "정체", 25-len(scores), "MSE", bounds(scores))
    baseline = {(r["image_index"], float(r["sigma"])): float(r["mse"]) for r in runs if r["dummy_seed"] == "0"}
    ref = read(OUT / "exp_e/reference.csv")
    assert len(ref) == 25 and all(baseline[r["image_index"], float(r["sigma"])] == float(r["mse"]) for r in ref)
    groups = defaultdict(list)
    for r in ref + read(OUT / "exp_e/exp_e.csv"):
        groups[r["model_seed"], r["noise_seed"]].append(r)
    assert len(groups) == 5
    for pair, rows in sorted(groups.items()):
        assert len(rows) == 25
        print("02", pair, "σ 0.01 / 0.03", bounds(mse(rows, .01)), bounds(mse(rows, .03)))


def identification():
    for cond in ["B1", "B2", "B3", "B4"]:
        groups = defaultdict(list)
        for f in (OUT / "ig").glob(f"ig_{cond}*.csv"):
            for row in read(f):
                groups[float(row["rho"])].append(row)
        assert set(groups) == {0, .12, .4, 1, 3, 10}
        for rho, rows in sorted(groups.items()):
            assert len(rows) == (15 if cond in ("B1", "B2") else 3)
            if cond == "B4":
                print("03", cond, rho, "최대 상관", bounds([float(r["pearson"]) for r in rows]))
            else:
                wins = sum(int(r["rank1"]) == (4 if cond == "B3" else 1) for r in rows)
                print("03", cond, rho, "원본 식별", wins, "/", len(rows))


def delay():
    for seed in range(3):
        folder = OUT / f"delay_mal1-attack-fedavg-s{seed}"
        summary = json.loads((folder / "summary.json").read_text())
        rounds = read(folder / "rounds.csv")
        assert len(rounds) == summary["rounds_completed"] == (summary["diverged_round"] or 41)-1
        assert all(r["num_accepted"] == "7" and r["malicious_accepted"] == "1"
                   and abs(float(r["accepted_malicious_ratio"])-1/7) < .0001 for r in rounds)
        print("04", seed, summary["diverged_round"] or "완주", summary["final_test_acc"])


def training():
    progress = read(OUT / "align/progress.csv")
    for order, rho in [("local", 0), ("local", 3), ("cfixed", 3)]:
        medians = []
        for seed in range(3):
            rows = [r for r in progress if r["order"] == order and float(r["rho"]) == rho and int(r["seed"]) == seed]
            assert [int(r["round"]) for r in rows] == list(range(1, 41))
            medians.append(median(float(r["progress"]) for r in rows))
        print("05", order, rho, medians, f"평균 {mean(medians):.4f}")
    for kind in ["noise", "clip_normal"]:
        base, noisy = [], []
        for seed in range(3):
            rows = read(EX / f"7_defense_clash/fl_{kind}_s{seed}.csv")
            original, = [r for r in rows if float(r["rho"]) == 0]
            row, = read(OUT / f"fl_rho10/{kind}_s{seed}.csv")
            assert float(row["rho"]) == 10 and len(row["val_curve"].split()) == 40
            base.append(float(original["test_acc"]))
            noisy.append(float(row["test_acc"]))
        print("06", kind, f"{mean(base):.2%} → {mean(noisy):.2%}")
    failed = read(OUT / "fl_rho10/divergence.csv")
    assert [r["seed"] for r in failed] == ["0", "1", "2"]
    for r in failed:
        row, = read(OUT / f"fl_rho10/clip_attack_s{r['seed']}_last.csv")
        assert int(row["rounds"]) == int(r["rounds_completed"]) == int(r["diverged_round"])-1
        print("06 공격", r["seed"], "발산", r["diverged_round"], "직전 정확도", row["test_acc"])


def classification():
    runs = read(OUT / "f1/f1_runs.csv")
    assert len(runs) == len({r["run"] for r in runs}) == 72
    groups = defaultdict(list)
    for r in runs:
        name = r["run"]
        summary = json.loads((EX / "4_main" / name / "summary.json").read_text())
        rows = read(OUT / f"f1/confusion_{name}.csv")
        matrix = [[int(row[key]) for key in row if key != "true/pred"] for row in rows]
        assert len(matrix) == 10 and all(len(row) == 10 and sum(row) == 1000 for row in matrix)
        correct = [row[i] for i, row in enumerate(matrix)]
        predicted = [sum(col) for col in zip(*matrix)]
        score = mean(2*tp/(1000+count) for tp, count in zip(correct, predicted))
        assert sum(correct)/10000 == float(r["acc"]) == summary["final_test_acc"]
        assert abs(score-float(r["macro_f1"])) < 1e-10
        assert sum(n > 0 for n in predicted) == int(r["predicted_classes"])
        assert r["diverged_round"] == str(summary["diverged_round"] or "")
        group = "발산" if r["diverged_round"] else ("공격+방어" if summary["attack"] else "무공격")
        groups[group].append(score)
    for group, scores in groups.items():
        print("07", group, len(scores), bounds(scores))


if __name__ == "__main__":
    lenet()
    identification()
    delay()
    training()
    classification()
