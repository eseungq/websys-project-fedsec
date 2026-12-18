"""fl_noise.py 재실행 로그에서 진행률과 발산 시점만 CSV로 추출한다."""
import csv
from pathlib import Path

ROOT = Path("experiments/live/followup")


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    progress, failures = [], []
    for seed in range(3):
        for order in ["local", "cfixed"]:
            source = ROOT / f"align/align_{order}_s{seed}.log"
            for line in source.read_text().splitlines():
                if line.startswith("align "):
                    values = dict(part.split("=") for part in line.split()[1:])
                    progress.append({"seed": seed, "order": order, **values})
        path = ROOT / f"fl_rho10/clip_attack_s{seed}.log"
        log = path.read_text()
        if "TrainingDiverged:" not in log or "nan" not in log.lower():
            print(f"시드 {seed}에서 기존 NaN 발산이 재현되지 않았습니다. {path} 확인")
            continue
        before = log.split("Traceback")[0]
        completed = sum(line.startswith("rho=") for line in before.splitlines())
        replay = path.with_name(path.stem + "_last.log")
        failures.append({"seed": seed, "rho": 10, "rounds_completed": completed, "diverged_round": completed+1,
                             "error": "TrainingDiverged", "local_loss": "NaN",
                             "replay_log_match": replay.exists() and replay.read_text() == before})
    if len(progress) != 360:
        raise ValueError(f"진행률 {len(progress)}/360건")
    save(ROOT / "align/progress.csv", progress)
    if failures:
        save(ROOT / "fl_rho10/divergence.csv", failures)


if __name__ == "__main__":
    main()
