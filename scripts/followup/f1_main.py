"""Re-evaluate all final models on the CPU. Run from the repository root."""
import csv
import json
import os
from pathlib import Path

import torch

from fedsec.data.cifar10 import load_cifar10
from fedsec.models.cnn import SimpleCNN

repo = Path(".")
out = Path("experiments/live/followup") / "f1"
names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


@torch.no_grad()
def main():
    paths = sorted(p for p in Path(os.environ.get("FEDSEC_MAIN_DIR", "experiments/4_main")).glob("*/models/final_model.pt")
                   if p.parents[1].name != "_tables")
    if len(paths) != 72:
        raise ValueError(f"최종 모델 {len(paths)}/72개. FEDSEC_MAIN_DIR와 본 실험 재실행 결과를 확인하세요.")
    test = load_cifar10(repo / "data", torch.device("cpu"))[1]
    model = SimpleCNN().eval()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "f1_runs.csv").open("x", newline="") as f, (out / "classes.csv").open("x", newline="") as c:
        runs, classes = csv.writer(f), csv.writer(c)
        runs.writerow(["run", "acc", "macro_f1", "predicted_classes", "diverged_round"])
        classes.writerow(["run", "class", "precision", "recall", "f1"])
        for path in paths:
            folder = path.parents[1]
            summary = json.loads((folder / "summary.json").read_text())
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            pred = torch.cat([model(batch).argmax(1) for batch in test.images.split(1000)])
            cm = torch.bincount(test.labels * 10 + pred, minlength=100).reshape(10, 10)
            acc = cm.trace().item() / len(test)
            if acc != summary["final_test_acc"]:
                raise ValueError(f"{folder.name}: {acc} != {summary['final_test_acc']}")
            tp = cm.diag().double()
            count, actual = cm.sum(0), cm.sum(1)
            precision, recall = tp / count.clamp_min(1), tp / actual
            f1 = 2 * tp / (actual + count)
            classes.writerows((folder.name, *row) for row in zip(names, precision.tolist(), recall.tolist(), f1.tolist()))
            with (out / f"confusion_{folder.name}.csv").open("x", newline="") as h:
                writer = csv.writer(h)
                writer.writerow(["true/pred", *names])
                writer.writerows([name, *values] for name, values in zip(names, cm.tolist()))
            runs.writerow([folder.name, acc, f1.mean().item(), count.count_nonzero().item(), summary["diverged_round"]])
            f.flush()
            print(folder.name, acc, f1.mean().item(), flush=True)


if __name__ == "__main__":
    main()
