"""Run five images per seed pair, validating the reference before the sweep."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo / "scripts"))
import torch
from run_dlg import load_dlg_config, load_images, run_case
from torchvision.utils import save_image

from fedsec.attacks.dlg import victim_gradients
from fedsec.models.lenet import build_dlg_lenet

out = Path("experiments/live/followup") / "exp_e"
sigmas = (0., .001, .01, .03, .1)
pairs = [(1, 0), (2, 0), (0, 1), (0, 2)]


def run_image(task):
    m, n, image, name = task
    idx, label, pixels = image
    original = torch.from_numpy(pixels)
    cfg = replace(load_dlg_config(repo / "configs/dlg.yaml"), model_seed=m, noise_seed=n, dummy_seed=0)
    assert cfg.iterations == (300,)
    model = build_dlg_lenet(cfg.model_seed)
    grads = victim_gradients(model, original, torch.tensor([label]))
    rows = []
    for sigma in sigmas:
        result, row = run_case(model, grads, original, label, sigma, 300, cfg)
        folder = "images" if (m, n) != (0, 0) else "reference"
        save_image(result.image.clamp(0, 1), out / folder / f"m{m}_n{n}_img{idx}_sigma{sigma:g}.png")
        rows.append({"model_seed": m, "noise_seed": n, "dummy_seed": 0, "image_index": idx,
                     "class": name, "sigma": sigma, **row})
        print(m, n, idx, sigma, row["mse"], flush=True)
    return rows


def main():
    images, classes = load_images(load_dlg_config(repo / "configs/dlg.yaml"))
    assert [i for i, _, _ in images] == [1, 27, 38, 52, 61]
    with (out.parent / "exp_a_seed0.csv").open() as f:
        reference = {(int(r["image_index"]), float(r["sigma"])): float(r["mse"]) for r in csv.DictReader(f)}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seeds, folder, filename in [([(0, 0)], "reference", "reference.csv"), (pairs, "images", "exp_e.csv")]:
            (out / folder).mkdir(parents=True, exist_ok=True)
            tasks = [(m, n, (i, y, x.numpy()), classes[y]) for m, n in seeds for i, y, x in images]
            rows = [r for batch in pool.map(run_image, tasks) for r in batch]
            with (out / filename).open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            if folder == "reference":
                delta = max(abs(r["mse"] - reference[r["image_index"], r["sigma"]]) for r in rows)
                print("reference max difference", delta, flush=True)
                if delta != 0:
                    raise ValueError("reference mismatch")


if __name__ == "__main__":
    main()
