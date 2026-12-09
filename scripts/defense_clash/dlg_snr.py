"""DLG 이미지 한 장 그래디언트의 노름과, σ별 노이즈/신호 비(ρ = σ·√d / ‖g‖)를 잰다. 레포 코드는 import만 한다."""
import math
import sys
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "scripts"))
import torch
from run_dlg import load_dlg_config, load_images
from fedsec.attacks.dlg import victim_gradients
from fedsec.models.lenet import build_dlg_lenet

cfg = load_dlg_config(REPO / "configs/dlg.yaml")
model = build_dlg_lenet(cfg.model_seed)
d = sum(p.numel() for p in model.parameters())
images, names = load_images(cfg)
print(f"LeNet d={d}, sqrt(d)={math.sqrt(d):.1f}")
for (index, label, image), name in zip(images, names):
    g = victim_gradients(model, image, torch.tensor([label]))
    norm = math.sqrt(sum(float((t ** 2).sum()) for t in g))
    rho = {s: s * math.sqrt(d) / norm for s in (1e-3, 1e-2, 3e-2, 1e-1)}
    print(f"img{index} {name:<10} ‖g‖={norm:8.3f}  " + "  ".join(f"ρ(σ={s:g})={r:.2f}" for s, r in rho.items()))
