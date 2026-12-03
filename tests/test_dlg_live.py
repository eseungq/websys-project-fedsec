"""대시보드 시연용 모델 역추적(fedsec.attacks.dlg_live): 피해자·이미지 선택, 복원 기록, run_clients 라운드 훅.

CIFAR-10 대신 가짜 이미지로, 복원 반복은 2회로 줄여 빠르게 돈다 (복원 품질이 아니라 연결을 확인).
"""

import csv
from dataclasses import replace

import numpy as np
import pytest
import torch

from fedsec.attacks import dlg_live
from fedsec.attacks.dlg import Reconstruction
from fedsec.attacks.dlg_live import (
    MAX_ATTEMPTS,
    ROUNDS_CSV,
    LiveDLG,
    is_stalled,
    original_name,
    pick,
    reconstructed_name,
)
from fedsec.client import program
from fedsec.client.program import client_plan, run_clients
from fedsec.logger.progress import ProgressFile
from fedsec.server.app import create_app
from fedsec.server.scenario import build_defense, scenario_policy
from fedsec.server.state import ServerState, initial_global_state
from tests.test_client_round import AD, CFG, CLIENTS, NUM_CLIENTS, SEED, VAL, FlaskApi, _env

PER_CLIENT = 6
CLASSES = [f"c{i}" for i in range(10)]


def fake_dlg(tmp_path, seed=SEED, iterations=2) -> LiveDLG:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(NUM_CLIENTS * PER_CLIENT, 32, 32, 3), dtype=np.uint8)
    labels = [int(v) for v in rng.integers(0, 10, size=NUM_CLIENTS * PER_CLIENT)]
    indices = [list(range(c * PER_CLIENT, (c + 1) * PER_CLIENT)) for c in range(NUM_CLIENTS)]
    return LiveDLG(tmp_path, seed, indices, images, labels, CLASSES, iterations=iterations)


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_pick_is_reproducible_and_stays_in_choices():
    first = [pick("dlg-victim", 0, r, [7, 2, 5]) for r in range(1, 20)]
    again = [pick("dlg-victim", 0, r, [5, 7, 2]) for r in range(1, 20)]   # 후보 순서와 무관

    assert first == again and set(first) <= {2, 5, 7}
    assert len(set(first)) > 1                                           # 라운드마다 바뀐다
    with pytest.raises(ValueError):
        pick("dlg-victim", 0, 1, [])


def test_attack_round_restores_one_victim_with_every_sigma(tmp_path):
    hook = fake_dlg(tmp_path)

    rows = hook(3, [1, 4, 6])

    victim, index = rows[0]["victim"], rows[0]["image_index"]
    assert victim in (1, 4, 6) and index in range(victim * PER_CLIENT, (victim + 1) * PER_CLIENT)
    assert [r["sigma"] for r in rows] == [0.0, 0.01, 0.1]
    assert {(r["victim"], r["image_index"], r["round"]) for r in rows} == {(victim, index, 3)}
    folder = tmp_path / "dlg"
    assert (folder / original_name(3, victim, index)).is_file()
    assert all((folder / reconstructed_name(3, victim, index, s)).is_file() for s in (0.0, 0.01, 0.1))
    saved = read_rows(folder / ROUNDS_CSV)
    assert [r["reconstructed"] for r in saved] == [r["reconstructed"] for r in rows]


def test_same_seed_and_round_pick_same_victim_and_image(tmp_path):
    a = fake_dlg(tmp_path / "a")(2, [0, 3, 8])
    b = fake_dlg(tmp_path / "b")(2, [0, 3, 8])
    other = fake_dlg(tmp_path / "c", seed=SEED + 1)

    assert (a[0]["victim"], a[0]["image_index"]) == (b[0]["victim"], b[0]["image_index"])
    assert [round(r["mse"], 6) for r in a] == [round(r["mse"], 6) for r in b]
    picks = {(other(r, list(range(10)))[0]["victim"]) for r in range(1, 6)}
    assert len(picks) > 1


def fake_result(pixel: float, grad_diff: float, diverged: bool = False) -> Reconstruction:
    image = torch.full((1, 3, 32, 32), pixel)
    return Reconstruction(image=image, label_logits=torch.zeros(1, 10), grad_diff=grad_diff, iterations=2,
                          diverged=diverged, trajectory=())


LENET_PARAMS = 15_826


# 값은 CIFAR-10에서 실제로 측정한 (최대 픽셀, 그래디언트 차이)
@pytest.mark.parametrize("result,sigma,stalled", [
    (fake_result(0.9, 1e-4), 0.0, False), (fake_result(1.75, 0.007), 0.0, False),     # σ 0 수렴
    (fake_result(19.3, 11.5), 0.0, True), (fake_result(7.9e6, 379.0), 0.0, True),     # σ 0 정체
    (fake_result(3.69, 1.28), 0.01, False), (fake_result(2e5, 1210.0), 0.01, True),
    (fake_result(23.3, 131.0), 0.1, False),        # σ 0.1은 수렴해도 픽셀이 20~30까지 커진다 (정체 아님)
    (fake_result(32.6, 193.0), 0.1, False), (fake_result(1.6e5, 680.0), 0.1, True),
    (fake_result(0.5, float("nan"), diverged=True), 0.0, True),
])
def test_is_stalled_compares_gradient_difference_with_noise_floor(result, sigma, stalled):
    assert is_stalled(result, sigma, LENET_PARAMS) is stalled


def scripted_reconstruct(monkeypatch, results):
    """복원 결과를 차례로 돌려주고, 쓰인 더미 시드를 기록한다."""
    seeds = []

    def reconstruct(model, gradients, shape, iterations, dummy_seed, record_every=10):
        seeds.append(dummy_seed)
        return results[len(seeds) - 1]

    monkeypatch.setattr(dlg_live, "reconstruct", reconstruct)
    return seeds


def test_stalled_start_is_retried_with_next_dummy_seed(tmp_path, monkeypatch):
    hook = fake_dlg(tmp_path)
    hook.sigmas = (0.0,)
    seeds = scripted_reconstruct(monkeypatch, [fake_result(4e6, 380.0), fake_result(0.8, 1e-4)])

    row = hook(1, [2])[0]

    assert seeds == [0, 1]
    assert (row["attempts"], row["dummy_seed"], row["stalled"]) == (2, 1, False)


def test_good_first_start_is_not_retried(tmp_path, monkeypatch):
    hook = fake_dlg(tmp_path)
    hook.sigmas = (0.0,)
    seeds = scripted_reconstruct(monkeypatch, [fake_result(0.9, 2e-4)])

    row = hook(1, [2])[0]

    assert seeds == [0] and (row["attempts"], row["stalled"]) == (1, False)


def test_all_stalled_keeps_smallest_gradient_difference(tmp_path, monkeypatch):
    hook = fake_dlg(tmp_path)
    hook.sigmas = (0.0,)
    diffs = [900.0, 120.0, float("nan"), 640.0, 300.0, 410.0, 1500.0, 220.0]
    assert len(diffs) == MAX_ATTEMPTS
    seeds = scripted_reconstruct(monkeypatch, [fake_result(1e5, d, diverged=d != d) for d in diffs])

    row = hook(1, [2])[0]

    assert seeds == list(range(MAX_ATTEMPTS))
    assert (row["attempts"], row["dummy_seed"], row["grad_diff"], row["stalled"]) == (MAX_ATTEMPTS, 1, 120.0, True)


def test_no_accepted_client_means_no_attack(tmp_path):
    assert fake_dlg(tmp_path)(1, []) == []
    assert not (tmp_path / "dlg").exists()


def test_plan_dict_has_dlg_only_when_set():
    plan = client_plan("x", _env("baseline"), AD, SEED, NUM_CLIENTS)

    assert "dlg" not in plan.to_dict()          # 기존 결과의 config.yaml과 비교가 어긋나지 않게
    assert replace(plan, dlg=True).to_dict()["dlg"] is True


def test_run_clients_rejects_dlg_together_with_collusion(tmp_path):
    plan = replace(client_plan("x", _env("baseline"), AD.with_overrides(attack=True), SEED, NUM_CLIENTS), dlg=True)

    with pytest.raises(ValueError, match="함께 켤 수 없습니다"):
        run_clients(CFG, tmp_path, repo_root=tmp_path, server_url="unused", plan=plan)


@pytest.mark.parametrize("env_name", ["baseline", "delay", "partial"])
def test_round_hook_attacks_only_clients_accepted_in_that_round(tmp_path, monkeypatch, env_name):
    env = _env(env_name)
    cfg = replace(CFG, rounds=2)
    policy = scenario_policy(env, build_defense(AD), SEED, NUM_CLIENTS)
    defense = {key: value for key, value in AD.to_dict().items() if not key.startswith("attack")}
    state = ServerState(initial_global_state(SEED, cfg.model), num_clients=NUM_CLIENTS, policy=policy,
                        config={"seed": SEED, "model": cfg.model, "env": env.name, "per_round": env.per_round,
                                "deadline": env.timing.deadline, **defense})
    api = FlaskApi(create_app(state).test_client())
    monkeypatch.setattr(program, "ServerApi", lambda url: api)
    monkeypatch.setattr(program, "_load_data", lambda cfg, root, device: (VAL, CLIENTS, VAL))
    monkeypatch.setattr(program, "pick_device", lambda: torch.device("cpu"))
    plan = replace(client_plan("dlg", env, AD, SEED, NUM_CLIENTS), dlg=True)
    calls = []
    hook = fake_dlg(tmp_path)

    def recording_hook(round_idx, accepted):
        calls.append((round_idx, list(accepted)))
        return hook(round_idx, accepted)

    summary = run_clients(cfg, tmp_path, repo_root=tmp_path, server_url="unused", plan=plan, round_hook=recording_hook)

    assert summary["dlg"] is True and summary["attack"] is False    # 조회형 목록에서 DLG 조건으로 보이게
    clients = read_rows(tmp_path / "clients.csv")
    for round_idx, accepted in calls:
        logged = sorted(int(r["client"]) for r in clients if r["round"] == str(round_idx) and r["accepted"] == "True")
        assert accepted == logged                                   # 훅은 그 라운드에 채택된 클라이언트를 받는다
    assert [r for r, _ in calls] == [1, 2]
    rows = read_rows(tmp_path / "dlg" / ROUNDS_CSV)
    assert len(rows) == 2 * 3                                        # 2라운드 × σ 3개
    for round_idx, accepted in calls:
        victims = {int(r["victim"]) for r in rows if r["round"] == str(round_idx)}
        assert len(victims) == 1 and victims <= set(accepted)
    assert not {int(r["victim"]) for r in rows} & set(plan.delayed)  # 지연(late) 클라이언트는 공격당하지 않는다


# ---- 실시간 진행 상황 (progress.json) ----

class Recorder:
    """progress(**fields) 호출마다 그때까지 합친 상태를 남긴다 (ProgressFile과 같은 합치기)."""

    def __init__(self):
        self.state, self.snapshots = {}, []

    def __call__(self, **fields):
        self.state = {**self.state, **fields}
        self.snapshots.append(dict(self.state))


def test_progress_file_merges_fields_and_leaves_no_temp_file(tmp_path):
    import json
    progress = ProgressFile(tmp_path / "progress.json")

    progress(round=1, phase="training", trained=[])
    progress(current=3)

    saved = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert (saved["round"], saved["phase"], saved["current"], saved["trained"]) == (1, "training", 3, [])
    assert [p.name for p in tmp_path.iterdir()] == ["progress.json"]


def test_run_clients_reports_each_client_as_it_trains(tmp_path, monkeypatch):
    env = _env("partial")
    cfg = replace(CFG, rounds=2)
    policy = scenario_policy(env, build_defense(AD), SEED, NUM_CLIENTS)
    defense = {key: value for key, value in AD.to_dict().items() if not key.startswith("attack")}
    state = ServerState(initial_global_state(SEED, cfg.model), num_clients=NUM_CLIENTS, policy=policy,
                        config={"seed": SEED, "model": cfg.model, "env": env.name, "per_round": env.per_round,
                                "deadline": env.timing.deadline, **defense})
    api = FlaskApi(create_app(state).test_client())
    monkeypatch.setattr(program, "ServerApi", lambda url: api)
    monkeypatch.setattr(program, "_load_data", lambda cfg, root, device: (VAL, CLIENTS, VAL))
    monkeypatch.setattr(program, "pick_device", lambda: torch.device("cpu"))
    recorder = Recorder()

    run_clients(cfg, tmp_path, repo_root=tmp_path, server_url="unused",
                plan=client_plan("p", env, AD, SEED, NUM_CLIENTS), progress=recorder)

    for round_idx in (1, 2):
        snaps = [s for s in recorder.snapshots if s.get("round") == round_idx]
        participants = snaps[0]["participants"]
        started = [s["current"] for s in snaps if s.get("current") is not None]
        assert len(participants) == 5 and started == participants          # 참여자가 차례로 한 명씩 학습
        trained = [len(s["trained"]) for s in snaps if s.get("phase") == "training" and s.get("current") is None]
        assert trained == list(range(6))                                    # 학습을 끝낸 수가 0 → 5로 하나씩 는다
        phases = [s["phase"] for s in snaps]
        assert phases.index("training") < phases.index("submitting") < phases.index("round_done")
    assert recorder.state["phase"] == "finished"


def test_live_dlg_reports_victim_sigma_and_finish(tmp_path):
    hook = fake_dlg(tmp_path)
    recorder = Recorder()
    hook.progress = recorder

    rows = hook(2, [1, 4])

    dlg_states = [s["dlg"] for s in recorder.snapshots]
    assert all(s["phase"] == "dlg" for s in recorder.snapshots)
    assert {d["victim"] for d in dlg_states} == {rows[0]["victim"]} and dlg_states[0]["round"] == 2
    assert [d["sigma"] for d in dlg_states if d.get("attempt") == 1] == [0.0, 0.01, 0.1]
    assert dlg_states[-1]["finished"] is True and dlg_states[-1]["done"] == [0.0, 0.01, 0.1]
