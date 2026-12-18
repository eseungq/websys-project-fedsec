# 발표 이후 추가 실험 실행 방법

[분석](../../reports/analysis/추가실험.md) · [공개 결과](../../experiments/8_followup/)

## 결과만 확인

저장소 루트에서 아래 명령을 실행한다. Python 표준 라이브러리로 공개 CSV를 집계하고 72개 혼동행렬의 정확도를 본 실험 요약과 대조한다.

```bash
python scripts/followup/summarize.py
```

## 재실행 준비

[설치 안내](../../docs/manuals/install.md)에 따라 가상환경을 활성화하고 CIFAR-10을 `data/`에 준비한다. 아래 Bash 명령은 저장소 루트에서 차례로 실행한다. 결과는 비어 있는 `experiments/live/followup/`에 저장한다. 기존 파일이 있으면 일부 스크립트가 중단되므로 새 작업 디렉터리에서 실행한다.

```bash
S=scripts/followup
O=experiments/live/followup
mkdir -p "$O/align" "$O/fl_rho10"
export OMP_NUM_THREADS=2
```

3번의 학습 후 모델과 7번의 모델 72개는 저장소에 포함하지 않는다. 기본 경로는 `experiments/4_main/<실행>/models/final_model.pt`다. B1·B3·B4에는 같은 경로의 baseline-normal-fedavg-s0 초기 모델 `round_000.pt`도 필요하다. 모델이 없으면 아래 명령으로 본 실험부터 실행한다. 기기와 실행 환경에 따라 발산 시점이나 수치가 달라질 수 있다.

```bash
python scripts/run_main.py --prefix live/followup/main --seeds 0 1 2
export FEDSEC_MAIN_DIR="$O/main"
```

## 1~2. LeNet의 초기값과 노이즈

```bash
for s in 0 1 2 3 4; do
  python "$S/exp_a_seeds.py" . --dummy-seed "$s"
done
python "$S/exp_e_seeds.py" .
```

## 3. SimpleCNN의 DLG와 Inverting Gradients

```bash
export OMP_NUM_THREADS=1
python "$S/metrics.py" .
python "$S/null_baseline.py" . > "$O/null_baseline.txt"
for i in 1 27 38 52 61; do
  for c in B1 B2; do
    python "$S/exp_b_simplecnn.py" . --cond "$c" --images "$i"
  done
  python "$S/exp_b_simplecnn.py" . --cond B1 --images "$i" --rhos 1 2 3 5 --out-dir "$O/b_high_rho"
done
for r in 0 0.04 0.12 0.4; do
  python "$S/exp_b_simplecnn.py" . --cond B3 --rhos "$r"
done
for r in 1 3; do
  python "$S/exp_b_simplecnn.py" . --cond B3 --rhos "$r" --out-dir "$O/b_high_rho"
done
python "$S/exp_b_simplecnn.py" . --cond B4
python "$S/score_pngs.py" .

for tv in 1e-4 1e-3 1e-2 1e-1; do
  for it in 1000 4000; do
    python "$S/exp_d_ig.py" . --cond B2 --images 1 27 --rhos 0 --seeds 0 \
      --iterations "$it" --tv "$tv" --out-dir "$O/ig_tune" --tag "_tv${tv}_it$it"
  done
done
for c in B1 B2; do
  for i in 1 27 38 52 61; do
    python "$S/exp_d_ig.py" . --cond "$c" --images "$i" --rhos 0 0.12 0.4 1 3 10 --iterations 4000 --tag "_img$i"
  done
done
for r in 0 0.12 0.4 1 3 10; do
  python "$S/exp_d_ig.py" . --cond B3 --rhos "$r" --iterations 4000 --tag "_rho$r"
done
python "$S/exp_d_ig.py" . --cond B4 --rhos 0 0.12 0.4 1 3 10 --iterations 4000
unset OMP_NUM_THREADS
```

## 4. 악성 1명과 정상 2명 지연

```bash
for s in 0 1 2; do
  python scripts/run_server_experiment.py --name "live/followup/delay_mal1-attack-fedavg-s$s" \
    --env "configs/followup/delay_mal1_s$s.yaml" --seed "$s" --attack --aggregator fedavg --evaluate-test
done
```

## 5~6. 정상 방향 진행률과 높은 노이즈에서의 학습 비용

기존 [fl_noise.py](../defense_clash/fl_noise.py)를 사용한다. ρ=10 공격 실행이 NaN으로 중단되면 완료된 라운드까지만 다시 실행해 로그를 비교한다. 다른 오류는 그대로 중단한다.

```bash
F=scripts/defense_clash/fl_noise.py
for s in 0 1 2; do
  a="$O/align/align_local_s$s"
  python "$F" . "$a.csv" --seed "$s" --rhos 0 3 --defense clip --attack > "$a.log" 2>&1
  a="$O/align/align_cfixed_s$s"
  python "$F" . "$a.csv" --seed "$s" --rhos 3 --defense clip --attack --order central_fixed > "$a.log" 2>&1
  d="$O/fl_rho10"
  python "$F" . "$d/noise_s$s.csv" --seed "$s" --rhos 10 > "$d/noise_s$s.log" 2>&1
  python "$F" . "$d/clip_normal_s$s.csv" --seed "$s" --rhos 10 --defense clip > "$d/clip_normal_s$s.log" 2>&1
  a="$d/clip_attack_s$s"
  if ! python "$F" . "$a.csv" --seed "$s" --rhos 10 --defense clip --attack > "$a.log" 2>&1; then
    grep -qi 'TrainingDiverged:.*nan' "$a.log" || exit 1
    n=$(grep -c '^rho=' "$a.log")
    python "$F" . "${a}_last.csv" --seed "$s" --rhos 10 --defense clip --attack --rounds "$n" > "${a}_last.log" 2>&1
  fi
done
python "$S/collect.py"
```

## 7. 모델 72개의 분류 성능

```bash
python "$S/f1_main.py"
```

`f1/`에 실행별 지표, 클래스별 지표, 혼동행렬을 저장한다. 발산한 실행은 마지막 저장 모델을 사용한다. 맨 위의 집계 명령은 항상 `experiments/8_followup/`의 공개 결과를 읽는다.
