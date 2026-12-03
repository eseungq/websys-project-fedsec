# web — Flask 웹 서버

`python web/app.py`로 실행하면 http://127.0.0.1:8765/ 에서 대시보드와 연합학습 REST API가 한 서버·한 포트로 함께 뜹니다.

| 파일 | 역할 |
|---|---|
| `app.py` | 서버 실행. 연합학습 API 앱(`src/fedsec/server/app.py`)에 대시보드(`routes.py`)를 붙여 띄움 |
| `routes.py` | 대시보드 주소: `/` 화면, `/api/runs`·`/api/comparison`·`/api/dlg` (조회형), `/api/start`·`/api/status`·`/api/stop` (실행형), `/api/run-dlg/` (실행형 DLG 조건의 복원 이미지) |
| `results.py` | `experiments/` 실험 결과·비교표 읽기 (DLG 조건 실행의 `dlg/` 복원 기록 포함) |
| `dlg.py` | `experiments/3_dlg/` DLG 결과 읽기 |
| `run.py` | 실행형: 서버 상태를 새로 만들고 가상 클라이언트 프로그램을 하위 프로세스로 실행. 환경 4개 × 공격 조건 3개(정상 / 모델 역추적 / 내부자 협력 공격) |

**실행형 실시간 표시**
- 실행형은 `run_clients.py --progress`로 띄워, 클라이언트 프로그램이 학습 단계가 바뀔 때마다 결과 폴더의 `progress.json`을 갱신합니다 (`src/fedsec/logger/progress.py`).
- 화면은 1초마다 이 파일을 읽어 클라이언트 카드를 한 명씩 바꿉니다: 학습 대기 → 학습 중 → 학습 완료 → 제출 중 → (라운드가 끝나면) 채택·제외. DLG 조건에서는 피해자 카드에 복원 중인 σ와 시도 횟수가 나옵니다.
- `--progress`를 주지 않으면 파일을 만들지 않으므로 본 실험 결과에는 영향이 없습니다.

**실행형 공격 조건**
- 정상, 내부자 협력 공격: 방어로 FedAvg·클리핑·중앙값 중 하나를 고릅니다. 악성 표시는 내부자 협력 공격일 때만 나옵니다.
- 모델 역추적 공격(DLG): 시연용 확장입니다. 정상 학습 + FedAvg로 돌리며, 서버가 매 라운드 채택된 클라이언트 1명의 이미지 1장을 복원합니다(`src/fedsec/attacks/dlg_live.py`). 노이즈 σ 0·0.01·0.1을 같은 피해자에게 모두 적용하고, 복원은 100회로 고정입니다. 복원이 시작값 때문에 멈추면(최적화 정체) 시작값을 바꿔 최대 8번 시도합니다. 라운드는 1~5입니다. 결과는 클라이언트 카드(노출됨·복원됨·공격 불가), KPI 세 번째 카드, 3번 탭의 라운드 × σ 표에 나옵니다.
- 명세와 보고서의 DLG 실험(`scripts/run_dlg.py`, `experiments/3_dlg/`)은 학습 실험과 분리된 실험이며, 3번 탭 아래쪽에 그대로 보입니다.
| `files.py` | 파일 읽기 도우미 (`experiments/` 밖 경로 거부) |
| `templates/index.html` | 대시보드 화면 |
| `static/` | `style.css`, `app.js`(화면 동작), `views.js`·`charts.js`(그리기), `dom.js`(DOM 도우미) |

- 모든 통신은 같은 PC의 localhost에서 이뤄집니다.
- 대시보드 화면은 안태현 PR #8 대시보드(MIT, `LICENSE-dashboard`)를 바탕으로 이 엔진에 맞게 다시 작성했습니다.
