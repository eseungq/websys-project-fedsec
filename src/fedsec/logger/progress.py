"""실행 중 진행 상황 파일(progress.json). 대시보드 실행형이 1초마다 읽어 클라이언트 카드를 실시간으로 바꾼다.

라운드·학습 중인 클라이언트·학습을 끝낸 클라이언트·DLG 복원 단계를 담는다. 결과 기록(rounds.csv 등)과 별개인
표시용 파일이라, 쓰기에 실패해도 실행을 멈추지 않는다. run_clients.py --progress를 줄 때만 만든다.
"""

import json
import os
import time
from pathlib import Path

WRITE_RETRIES = 3   # Windows에서 읽는 쪽이 파일을 잠깐 열고 있으면 바꿔치기가 실패할 수 있다


class ProgressFile:
    """progress(**fields)처럼 부르면 지금 상태에 fields를 덮어써 파일로 남긴다."""

    def __init__(self, path: Path):
        self.path = path
        self.state: dict = {}

    def __call__(self, **fields) -> None:
        self.state = {**self.state, **fields, "updated": round(time.time(), 3)}
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        except OSError:
            return
        for _ in range(WRITE_RETRIES):
            try:
                os.replace(tmp, self.path)   # 읽는 쪽이 쓰다 만 파일을 보지 않게 한 번에 바꾼다
                return
            except PermissionError:
                time.sleep(0.05)


def no_progress(**fields) -> None:
    """진행 기록을 하지 않을 때 (기본값)."""
