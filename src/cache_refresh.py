"""DB나 모델 파일이 바뀌면 앱 캐시를 비운다.

data_loader.py에 두지 않은 이유: 배포 서버는 새 커밋을 받아도 이미 읽은 모듈을 다시
읽지 않는다. data_loader에 함수를 추가하자 새 app.py가 예전 data_loader에서 그 함수를
찾다가 ImportError로 멈췄다 (TS-020). 처음 읽히는 파일이면 새 내용으로 읽힌다.
"""

from pathlib import Path

import streamlit as st

BASE = Path(__file__).parent.parent
DB_PATH = BASE / "data" / "salarycast.db"
MODELS = BASE / "models"


def watched_files() -> list[Path]:
    return [DB_PATH, *sorted(MODELS.glob("*.pkl"))]


@st.cache_resource
def _loaded_files() -> dict:
    return {"stamp": None}


def clear_cache_if_files_changed() -> None:
    """DB나 모델 파일이 바뀌었으면 모든 캐시를 비운다.

    캐시는 함수 코드가 바뀔 때만 새로 계산한다. 배포 서버는 새 커밋을 받아도
    프로세스를 그대로 두기 때문에, 데이터만 고친 커밋은 예전 값을 계속 보여줬다.
    """
    stamp = tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in watched_files())
    if _loaded_files()["stamp"] == stamp:
        return
    st.cache_data.clear()
    st.cache_resource.clear()
    _loaded_files()["stamp"] = stamp
