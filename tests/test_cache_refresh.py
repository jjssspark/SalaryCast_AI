"""데이터나 모델 파일만 바뀌어도 캐시를 비우는가.

배포 서버는 새 커밋을 받으면 코드만 다시 읽고 프로세스는 그대로 둔다. Streamlit
캐시는 함수 코드가 바뀔 때만 새로 계산해서, 데이터만 고친 커밋은 화면에 반영되지
않았다 (TS-020).
"""

import streamlit as st

from src import cache_refresh


def test_cache_is_cleared_only_when_files_change(monkeypatch, tmp_path):
    db_file = tmp_path / "salarycast.db"
    db_file.write_bytes(b"old")
    monkeypatch.setattr(cache_refresh, "watched_files", lambda: [db_file])

    calls = []

    @st.cache_data
    def load():
        calls.append(1)
        return len(calls)

    cache_refresh.clear_cache_if_files_changed()
    assert load() == 1

    cache_refresh.clear_cache_if_files_changed()
    assert load() == 1, "파일이 그대로인데 캐시를 비웠다"

    db_file.write_bytes(b"new data")
    cache_refresh.clear_cache_if_files_changed()
    assert load() == 2, "파일이 바뀌었는데 예전 값을 돌려준다"
