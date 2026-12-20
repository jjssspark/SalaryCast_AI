"""기사로 확인한 데이터 오류가 다시 생기지 않는가.

- 박용택 2019년 계약 나이가 42세로 적혀 있었다 (1979년생이라 40세)
- 김상수(KT 내야수)의 생년이 계약마다 1990, 1989로 달랐다 (1990년생)
- 최형우 2026년 계약 구단이 KIA로 적혀 있었다 (삼성과 2년 26억)
- 네이버가 은퇴한 선수의 포지션 자리에 코치 직함을 넘겨줬다 (고영민, 김연훈, 박정배)
"""

from pathlib import Path

import pandas as pd
import pytest

from scripts.build_season_stats_v3 import extract_position

DATA = Path(__file__).parent.parent / "data"


@pytest.fixture(scope="module")
def contracts() -> pd.DataFrame:
    return pd.read_csv(DATA / "fa_contracts_v9.csv", encoding="utf-8-sig")


def test_age_matches_birth_year(contracts):
    wrong = contracts[contracts["age_at_fa"] != contracts["fa_year"] - contracts["birth_year"]]
    assert wrong.empty, wrong[["player_name", "fa_year", "age_at_fa", "birth_year"]].to_string()


def test_each_player_has_one_birth_year(contracts):
    counts = contracts.dropna(subset=["player_id"]).groupby("player_id")["birth_year"].nunique()
    assert counts.max() == 1, counts[counts > 1].to_dict()


def test_choi_hyungwoo_2026_contract_is_with_samsung(contracts):
    row = contracts[(contracts["player_name"] == "최형우") & (contracts["fa_year"] == 2026)]
    assert row["team"].tolist() == ["삼성"]


@pytest.mark.parametrize("title", ["작전,주루코치", "외야수비,주루코치", "2군 투수코치", "수석코치", "감독"])
def test_staff_titles_are_not_positions(title):
    assert extract_position(f'{{"position": "{title}"}}') is None


def test_real_positions_are_kept():
    assert extract_position('{"position": "내야수"}') == "내야수"


def test_no_staff_title_in_player_master():
    master = pd.read_csv(DATA / "player_master.csv", encoding="utf-8-sig")
    staff = master[master["position"].str.contains("코치|감독", na=False)]
    assert staff.empty, staff[["player_name", "position"]].to_string()
