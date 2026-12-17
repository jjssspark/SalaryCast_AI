"""이름이 같은 선수의 생년과 투수 포지션 필요도 (TC-D01, TC-D02)."""

from types import SimpleNamespace

import pandas as pd
import pytest

from src import data_loader
from src.features import resolve_age_at
from src.serving import team_offers


def test_age_uses_the_birth_year_of_that_player_id():
    assert resolve_age_at(2027, {76: 1990}, 76) == 37


def test_age_is_unknown_when_the_player_id_has_no_birth_year():
    assert resolve_age_at(2026, {76: 1990}, 99) is None


NEED = {"SP": 0.9, "SU": 0.6, "CL": 0.3, "OF": 0.1}


def _offer(is_hitter: bool, position_code: str | None, role: str | None) -> pd.Series:
    context = SimpleNamespace(
        teams=pd.DataFrame([
            {"team_name": "A", "win_now_score": 0.0, "cap_space_score": 0.0},
        ]),
        position_need=pd.DataFrame(
            [{"team_name": "A", "position": p, "need_score": s} for p, s in NEED.items()]
        ),
    )
    card = SimpleNamespace(
        is_hitter=is_hitter, position_code=position_code, role=role, predicted=10.0
    )
    return team_offers(context, card).iloc[0]


# 필요도 자료에는 중간 계투(RP)가 따로 없어 셋업(SU) 값을 쓴다.
@pytest.mark.parametrize(
    ("role", "need"), [("SP", 0.9), ("SU", 0.6), ("CL", 0.3), ("RP", 0.6)]
)
def test_pitcher_offer_uses_the_need_for_his_role(role, need):
    offer = _offer(False, None, role)
    assert offer["need_score"] == need
    assert offer["offer"] == pytest.approx(10 * (1 + need * 0.20))


def test_hitter_offer_uses_the_need_for_his_position():
    assert _offer(True, "OF", None)["need_score"] == 0.1


def test_every_contract_player_has_a_birth_year_by_id():
    """이름 검색을 없애도 계약 선수의 나이가 사라지면 안 된다."""
    contracts = data_loader.load_data()[3]
    known = contracts.dropna(subset=["player_id", "birth_year"])
    missing = set(known["player_id"].astype(int)) - set(data_loader.load_birth_lookup())
    assert not missing
