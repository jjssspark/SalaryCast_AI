"""FA 계약을 붙일 때 동명이인의 계약이 딸려오지 않는가.

투수 김현수의 카드에 타자 김현수의 16.67억 계약이 붙어 "고평가 계약"으로 표시된 적이
있다. 이름으로 계약을 찾았기 때문이다. 지금은 fa_contracts_v8.csv에 player_id가
박혀 있어 그것으로만 맞춘다. 이 테스트는 그 player_id가 실제로 맞게 들어갔는지를
확인한다.

_past_contract가 쓰는 것은 fa 테이블 하나지만, 유형 대조를 위해 master도 읽는다.
Context 전체를 만들면 모델까지 로드해야 해서 SimpleNamespace로 세운다.
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.serving import _past_contract

DATA = Path("data")

SOURCES = {
    "fa": "fa_contracts_v8.csv",
    "master": "player_master.csv",
    "hitter_seasons": "hitter_season_stats_2010_2026_v4.csv",
    "pitcher_seasons": "pitcher_season_stats_2010_2026_v4.csv",
}


@pytest.fixture(scope="module")
def context():
    for name in SOURCES.values():
        if not (DATA / name).exists():
            pytest.skip(f"{name}이 없어 건너뛴다")

    return SimpleNamespace(**{
        attr: pd.read_csv(DATA / name, encoding="utf-8-sig")
        for attr, name in SOURCES.items()
    })


def _ids(context, name: str) -> dict[str, int]:
    """이름이 같은 타자·투수의 player_id."""
    rows = context.master[context.master["player_name"] == name]
    return {str(row.player_type): int(row.player_id) for row in rows.itertuples()}


def test_pitcher_does_not_inherit_the_hitters_contract(context):
    """타자 김현수의 FA 계약이 투수 김현수에게 붙으면 안 된다."""
    ids = _ids(context, "김현수")
    assert "pitcher" in ids and "hitter" in ids, "김현수 동명이인 표본이 사라졌다"

    assert _past_contract(context, ids["pitcher"]) is None

    signed = _past_contract(context, ids["hitter"])
    assert signed is not None, "실제 계약 당사자가 계약을 못 찾았다"
    assert signed["position"] != "P"


def test_hitter_does_not_inherit_the_pitchers_contract(context):
    """투수 양현종의 FA 계약이 타자 양현종에게 붙으면 안 된다.

    전에는 최원준으로 검사했는데, 타자 최원준도 FA 계약을 맺은 선수였다.
    계약 파일의 번호가 틀린 상태를 이 테스트가 정답으로 확인하고 있었다.
    """
    ids = _ids(context, "양현종")
    assert "pitcher" in ids and "hitter" in ids, "양현종 동명이인 표본이 사라졌다"

    assert _past_contract(context, ids["hitter"]) is None

    signed = _past_contract(context, ids["pitcher"])
    assert signed is not None, "실제 계약 당사자가 계약을 못 찾았다"
    assert signed["position"] == "P"


def test_every_matched_contract_agrees_with_the_player_type(context):
    """전수 점검 — 붙은 계약의 포지션과 선수 유형이 어긋나는 카드가 없어야 한다."""
    signed_names = set(context.fa["player_name"])
    mismatched = []

    for row in context.master.itertuples():
        if row.player_name not in signed_names:
            continue
        contract = _past_contract(context, int(row.player_id))
        if contract is None:
            continue
        if (contract["position"] == "P") != (str(row.player_type) == "pitcher"):
            mismatched.append((row.player_name, int(row.player_id), contract["position"]))

    assert not mismatched, f"유형이 어긋난 계약 매칭: {mismatched}"


def test_two_choi_wonjuns_have_their_own_contracts(context):
    """KT 외야수의 계약이 두산 투수 번호에 붙어 있었다."""
    ids = _ids(context, "최원준")

    outfielder = _past_contract(context, ids["hitter"])
    pitcher = _past_contract(context, ids["pitcher"])

    assert (outfielder["team"], outfielder["annual_avg_salary"]) == ("KT", 12.0)
    assert (pitcher["team"], pitcher["annual_avg_salary"]) == ("두산", 9.5)
