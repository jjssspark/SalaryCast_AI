"""서비스 DB가 CSV 원본과 같은 값을 주고, 잘못된 데이터는 거절하는가."""

import hashlib
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_db import SOURCES, build
from src import data_loader
from src.db import DB_PATH, connect

DATA = Path("data")


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, encoding="utf-8-sig", float_precision="round_trip")


def _assert_same(actual: pd.DataFrame, expected: pd.DataFrame, keys: list[str]) -> None:
    """DB가 주는 컬럼 전부가 CSV와 같은지. 행 순서는 보지 않는다."""
    columns = list(actual.columns)
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True),
        expected[columns].sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )


@pytest.fixture
def writable(tmp_path):
    path = tmp_path / "test.db"
    build(path)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    yield db
    db.close()


def test_committed_db_was_built_from_the_current_csv_files():
    with connect() as db:
        stored = dict(db.execute("SELECT file_name, sha256 FROM source_files"))
    actual = {
        name: hashlib.sha256((DATA / name).read_bytes()).hexdigest() for name in SOURCES
    }
    assert stored == actual, "CSV가 바뀌었다. python scripts/build_db.py 로 DB를 다시 만들 것"


def test_db_has_no_broken_references():
    with connect() as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_season_stats_match_the_csv():
    hitters, pitchers = data_loader.load_season_stats()
    keys = ["player_id", "collect_year"]
    hitter_csv = _csv("hitter_season_stats_2010_2026_v4.csv")
    pitcher_csv = _csv("pitcher_season_stats_2010_2026_v4.csv")
    assert set(hitters.columns) == set(hitter_csv.columns)
    assert set(pitchers.columns) == set(pitcher_csv.columns)
    _assert_same(hitters, hitter_csv, keys)
    _assert_same(pitchers, pitcher_csv, keys)


def test_reference_tables_match_the_csv():
    teams, needs, future, fa, eligibility = data_loader.load_data()
    _assert_same(teams, _csv("teams.csv"), ["team_name"])
    _assert_same(needs, _csv("position_need.csv"), ["team_name", "position"])
    _assert_same(future, _csv("future_fa_candidates_v2.csv"), ["player_id"])
    _assert_same(eligibility, _csv("fa_eligibility_estimated.csv"), ["player_id"])

    # 생년은 선수당 하나만 저장한다. 계약마다 다르게 적힌 선수는 최근 계약 값이 남는다.
    fa_csv = _csv("fa_contracts_v8.csv").dropna(subset=["player_id"]).sort_values("fa_year")
    fa_csv["birth_year"] = fa_csv.groupby("player_id")["birth_year"].transform("last")
    _assert_same(fa.dropna(subset=["player_id"]), fa_csv, ["player_id", "fa_year"])
    assert len(fa) == len(_csv("fa_contracts_v8.csv"))


def test_player_tables_match_the_csv():
    master, photos = data_loader.load_search_index()
    _assert_same(master, _csv("player_master.csv"), ["player_id"])
    _assert_same(photos, _csv("player_photos.csv"), ["player_id"])
    _assert_same(
        data_loader.load_awards(), _csv("star_features_v2.csv"), ["player_id", "year", "award"]
    )
    _assert_same(data_loader.load_extensions(), _csv("non_fa_extensions.csv"), ["player_name"])
    # 생년은 보완 파일이 먼저고, 거기 없는 선수만 가장 최근 계약에 적힌 값을 쓴다.
    contracts = _csv("fa_contracts_v8.csv").dropna(subset=["player_id"])
    contracts = contracts.sort_values("fa_year", kind="stable")
    births = _csv("player_birth_manual.csv")
    assert data_loader.load_birth_lookup() == {
        **dict(zip(contracts["player_id"].astype(int), contracts["birth_year"], strict=True)),
        **dict(zip(births["player_id"], births["birth_year"], strict=True)),
    }


def test_app_connection_is_read_only():
    with connect() as db, pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.execute("DELETE FROM players")


def test_same_player_cannot_have_two_contracts_in_one_year(writable):
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        writable.execute(
            """INSERT INTO fa_contracts
               (player_id, fa_year, team_id, position_code, contract_years,
                total_amount_manwon, annual_amount_manwon)
               SELECT player_id, fa_year, team_id, position_code, contract_years,
                      total_amount_manwon, annual_amount_manwon
               FROM fa_contracts WHERE player_id IS NOT NULL LIMIT 1"""
        )


def test_contract_for_an_unknown_player_is_rejected(writable):
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        writable.execute(
            """INSERT INTO fa_contracts
               (player_id, fa_year, team_id, position_code, contract_years,
                total_amount_manwon, annual_amount_manwon)
               VALUES (1, 2027, 1, 'C', 4, 400000, 100000)"""
        )


def test_contract_whose_total_does_not_add_up_is_rejected(writable):
    with pytest.raises(sqlite3.IntegrityError, match="ck_fa_contracts_amount"):
        writable.execute(
            "UPDATE fa_contracts SET total_amount_manwon = total_amount_manwon * 2 WHERE id = 1"
        )


def test_player_with_records_cannot_be_deleted(writable):
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        writable.execute(
            "DELETE FROM players WHERE id = (SELECT player_id FROM hitter_seasons LIMIT 1)"
        )


def test_rebuilding_gives_the_same_content(tmp_path):
    path = tmp_path / "again.db"
    build(path)
    with sqlite3.connect(path) as fresh, connect(DB_PATH) as committed:
        assert list(fresh.iterdump()) == list(committed.iterdump())
