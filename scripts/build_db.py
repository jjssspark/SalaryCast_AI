"""data/*.csv를 읽어 서비스 DB(data/salarycast.db)를 처음부터 다시 만든다.

실행: python scripts/build_db.py

수집·학습 파이프라인은 CSV를 그대로 쓴다. DB는 앱이 읽는 결과물이라 CSV를 고치면
이 스크립트를 다시 돌린다. 안 돌리면 tests/test_database.py가 실패한다.

임시 파일에 만든 뒤 바꿔치기하므로, 제약 위반으로 중간에 멈춰도 기존 DB는 그대로다.
"""

from __future__ import annotations

import hashlib
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.db import DB_PATH  # noqa: E402

DATA = ROOT / "data"
SCHEMA = ROOT / "db" / "schema.sql"
MANWON_PER_EOK = 10000

SOURCES = (
    "teams.csv",
    "position_need.csv",
    "player_master.csv",
    "player_photos.csv",
    "player_photos_manual.csv",
    "player_birth_manual.csv",
    "star_features_v2.csv",
    "hitter_season_stats_2010_2026_v4.csv",
    "pitcher_season_stats_2010_2026_v4.csv",
    "fa_contracts_v9.csv",
    "non_fa_extensions.csv",
    "future_fa_candidates_v2.csv",
    "fa_eligibility_estimated.csv",
)

# 이름이 바뀐 구단. 옛 시즌 기록과 계약이 이 약칭으로 남아 있다.
FORMER_TEAMS = {"SK": ("SK 와이번스", "SSG"), "넥센": ("넥센 히어로즈", "키움")}


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, encoding="utf-8-sig", float_precision="round_trip")


def _insert(db: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    """컬럼 이름이 테이블과 같은 DataFrame을 넣는다. 결측은 NULL."""
    rows = frame.astype(object).where(frame.notna(), None)
    columns = ", ".join(rows.columns)
    marks = ", ".join("?" * len(rows.columns))
    db.executemany(
        f"INSERT INTO {table} ({columns}) VALUES ({marks})",  # 이름은 전부 이 파일의 상수다
        rows.itertuples(index=False, name=None),
    )


def _manwon(eok: pd.Series) -> pd.Series:
    return (eok * MANWON_PER_EOK).round().astype(int)


def _load_teams(db: sqlite3.Connection) -> dict[str, int]:
    teams = _read("teams.csv")
    ids = {abbr: number for number, abbr in enumerate(teams["team_abbr"], start=1)}
    _insert(db, "teams", pd.DataFrame({
        "id": teams["team_abbr"].map(ids),
        "abbr": teams["team_abbr"],
        "full_name": teams["team_name"],
    }))
    former = pd.DataFrame([
        {"id": len(ids) + offset, "abbr": abbr, "full_name": name,
         "successor_team_id": ids[successor]}
        for offset, (abbr, (name, successor)) in enumerate(FORMER_TEAMS.items(), start=1)
    ])
    _insert(db, "teams", former)

    _insert(db, "team_market_scores", pd.DataFrame({
        "team_id": teams["team_abbr"].map(ids),
        "win_now_score": teams["win_now_score"],
        "cap_space_score": teams["cap_space_score"],
    }))

    needs = _read("position_need.csv")
    id_by_name = dict(zip(teams["team_name"], ids.values(), strict=True))
    _insert(db, "team_position_needs", pd.DataFrame({
        "team_id": needs["team_name"].map(id_by_name),
        "position_code": needs["position"],
        "need_score": needs["need_score"],
    }))
    return {**ids, **dict(zip(former["abbr"], former["id"], strict=True))}


def _load_players(db: sqlite3.Connection, team_ids: dict[str, int]) -> None:
    master = _read("player_master.csv")
    players = master.rename(columns={"player_id": "id", "player_name": "name"})
    players = players.assign(latest_team_id=players["team_latest"].map(team_ids))
    _insert(db, "players", players.drop(columns="team_latest"))

    awards = _read("star_features_v2.csv").rename(
        columns={"year": "award_year", "award": "award_type"}
    )
    _insert(db, "player_awards", awards.drop(columns="player_name"))
    _insert(db, "player_photos", _photos())
    _insert(db, "player_births", _births())


def _photos() -> pd.DataFrame:
    """수기로 채운 사진이 API 수집분을 덮는다. 빈 행은 채울 자리만 적어 둔 것이다."""
    collected = _read("player_photos.csv").rename(columns={"collected_at": "collected_date"})
    manual = _read("player_photos_manual.csv")
    local_path = "assets/photos/" + manual["photo_file"].astype("string")
    manual = manual.assign(
        photo_url=manual["photo_url"].astype("string").fillna(local_path),
        source="manual",
        collected_date=None,
    ).dropna(subset=["photo_url"])
    if not manual.empty:
        collected = pd.concat(
            [collected[~collected["player_id"].isin(manual["player_id"])],
             manual[list(collected.columns)]],
            ignore_index=True,
        )
    return collected[["player_id", "photo_url", "source", "collected_date"]]


def _births() -> pd.DataFrame:
    """생년 보완 파일에 없는 선수는 계약 파일에 적힌 생년으로 채운다."""
    known = _read("player_birth_manual.csv")[
        ["player_id", "birth_year", "source", "confidence"]
    ]
    contracts = _read("fa_contracts_v9.csv").dropna(subset=["player_id"])
    contracts = contracts.astype({"player_id": int}).sort_values("fa_year", kind="stable")
    distinct = contracts.drop_duplicates(["player_id", "birth_year"])
    for row in distinct[distinct["player_id"].duplicated()].itertuples():
        print(f"[확인 필요] {row.player_name}({row.player_id})의 생년이 계약마다 다르다. "
              "최근 계약 값을 쓴다")
    contracts = contracts.drop_duplicates("player_id", keep="last")[["player_id", "birth_year"]]

    extra = contracts[~contracts["player_id"].isin(known["player_id"])]
    return pd.concat(
        [known, extra.assign(source="fa_contract", confidence=None)], ignore_index=True
    )


def _load_seasons(db: sqlite3.Connection, team_ids: dict[str, int]) -> None:
    for table, name in (
        ("hitter_seasons", "hitter_season_stats_2010_2026_v4.csv"),
        ("pitcher_seasons", "pitcher_season_stats_2010_2026_v4.csv"),
    ):
        seasons = _read(name).rename(columns={"collect_year": "season_year"})
        seasons = seasons.assign(
            team_id=seasons["team"].map(team_ids),
            is_qualified=seasons["is_qualified"].astype(int),
        )
        _insert(db, table, seasons.drop(columns=["player_name", "team"]))


def _load_contracts(db: sqlite3.Connection, team_ids: dict[str, int]) -> None:
    fa = _read("fa_contracts_v9.csv")
    _insert(db, "fa_contracts", pd.DataFrame({
        "player_id": fa["player_id"].astype("Int64"),
        "unmatched_player_name": fa["player_name"].where(fa["player_id"].isna()),
        "fa_year": fa["fa_year"],
        "team_id": fa["team"].map(team_ids),
        "position_code": fa["position"],
        "contract_years": fa["contract_years"],
        "total_amount_manwon": _manwon(fa["total_contract_amount"]),
        "annual_amount_manwon": _manwon(fa["annual_avg_salary"]),
    }))

    extensions = _read("non_fa_extensions.csv")
    _insert(db, "non_fa_extensions", pd.DataFrame({
        "player_id": [
            _only_player(db, row.player_name, team_ids[row.team])
            for row in extensions.itertuples()
        ],
        "team_id": extensions["team"].map(team_ids),
        "sign_date": extensions["sign_date"],
        "contract_years": extensions["years"],
        "total_amount_manwon": _manwon(extensions["total_amount"]),
        "annual_amount_manwon": _manwon(extensions["annual_avg_salary"]),
        "through_year": extensions["through_year"],
        "amount_note": extensions["amount_note"],
        "source": extensions["source"],
    }))


def _only_player(db: sqlite3.Connection, name: str, team_id: int) -> int:
    """비FA 계약 파일에는 player_id가 없어 이름과 소속으로 찾는다. 한 명이 아니면 멈춘다."""
    found = db.execute(
        "SELECT id FROM players WHERE name = ? AND latest_team_id = ?", (name, team_id)
    ).fetchall()
    if len(found) != 1:
        raise ValueError(f"비FA 계약 선수를 한 명으로 좁히지 못했다: {name} ({len(found)}명)")
    return found[0][0]


def _load_fa_schedule(db: sqlite3.Connection, team_ids: dict[str, int]) -> None:
    future = _read("future_fa_candidates_v2.csv")
    _insert(db, "fa_candidates", future.assign(team_id=future["team_2026"].map(team_ids))[
        ["player_id", "team_id", "fa_year_expected", "position", "fa_grade", "note"]
    ])
    _insert(db, "fa_eligibility_estimates", _read("fa_eligibility_estimated.csv")[
        ["player_id", "fa_year_expected", "basis"]
    ])


def build(path: Path = DB_PATH) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    try:
        db.executescript(SCHEMA.read_text(encoding="utf-8"))
        with db:
            team_ids = _load_teams(db)
            _load_players(db, team_ids)
            _load_seasons(db, team_ids)
            _load_contracts(db, team_ids)
            _load_fa_schedule(db, team_ids)
            _insert(db, "source_files", pd.DataFrame([
                {"file_name": name,
                 "sha256": hashlib.sha256((DATA / name).read_bytes()).hexdigest(),
                 "row_count": len(_read(name))}
                for name in SOURCES
            ]))
        db.execute("VACUUM")
    finally:
        db.close()
    temporary.replace(path)


def main() -> None:
    build()
    db = sqlite3.connect(DB_PATH)
    tables = [row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
    )]
    for table in tables:
        count = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table:<26}{count:>6}")
    db.close()
    print(f"저장: {DB_PATH} ({DB_PATH.stat().st_size / 1024 / 1024:.1f}MB)")


if __name__ == "__main__":
    main()
