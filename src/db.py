"""StoveLens AI — 서비스 DB 조회.

호출 위치: src/data_loader.py
데이터 파일: data/salarycast.db (scripts/build_db.py가 CSV로 만든다. 스키마는 db/schema.sql)

컬럼 이름은 앱과 학습 코드가 같이 쓰는 이름(CSV 헤더)으로 돌려준다.
금액은 DB에 만원 정수로 들어 있어 여기서 억 원으로 바꾼다.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).parent.parent / "data" / "salarycast.db"

TEAMS = """
    SELECT t.full_name AS team_name, t.abbr AS team_abbr,
           s.win_now_score, s.cap_space_score
    FROM team_market_scores s
    JOIN teams t ON t.id = s.team_id
    ORDER BY t.id
"""

POSITION_NEEDS = """
    SELECT t.full_name AS team_name, n.position_code AS position, n.need_score
    FROM team_position_needs n
    JOIN teams t ON t.id = n.team_id
    ORDER BY t.id, n.position_code
"""

FA_CANDIDATES = """
    SELECT p.name AS player_name, c.player_id, t.abbr AS team_2026,
           c.fa_year_expected, c.position, p.player_type, c.fa_grade, c.note
    FROM fa_candidates c
    JOIN players p ON p.id = c.player_id
    JOIN teams t ON t.id = c.team_id
    ORDER BY c.fa_year_expected, p.name, p.id
"""

FA_CONTRACTS = """
    SELECT COALESCE(p.name, c.unmatched_player_name) AS player_name, c.player_id,
           c.fa_year, c.position_code AS position, c.contract_years,
           c.total_amount_manwon / 10000.0 AS total_contract_amount,
           c.annual_amount_manwon / 10000.0 AS annual_avg_salary,
           t.abbr AS team, b.birth_year
    FROM fa_contracts c
    JOIN teams t ON t.id = c.team_id
    LEFT JOIN players p ON p.id = c.player_id
    LEFT JOIN player_births b ON b.player_id = c.player_id
    ORDER BY c.fa_year, c.id
"""

FA_ELIGIBILITY = """
    SELECT e.player_id, p.name AS player_name, p.player_type, p.position,
           t.abbr AS team_latest, p.first_year, p.season_count,
           e.fa_year_expected, e.basis
    FROM fa_eligibility_estimates e
    JOIN players p ON p.id = e.player_id
    JOIN teams t ON t.id = p.latest_team_id
    ORDER BY p.name, p.id
"""

EXTENSIONS = """
    SELECT p.name AS player_name, t.abbr AS team, x.sign_date, x.contract_years AS years,
           x.total_amount_manwon / 10000.0 AS total_amount,
           x.annual_amount_manwon / 10000.0 AS annual_avg_salary,
           x.through_year, x.amount_note, x.source
    FROM non_fa_extensions x
    JOIN players p ON p.id = x.player_id
    JOIN teams t ON t.id = x.team_id
    ORDER BY x.id
"""

PLAYERS = """
    SELECT p.id AS player_id, p.name AS player_name, p.chosung, p.player_type,
           p.position, p.position_source, t.abbr AS team_latest,
           p.first_year, p.latest_year, p.season_count
    FROM players p
    JOIN teams t ON t.id = p.latest_team_id
    ORDER BY p.name, p.id
"""

PHOTOS = """
    SELECT ph.player_id, p.name AS player_name, ph.photo_url, ph.source,
           ph.collected_date AS collected_at
    FROM player_photos ph
    JOIN players p ON p.id = ph.player_id
    ORDER BY p.name, p.id
"""

AWARDS = """
    SELECT a.player_id, p.name AS player_name, a.award_year AS year, a.award_type AS award
    FROM player_awards a
    JOIN players p ON p.id = a.player_id
    ORDER BY a.award_year, a.player_id, a.award_type
"""

# 계약 파일에서 온 생년은 FA_CONTRACTS가 따로 돌려주므로 여기서는 뺀다.
BIRTHS = """
    SELECT player_id, birth_year FROM player_births
    WHERE source <> 'fa_contract' ORDER BY player_id
"""

HITTER_SEASONS = """
    SELECT s.season_year AS collect_year, s.player_id, p.name AS player_name, t.abbr AS team,
           s.position, s.is_qualified, s.games, s.ab, s.avg, s.obp, s.slg, s.ops, s.isop,
           s.babip, s.woba, s.wrc_plus, s.hr, s.rbi, s.run, s.hit, s.h2, s.h3, s.bb, s.hbp,
           s.so, s.sb, s.wpa, s.war, s.season_completion
    FROM hitter_seasons s
    JOIN players p ON p.id = s.player_id
    JOIN teams t ON t.id = s.team_id
    ORDER BY s.season_year, p.name, p.id
"""

PITCHER_SEASONS = """
    SELECT s.season_year AS collect_year, s.player_id, p.name AS player_name, t.abbr AS team,
           s.position, s.is_qualified, s.innings, s.games, s.era, s.whip, s.win, s.lose,
           s.save, s.hold, s.qs, s.so, s.bb, s.hbp, s.hit, s.hr, s.r, s.er, s.k9, s.bb9,
           s.k_bb, s.pa_k_rate, s.pa_bb_rate, s.wpa, s.war, s.ip_per_game, s.pitcher_role,
           s.season_completion
    FROM pitcher_seasons s
    JOIN players p ON p.id = s.player_id
    JOIN teams t ON t.id = s.team_id
    ORDER BY s.season_year, p.name, p.id
"""


@contextmanager
def connect(path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """읽기 전용 연결. 앱은 DB를 고칠 일이 없다."""
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        yield connection
    finally:
        connection.close()


def query(sql: str) -> pd.DataFrame:
    with connect() as connection:
        return pd.read_sql_query(sql, connection)


def query_seasons(sql: str) -> pd.DataFrame:
    """SQLite에는 불리언이 없어 0/1로 들어 있다."""
    return query(sql).astype({"is_qualified": bool})
