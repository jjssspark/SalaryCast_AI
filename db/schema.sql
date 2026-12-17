-- SalaryCast AI 서비스 DB (SQLite 3.37+ / STRICT)
-- 원본은 data/*.csv이고, scripts/build_db.py가 이 파일로 통째로 다시 만든다.
-- 금액은 부동소수 오차를 피하려고 만원 단위 정수로 저장한다 (1억 = 10000).

PRAGMA foreign_keys = ON;

CREATE TABLE teams (
    id                INTEGER PRIMARY KEY,
    abbr              TEXT NOT NULL,
    full_name         TEXT NOT NULL,
    successor_team_id INTEGER REFERENCES teams(id) ON DELETE RESTRICT,
    CONSTRAINT uq_teams_abbr UNIQUE (abbr),
    CONSTRAINT ck_teams_successor CHECK (successor_team_id <> id)
) STRICT;
CREATE INDEX idx_teams_successor_team_id ON teams(successor_team_id);

CREATE TABLE team_market_scores (
    team_id         INTEGER PRIMARY KEY REFERENCES teams(id) ON DELETE RESTRICT,
    win_now_score   REAL NOT NULL CHECK (win_now_score BETWEEN 0 AND 1),
    cap_space_score REAL NOT NULL CHECK (cap_space_score BETWEEN 0 AND 1)
) STRICT;

CREATE TABLE team_position_needs (
    team_id       INTEGER NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
    position_code TEXT NOT NULL
        CHECK (position_code IN ('C','1B','2B','3B','SS','IF','OF','SP','SU','CL')),
    need_score    REAL NOT NULL CHECK (need_score BETWEEN 0 AND 1),
    PRIMARY KEY (team_id, position_code)
) STRICT;

CREATE TABLE players (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL,
    chosung         TEXT NOT NULL,
    player_type     TEXT NOT NULL CHECK (player_type IN ('hitter','pitcher')),
    position        TEXT NOT NULL,
    position_source TEXT NOT NULL CHECK (position_source IN ('네이버','추정')),
    latest_team_id  INTEGER NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
    first_year      INTEGER NOT NULL,
    latest_year     INTEGER NOT NULL,
    season_count    INTEGER NOT NULL CHECK (season_count > 0),
    CONSTRAINT ck_players_years CHECK (first_year <= latest_year)
) STRICT;
CREATE INDEX idx_players_name ON players(name);
CREATE INDEX idx_players_latest_team_id ON players(latest_team_id);

CREATE TABLE player_photos (
    player_id      INTEGER PRIMARY KEY REFERENCES players(id) ON DELETE RESTRICT,
    photo_url      TEXT NOT NULL,
    source         TEXT NOT NULL CHECK (source IN ('naver_api','manual')),
    collected_date TEXT
) STRICT;

CREATE TABLE player_births (
    player_id  INTEGER PRIMARY KEY REFERENCES players(id) ON DELETE RESTRICT,
    birth_year INTEGER NOT NULL CHECK (birth_year BETWEEN 1950 AND 2015),
    source     TEXT NOT NULL CHECK (source IN ('wikidata','kbo','fa_contract')),
    confidence TEXT
) STRICT;

CREATE TABLE player_awards (
    player_id  INTEGER NOT NULL REFERENCES players(id) ON DELETE RESTRICT,
    award_year INTEGER NOT NULL,
    award_type TEXT NOT NULL CHECK (award_type IN ('MVP','GG','NT')),
    PRIMARY KEY (player_id, award_year, award_type)
) STRICT;

CREATE TABLE hitter_seasons (
    player_id         INTEGER NOT NULL REFERENCES players(id) ON DELETE RESTRICT,
    season_year       INTEGER NOT NULL CHECK (season_year >= 1982),
    team_id           INTEGER NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
    position          TEXT,
    is_qualified      INTEGER NOT NULL CHECK (is_qualified IN (0, 1)),
    games             INTEGER NOT NULL CHECK (games >= 0),
    ab                INTEGER NOT NULL CHECK (ab >= 0),
    avg               REAL NOT NULL,
    obp               REAL NOT NULL,
    slg               REAL NOT NULL,
    ops               REAL NOT NULL,
    isop              REAL NOT NULL,
    babip             REAL NOT NULL,
    woba              REAL NOT NULL,
    wrc_plus          REAL NOT NULL,
    hr                INTEGER NOT NULL,
    rbi               INTEGER NOT NULL,
    run               INTEGER NOT NULL,
    hit               INTEGER NOT NULL,
    h2                INTEGER NOT NULL,
    h3                INTEGER NOT NULL,
    bb                INTEGER NOT NULL,
    hbp               INTEGER NOT NULL,
    so                INTEGER NOT NULL,
    sb                INTEGER NOT NULL,
    wpa               REAL NOT NULL,
    war               REAL,
    season_completion REAL NOT NULL CHECK (season_completion > 0 AND season_completion <= 1),
    PRIMARY KEY (player_id, season_year),
    CONSTRAINT ck_hitter_seasons_hit CHECK (hit <= ab)
) STRICT;
CREATE INDEX idx_hitter_seasons_team_id_season_year ON hitter_seasons(team_id, season_year);

CREATE TABLE pitcher_seasons (
    player_id         INTEGER NOT NULL REFERENCES players(id) ON DELETE RESTRICT,
    season_year       INTEGER NOT NULL CHECK (season_year >= 1982),
    team_id           INTEGER NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
    position          TEXT,
    is_qualified      INTEGER NOT NULL CHECK (is_qualified IN (0, 1)),
    innings           REAL NOT NULL CHECK (innings >= 0),
    games             INTEGER NOT NULL CHECK (games >= 0),
    era               REAL NOT NULL,
    whip              REAL NOT NULL,
    win               INTEGER NOT NULL,
    lose              INTEGER NOT NULL,
    save              INTEGER NOT NULL,
    hold              INTEGER NOT NULL,
    qs                INTEGER NOT NULL,
    so                INTEGER NOT NULL,
    bb                INTEGER NOT NULL,
    hbp               INTEGER NOT NULL,
    hit               INTEGER NOT NULL,
    hr                INTEGER NOT NULL,
    r                 INTEGER NOT NULL,
    er                INTEGER NOT NULL,
    k9                REAL NOT NULL,
    bb9               REAL NOT NULL,
    k_bb              REAL NOT NULL,
    pa_k_rate         REAL NOT NULL,
    pa_bb_rate        REAL NOT NULL,
    wpa               REAL NOT NULL,
    war               REAL,
    ip_per_game       REAL NOT NULL,
    pitcher_role      TEXT NOT NULL CHECK (pitcher_role IN ('SP','SU','CL','RP')),
    season_completion REAL NOT NULL CHECK (season_completion > 0 AND season_completion <= 1),
    PRIMARY KEY (player_id, season_year),
    CONSTRAINT ck_pitcher_seasons_er CHECK (er <= r)
) STRICT;
CREATE INDEX idx_pitcher_seasons_team_id_season_year ON pitcher_seasons(team_id, season_year);

-- 선수를 확정하지 못한 계약은 player_id를 비우고 원본 이름만 남긴다 (투수 김상수 2021 SK).
CREATE TABLE fa_contracts (
    id                    INTEGER PRIMARY KEY,
    player_id             INTEGER REFERENCES players(id) ON DELETE RESTRICT,
    unmatched_player_name TEXT,
    fa_year               INTEGER NOT NULL,
    team_id               INTEGER NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
    position_code         TEXT NOT NULL
        CHECK (position_code IN ('C','1B','2B','3B','SS','IF','OF','P')),
    contract_years        INTEGER NOT NULL CHECK (contract_years > 0),
    total_amount_manwon   INTEGER NOT NULL CHECK (total_amount_manwon > 0),
    annual_amount_manwon  INTEGER NOT NULL CHECK (annual_amount_manwon > 0),
    CONSTRAINT uq_fa_contracts_player_id_fa_year UNIQUE (player_id, fa_year),
    CONSTRAINT ck_fa_contracts_player
        CHECK ((player_id IS NULL) <> (unmatched_player_name IS NULL)),
    -- 연평균은 0.01억에서 반올림한 값이라 그만큼만 어긋날 수 있다.
    CONSTRAINT ck_fa_contracts_amount
        CHECK (abs(total_amount_manwon - annual_amount_manwon * contract_years)
               <= 100 * contract_years)
) STRICT;
CREATE INDEX idx_fa_contracts_team_id ON fa_contracts(team_id);
CREATE INDEX idx_fa_contracts_fa_year ON fa_contracts(fa_year);

CREATE TABLE non_fa_extensions (
    id                   INTEGER PRIMARY KEY,
    player_id            INTEGER NOT NULL REFERENCES players(id) ON DELETE RESTRICT,
    team_id              INTEGER NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
    sign_date            TEXT NOT NULL CHECK (sign_date IS date(sign_date)),
    contract_years       INTEGER NOT NULL CHECK (contract_years > 0),
    total_amount_manwon  INTEGER NOT NULL CHECK (total_amount_manwon > 0),
    annual_amount_manwon INTEGER NOT NULL CHECK (annual_amount_manwon > 0),
    through_year         INTEGER NOT NULL,
    amount_note          TEXT,
    source               TEXT NOT NULL,
    CONSTRAINT uq_non_fa_extensions_player_id_sign_date UNIQUE (player_id, sign_date)
) STRICT;
CREATE INDEX idx_non_fa_extensions_team_id ON non_fa_extensions(team_id);

-- 조사해서 확인한 FA 예정 선수. 아래 추정 테이블과 섞지 않는다.
CREATE TABLE fa_candidates (
    player_id        INTEGER PRIMARY KEY REFERENCES players(id) ON DELETE RESTRICT,
    team_id          INTEGER NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
    fa_year_expected INTEGER NOT NULL,
    position         TEXT NOT NULL,
    fa_grade         TEXT CHECK (fa_grade IN ('A','B','C')),
    note             TEXT
) STRICT;
CREATE INDEX idx_fa_candidates_team_id ON fa_candidates(team_id);

-- 데뷔 연도와 시즌 수로 계산한 추정 자격 연도.
CREATE TABLE fa_eligibility_estimates (
    player_id        INTEGER PRIMARY KEY REFERENCES players(id) ON DELETE RESTRICT,
    fa_year_expected INTEGER NOT NULL,
    basis            TEXT NOT NULL
) STRICT;

-- 어떤 CSV로 만든 DB인지. CSV만 고치고 DB를 안 만들면 테스트가 여기서 잡는다.
CREATE TABLE source_files (
    file_name TEXT PRIMARY KEY,
    sha256    TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK (row_count >= 0)
) STRICT;
