# ERD

StoveLens AI 서비스 DB의 테이블 14개와 관계를 정리한 문서. 2026-12-17 기준.

- DB: SQLite (`data/salarycast.db`)
- 스키마 원본: `db/schema.sql`
- 컬럼 전체 설명: `03_테이블정의서.xlsx`

## 전체 관계

선수(players)와 구단(teams)이 중심이고 나머지가 여기에 연결된다.

```mermaid
erDiagram
    teams |o--o{ teams : "이름 변경"
    teams ||--o| team_market_scores : "점수"
    teams ||--o{ team_position_needs : "필요도"
    teams ||--o{ players : "최근 소속"
    teams ||--o{ hitter_seasons : "당시 소속"
    teams ||--o{ pitcher_seasons : "당시 소속"
    teams ||--o{ fa_contracts : "계약 구단"
    teams ||--o{ non_fa_extensions : "계약 구단"
    teams ||--o{ fa_candidates : "현재 구단"
    players ||--o| player_photos : "사진"
    players ||--o| player_births : "생년"
    players ||--o{ player_awards : "수상"
    players ||--o{ hitter_seasons : "타자 기록"
    players ||--o{ pitcher_seasons : "투수 기록"
    players |o--o{ fa_contracts : "FA 계약"
    players ||--o{ non_fa_extensions : "다년계약"
    players ||--o| fa_candidates : "FA 예정"
    players ||--o| fa_eligibility_estimates : "FA 추정"
```

`source_files`는 DB를 만들 때 쓴 CSV를 적어 두는 테이블이라 다른 테이블과 연결되지 않는다.

## 선수와 시즌 기록

시즌 기록은 컬럼이 많아서 주요 컬럼만 적었다.

```mermaid
erDiagram
    players {
        INTEGER id PK "선수 번호"
        TEXT name "이름"
        TEXT chosung "초성"
        TEXT player_type "hitter, pitcher"
        TEXT position "포지션"
        INTEGER latest_team_id FK "최근 구단"
        INTEGER first_year "첫 시즌"
        INTEGER latest_year "마지막 시즌"
        INTEGER season_count "시즌 수"
    }
    hitter_seasons {
        INTEGER player_id PK, FK
        INTEGER season_year PK
        INTEGER team_id FK
        INTEGER ab "타수"
        INTEGER hr "홈런"
        REAL ops "OPS"
        REAL war "팀 기여도"
    }
    pitcher_seasons {
        INTEGER player_id PK, FK
        INTEGER season_year PK
        INTEGER team_id FK
        REAL innings "이닝"
        REAL era "평균자책점"
        TEXT pitcher_role "SP, SU, CL, RP"
        REAL war "팀 기여도"
    }
    player_awards {
        INTEGER player_id PK, FK
        INTEGER award_year PK
        TEXT award_type PK "MVP, GG, NT"
    }
    player_births {
        INTEGER player_id PK, FK
        INTEGER birth_year "태어난 해"
        TEXT source "출처"
        TEXT confidence "확인 방법"
    }
    player_photos {
        INTEGER player_id PK, FK
        TEXT photo_url "사진 주소"
        TEXT source "출처"
        TEXT collected_date "수집일"
    }
    players ||--o{ hitter_seasons : ""
    players ||--o{ pitcher_seasons : ""
    players ||--o{ player_awards : ""
    players ||--o| player_births : ""
    players ||--o| player_photos : ""
```

## 계약과 구단

```mermaid
erDiagram
    teams {
        INTEGER id PK
        TEXT abbr UK "약칭"
        TEXT full_name "전체 이름"
        INTEGER successor_team_id FK "바뀐 뒤 구단"
    }
    team_market_scores {
        INTEGER team_id PK, FK
        REAL win_now_score "우승 의지"
        REAL cap_space_score "재정 여력"
    }
    team_position_needs {
        INTEGER team_id PK, FK
        TEXT position_code PK
        REAL need_score "필요도"
    }
    fa_contracts {
        INTEGER id PK
        INTEGER player_id FK "없으면 비움"
        TEXT unmatched_player_name "번호 없는 선수 이름"
        INTEGER fa_year "계약 연도"
        INTEGER team_id FK
        TEXT position_code "포지션"
        INTEGER contract_years "기간"
        INTEGER total_amount_manwon "총액"
        INTEGER annual_amount_manwon "연평균"
    }
    non_fa_extensions {
        INTEGER id PK
        INTEGER player_id FK
        INTEGER team_id FK
        TEXT sign_date "계약일"
        INTEGER contract_years "기간"
        INTEGER annual_amount_manwon "연평균"
        INTEGER through_year "끝나는 해"
    }
    fa_candidates {
        INTEGER player_id PK, FK
        INTEGER team_id FK
        INTEGER fa_year_expected "FA 연도"
        TEXT position "포지션"
        TEXT fa_grade "A, B, C"
    }
    fa_eligibility_estimates {
        INTEGER player_id PK, FK
        INTEGER fa_year_expected "추정 연도"
        TEXT basis "근거"
    }
    teams ||--o| team_market_scores : ""
    teams ||--o{ team_position_needs : ""
    teams ||--o{ fa_contracts : ""
    teams ||--o{ non_fa_extensions : ""
    teams ||--o{ fa_candidates : ""
    fa_candidates }o--|| players : ""
    fa_eligibility_estimates }o--|| players : ""
    fa_contracts }o--o| players : ""
    non_fa_extensions }o--|| players : ""
```

## 확인할 점

- 한 선수가 타자 기록과 투수 기록을 모두 가질 수 있다. 투수가 타석에 선 경우도 기록이 남기 때문이다.
- `fa_contracts.player_id`만 비어 있을 수 있다. 투수 김상수(2021 SK) 1건이 그렇다.
- 선수나 구단을 지울 때 연결된 기록이 있으면 DB가 막는다(`ON DELETE RESTRICT`).
