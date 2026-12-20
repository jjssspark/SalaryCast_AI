"""2027 FA 실제 계약과 앱 예측 비교.

모델은 2026년까지의 계약으로 학습했으니 2027 계약은 한 번도 본 적 없는 정답이다.
앱이 화면에 보여주는 값(예상 연봉, 예상 범위)을 그대로 뽑아 실제 계약과 비교한다.
이 계약은 학습 데이터에 넣지 않는다.

입력: data/fa_2027_actual.csv (기사로 확인한 계약, 출처 포함), 서비스 DB, models/
출력: output/reports/fa2027_check.md, output/reports/fa2027_check.csv
실행: .venv/bin/python -m scripts.check_fa2027
"""

import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# 앱 밖에서 돌리므로 Streamlit 캐시를 끈다
st.cache_data = lambda func=None, **_: func if func else (lambda g: g)
st.cache_resource = st.cache_data

from app.app import build_context  # noqa: E402
from src.serving import build_card  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "output" / "reports"
CLOSE_ENOUGH = 0.15  # 앱이 "적정 계약"으로 보는 기준과 같다

# 왜 틀렸는지. 숫자는 데이터로 확인했고, 마지막 문단만 확인하지 않은 추정이다
NOTES = """## 확인한 것

- 12명 중 10명을 실제보다 낮게 불렀다. 범위 안에 든 5명은 모두 연 7억 이하 계약이다.
- 원태인의 연평균 48.75억은 학습한 계약 211건 중 가장 높았던 이대호(2017) 37.5억보다 11억 넘게 높다.
  투수만 보면 최고가 차우찬(2017) 23.75억이라 원태인은 그 두 배다.
  연도별 계약 평균은 2021~2026년에 7.3~13.8억이었는데, 이번 12명은 17.0억이다.
- 홍창기는 2023~2024년 OPS .856, .857이었지만 2025년 51경기(부상), 2026년 OPS .671로 떨어졌다.
  모델은 최근 3시즌만 보기 때문에 6.2억으로 불렀고, 시장은 4년 100억을 줬다.

## 추정 (확인하지 않음)

- 모델은 해마다 오른 시장 수준을 과거 계약으로 맞춘다. 올해처럼 한 해에 크게 뛰면 따라가지 못한다.
- 대형 계약은 최근 성적보다 이름값, 경쟁 구단 수, 잔류 의지가 크게 작용하는데, 이건 입력에 없다.
- 아직 계약하지 않은 선수(박동원, 최재훈, 박치국, 권희동, 정수빈 등)가 남아 있어 결과가 바뀔 수 있다.
"""


def compare() -> pd.DataFrame:
    context = build_context()
    actual = pd.read_csv(ROOT / "data" / "fa_2027_actual.csv", encoding="utf-8-sig")
    rows = []
    for contract in actual.itertuples(index=False):
        card = build_card(context, int(contract.player_id))
        rows.append({
            "선수": contract.player_name,
            "구분": "타자" if card.is_hitter else "투수",
            "계약 구단": contract.team,
            "이전 구단": contract.prev_team,
            "기간": int(contract.contract_years),
            "총액": contract.total_contract_amount,
            "실제 연평균": contract.annual_avg_salary,
            "예측": round(card.predicted, 2),
            "범위 아래": round(card.low, 2),
            "범위 위": round(card.high, 2),
        })
    result = pd.DataFrame(rows)
    result["오차"] = (result["예측"] - result["실제 연평균"]).round(2)
    result["범위 안"] = result["실제 연평균"].between(result["범위 아래"], result["범위 위"])
    result["15% 안"] = result["오차"].abs() / result["실제 연평균"] <= CLOSE_ENOUGH
    return result


def markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def summary(result: pd.DataFrame) -> pd.DataFrame:
    groups = [("타자", result[result["구분"] == "타자"]), ("투수", result[result["구분"] == "투수"]), ("전체", result)]
    return pd.DataFrame([{
        "구분": name,
        "계약": len(g),
        "평균 오차": f"{g['오차'].abs().mean():.2f}억",
        "치우침": f"{g['오차'].mean():+.2f}억",
        "범위 안": f"{int(g['범위 안'].sum())}명",
        "15% 안": f"{int(g['15% 안'].sum())}명",
    } for name, g in groups])


def main() -> None:
    result = compare()
    result.to_csv(REPORTS / "fa2027_check.csv", index=False, encoding="utf-8-sig")
    table = result.sort_values("오차").assign(
        **{"범위 안": lambda d: d["범위 안"].map({True: "O", False: "X"}),
           "15% 안": lambda d: d["15% 안"].map({True: "O", False: "X"})}
    )
    text = (
        "# 2027 FA 예측과 실제 계약\n\n"
        "2026-12-20까지 계약한 2027 FA 12명. 금액은 연평균, 억 원. 오차 = 예측 - 실제.\n"
        "모델은 2026년까지의 계약만 보고 학습했다. 계약 출처는 data/fa_2027_actual.csv에 있다.\n\n"
        "## 요약\n\n" + markdown(summary(result)) + "\n\n"
        "## 선수별\n\n" + markdown(table) + "\n\n" + NOTES
    )
    (REPORTS / "fa2027_check.md").write_text(text, encoding="utf-8")
    print(summary(result).to_string(index=False))


if __name__ == "__main__":
    main()
