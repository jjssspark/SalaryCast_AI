"""FA 계약 v8 -> v9: 기사로 확인한 나이, 생년, 구단 오류 세 건을 고친다.

  박용택 2019  나이 42 -> 40. 1979년생이고 2015년 계약은 36세로 맞게 적혀 있다.
               LG 2년 25억, 데일리안 https://m.dailian.co.kr/news/view/761010/
  김상수 2023  생년 1989 -> 1990, 나이 34 -> 33. 같은 선수의 2019년 계약은 1990년생.
               KT 4년 29억, OSEN https://osen.co.kr/article/G1111995615
  최형우 2026  구단 KIA -> 삼성. 2025-12-03 삼성과 2년 최대 26억.
               일간스포츠 https://isplus.com/article/view/isp202512030149

다른 행은 글자 하나 바꾸지 않으려고 CSV를 줄 단위로 고친다.

출력: data/fa_contracts_v9.csv
"""

from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

FIXES = {
    "박용택,72133.0,2019,42,OF,2,25.0,12.5,LG,1979,원본":
        "박용택,72133.0,2019,40,OF,2,25.0,12.5,LG,1979,원본",
    "김상수,79402.0,2023,34,SS,4,29.0,7.25,KT,1989,원본":
        "김상수,79402.0,2023,33,SS,4,29.0,7.25,KT,1990,기사",
    "최형우,72443.0,2026,43,OF,2,26.0,13.0,KIA,1983,원본":
        "최형우,72443.0,2026,43,OF,2,26.0,13.0,삼성,1983,원본",
}


def main() -> None:
    raw = (DATA / "fa_contracts_v8.csv").read_bytes().decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(newline)
    for wrong in FIXES:
        if lines.count(wrong) != 1:
            raise SystemExit(f"고칠 행을 찾지 못했다: {wrong}")

    fixed = [FIXES.get(line, line) for line in lines]
    (DATA / "fa_contracts_v9.csv").write_bytes(newline.join(fixed).encode("utf-8-sig"))
    print(f"fa_contracts_v9.csv 저장: {len([x for x in fixed if x]) - 1}건, 고친 행 {len(FIXES)}개")


if __name__ == "__main__":
    main()
