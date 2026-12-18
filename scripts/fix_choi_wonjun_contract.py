"""FA 계약 v7 -> v8: 이름이 같은 두 최원준의 2026년 계약을 나눈다.

v7에는 KT 외야수 최원준(66606)의 계약이 두산 투수 최원준(67263)의 번호로 들어가
있었고, 투수가 두산과 맺은 계약은 빠져 있었다. 둘 다 2025년 11월에 계약했다.

  외야수 KT   4년 48억, 1997년생  https://ko.wikipedia.org/wiki/최원준_(1997년)
  투수   두산 4년 38억, 1994년생  https://ko.wikipedia.org/wiki/최원준_(1994년)

투수 계약 금액은 세계일보 2025-11-28 기사와도 같다.
다른 행은 글자 하나 바꾸지 않으려고 CSV를 줄 단위로 고친다.

출력: data/fa_contracts_v8.csv
"""

from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

WRONG = "최원준,67263.0,2026,29,P,4,48.0,12.0,KT,1997,원본"
OUTFIELDER = "최원준,66606.0,2026,29,OF,4,48.0,12.0,KT,1997,위키백과"
PITCHER = "최원준,67263.0,2026,32,P,4,38.0,9.5,두산,1994,위키백과"


def main() -> None:
    raw = (DATA / "fa_contracts_v7.csv").read_bytes().decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(newline)
    if lines.count(WRONG) != 1:
        raise SystemExit("고칠 행을 찾지 못했다. v7 파일이 바뀌었는지 확인할 것")

    at = lines.index(WRONG)
    fixed = [*lines[:at], OUTFIELDER, PITCHER, *lines[at + 1:]]
    (DATA / "fa_contracts_v8.csv").write_bytes(newline.join(fixed).encode("utf-8-sig"))
    print(f"fa_contracts_v8.csv 저장: {len([x for x in fixed if x]) - 1}건")


if __name__ == "__main__":
    main()
