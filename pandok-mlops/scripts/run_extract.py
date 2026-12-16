"""라벨 역추출 일괄 실행.

pairs.csv 형식 (헤더 필수):
    pair_id,orig_image,pandok_image,region,date
    p0001,/data/orig/A.tif,/data/pandok/A_판독.jpg,지역A,2024-03-01

사용:
    python scripts/run_extract.py --pairs data/pairs.csv --out data/extracted
결과:
    data/extracted/<pair_id>/labels.json   (원본 좌표 라벨, 검수 여부)
    data/extracted/<pair_id>/text_crops/   (OCR 입력)
    data/extracted/summary.csv             (쌍별 상태: auto / review / reject)
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pandok.config import load_config  # noqa: E402
from pandok.extract import run_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-debug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(args.pairs, encoding="utf-8-sig")))
    summary = []
    for i, r in enumerate(rows, 1):
        try:
            res = run_pair(r["orig_image"], r["pandok_image"], out, cfg, r["pair_id"], save_debug=not args.no_debug)
            status, n = res["status"], len(res["objects"])
            note = res["align"]["reason"]
        except Exception as e:  # 한 쌍 실패가 전체를 멈추지 않게
            status, n, note = "error", 0, str(e)
        summary.append({"pair_id": r["pair_id"], "status": status, "n_objects": n, "note": note,
                        "region": r.get("region", ""), "date": r.get("date", "")})
        print(f"[{i}/{len(rows)}] {r['pair_id']}: {status} ({n} objects) {note}")

    with open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    counts = {s: sum(1 for x in summary if x["status"] == s) for s in ("auto", "review", "reject", "error")}
    print("요약:", counts)


if __name__ == "__main__":
    main()
