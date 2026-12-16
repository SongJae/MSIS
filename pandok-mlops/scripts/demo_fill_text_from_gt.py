"""[시연 전용] OCR·사람 검수 없이 하류 단계(정규화·데이터셋·학습)를 시험하려고 정답(gt.json)으로 채운다.
실제 운용에서는 쓰지 않는다.
  - 주기 글자: 실제로는 scripts/run_ocr_normalize.py 가 PP-OCRv5로 읽음
  - 검수: 실제로는 CVAT에서 사람이 고치고 mlops/cvat/from_cvat.py 가 labels_reviewed.json 을 만듦

    python scripts/demo_fill_text_from_gt.py --labels /tmp/ext/demo_0001/labels.json --gt demo/gt.json [--simulate-review]
"""
import argparse
import json
from pathlib import Path


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--simulate-review", action="store_true",
                    help="사람이 CVAT에서 주기 연결을 바로잡은 것처럼 labels_reviewed.json 생성")
    a = ap.parse_args()
    lab = json.load(open(a.labels, encoding="utf-8"))
    gt = json.load(open(a.gt, encoding="utf-8"))["gt"]

    def nearest_gt(t):
        x0, y0 = t["pan_xyxy"][:2]
        return min(gt, key=lambda g: (g["text_xy"][0] - x0) ** 2 + (g["text_xy"][1] - y0) ** 2)

    for o in lab["objects"]:
        for t in o["texts"]:
            t["raw_text"], t["ocr_score"] = nearest_gt(t)["text"], 1.0
    json.dump(lab, open(a.labels, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("주기 채움:", [[t["raw_text"] for t in o["texts"]] for o in lab["objects"]])

    if a.simulate_review:
        # 모든 주기를 정답 박스와 가장 겹치는 객체로 다시 연결(사람 검수 흉내)
        texts = [t for o in lab["objects"] for t in o["texts"]]
        for o in lab["objects"]:
            o["texts"], o["review"] = [], False
        for t in texts:
            g = nearest_gt(t)
            obj = max(lab["objects"], key=lambda o: iou(o["orig_xyxy"], g["box"]))
            obj["texts"].append(t)
        lab["status"] = "reviewed"
        out = Path(a.labels).with_name("labels_reviewed.json")
        json.dump(lab, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("검수본:", out, [[t["raw_text"] for t in o["texts"]] for o in lab["objects"]])


if __name__ == "__main__":
    main()
