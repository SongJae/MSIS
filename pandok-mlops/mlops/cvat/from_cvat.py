"""CVAT 검수 결과(COCO 1.0 내보내기)를 각 쌍의 labels_reviewed.json 으로 반영.
dataset.build 는 labels_reviewed.json 이 있으면 그것을 우선 사용한다.

    python mlops/cvat/from_cvat.py --extracted data/extracted --export-dir data/cvat_exports
--export-dir 안의 */annotations/instances_default.json 을 모두 읽는다(작업별 압축을 풀어 넣어두면 됨).
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", required=True)
    ap.add_argument("--export-dir", required=True)
    a = ap.parse_args()
    n = 0
    for ann in Path(a.export_dir).glob("**/instances_default.json"):
        coco = json.load(open(ann, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        for img in coco["images"]:
            pair_id = Path(img["file_name"]).stem
            lp = Path(a.extracted) / pair_id / "labels.json"
            if not lp.exists():
                print("경고: 원래 추출 결과 없음 —", pair_id)
                continue
            lab = json.load(open(lp, encoding="utf-8"))
            objs = []
            for k, an in enumerate(x for x in coco["annotations"] if x["image_id"] == img["id"]):
                x, y, w, h = an["bbox"]
                attrs = an.get("attributes", {})
                text = attrs.get("text", "")
                objs.append({
                    "id": k, "shape": "box", "orig_xyxy": [x, y, x + w, y + h],
                    "orig_poly": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                    "rotation": attrs.get("rotation", 0),
                    "texts": [{"raw_text": t.strip(), "ocr_score": 1.0, "how": "human"} for t in text.split("/") if t.strip()],
                    "class": cats[an["category_id"]] if cats[an["category_id"]] != "unknown" else None,
                    "count": None, "attrs": {}, "review": False,
                })
            lab["objects"], lab["status"] = objs, "reviewed"
            json.dump(lab, open(lp.with_name("labels_reviewed.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            n += 1
    print(f"검수본 {n}건 반영")


if __name__ == "__main__":
    main()
