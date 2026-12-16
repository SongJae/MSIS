"""검수 대상(status=review)을 CVAT로 보낼 묶음 만들기 — CVAT의 'COCO 1.0' 형식.

    python mlops/cvat/to_cvat.py --extracted data/extracted --out data/cvat_inbox
결과
    data/cvat_inbox/images/<pair_id>.png           ← CVAT 작업(Task)에 올릴 원본 영상
    data/cvat_inbox/annotations/instances_default.json  ← 'Upload annotations → COCO 1.0' 로 불러오기
각 박스에는 속성으로 주기 원문(text), 연결 방식(how), 검수 사유(review)가 들어가 작업자가 화면에서 바로 고칠 수 있다.

CVAT 작업 순서
  1) Project 생성: 라벨 = configs/classes.yaml 의 name 들 + unknown, 속성 text(텍스트), how, review(체크박스)
  2) Task 생성 → images/ 업로드 → Actions › Upload annotations › COCO 1.0 → instances_default.json
  3) 작업자: 박스 위치·라벨·text 수정 (회전 박스 필요 시 Rotated, SAM 2 보조 도구 사용 가능)
  4) 완료 후 Actions › Export task dataset › COCO 1.0 → mlops/cvat/from_cvat.py 로 반영
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", default="configs/classes.yaml")
    a = ap.parse_args()
    import yaml

    names = [c["name"] for c in yaml.safe_load(open(a.classes, encoding="utf-8"))["classes"]] + ["unknown"]
    cat = {n: i + 1 for i, n in enumerate(names)}
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": v, "name": k} for k, v in cat.items()]}
    aid = 1
    for i, lp in enumerate(sorted(Path(a.extracted).glob("*/labels.json")), 1):
        lab = json.load(open(lp, encoding="utf-8"))
        if lab["status"] != "review" or (lp.parent / "labels_reviewed.json").exists():
            continue
        name = f"{lab['pair_id']}{Path(lab['orig_image']).suffix}"
        shutil.copy(lab["orig_image"], out / "images" / name)
        w, h = lab["orig_size"]
        coco["images"].append({"id": i, "file_name": name, "width": w, "height": h})
        for o in lab["objects"]:
            x0, y0, x1, y1 = o["orig_xyxy"]
            coco["annotations"].append({
                "id": aid, "image_id": i, "category_id": cat.get(o.get("class") or "unknown", cat["unknown"]),
                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0,
                "attributes": {"text": " / ".join(t["raw_text"] or "" for t in o["texts"]),
                               "how": ",".join(t["how"] for t in o["texts"]), "review": bool(o["review"]),
                               "object_id": o["id"]},
            })
            aid += 1
    json.dump(coco, open(out / "annotations" / "instances_default.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"검수 대상 영상 {len(coco['images'])}장, 박스 {aid - 1}개 →", out)


if __name__ == "__main__":
    main()
