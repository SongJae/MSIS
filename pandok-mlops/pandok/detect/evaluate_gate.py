"""성능 게이트 — 고정 평가셋(test)에서 새 모델이 운영 모델 이상일 때만 배포 승인.

평가: COCO mAP@0.5:0.95, mAP@0.5, 우선 클래스별 재현율(pycocotools).
    python -m pandok.detect.evaluate_gate --dataset data/dataset/rfdetr --candidate runs/rfdetr/best.pth \
        --champion /opt/pandok/serving/current.pth --priority bus vehicle --out gate.json
종료 코드 0 = 통과(배포 가능), 1 = 탈락.  Airflow DAG가 이 종료 코드로 분기한다.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from ..offline import enforce_offline

enforce_offline()


def coco_eval(model, test_dir: Path, thr=0.01):
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(test_dir / "_annotations.coco.json"))
    cat_ids = sorted(gt.getCatIds())
    preds = []
    for img in gt.dataset["images"]:
        det = model.predict(Image.open(test_dir / img["file_name"]).convert("RGB"), threshold=thr)
        for b, s, c in zip(det.xyxy, det.confidence, det.class_id):
            cid = int(c) if int(c) in cat_ids else cat_ids[min(int(c), len(cat_ids) - 1)]
            preds.append({"image_id": img["id"], "category_id": cid,
                          "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(s)})
    if not preds:
        return {"map": 0.0, "map50": 0.0, "recall": {}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(preds, f)
    dt = gt.loadRes(f.name)
    E = COCOeval(gt, dt, "bbox")
    E.evaluate()
    E.accumulate()
    E.summarize()
    rec = {}
    for k, cid in enumerate(E.params.catIds):
        r = E.eval["recall"][0, k, 0, -1]  # IoU=0.5, area=all, maxDets=100
        rec[gt.cats[cid]["name"]] = float(r) if r >= 0 else 0.0
    return {"map": float(E.stats[0]), "map50": float(E.stats[1]), "recall": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--champion", default=None)
    ap.add_argument("--size", choices=["medium", "large"], default="medium")
    ap.add_argument("--priority", nargs="*", default=[])
    ap.add_argument("--min-map50", type=float, default=0.0)
    ap.add_argument("--out", default="gate.json")
    a = ap.parse_args()
    from rfdetr import RFDETRLarge, RFDETRMedium

    M = {"medium": RFDETRMedium, "large": RFDETRLarge}[a.size]
    test = Path(a.dataset) / "test"
    cand = coco_eval(M(pretrain_weights=a.candidate), test)
    champ = coco_eval(M(pretrain_weights=a.champion), test) if a.champion and Path(a.champion).exists() else None
    ok = cand["map50"] >= a.min_map50
    if champ:
        ok = ok and cand["map50"] >= champ["map50"]
        for c in a.priority:
            ok = ok and cand["recall"].get(c, 0) >= champ["recall"].get(c, 0)
    report = {"pass": ok, "candidate": cand, "champion": champ, "priority": a.priority}
    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
