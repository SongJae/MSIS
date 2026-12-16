"""사전 탐지 — 대형 원본을 겹침 타일로 나눠 RF-DETR 추론 후 원본 좌표로 합치고 NMS.

출력(판독 도구에 표출할 후보 목록, 신뢰도 내림차순):
    [{"bbox": [x0, y0, x1, y1], "class": "bus", "conf": 0.91}, ...]

    python -m pandok.detect.predict_tiled --weights runs/rfdetr/checkpoint_best_total.pth \
        --image /data/new/scene.tif --out candidates.json
"""
import argparse
import json

import cv2
import numpy as np

from ..config import load_config, load_taxonomy
from ..dataset.build import _tiles
from ..offline import enforce_offline

enforce_offline()


def predict_large(model, img_bgr, names, tile=1024, overlap=200, thr=0.4, nms_iou=0.5):
    from PIL import Image

    h, w = img_bgr.shape[:2]
    boxes, scores, cls = [], [], []
    for x0, y0, x1, y1 in _tiles(w, h, tile, overlap):
        crop = Image.fromarray(cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        det = model.predict(crop, threshold=thr)  # supervision.Detections
        for b, s, c in zip(det.xyxy, det.confidence, det.class_id):
            boxes.append([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0])
            scores.append(float(s))
            cls.append(int(c))
    out = []
    for c in sorted(set(cls)):  # 클래스별 NMS (타일 겹침 중복 제거)
        idx = [i for i, k in enumerate(cls) if k == c]
        rects = [[boxes[i][0], boxes[i][1], boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]] for i in idx]
        keep = cv2.dnn.NMSBoxes(rects, [scores[i] for i in idx], thr, nms_iou)
        for k in np.array(keep).flatten():
            i = idx[int(k)]
            out.append({"bbox": [round(float(v), 1) for v in boxes[i]],
                        "class": names.get(cls[i], str(cls[i])), "conf": round(scores[i], 3)})
    return sorted(out, key=lambda d: -d["conf"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--size", choices=["medium", "large"], default="medium")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.4)
    a = ap.parse_args()
    cfg = load_config()
    from rfdetr import RFDETRLarge, RFDETRMedium

    model = {"medium": RFDETRMedium, "large": RFDETRLarge}[a.size](pretrain_weights=a.weights)
    tax = load_taxonomy(cfg["normalize"]["taxonomy"])
    # RF-DETR가 학습 데이터의 클래스 이름을 들고 있으면 그것을, 아니면 분류표 id 순서를 사용
    names = dict(enumerate(getattr(model, "class_names", None) or [])) or {x["id"]: x["name"] for x in tax["classes"]}
    img = cv2.imread(a.image)
    c = cfg["dataset"]
    res = predict_large(model, img, names, c["tile_size"], c["tile_overlap"], a.thr)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"후보 {len(res)}개 →", a.out)


if __name__ == "__main__":
    main()
