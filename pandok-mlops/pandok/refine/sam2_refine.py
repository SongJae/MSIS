"""박스 보정 — SAM 2 (Apache 2.0). ※ SAM 3는 라이선스상 군사 용도 금지라 사용하지 않음.

두 가지 용도
  refine : 판독관이 넉넉히 그린 박스 → 객체 모양 마스크 → 딱 맞는 박스
  split  : "버스 5대"처럼 묶어 그린 박스 → 박스 안 자동 분할 → 개별 객체 박스 후보 (검수 필수)

폐쇄망: 가중치는 configs/pipeline.yaml 의 models.sam2.checkpoint 에서만 읽는다(from_pretrained 사용 안 함).
대형 원본은 박스 주변만 잘라서 넣는다(GPU 메모리 절약).
"""
from pathlib import Path

import numpy as np

from ..offline import enforce_offline, model_path

enforce_offline()


class Sam2Refiner:
    def __init__(self, cfg: dict, device: str = "cuda"):
        import torch  # noqa: F401
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        ckpt = model_path(cfg, cfg["models"]["sam2"]["checkpoint"])
        self.model = build_sam2(cfg["models"]["sam2"]["config"], str(ckpt), device=device)
        self.predictor = SAM2ImagePredictor(self.model)
        self._amg = None

    @staticmethod
    def _crop(img, xyxy, pad_ratio=0.25):
        x0, y0, x1, y1 = xyxy
        pw, ph = (x1 - x0) * pad_ratio, (y1 - y0) * pad_ratio
        cx0, cy0 = int(max(x0 - pw, 0)), int(max(y0 - ph, 0))
        cx1, cy1 = int(min(x1 + pw, img.shape[1])), int(min(y1 + ph, img.shape[0]))
        return img[cy0:cy1, cx0:cx1], (cx0, cy0)

    def refine(self, img_rgb: np.ndarray, xyxy: list, min_keep: float = 0.3) -> dict:
        """박스를 객체에 맞게 줄인다. 마스크가 너무 작으면(박스의 min_keep 미만) 원래 박스 유지."""
        crop, (ox, oy) = self._crop(img_rgb, xyxy)
        self.predictor.set_image(crop)
        box = np.array([xyxy[0] - ox, xyxy[1] - oy, xyxy[2] - ox, xyxy[3] - oy], dtype=np.float32)
        masks, scores, _ = self.predictor.predict(box=box, multimask_output=False)
        m = masks[0] > 0
        if m.sum() == 0:
            return {"xyxy": list(xyxy), "score": 0.0, "changed": False}
        ys, xs = np.nonzero(m)
        new = [float(xs.min() + ox), float(ys.min() + oy), float(xs.max() + ox), float(ys.max() + oy)]
        area_old = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
        area_new = (new[2] - new[0]) * (new[3] - new[1])
        if area_new < min_keep * area_old:
            return {"xyxy": list(xyxy), "score": float(scores[0]), "changed": False}
        return {"xyxy": new, "score": float(scores[0]), "changed": True}

    def split_group(self, img_rgb: np.ndarray, xyxy: list, expected_count: int | None = None) -> list:
        """묶음 박스 안을 자동 분할해 개별 객체 후보를 낸다. 결과는 항상 검수 대상."""
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        if self._amg is None:
            self._amg = SAM2AutomaticMaskGenerator(self.model, points_per_side=32, pred_iou_thresh=0.8)
        x0, y0, x1, y1 = [int(v) for v in xyxy]
        crop = img_rgb[y0:y1, x0:x1]
        anns = self._amg.generate(crop)
        box_area = crop.shape[0] * crop.shape[1]
        cands = [a for a in anns if 0.005 * box_area < a["area"] < 0.5 * box_area]
        cands.sort(key=lambda a: a["predicted_iou"], reverse=True)
        if expected_count:
            cands = cands[: expected_count * 2]  # 수량 주기의 2배까지만 후보로
        out = []
        for a in cands:
            bx, by, bw, bh = a["bbox"]  # XYWH
            out.append({"xyxy": [x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh],
                        "score": float(a["predicted_iou"]), "review": True})
        return out


if __name__ == "__main__":
    import argparse
    import json

    import cv2

    from ..config import load_config

    ap = argparse.ArgumentParser(description="labels.json 의 박스를 SAM 2로 보정")
    ap.add_argument("labels", help="data/extracted/<pair_id>/labels.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = load_config()
    lab = json.load(open(args.labels, encoding="utf-8"))
    img = cv2.cvtColor(cv2.imread(lab["orig_image"]), cv2.COLOR_BGR2RGB)
    r = Sam2Refiner(cfg, args.device)
    for o in lab["objects"]:
        if o["shape"] != "box":
            continue
        res = r.refine(img, o["orig_xyxy"])
        o["orig_xyxy_raw"] = o["orig_xyxy"]
        o["orig_xyxy"] = res["xyxy"]
        o["sam2_score"] = res["score"]
    Path(args.labels).write_text(json.dumps(lab, ensure_ascii=False, indent=1), encoding="utf-8")
    print("보정 완료:", args.labels)
