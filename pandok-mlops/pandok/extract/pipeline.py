"""라벨 역추출 전체 실행: (원본, 판독영상) 한 쌍 → 원본 좌표 라벨 + 주기 크롭 + 검수 여부.

학습이 필요 없는 영상 처리 규칙(OpenCV)만 사용하므로 GPU·모델 없이 폐쇄망에서 바로 돌아간다.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .align import align, warp_orig_to_pan
from .classify import classify
from .link import link_texts
from .mask import annotation_mask


def _to_orig(box, H):
    pts = np.float32([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return {
        "xyxy": [round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1),
                 round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1)],
        "poly": [[round(float(x), 1), round(float(y), 1)] for x, y in q],  # 회전 박스(OBB)용 네 꼭짓점
    }


def run_pair(orig_path: str, pan_path: str, out_dir: str, cfg: dict, pair_id: str | None = None,
             save_debug: bool = True) -> dict:
    orig = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
    pan = cv2.imread(str(pan_path), cv2.IMREAD_COLOR)
    if orig is None or pan is None:
        raise FileNotFoundError(f"영상을 읽을 수 없습니다: {orig_path}, {pan_path}")
    pair_id = pair_id or Path(pan_path).stem
    out = Path(out_dir) / pair_id
    (out / "text_crops").mkdir(parents=True, exist_ok=True)

    # ① 위치 찾기
    a = align(pan, orig, cfg)
    result = {
        "pair_id": pair_id, "orig_image": str(orig_path), "pandok_image": str(pan_path),
        "orig_size": [orig.shape[1], orig.shape[0]],
        "align": {"ok": a.ok, "reason": a.reason, "n_matches": a.n_matches, "n_inliers": a.n_inliers,
                  "median_resid": round(a.median_resid, 2), "H": a.H.tolist()},
        "objects": [], "unlinked_texts": [], "status": "reject",
    }
    if a.n_inliers < cfg["align"]["min_inliers"]:
        result["status"] = "reject"
        _dump(out, result)
        return result

    # ② 원본 맞추기  ③ 빼기
    warped, valid = warp_orig_to_pan(orig, pan.shape, a.H)
    mask, band_rows = annotation_mask(pan, warped, valid, cfg)
    result["info_band_rows"] = band_rows

    # ④-1 나누기
    cl = classify(mask, cfg)
    shapes = [{"type": "box", "pan": b} for b in cl["boxes"]] + \
             [{"type": "circle", "pan": b} for b in cl["circles"]]

    # ④-2 연결
    links = link_texts(shapes, cl["text_lines"], cl["lines"], cl["rest"], cfg)

    # ⑤ 되돌리기 + 주기 크롭 저장(OCR 입력)
    for i, s in enumerate(shapes):
        o = _to_orig(s["pan"], a.H)
        result["objects"].append({
            "id": i, "shape": s["type"], "pan_xyxy": s["pan"], "orig_xyxy": o["xyxy"], "orig_poly": o["poly"],
            "texts": [], "review": False, "class": None, "count": None, "attrs": {},
        })
    for j, l in enumerate(links):
        t = l["text"]
        crop = pan[max(t[1] - 4, 0):t[3] + 4, max(t[0] - 4, 0):t[2] + 4]
        crop_path = out / "text_crops" / f"text_{j:03d}.png"
        cv2.imwrite(str(crop_path), crop)
        entry = {"pan_xyxy": t, "crop": str(crop_path), "how": l["how"], "raw_text": None, "ocr_score": None}
        if l["shape"] is None:
            result["unlinked_texts"].append(entry)
        else:
            obj = result["objects"][l["shape"]]
            obj["texts"].append(entry)
            obj["review"] = obj["review"] or l["review"]

    # 분기: 정합 품질 + 연결 애매 여부
    any_review = any(o["review"] for o in result["objects"]) or bool(result["unlinked_texts"])
    result["status"] = "auto" if (a.ok and not any_review) else "review"

    if save_debug:
        _save_debug(out, pan, orig, warped, mask, cl, result)
    _dump(out, result)
    return result


def _dump(out: Path, result: dict):
    with open(out / "labels.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


def _save_debug(out: Path, pan, orig, warped, mask, cl, result):
    cv2.imwrite(str(out / "dbg_orig_warped.jpg"), warped)
    cv2.imwrite(str(out / "dbg_mask.png"), mask)
    vis = (pan * 0.35).astype(np.uint8)
    vis[mask > 0] = (230, 230, 230)
    for b in cl["boxes"]:
        cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), (90, 230, 90), 3)
    for b in cl["circles"]:
        cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), (255, 200, 80), 3)
    for b in cl["lines"]:
        cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), (240, 110, 240), 2)
    for b in cl["text_lines"]:
        cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), (60, 214, 255), 2)
    cv2.imwrite(str(out / "dbg_classes.jpg"), vis)
    rec = orig.copy()
    for o in result["objects"]:
        x0, y0, x1, y1 = [int(v) for v in o["orig_xyxy"]]
        color = (0, 140, 255) if o["review"] else (60, 230, 60)
        cv2.rectangle(rec, (x0, y0), (x1, y1), color, 5)
        cv2.putText(rec, f"#{o['id']}", (x0 + 4, max(y0 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.imwrite(str(out / "dbg_recovered.jpg"), rec)
