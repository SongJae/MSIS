"""역추출 결과의 주기 크롭을 OCR → 정규화해 각 객체에 class/count 를 채운다.

    # GPU 서버(OCR + vLLM) 사용
    python scripts/run_ocr_normalize.py --extracted data/extracted
    # GPU 없이: OCR 결과(raw_text)가 이미 있을 때 규칙 기반 정규화만
    python scripts/run_ocr_normalize.py --extracted data/extracted --skip-ocr --normalizer rule

OCR 점수가 낮거나(class=unknown 포함) 정규화가 불확실하면 객체를 검수(review)로 돌린다.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pandok.config import load_config, load_taxonomy  # noqa: E402


def context_crop(img, xyxy, pad=0.5):
    x0, y0, x1, y1 = xyxy
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    return img[int(max(y0 - ph, 0)):int(min(y1 + ph, img.shape[0])), int(max(x0 - pw, 0)):int(min(x1 + pw, img.shape[1]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--normalizer", choices=["qwen", "rule"], default="qwen")
    ap.add_argument("--ocr-device", default="gpu:0")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tax = load_taxonomy(cfg["normalize"]["taxonomy"])
    ocr = None
    if not args.skip_ocr:
        from pandok.ocr.paddle_ocr import KoreanOCR
        ocr = KoreanOCR(cfg, args.ocr_device)
    if args.normalizer == "qwen":
        from pandok.normalize.qwen_vl import QwenNormalizer
        norm = QwenNormalizer(cfg, tax)
    else:
        from pandok.normalize.qwen_vl import RuleNormalizer
        norm = RuleNormalizer(tax)

    for pdir in sorted(p for p in Path(args.extracted).iterdir() if (p / "labels.json").exists()):
        # 검수본(CVAT)이 있으면 그것을, 없으면 자동 추출본을 정규화
        lp = pdir / "labels_reviewed.json" if (pdir / "labels_reviewed.json").exists() else pdir / "labels.json"
        lab = json.load(open(lp, encoding="utf-8"))
        if lab["status"] == "reject":
            continue
        orig = cv2.imread(lab["orig_image"])
        for o in lab["objects"]:
            if ocr is not None and o["texts"]:
                res = ocr.read([t["crop"] for t in o["texts"]])
                for t, r in zip(o["texts"], res):
                    t["raw_text"], t["ocr_score"] = r["text"], r["score"]
            text = " ".join(t["raw_text"] or "" for t in o["texts"]).strip()
            if not text:
                o["review"] = True
                continue
            n = norm.normalize(text, context_crop(orig, o["orig_xyxy"]) if orig is not None else None)
            o.update({"class": n["class"], "count": n["count"], "no": n["no"], "attrs": n.get("attrs", {}),
                      "norm_confidence": n.get("confidence")})
            low_ocr = any((t["ocr_score"] is not None and t["ocr_score"] < cfg["ocr"]["min_score"]) for t in o["texts"])
            if (n["class"] == "unknown" or low_ocr) and lab["status"] != "reviewed":
                o["review"] = True
        if lab["status"] == "auto" and any(o["review"] for o in lab["objects"]):
            lab["status"] = "review"
        lp.write_text(json.dumps(lab, ensure_ascii=False, indent=1), encoding="utf-8")
        print(lp.parent.name, lab["status"], [(o["id"], o["class"], o["count"]) for o in lab["objects"]])


if __name__ == "__main__":
    main()
