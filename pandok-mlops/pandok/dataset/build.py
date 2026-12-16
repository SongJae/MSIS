"""복원 라벨 → 학습 데이터셋 (RF-DETR용 COCO + MMRotate용 DOTA) 생성.

- 대상: status 가 auto 인 쌍 + 검수 완료본(labels_reviewed.json)이 있는 쌍. review 상태로 남은 객체는 제외.
- 대형 원본은 겹침 타일로 자르고, 타일에 min_visible_ratio 이상 보이는 객체만 라벨로 남긴다.
- 분할은 지역(region) 또는 날짜(date) 단위 — 같은 지역/시기가 학습과 평가에 섞이지 않게.

출력
  <out>/rfdetr/{train,valid,test}/_annotations.coco.json + 타일 이미지   ← RF-DETR dataset_dir
  <out>/dota/{train,val,test}/images/*.png, annfiles/*.txt               ← MMRotate DOTADataset
  <out>/manifest.json (어떤 쌍·어떤 타일이 어디로 갔는지, 데이터 버전 기록용)

    python -m pandok.dataset.build --extracted data/extracted --pairs data/pairs.csv --out data/dataset
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2

from ..config import load_config, load_taxonomy


def _tiles(w, h, size, overlap):
    step = size - overlap
    xs = list(range(0, max(w - size, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - size, 0) + 1, step)) or [0]
    if xs[-1] + size < w:
        xs.append(w - size)
    if ys[-1] + size < h:
        ys.append(h - size)
    for y in ys:
        for x in xs:
            yield max(x, 0), max(y, 0), min(x + size, w), min(y + size, h)


def _clip(box, tile):
    x0, y0, x1, y1 = box
    tx0, ty0, tx1, ty1 = tile
    cx0, cy0, cx1, cy1 = max(x0, tx0), max(y0, ty0), min(x1, tx1), min(y1, ty1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None, 0.0
    vis = (cx1 - cx0) * (cy1 - cy0) / max((x1 - x0) * (y1 - y0), 1e-6)
    return [cx0 - tx0, cy0 - ty0, cx1 - tx0, cy1 - ty0], vis


def _split_of(key: str, split: dict) -> str:
    # 지역/날짜 문자열 해시로 고정 분할(재실행해도 같은 결과)
    r = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 / 1000
    if r < split["train"]:
        return "train"
    return "valid" if r < split["train"] + split["valid"] else "test"


def load_labels(pair_dir: Path):
    rev = pair_dir / "labels_reviewed.json"   # CVAT 검수 결과(mlops/cvat/from_cvat.py 가 생성)
    if rev.exists():
        return json.load(open(rev, encoding="utf-8")), True
    lab = json.load(open(pair_dir / "labels.json", encoding="utf-8"))
    return lab, False


def build(extracted: str, pairs_csv: str, out: str, cfg: dict):
    c = cfg["dataset"]
    tax = load_taxonomy(cfg["normalize"]["taxonomy"])
    cls_id = {x["name"]: x["id"] for x in tax["classes"]}
    meta = {r["pair_id"]: r for r in csv.DictReader(open(pairs_csv, encoding="utf-8-sig"))}
    out = Path(out)
    coco = {s: {"images": [], "annotations": [], "categories": [{"id": v, "name": k} for k, v in cls_id.items()]}
            for s in ("train", "valid", "test")}
    manifest, ann_id, img_id = [], 1, 1

    for pdir in sorted(Path(extracted).iterdir()):
        if not (pdir / "labels.json").exists():
            continue
        lab, reviewed = load_labels(pdir)
        if lab["status"] == "reject" or (lab["status"] == "review" and not reviewed):
            continue
        objs = [o for o in lab["objects"] if (reviewed or not o["review"]) and o.get("class") in cls_id]
        if not objs:
            continue
        m = meta.get(lab["pair_id"], {})
        split = _split_of(str(m.get(c["split_key"], lab["pair_id"])), c["split"])
        img = cv2.imread(lab["orig_image"])
        h, w = img.shape[:2]
        for t in _tiles(w, h, c["tile_size"], c["tile_overlap"]):
            labs = []
            for o in objs:
                b, vis = _clip(o["orig_xyxy"], t)
                if b is not None and vis >= c["min_visible_ratio"]:
                    labs.append((o, b))
            if not labs:
                continue
            name = f"{lab['pair_id']}_{t[0]}_{t[1]}.png"
            tile = img[t[1]:t[3], t[0]:t[2]]
            # RF-DETR(COCO)
            d = out / "rfdetr" / split
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / name), tile)
            coco[split]["images"].append({"id": img_id, "file_name": name, "width": tile.shape[1], "height": tile.shape[0]})
            # DOTA(MMRotate): 네 꼭짓점 + 클래스 + difficult
            dsplit = {"valid": "val"}.get(split, split)
            di, da = out / "dota" / dsplit / "images", out / "dota" / dsplit / "annfiles"
            di.mkdir(parents=True, exist_ok=True)
            da.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(di / name), tile)
            lines = []
            for o, b in labs:
                bw, bh = b[2] - b[0], b[3] - b[1]
                coco[split]["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": cls_id[o["class"]],
                                                   "bbox": [round(b[0], 1), round(b[1], 1), round(bw, 1), round(bh, 1)],
                                                   "area": round(bw * bh, 1), "iscrowd": 0})
                ann_id += 1
                x0, y0, x1, y1 = b
                lines.append(f"{x0:.1f} {y0:.1f} {x1:.1f} {y0:.1f} {x1:.1f} {y1:.1f} {x0:.1f} {y1:.1f} {o['class']} 0")
            (da / name.replace(".png", ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
            manifest.append({"pair_id": lab["pair_id"], "tile": name, "split": split, "n": len(labs), "reviewed": reviewed})
            img_id += 1

    for s, d in coco.items():
        p = out / "rfdetr" / s
        p.mkdir(parents=True, exist_ok=True)
        json.dump(d, open(p / "_annotations.coco.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    stats = {s: len(coco[s]["images"]) for s in coco}
    print("타일 수:", stats, "객체 수:", ann_id - 1)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    build(a.extracted, a.pairs, a.out, load_config(a.config))
