"""시연 영상 쌍으로 역추출 결과를 정답(gt.json)과 비교한다. GPU·모델 불필요.

    python -m pytest tests/ -q      또는      python tests/test_extract_demo.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pandok.config import load_config  # noqa: E402
from pandok.extract import run_pair  # noqa: E402


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def test_demo_pair():
    cfg = load_config()
    gt = json.load(open(ROOT / "demo" / "gt.json", encoding="utf-8"))["gt"]
    with tempfile.TemporaryDirectory() as tmp:
        res = run_pair(ROOT / "demo/orig.png", ROOT / "demo/pandok.jpg", tmp, cfg, "demo")
    assert res["align"]["n_inliers"] > 500
    boxes = [g for g in gt if g["mode"] != "circle"]
    ious = [max(iou(o["orig_xyxy"], g["box"]) for o in res["objects"]) for g in boxes]
    print("box IoU:", [round(v, 3) for v in ious])
    assert min(ious) > 0.9
    n_texts = sum(len(o["texts"]) for o in res["objects"])
    assert n_texts == 6
    assert res["status"] == "review"  # ② 주기가 애매 판정 → 검수


if __name__ == "__main__":
    test_demo_pair()
    print("OK")
