"""Triton 추론 서버 호출 예시 — 판독 도구(또는 KSIS-MIFS 연동장비)가 새 영상 타일을 보내 후보를 받는다.

서버 기동(폐쇄망, 반입한 이미지 사용):
    docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
        -v $PWD/mlops/triton/model_repository:/models <반입한 tritonserver 이미지> \
        tritonserver --model-repository=/models

    python mlops/triton/client_example.py --image tile.png --url localhost:8000
"""
import argparse

import cv2
import numpy as np


def preprocess(img_bgr, size):
    img = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (size, size)).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    return ((img - mean) / std).transpose(2, 0, 1)[None]


def main():
    import tritonclient.http as http

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--url", default="localhost:8000")
    ap.add_argument("--size", type=int, default=576)
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--in-name", default="input")
    ap.add_argument("--box-name", default="dets")
    ap.add_argument("--cls-name", default="labels")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    h, w = img.shape[:2]
    cli = http.InferenceServerClient(a.url)
    inp = http.InferInput(a.in_name, [1, 3, a.size, a.size], "FP32")
    inp.set_data_from_numpy(preprocess(img, a.size))
    res = cli.infer("rfdetr", [inp], outputs=[http.InferRequestedOutput(a.box_name), http.InferRequestedOutput(a.cls_name)])
    boxes = res.as_numpy(a.box_name)[0]
    logits = res.as_numpy(a.cls_name)[0]
    prob = 1 / (1 + np.exp(-logits))
    cls = prob.argmax(-1)
    conf = prob.max(-1)
    for (cx, cy, bw, bh), c, s in zip(boxes, cls, conf):
        if s < a.thr:
            continue
        x0, y0 = (cx - bw / 2) * w, (cy - bh / 2) * h
        print({"bbox": [round(float(x0), 1), round(float(y0), 1), round(float(x0 + bw * w), 1), round(float(y0 + bh * h), 1)],
               "class_id": int(c), "conf": round(float(s), 3)})


if __name__ == "__main__":
    main()
