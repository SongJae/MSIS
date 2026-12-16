"""역추출 ④-1 나누기: 표기 마스크를 모양으로 박스 / 원 / 지시선 / 글자로 분류한다."""
import cv2
import numpy as np


def classify(mask: np.ndarray, cfg: dict) -> dict:
    c = cfg["classify"]
    k = c["line_kernel"]

    # (a) 가로·세로로 k px 이상 이어지는 직선만 → 사각형 박스
    hor = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    ver = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    hv = cv2.dilate(cv2.bitwise_or(hor, ver), np.ones((5, 5), np.uint8))
    hv = cv2.morphologyEx(hv, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    boxes = []
    cnts, _ = cv2.findContours(hv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > c["min_box_w"] and h > c["min_box_h"]:
            # 폭의 절반 이상 이어지는 가로선 = 위/아래 변 (붙어 있는 지시선 제외)
            rows = np.where((hor[y:y + h, x:x + w] > 0).sum(axis=1) > 0.5 * w)[0]
            cols = np.where((ver[y:y + h, x:x + w] > 0).sum(axis=0) > 0.3 * h)[0]
            if len(rows) and len(cols):
                boxes.append([x + int(cols.min()), y + int(rows.min()), x + int(cols.max()), y + int(rows.max())])

    # (b) 나머지 성분
    rest = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(hv, np.ones((3, 3), np.uint8))))
    rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # 원: 허프 원 검출 후 둘레 지지율 확인
    circles = []
    hc = cv2.HoughCircles(cv2.GaussianBlur(rest, (5, 5), 0), cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
                          param1=80, param2=22, minRadius=c["circle_min_r"], maxRadius=c["circle_max_r"])
    if hc is not None:
        for cx, cy, r in hc[0]:
            cx, cy, r = int(cx), int(cy), int(r)
            ring = np.zeros_like(rest)
            cv2.circle(ring, (cx, cy), r, 255, 5)
            support = (cv2.bitwise_and(ring, rest) > 0).sum() / max((ring > 0).sum(), 1)
            if support > c["circle_support"]:
                circles.append([cx - r, cy - r, cx + r, cy + r])
                cv2.circle(rest, (cx, cy), r, 0, 7)

    # 지시선(가늘고 긴 성분) / 글자(나머지 작은 덩어리)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(rest, 8)
    texts, lines = [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 10:
            continue
        fill = area / float(w * h)
        if max(w, h) > c["leader_min_len"] and fill < c["leader_max_fill"]:
            lines.append([int(x), int(y), int(x + w), int(y + h)])
        else:
            texts.append([int(x), int(y), int(x + w), int(y + h)])

    # 글자 덩어리를 줄 단위로 병합
    tm = np.zeros_like(mask)
    for x0, y0, x1, y1 in texts:
        tm[y0:y1, x0:x1] = 255
    tm = cv2.dilate(tm, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5)))
    _, _, ts, _ = cv2.connectedComponentsWithStats(tm, 8)
    text_lines = [[int(a[0]), int(a[1]), int(a[0] + a[2]), int(a[1] + a[3])]
                  for a in ts[1:] if a[2] > 40 and a[3] > 12]

    return {"boxes": boxes, "circles": circles, "lines": lines, "text_lines": text_lines, "rest": rest}
