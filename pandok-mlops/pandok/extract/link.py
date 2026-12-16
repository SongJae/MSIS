"""역추출 ④-2 연결: 글자(주기)마다 어느 도형의 설명인지 짝을 짓는다.

규칙 1  지시선이 글자에 닿아 있으면 반대쪽 끝에서 같은 방향으로 연장해 처음 닿는 도형
규칙 2  지시선이 없으면 글자 테두리에서 가장 가까운 도형
애매    1·2순위 거리 비가 ambiguous_ratio 미만이면 검수(review=True)
"""
import cv2
import numpy as np


def pt_shape_dist(p, shape):
    b = shape["pan"]
    if shape["type"] == "circle":
        cx, cy, rad = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2
        return abs(((p[0] - cx) ** 2 + (p[1] - cy) ** 2) ** .5 - rad)
    if b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]:
        return min(p[0] - b[0], b[2] - p[0], p[1] - b[1], b[3] - p[1])
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return (dx * dx + dy * dy) ** .5


def text_shape_dist(t, shape):
    xs = np.linspace(t[0], t[2], 12)
    ys = np.linspace(t[1], t[3], 5)
    pts = [(x, t[1]) for x in xs] + [(x, t[3]) for x in xs] + [(t[0], y) for y in ys] + [(t[2], y) for y in ys]
    return min(pt_shape_dist(p, shape) for p in pts)


def bbox_gap(a, b):
    dx = max(b[0] - a[2], 0, a[0] - b[2])
    dy = max(b[1] - a[3], 0, a[1] - b[3])
    return (dx * dx + dy * dy) ** .5


def _follow_leader(t, L, rest, shapes, c):
    comp = np.zeros_like(rest)
    comp[L[1]:L[3] + 1, L[0]:L[2] + 1] = rest[L[1]:L[3] + 1, L[0]:L[2] + 1]
    yy, xx = np.nonzero(comp)
    if len(xx) < 5:
        return None
    P = np.stack([xx, yy], 1).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(P, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    proj = (P[:, 0] - x0) * vx + (P[:, 1] - y0) * vy
    e1 = (x0 + vx * proj.min(), y0 + vy * proj.min())
    e2 = (x0 + vx * proj.max(), y0 + vy * proj.max())
    tc = ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2)
    d1 = (e1[0] - tc[0]) ** 2 + (e1[1] - tc[1]) ** 2
    d2 = (e2[0] - tc[0]) ** 2 + (e2[1] - tc[1]) ** 2
    far, sgn = (e2, 1) if d2 > d1 else (e1, -1)
    for step in range(0, c["leader_ray_px"], 2):
        p = (far[0] + sgn * vx * step, far[1] + sgn * vy * step)
        for i, s in enumerate(shapes):
            if pt_shape_dist(p, s) < 8:
                return i
    return None


def link_texts(shapes: list, text_lines: list, lines: list, rest: np.ndarray, cfg: dict) -> list:
    c = cfg["link"]
    links = []
    if not shapes:
        return [{"text": t, "shape": None, "how": "none", "review": True} for t in text_lines]
    for t in text_lines:
        target, how, review = None, "nearest", False
        for L in lines:
            if bbox_gap(t, L) < c["leader_touch_px"]:
                target = _follow_leader(t, L, rest, shapes, c)
                if target is not None:
                    how = "leader"
                    break
        if target is None:
            ds = sorted((text_shape_dist(t, s), i) for i, s in enumerate(shapes))
            target = ds[0][1]
            if len(ds) > 1 and ds[0][0] > c["ambiguous_min_px"] and ds[1][0] < c["ambiguous_ratio"] * ds[0][0]:
                review = True
        links.append({"text": t, "shape": target, "how": how, "review": review})
    return links
