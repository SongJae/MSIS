"""역추출 ① 위치 찾기: 판독영상이 원본의 어디를, 몇 배로 캡처한 것인지 계산한다.

SIFT 특징점 매칭 + RANSAC 호모그래피.
H는 '판독영상 좌표 → 원본 좌표' 변환(3x3)이다.
원본이 매우 크면(대형 위성영상) 축소본에서 먼저 위치를 잡고 그 영역에서 다시 정밀 정합한다.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AlignResult:
    H: np.ndarray            # 판독영상 → 원본
    n_matches: int
    n_inliers: int
    median_resid: float      # 정합 후 밝기 차 중앙값(0-255)
    ok: bool
    reason: str = ""


def _match(img_a, img_b, n_features, ratio, reproj):
    sift = cv2.SIFT_create(nfeatures=n_features)
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return None, 0, 0
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 4:
        return None, len(good), 0
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, reproj)
    n_in = int(inl.sum()) if inl is not None else 0
    return H, len(good), n_in


def align(pan: np.ndarray, orig: np.ndarray, cfg: dict) -> AlignResult:
    c = cfg["align"]
    scale = 1.0
    orig_for_match = orig
    offset = np.eye(3)

    # 대형 원본: 축소본에서 대략 위치를 찾고, 그 주변만 잘라 정밀 정합
    max_side = max(orig.shape[:2])
    if max_side > c["coarse_max_side"]:
        scale = c["coarse_max_side"] / max_side
        small = cv2.resize(orig, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        pan_small = cv2.resize(pan, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if max(pan.shape[:2]) * scale > 200 else pan
        Hc, _, n_in = _match(pan_small, small, c["sift_features"], c["ratio_test"], c["ransac_reproj_px"])
        if Hc is not None and n_in >= c["min_inliers"] // 2:
            s_pan = pan_small.shape[1] / pan.shape[1]
            S_pan = np.diag([s_pan, s_pan, 1.0])
            S_orig_inv = np.diag([1 / scale, 1 / scale, 1.0])
            H_full = S_orig_inv @ Hc @ S_pan
            h, w = pan.shape[:2]
            corners = cv2.perspectiveTransform(
                np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H_full).reshape(-1, 2)
            pad = 0.1 * (corners.max(0) - corners.min(0))
            x0, y0 = np.maximum(corners.min(0) - pad, 0).astype(int)
            x1, y1 = np.minimum(corners.max(0) + pad, [orig.shape[1], orig.shape[0]]).astype(int)
            orig_for_match = orig[y0:y1, x0:x1]
            offset = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)

    H, n_m, n_in = _match(pan, orig_for_match, c["sift_features"], c["ratio_test"], c["ransac_reproj_px"])
    if H is None or n_in < c["min_inliers"]:
        return AlignResult(np.eye(3), n_m, n_in, 255.0, False, "특징점 매칭 부족")
    H = offset @ H

    # 정합 품질: 원본을 판독영상 좌표로 투영해 밝기 차 중앙값 계산
    warped, valid = warp_orig_to_pan(orig, pan.shape, H)
    gd = cv2.absdiff(cv2.cvtColor(pan, cv2.COLOR_BGR2GRAY), cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    resid = float(np.median(gd[valid > 0])) if (valid > 0).any() else 255.0
    ok = resid <= c["max_median_resid"]
    return AlignResult(H, n_m, n_in, resid, ok, "" if ok else "정합 잔차 큼")


def warp_orig_to_pan(orig: np.ndarray, pan_shape, H: np.ndarray):
    """역추출 ② 원본 맞추기: 원본을 판독영상과 같은 위치·크기로 변환한다."""
    h, w = pan_shape[:2]
    Hinv = np.linalg.inv(H)
    warped = cv2.warpPerspective(orig, Hinv, (w, h), flags=cv2.INTER_AREA)
    valid = cv2.warpPerspective(np.full(orig.shape[:2], 255, np.uint8), Hinv, (w, h))
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
    return warped, valid
