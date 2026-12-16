"""역추출 ③ 빼기: 판독영상 − (맞춘) 원본 = 판독관이 그린 표기만 남은 마스크."""
import cv2
import numpy as np


def annotation_mask(pan: np.ndarray, orig_warped: np.ndarray, valid: np.ndarray, cfg: dict):
    c = cfg["mask"]
    pb = cv2.GaussianBlur(pan, (3, 3), 0)
    ob = cv2.GaussianBlur(orig_warped, (3, 3), 0)
    lab_p = cv2.cvtColor(pb, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_o = cv2.cvtColor(ob, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.sqrt(((lab_p - lab_o) ** 2).sum(axis=2))
    mask = ((diff > c["lab_delta"]) & (valid > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # 위·아래 정보 띠(판독 정보 헤더 등): 행 밀도가 높은 연속 구간은 표기에서 제외
    h = mask.shape[0]
    rowd = (mask > 0).mean(axis=1)
    band = np.zeros(h, bool)
    for rng in (range(h), range(h - 1, -1, -1)):
        for r in rng:
            if rowd[r] > c["info_band_row_density"]:
                band[r] = True
            else:
                break
    mask[band] = 0
    return mask, int(band.sum())
