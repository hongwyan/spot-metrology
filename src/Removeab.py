#Remove abnormal 
import numpy as np
import cv2

def disk_template(r: int) -> np.ndarray:
    k = 2 * r + 1
    t = np.zeros((k, k), np.uint8)
    cv2.circle(t, (r, r), r, 255, -1)
    return t

def remove_abnormal(
    filled_u8: np.ndarray,          # {0,255}
    dist: np.ndarray,               # float32 DT map
    centers_xy: np.ndarray,         # (N,2) float32 (x,y)
    pad: int = 3,
    r_min: int = 2,
    r_max: int = 200,
    score_thr: float = 0.55,
    r_search: int = 1,              # test radii in [r0-r_search, r0+r_search]
):
    H, W = filled_u8.shape
    keep = []

    for (cx, cy) in centers_xy:
        x = int(round(cx)); y = int(round(cy))
        if x < 0 or x >= W or y < 0 or y >= H:
            continue

        r0 = int(round(dist[y, x]))
        if r0 < r_min or r0 > r_max:
            continue

        best = -1.0

        for r in range(max(r_min, r0 - r_search), min(r_max, r0 + r_search) + 1):
            R = r + pad
            x0, x1 = x - R, x + R + 1
            y0, y1 = y - R, y + R + 1
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue

            roi = filled_u8[y0:y1, x0:x1]

            templ = disk_template(r)
            # place template centered in same ROI size using matchTemplate:
            # we match templ against roi; the best match should be at center if it's a disk.
            res = cv2.matchTemplate(roi, templ, cv2.TM_CCOEFF_NORMED)
            # res shape = (roiH-templH+1, roiW-templW+1); center position = (pad,pad)
            score = float(res[pad, pad]) if (0 <= pad < res.shape[0] and 0 <= pad < res.shape[1]) else float(res.max())

            if score > best:
                best = score

        if best >= score_thr:
            keep.append((cx, cy))

    return np.asarray(keep, np.float32)


    




