#measure
import numpy as np
import cv2
import math

def measure_spot_features(filled_u8: np.ndarray,
                          dist: np.ndarray,
                          centers_xy: np.ndarray,
                          pad: int = 4,
                          min_area: int = 30):
    """
    For each center, extract the connected component containing it within a local ROI,
    then compute size + circularity.
    Returns: list of dicts with keys: x,y,r_dt,area,r_eq,circ,bbox(x0,y0,w,h)
    """
    H, W = filled_u8.shape
    out = []

    for (cx, cy) in centers_xy:
        x = int(round(cx)); y = int(round(cy))
        if x < 0 or x >= W or y < 0 or y >= H:
            continue

        r_dt = float(dist[y, x])
        if r_dt <= 0:
            continue

        R = int(math.ceil(r_dt)) + pad
        x0, x1 = x - R, x + R + 1
        y0, y1 = y - R, y + R + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue

        roi = (filled_u8[y0:y1, x0:x1] > 0).astype(np.uint8)

        # CC inside ROI
        num, labmap, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        ly, lx = y - y0, x - x0
        lab = int(labmap[ly, lx])
        if lab == 0:
            continue

        area = int(stats[lab, 4])
        if area < min_area:
            continue

        # Build the component mask (only this label)
        comp = (labmap == lab).astype(np.uint8) * 255

        # Contour for perimeter/circularity
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)

        A = float(cv2.contourArea(cnt))
        P = float(cv2.arcLength(cnt, True))
        if A <= 1e-6 or P <= 1e-6:
            continue

        circ = (4.0 * math.pi * A) / (P * P)
        r_eq = math.sqrt(A / math.pi)

        bx = int(stats[lab, cv2.CC_STAT_LEFT])
        by = int(stats[lab, cv2.CC_STAT_TOP])
        bw = int(stats[lab, cv2.CC_STAT_WIDTH])
        bh = int(stats[lab, cv2.CC_STAT_HEIGHT])

        out.append({
            "x": float(cx), "y": float(cy),
            "r_dt": r_dt,
            "area": A,
            "r_eq": r_eq,
            "circ": circ,
            "bbox": (x0 + bx, y0 + by, bw, bh),
        })

    return out
