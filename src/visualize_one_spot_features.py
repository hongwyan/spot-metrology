# visualize_one_spot_features.py
import numpy as np
import cv2
import math

def visualize_one_spot_features(
    filled_u8: np.ndarray,          # {0,255}
    dist: np.ndarray,               # float32 DT map
    centers_xy: np.ndarray,         # (N,2) (x,y)
    out_path: str,
    spot_index: int = 5,
    pad: int = 4,
    min_area: int = 30
) -> bool:
    """
    Pick one center (spot_index), find the connected component containing it within a local ROI,
    draw its contour + center + text info onto a BGR visualization, and save.
    Returns True if succeeded, False if the chosen spot could not be measured.
    """
    H, W = filled_u8.shape
    if centers_xy is None or len(centers_xy) == 0:
        return False
    if spot_index < 0 or spot_index >= len(centers_xy):
        return False

    cx, cy = centers_xy[spot_index]
    x = int(round(cx)); y = int(round(cy))
    if x < 0 or x >= W or y < 0 or y >= H:
        return False

    r_dt = float(dist[y, x])
    if r_dt <= 0:
        return False

    R = int(math.ceil(r_dt)) + pad
    x0, x1 = x - R, x + R + 1
    y0, y1 = y - R, y + R + 1
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return False

    roi = (filled_u8[y0:y1, x0:x1] > 0).astype(np.uint8)
    num, labmap, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)

    ly, lx = y - y0, x - x0
    lab = int(labmap[ly, lx])
    if lab == 0:
        return False

    area_px = int(stats[lab, cv2.CC_STAT_AREA])
    if area_px < min_area:
        return False

    comp = (labmap == lab).astype(np.uint8) * 255
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    cnt = max(contours, key=cv2.contourArea)

    A = float(cv2.contourArea(cnt))
    P = float(cv2.arcLength(cnt, True))
    if A <= 1e-6 or P <= 1e-6:
        return False

    circ = (4.0 * math.pi * A) / (P * P)
    r_eq = math.sqrt(A / math.pi)

    # Visualization base
    vis = cv2.cvtColor(filled_u8, cv2.COLOR_GRAY2BGR)

    # Draw contour (shift ROI contour to full-image coords)
    cnt_full = cnt.copy()
    cnt_full[:, 0, 0] += x0
    cnt_full[:, 0, 1] += y0
    cv2.drawContours(vis, [cnt_full], -1, (0, 0, 255), 1)

    # Draw center
    cv2.circle(vis, (x, y), 2, (0, 0, 255), -1)

    # Text info near center (clamped)
    lines = [
        f"idx={spot_index}",
        f"(x,y)=({x},{y})",
        f"r_dt={r_dt:.2f}",
        f"area={A:.0f}",
        f"r_eq={r_eq:.2f}",
        f"circ={circ:.3f}",
    ]
    tx = min(max(x + 20, 0), W - 300)
    ty = min(max(y - 20, 20), H - 10)

    for i, s in enumerate(lines):
        cv2.putText(vis, s, (tx, ty + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, vis)
    return True
