#remove bottom right rectangle
import cv2
import numpy as np

def remove_bottom_right_rectangle(img:np.ndarray,
                                  bottom_fraction:float=0.2,
                                  right_fraction:float=0.4,
                                  area_fraction_min:float=0.01,
                                  ) -> np.ndarray:
    H, W = img.shape
    img_area = H * W

    num, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)

    best = -1
    best_score = -1

    for i in range(1, num):  # skip background 0
        x, y, w, h, area = stats[i]
        
        if area < area_fraction_min * img_area:
            continue

        if x + w/2 < W * (1 - right_fraction):
            continue
        if y + h/2 < H * (1 - bottom_fraction):
            continue

        fill_ratio = area / (w * h)
        if fill_ratio < 0.8:
            continue
            
        score = area
        if score > best_score:
            best = i
            best_score = score

    out = img.copy()
    if best != -1:
        out[labels == best] = 0

    return out




    