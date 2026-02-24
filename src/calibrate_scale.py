#calibrate_scale.py
import cv2
import numpy as np
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\29905\Tesseract\tesseract.exe"
import re

def calibrate_scale(img: np.ndarray, 
                    rect: np.ndarray, 
                    min_area: int = 50, 
                    p_order: str = "a",
                    ) :
    num, labels, stats, _ = cv2.connectedComponentsWithStats(rect, connectivity=8)   
    if num <= 1:
        raise ValueError("No connected components found in the rectangle image.")
    
    best = -1
    best_area = -1

    for i in range(1, num):  # skip background 0
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        if area > best_area:
            best = i
            best_area = area

    x, y, w, h, area = stats[best]
    roi = img[y+10:y+h-10, x+10:x+w-10]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, roi_bin = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    roi_inv = cv2.bitwise_not(roi_bin)
    num_roi, labels_roi, stats_roi, _ = cv2.connectedComponentsWithStats(roi_inv, connectivity=8)
    bar_width = -1
    bar = -1
    
    for i in range(1, num_roi):  # skip background 0
        x, y, w, h, area = stats_roi[i]
        if w > bar_width:
            bar_width = w
            bar = i

    if bar == -1:
        raise ValueError("No bar found in the rectangle image.")
    bar_x, bar_y, bar_w, bar_h, bar_area = stats_roi[bar]
    cv2.line(roi, (bar_x, bar_y), (bar_x + bar_w, bar_y), (0, 255, 0), 2)
    cv2.imwrite(f"data/test/calibrated_scale_{p_order}.jpg", roi)


    # OCR to read the scale text    
    text = roi_inv.copy()
    text[labels_roi == bar] = 0
    text = cv2.medianBlur(text, 3)
    text = cv2.resize(text, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    config = "--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.umμnM"
    s = pytesseract.image_to_string(text, config=config)

    s = s.replace(" ", "").replace("µ", "μ").lower()

    m = re.search(r"(\d+(\.\d+)?)(μm|um|nm|mm)", s)
    if not m:
        return None

    val = float(m.group(1))
    unit = m.group(3)

    if unit in ("um", "μm"):
        return val, bar_width
    if unit == "nm":
        return val / 1000.0, bar_width
    if unit == "mm":
        return val * 1000.0, bar_width




