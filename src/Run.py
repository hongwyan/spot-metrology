import cv2
import numpy as np
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\29905\Tesseract\tesseract.exe"
import re
from scipy.ndimage import binary_fill_holes
from Removerect import remove_bottom_right_rectangle
from Removeab import remove_abnormal
from measure import measure_spot_features
from visualize_one_spot_features import visualize_one_spot_features
from calibrate_scale import calibrate_scale
from halo_removal import spot_contour_from_polar_grad

outputPath = str
outputPath = "data/test"
p_orders = ["a", "b", "c", "d", "e", "f"]

for p_order in p_orders:
    # load image 
    img = cv2.imread(f"data/raw/{p_order}.jpg")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (11, 11), 0)
    cv2.imwrite(outputPath + f"/gray_blur_{p_order}.jpg", gray_blur)

    # Scharr 
    sx = cv2.Scharr(gray_blur, ddepth=cv2.CV_32F, dx=1, dy=0)
    sy = cv2.Scharr(gray_blur, ddepth=cv2.CV_32F, dx=0, dy=1)
    sch_mag = cv2.magnitude(sx, sy)
    sch_mag_u8 = cv2.normalize(sch_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # binarize
    _, sch_binary = cv2.threshold(sch_mag_u8, 20, 255, cv2.THRESH_BINARY)

    # fill holes
    sch_filled = binary_fill_holes(sch_binary // 255).astype(np.uint8) * 255

    # scale detection and calibration
    # remove bottom right rectangle
    sch_no_rect = remove_bottom_right_rectangle(sch_filled, bottom_fraction=0.4, right_fraction=0.4, area_fraction_min=0.001)
    rect = sch_filled - sch_no_rect

    # calibrate scale
    scale_val, bar_width = calibrate_scale(img, rect, p_order=p_order)
    print(f"Picture_number: {p_order}, Scale value: {scale_val}, Bar width: {bar_width}")

    # center detection
    # distance transform
    dist_transform = cv2.distanceTransform(sch_no_rect, cv2.DIST_L2, 5)
    cv2.imwrite(outputPath + f"/dist_transform_{p_order}.jpg", dist_transform*255/dist_transform.max())


    # peaks
    mx = cv2.dilate(dist_transform, np.ones((5, 5), dtype=np.uint8))
    peaks = (dist_transform == mx) & (dist_transform > 0)
    peaks_u8 = (peaks.astype(np.uint8)) * 255

    # merge
    peaks_merged = cv2.dilate(peaks_u8, np.ones((15, 15), dtype=np.uint8))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(peaks_merged, connectivity=8)
    '''vis = cv2.cvtColor(sch_no_rect, cv2.COLOR_GRAY2BGR)

    for i in range(1, num):  # skip background 0
        cx, cy = centroids[i]
        cv2.circle(vis, (int(cx), int(cy)), 2, (0, 0, 255), -1)

    cv2.imwrite(outputPath + f"/centroids_vis_{p_order}.jpg", vis)'''
    kept_centroids = remove_abnormal(sch_no_rect, dist_transform, centroids, pad=0, r_min=2, r_max=200, score_thr=0.55, r_search=1) # detected centers after removing abnormal ones

    # halo removal and feature measurement
    pts_xys, r_thetas = spot_contour_from_polar_grad(sch_no_rect, dist_transform, kept_centroids, n_theta=360, r_lo_frac=0.65, r_hi_frac=0.9, smooth_theta_ksize=9, lam=0.25, delta=0.1)
    for pts_xy in pts_xys:
        edge = pts_xy.astype(np.int32)
        cv2.polylines(img, [edge], isClosed=True, color=(0, 0, 255), thickness=1)

    cv2.imwrite(outputPath + f"/removed_halo_{p_order}.jpg", img)






