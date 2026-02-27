import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes
from Removerect import remove_bottom_right_rectangle
from Removeab import remove_abnormal
from halo_removal import spot_contour_from_polar_grad

outputPath = str
outputPath = "data/test"

img = cv2.imread(f"data/raw/a.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_blur = cv2.GaussianBlur(gray, (11, 11), 0)

sx = cv2.Scharr(gray_blur, ddepth=cv2.CV_32F, dx=1, dy=0)
sy = cv2.Scharr(gray_blur, ddepth=cv2.CV_32F, dx=0, dy=1)
sch_mag = cv2.magnitude(sx, sy)
sch_mag_u8 = cv2.normalize(sch_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
_, sch_binary = cv2.threshold(sch_mag_u8, 20, 255, cv2.THRESH_BINARY)
sch_filled = binary_fill_holes(sch_binary // 255).astype(np.uint8) * 255
sch_no_rect = remove_bottom_right_rectangle(sch_filled, bottom_fraction=0.4, right_fraction=0.4, area_fraction_min=0.001)

dist_transform = cv2.distanceTransform(sch_no_rect, cv2.DIST_L2, 5)
mx = cv2.dilate(dist_transform, np.ones((5, 5), dtype=np.uint8))
peaks = (dist_transform == mx) & (dist_transform > 0)
peaks_u8 = (peaks.astype(np.uint8)) * 255
peaks_merged = cv2.dilate(peaks_u8, np.ones((15, 15), dtype=np.uint8))
num, labels, stats, centroids = cv2.connectedComponentsWithStats(peaks_merged, connectivity=8)
kept_centroids = remove_abnormal(sch_no_rect, dist_transform, centroids, pad=0, r_min=2, r_max=200, score_thr=0.55, r_search=1)
pts_xys, r_thetas = spot_contour_from_polar_grad(gray_blur, dist_transform, kept_centroids, n_theta=360, r_lo_frac=0.65, r_hi_frac=1, smooth_theta_ksize=0, lam=0.5)
edge = pts_xys[1020].astype(np.int32)
cv2.polylines(img, [edge], isClosed=True, color=(0, 0, 255), thickness=1)

cx, cy = kept_centroids[1020]
cx, cy = int(round(cx)), int(round(cy))
r_max = int(round(dist_transform[cy, cx]))
cv2.circle(img, (cx, cy), r_max, (255, 0, 0), 0)
cv2.imwrite(outputPath + f"/removed_halo_a[1020].jpg", img)

k = 2 * r_max + 1
ROI = gray_blur[cy-r_max:cy+r_max+1, cx-r_max:cx+r_max+1]
polar = cv2.warpPolar(ROI, (360, r_max), (r_max, r_max), r_max, cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR).astype(np.float32)

r = np.arange(polar.shape[0], dtype=np.float32)
angles_deg = list(range(0, 360, 30))  # 0,45,...,315 (8 plots)

fig, axes = plt.subplots(2, 6, figsize=(18, 7), constrained_layout=True)
axes = axes.ravel()

for i, ang in enumerate(angles_deg):
    y = polar[:, ang]
    ax = axes[i]
    ax.plot(r, y)
    ax.set_title(f"{ang}°")
    ax.set_xlabel("r")
    ax.set_ylabel("I")
    ax.grid(True)

plt.suptitle(f"Radial profiles (cx,cy)=({cx},{cy}), r_max={r_max}", y=1.02)
plt.savefig(outputPath + f"/polar_profiles_a[50].png")

dr = cv2.Scharr(polar, ddepth=cv2.CV_32F, dx=0, dy=1)
grad = np.abs(dr)
for i, ang in enumerate(angles_deg):
    y = grad[:, ang]
    ax = axes[i]
    ax.plot(r, y)
    ax.set_title(f"{ang}°")
    ax.set_xlabel("r")
    ax.set_ylabel("|dI/dr|")
    ax.grid(True)

plt.suptitle(f"Radial gradient profiles (cx,cy)=({cx},{cy}), r_max={r_max}", y=1.02)
plt.savefig(outputPath + f"/polar_gradient_profiles_a[50].png")