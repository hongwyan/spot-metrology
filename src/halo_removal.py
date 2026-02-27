# halo removal
import numpy as np
import cv2

def spot_contour_from_polar_grad(
    scharr_mag: np.ndarray,
    distance_transform: np.ndarray,
    centroid: np.ndarray,
    n_theta: int = 360,
    r_lo_frac: float = 0.7,
    r_hi_frac: float = 0.9,
    smooth_theta_ksize: int = 9,
    lam: float = 0.05,
    delta: float = 0.1,
):
    """
    returns:
      pts_xy: (N,2) float32, contour points in original image coords
      r_theta: (N,) float32, cleaned radius for each theta sample
      theta: (N,) float32, theta in radians
      grad_polar: (r_max, n_theta) float32, radial gradient magnitude in polar domain
    """

    pts_xys = []
    r_thetas = []

    for (cx, cy) in centroid:
        #spots in polar coordinates, shape=(r_max, n_theta)
        cx = int(round(cx)); cy = int(round(cy))
        r_max = int(round(distance_transform[cy, cx]))
        r_low = int(round(r_lo_frac * r_max))
        r_high = int(round(r_hi_frac * r_max))
        k = 2 * r_max + 1
        ROI = scharr_mag[cy-r_max:cy+r_max+1, cx-r_max:cx+r_max+1]
        polar = cv2.warpPolar(ROI, (n_theta, r_max), (r_max, r_max), r_max, cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR).astype(np.float32) 

        dr = cv2.Scharr(polar, ddepth=cv2.CV_32F, dx=0, dy=1)
        grad = np.abs(dr)
        g_min, g_max = np.min(grad), np.max(grad)
        g_norm = (grad - g_min) / (g_max - g_min + 1e-8)
        band = g_norm[r_low:r_high, :]

        r_vec = np.arange(r_low, r_high, dtype=np.float32)[:, None]
        r_norm = r_vec / (r_max + 1e-8)

        score = band + lam*r_norm

        r_idx = np.argmax(score, axis=0) + r_low
        r_theta = r_idx.astype(np.int64)

        hist = np.bincount(r_theta - r_low, minlength=r_high - r_low + 1)
        r0 = np.argmax(hist) + r_low
        delta_r = int(round(delta * r_max))
        band0 = g_norm[r0 - delta_r:min(r0 + delta_r, r_max), :]
        r_norm0 = np.arange(r0 - delta_r, min(r0 + delta_r, r_max), dtype=np.float32)[:, None] / (r_max + 1e-8)
        score0 = band0 + lam*r_norm0
        if score0.shape[0] == 0:
            r_theta = np.full(n_theta, r0, dtype=np.int64)
        else:
            r_theta = np.argmax(score0, axis=0) + (r0 - delta_r)

        if smooth_theta_ksize and smooth_theta_ksize >= 3 and smooth_theta_ksize % 2 == 1:
            k = smooth_theta_ksize
            pad = k // 2
            r_pad = np.concatenate([r_theta[-pad:], r_theta, r_theta[:pad]])
            kernel = np.ones(k, np.float32) / k
            r_theta = np.convolve(r_pad, kernel, mode="valid").astype(np.float32)

        theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False, dtype=np.float32)
        pts_x = cx + r_theta * np.cos(theta)
        pts_y = cy + r_theta * np.sin(theta)
        pts_xy = np.stack([pts_x, pts_y], axis=-1).astype(np.float32)
        pts_xys.append(pts_xy)
        r_thetas.append(r_theta)

    return pts_xys, r_thetas