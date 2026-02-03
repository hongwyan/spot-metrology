from __future__ import annotations

import argparse
import os
import cv2

from .utils.io import imread_bgr, ensure_dir
from .utils.scale import Calibration
from .utils.spots import DetectConfig, detect_and_measure_spots


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True, help="path to one .jpg image")
    ap.add_argument("--calib", required=True, help="path to calib.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--csv_name", default="spots.csv")
    ap.add_argument("--overlay_name", default="overlay.jpg")
    ap.add_argument("--row_eps_px", type=float, default=20.0)
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    img = imread_bgr(args.img)
    calib = Calibration.from_json(args.calib)

    cfg = DetectConfig(row_eps_px=args.row_eps_px)

    df, overlay = detect_and_measure_spots(
        img_bgr=img,
        um_per_px=calib.um_per_px,
        scale_roi_bbox=calib.roi_bbox,  # mask out bottom-right calibration area
        cfg=cfg,
    )

    out_csv = os.path.join(args.out_dir, args.csv_name)
    out_overlay = os.path.join(args.out_dir, args.overlay_name)

    df.to_csv(out_csv, index=False)
    cv2.imwrite(out_overlay, overlay)

    print(f"spots={len(df)}")
    print(f"saved: {out_csv}")
    print(f"saved: {out_overlay}")


if __name__ == "__main__":
    main()
