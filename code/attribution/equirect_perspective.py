"""Gnomonic (rectilinear) re-projection of an equirectangular frame, in THIS project's convention.

Why: every re-ranker tried so far (E5-A ImageBind, E5-B TalkNet) is trained on perspective imagery
and was fed equirect-distorted crops. That is the same domain shift the paper already documents for
Sonic4D, which reaches ~26.6 deg on an in-distribution crop and ~80 deg on native 360. This module
lets a crop be rendered as a normal camera would see it before any scorer touches it.

CONVENTION (must match equirect_param_doa.az_from_equirect_cx):
    az = (0.5 - x/W) * 360      so az=0 is the image centre and POSITIVE az is to the LEFT
    el = (0.5 - y/H) * 180      so el=+90 is the top row

World frame used here: X right, Y up, Z forward (towards az=0), and therefore
    d(az, el) = [-sin(az)cos(el), sin(el), cos(az)cos(el)]
which is inverted by  el = asin(dy),  az = atan2(-dx, dz).

`self_test()` checks the round trip numerically rather than by inspection; run this file directly.
"""
from __future__ import annotations
import numpy as np
import cv2


def dir_from_azel(az_deg, el_deg):
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([-np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)], float)


def azel_from_dir(d):
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    el = np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1)))
    az = np.degrees(np.arctan2(-d[..., 0], d[..., 2]))
    return az, el


def equirect_xy(az, el, W, H):
    """Azimuth/elevation -> equirect pixel coordinates (float, wrapping in x)."""
    x = (0.5 - np.asarray(az) / 360.0) * W
    y = (0.5 - np.asarray(el) / 180.0) * H
    return np.mod(x, W), np.clip(y, 0, H - 1)


def reproject(img, az0, el0, fov_deg, out=112):
    """Render a rectilinear view of `img` centred on (az0, el0) with horizontal FOV `fov_deg`."""
    H, W = img.shape[:2]
    f = (out / 2.0) / np.tan(np.radians(fov_deg) / 2.0)

    fwd = dir_from_azel(az0, el0)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, fwd)
    n = np.linalg.norm(right)
    if n < 1e-6:                      # looking straight up/down: pick any horizontal basis
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / n
    up = np.cross(fwd, right)

    px, py = np.meshgrid(np.arange(out) - out / 2.0 + 0.5,
                         np.arange(out) - out / 2.0 + 0.5)
    rays = (fwd[None, None, :] * f
            + right[None, None, :] * px[..., None]
            - up[None, None, :] * py[..., None])
    az, el = azel_from_dir(rays)
    ex, ey = equirect_xy(az, el, W, H)
    return cv2.remap(img, ex.astype(np.float32), ey.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def box_to_azel(box, W, H):
    """Detector box (xyxy px) -> (az, el) of its centre, and its angular width/height in degrees."""
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    az = (0.5 - cx / W) * 360.0
    el = (0.5 - cy / H) * 180.0
    ang_w = (box[2] - box[0]) / W * 360.0 * np.cos(np.radians(el))   # true angular width
    ang_h = (box[3] - box[1]) / H * 180.0
    return az, el, ang_w, ang_h


def self_test():
    """Numeric checks; conventions are too easy to get subtly wrong to trust by eye."""
    W, H = 1920, 960
    # 1. az/el <-> direction round trip
    for az in (-179.0, -90.0, -1.0, 0.0, 37.0, 90.0, 179.0):
        for el in (-80.0, -30.0, 0.0, 30.0, 80.0):
            a2, e2 = azel_from_dir(dir_from_azel(az, el))
            assert abs(((a2 - az + 180) % 360) - 180) < 1e-6, (az, el, a2)
            assert abs(e2 - el) < 1e-6, (az, el, e2)

    # 2. equirect_xy agrees with the deployed az_from_equirect_cx
    for cxn in (0.0, 0.25, 0.5, 0.75, 0.999):
        az = (0.5 - cxn) * 360.0
        x, _ = equirect_xy(az, 0.0, W, H)
        assert abs(x - cxn * W) < 1e-3, (cxn, x)

    # 3. the CENTRE pixel of a reprojection must sample exactly (az0, el0).
    #    Mark a small DISC, not one pixel: at 40 deg FOV over 41 px an output pixel spans ~1 deg
    #    while an equirect pixel spans ~0.19 deg, so a single marked pixel can be missed entirely
    #    by the sampling grid and the test would fail on a correct implementation.
    img = np.zeros((H, W, 3), np.uint8)
    for az0, el0 in ((0, 0), (73, 0), (-120, 25), (170, -40), (-3, -60)):
        x, y = equirect_xy(az0, el0, W, H)
        img[:] = 0
        cv2.circle(img, (int(x) % W, int(y)), 6, (0, 0, 255), -1)
        p = reproject(img, az0, el0, 40.0, out=41)
        assert p[..., 2].max() > 0, (az0, el0, "target not sampled at all")
        cy, cx = np.unravel_index(np.argmax(p[..., 2]), p.shape[:2])
        assert abs(cx - 20) <= 1 and abs(cy - 20) <= 1, (az0, el0, cx, cy)

    print("equirect_perspective self-test: PASS")


if __name__ == "__main__":
    self_test()
