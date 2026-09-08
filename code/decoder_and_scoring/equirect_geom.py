"""Equirectangular <-> perspective (rectilinear) geometry for STARSS23 360 video,
plus a calibrated crop-pixel <-> world-DoA mapping.

We do NOT depend on ffmpeg v360 or py360convert: the perspective crop is rendered
with cv2.remap over a camera model we control, so the SAME camera model is used to
map SAM2 crop-pixels back to world azimuth/elevation. That consistency is the whole
point (no hidden convention between the crop we show ViSAGe/SAM2 and the DoA we read).

Two coordinate frames:

1. INTERNAL sphere frame (self-consistent, fixed):
     lon in (-180,180], lat in [-90,90]
     unit vector p = [cos(lat) sin(lon), sin(lat), cos(lat) cos(lon)]
     -> lon=0,lat=0 is +Z ("image center" of the equirect); +lon swings toward +X;
        +lat is up (+Y). Equirect pixel (u,v): u=0..W maps lon=-180..180,
        v=0..H maps lat=+90..-90 (row 0 = top = +90).

2. WORLD (mocap / AmbiX FOA) frame:
     az: 0 = front, +90 = left, CCW (STARSS23 metadata / our decoder frame)
     el: up positive
   Related to the sphere frame by a single calibrated yaw offset + sign and an
   elevation sign, MEASURED empirically (see AZ_SIGN, LON0_DEG, EL_SIGN below).

     az = AZ_SIGN * lon + LON0_DEG        (mod 360 -> (-180,180])
     el = EL_SIGN * lat
   inverse:
     lon = AZ_SIGN * (az - LON0_DEG)
     lat = EL_SIGN * el

CALIBRATION (set after the empirical yaw check in calibrate_yaw.py):
  These defaults are the STARSS23 / DCASE2023 audio-visual convention hypothesis
  (image center = front; left in image = +az = left). They are OVERRIDDEN by the
  measured values written to calib.json and MUST be verified before trusting numbers.
"""
from __future__ import annotations
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_CALIB_PATH = os.path.join(HERE, "calib.json")

# --- calibrated parameters (defaults = hypothesis; overwrite via calib.json) -----
AZ_SIGN = 1.0     # +1: +lon (toward +X / right-of-center in equirect) == +az (left)
LON0_DEG = 0.0    # world az of the equirect center column
EL_SIGN = 1.0     # +1: +lat (up in image) == +el (up)


def load_calib() -> dict:
    global AZ_SIGN, LON0_DEG, EL_SIGN
    if os.path.exists(_CALIB_PATH):
        c = json.load(open(_CALIB_PATH))
        AZ_SIGN = float(c.get("az_sign", AZ_SIGN))
        LON0_DEG = float(c.get("lon0_deg", LON0_DEG))
        EL_SIGN = float(c.get("el_sign", EL_SIGN))
    return dict(az_sign=AZ_SIGN, lon0_deg=LON0_DEG, el_sign=EL_SIGN)


def _wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


# --- world <-> sphere ------------------------------------------------------------
def lonlat_to_azel(lon, lat):
    az = _wrap180(AZ_SIGN * np.asarray(lon) + LON0_DEG)
    el = EL_SIGN * np.asarray(lat)
    return az, el


def azel_to_lonlat(az, el):
    lon = _wrap180(AZ_SIGN * (np.asarray(az) - LON0_DEG))  # AZ_SIGN in {+1,-1}, its own inverse
    lat = EL_SIGN * np.asarray(el)
    return lon, lat


# --- sphere unit-vector <-> lonlat ----------------------------------------------
def lonlat_to_vec(lon_deg, lat_deg):
    lon = np.radians(lon_deg); lat = np.radians(lat_deg)
    return np.stack([np.cos(lat) * np.sin(lon),
                     np.sin(lat),
                     np.cos(lat) * np.cos(lon)], axis=-1)


def vec_to_lonlat(v):
    v = np.asarray(v, dtype=np.float64)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    lon = np.degrees(np.arctan2(x, z))
    lat = np.degrees(np.arctan2(y, np.hypot(x, z)))
    return lon, lat


# --- perspective camera ----------------------------------------------------------
def _yaw_rot(yaw_deg):
    """Rotation about +Y (up). Maps camera-forward (+Z) to azimuth `yaw` in sphere lon."""
    c = np.cos(np.radians(yaw_deg)); s = np.sin(np.radians(yaw_deg))
    # v_world = R @ v_cam ; camera looking along +Z rotates toward +X as yaw grows
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])


def crop_pixel_to_vec(px, py, out_w, out_h, hfov_deg, yaw_deg, pitch_deg=0.0):
    """Perspective crop pixel -> world sphere unit vector.

    Camera frame: x right, y UP, z forward. Image row 0 = top. Rectilinear pinhole.
    """
    f = (out_w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    x = (np.asarray(px, dtype=np.float64) - (out_w - 1) / 2.0) / f
    y = -(np.asarray(py, dtype=np.float64) - (out_h - 1) / 2.0) / f   # image y down -> world up
    z = np.ones_like(x)
    d = np.stack([x, y, z], axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    if pitch_deg:
        cp = np.cos(np.radians(pitch_deg)); sp = np.sin(np.radians(pitch_deg))
        Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])  # about +X
        d = d @ Rp.T
    R = _yaw_rot(yaw_deg)
    return d @ R.T


def crop_pixel_to_azel(px, py, out_w, out_h, hfov_deg, yaw_deg, pitch_deg=0.0):
    v = crop_pixel_to_vec(px, py, out_w, out_h, hfov_deg, yaw_deg, pitch_deg)
    lon, lat = vec_to_lonlat(v)
    return lonlat_to_azel(lon, lat)


def build_crop_maps(eq_w, eq_h, out_w, out_h, hfov_deg, yaw_deg, pitch_deg=0.0):
    """cv2.remap sample maps (map_x, map_y) that render a perspective crop from an
    equirect image of size (eq_h, eq_w)."""
    py, px = np.meshgrid(np.arange(out_h), np.arange(out_w), indexing="ij")
    v = crop_pixel_to_vec(px, py, out_w, out_h, hfov_deg, yaw_deg, pitch_deg)
    lon, lat = vec_to_lonlat(v)
    u = (lon + 180.0) / 360.0 * eq_w
    vv = (90.0 - lat) / 180.0 * eq_h
    return u.astype(np.float32), vv.astype(np.float32)


def render_crop(eq_img, out_w, out_h, hfov_deg, yaw_deg, pitch_deg=0.0):
    import cv2
    eq_h, eq_w = eq_img.shape[:2]
    mx, my = build_crop_maps(eq_w, eq_h, out_w, out_h, hfov_deg, yaw_deg, pitch_deg)
    return cv2.remap(eq_img, mx, my, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def camera_yaw_pitch_for(az, el):
    """Camera (yaw_deg, pitch_deg) that CENTERS a perspective crop on world DoA (az,el).

    The crop camera's yaw/pitch live in the internal sphere frame, NOT world az/el:
    yaw = lon(az), pitch = -lat(el). Verified: crop_pixel_to_azel(center; yaw,pitch) == (az,el)
    for any calibration (az_sign, lon0, el_sign). Use this everywhere a crop is pointed at a DoA.
    """
    lon, lat = azel_to_lonlat(az, el)
    return float(lon), float(-lat)


def azel_to_equirect_pixel(az, el, eq_w, eq_h):
    lon, lat = azel_to_lonlat(az, el)
    u = (np.asarray(lon) + 180.0) / 360.0 * eq_w
    v = (90.0 - np.asarray(lat)) / 180.0 * eq_h
    return u, v


load_calib()


# --------------------------------------------------------------------------- tests
def _project_azel_to_crop_pixel(az, el, out_w, out_h, hfov_deg, yaw_deg, pitch_deg=0.0):
    """Analytic inverse of crop_pixel_to_azel (for testing / seeding SAM2 boxes).
    Returns (px, py) or None if the DoA falls behind/outside the crop frustum."""
    lon, lat = azel_to_lonlat(az, el)
    v = lonlat_to_vec(lon, lat)                     # world unit vector
    R = _yaw_rot(yaw_deg)
    d = v @ R                                        # world->camera (R orthonormal: R^-1=R^T, v@R == R^T@v)
    if pitch_deg:
        cp = np.cos(np.radians(pitch_deg)); sp = np.sin(np.radians(pitch_deg))
        Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        d = d @ Rp
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    if np.any(z <= 1e-6):
        return None
    f = (out_w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    px = x / z * f + (out_w - 1) / 2.0
    py = -y / z * f + (out_h - 1) / 2.0
    return px, py


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # (1) sphere/calibration round trip: azel -> lonlat -> vec -> lonlat -> azel
    az = rng.uniform(-179, 179, 5000); el = rng.uniform(-89, 89, 5000)
    lon, lat = azel_to_lonlat(az, el)
    raz, rel = lonlat_to_azel(*vec_to_lonlat(lonlat_to_vec(lon, lat)))
    e1 = np.max(np.abs(_wrap180(raz - az))); e2 = np.max(np.abs(rel - el))
    print(f"(1) azel<->vec round trip: max az err {e1:.2e}, el err {e2:.2e}")

    # (2) camera round trip: crop pixel -> azel -> crop pixel (source kept near center)
    W, H, hfov = 448, 448, 90.0
    bad = 0
    for _ in range(3000):
        yaw = rng.uniform(-180, 180); pitch = rng.uniform(-20, 20)
        px = rng.uniform(0.15 * W, 0.85 * W); py = rng.uniform(0.15 * H, 0.85 * H)
        a, e = crop_pixel_to_azel(px, py, W, H, hfov, yaw, pitch)
        r = _project_azel_to_crop_pixel(a, e, W, H, hfov, yaw, pitch)
        if r is None or abs(r[0] - px) > 1e-3 or abs(r[1] - py) > 1e-3:
            bad += 1
    print(f"(2) pixel<->azel round trip (near-center): {bad}/3000 mismatch")

    # (3) camera_yaw_pitch_for: a crop pointed at (az,el) reads (az,el) at its center pixel
    bad3 = 0
    for _ in range(3000):
        az = rng.uniform(-179, 179); el = rng.uniform(-80, 80)
        yaw, pitch = camera_yaw_pitch_for(az, el)
        a, e = crop_pixel_to_azel((W - 1) / 2, (H - 1) / 2, W, H, hfov, yaw, pitch)
        if abs(_wrap180(a - az)) > 1e-6 or abs(e - el) > 1e-6:
            bad3 += 1
    print(f"(3) camera_yaw_pitch_for centers on DoA: {bad3}/3000 mismatch  (calib {load_calib()})")
    print("SELF-TEST", "PASS" if (e1 < 1e-6 and e2 < 1e-6 and bad == 0 and bad3 == 0) else "FAIL")
    print("calib:", load_calib())
