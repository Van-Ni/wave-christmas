"""
Christmas tree made of text characters, drawn as a spinning 3D point cloud
in a Tkinter window, then smoothly fading into a target logo
(White on transparent.png) and seamlessly fading back. Only needs numpy
(Tkinter ships with Python).

    py -m pip install numpy
    py christmas_tree.py [optional_image_path]

Controls:
    SPACE       = pause / resume
    R           = replay from the beginning
    N / RIGHT   = jump to next animation phase
    ESC         = quit
"""
from dataclasses import dataclass
import importlib
import math
import os
import sys
import time
import numpy as np

W = H = 805
rng = np.random.default_rng(7)

# ------------------------------------------------------------- cycle config --
DEFAULT_IMAGE = "White on transparent.png"   # image in the same folder (or CLI arg)
TREE_HOLD_SEC = 30.0         # seconds to display the tree after building
FADE_TO_IMG_SEC = 1.6        # smooth fade from Christmas tree to logo
IMG_HOLD_SEC = 10.0          # seconds to showcase the target logo
FADE_TO_TREE_SEC = 1.6       # smooth fade from logo back to Christmas tree

# ---------------------------------------------------------------- geometry --
TREE_H, TREE_R, BASE_Y, TIERS = 2.5, 1.15, -1.2, 5
CAM_DIST, FOCAL, TILT = 9.0, 2250.0 * 805 / 900, 0.22
COS_TILT, SIN_TILT = math.cos(TILT), math.sin(TILT)

GOLD = (255, 205, 70)
RED = (230, 45, 50)
BAUBLES = [RED, GOLD, (70, 130, 255), (255, 125, 190), (255, 150, 40), (170, 90, 230)]

# angle(deg), distance from trunk, (sx, sy, sz), yaw(deg), box color, ribbon color, delay
GIFTS = [
    (200, 1.20, (.55, .42, .50), 25, (150, 100, 210), GOLD, 0.00),
    (250, 1.05, (.42, .55, .42), -15, (60, 170, 90), RED, 0.25),
    (320, 1.30, (.60, .40, .50), 40, RED, GOLD, 0.50),
    (10, 1.20, (.45, .35, .45), 10, (0, 64, 255), GOLD, 0.75),
    (80, 1.25, (.50, .45, .50), -30, (235, 120, 40), GOLD, 1.00),
    (140, 1.10, (.38, .30, .38), 20, RED, GOLD, 1.25),
]


def rot_y(p, a):
    c, s = math.cos(a), math.sin(a)
    return p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=p.dtype).T


def tree_radius(h):
    """Radius of the tree at relative height h (0 bottom .. 1 top), with drooping tiers."""
    frac = (h * TIERS) % 1.0
    return TREE_R * (1 - h) * (0.62 + 0.38 * (1 - frac))


def sphere(center, radius, n):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.asarray(center) + v * radius


def box_surface(size, n):
    """Random points on the surface of a box centered at the origin, plus face normals."""
    sx, sy, sz = size
    areas = np.array([sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy])
    face = rng.choice(6, n, p=areas / areas.sum())
    pts = rng.uniform(-.5, .5, (n, 3)) * np.array(size)
    nrm = np.zeros((n, 3))
    for f in range(6):
        m = face == f
        axis, sign = f // 2, (1 if f % 2 else -1)
        pts[m, axis] = sign * size[axis] / 2
        nrm[m, axis] = sign
    return pts, nrm


class Cloud:
    """Collects points (position, color, time-it-appears)."""

    def __init__(self):
        self._p, self._c, self._t = [], [], []
        self.n_ground = 0
        self.gift_faces: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]] = []

    def add(self, pts, color, t0):
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        self._p.append(pts)
        self._c.append(np.broadcast_to(np.asarray(color, float), (n, 3)).copy())
        self._t.append(np.broadcast_to(np.asarray(t0, float), (n,)).copy())

    def finish(self):
        self.pos = np.concatenate(self._p).astype(np.float32)
        self.col = np.clip(np.concatenate(self._c), 0, 255).astype(np.float32)
        self.t0 = np.concatenate(self._t).astype(np.float32)
        self.gid = (np.arange(len(self.pos), dtype=np.int32) % 10).astype(np.int8)
        self.build_done = float(self.t0.max())
        return self


def build_scene():
    cloud = Cloud()

    # ground disc (snowy white)
    n = 34000
    cloud.n_ground = n
    r = 1.8 * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    pts = np.stack([r * np.cos(a), np.full(n, BASE_Y - 0.02), r * np.sin(a)], 1)
    shade = 190 + rng.random((n, 1)) * 60
    cloud.add(pts, np.hstack([shade * .85, shade * .93, shade]), r * 0.35)

    # trunk
    n = 120
    a = rng.random(n) * 2 * np.pi
    pts = np.stack([.13 * np.cos(a), BASE_Y + rng.random(n) * .3, .13 * np.sin(a)], 1)
    cloud.add(pts, (110, 70, 40), 0.2)

    # tree body: mostly on the surface, grows from the bottom up
    n = 22000
    h = rng.random(n) ** 0.85
    a = rng.random(n) * 2 * np.pi
    r = tree_radius(h) * (1 - rng.random(n) ** 3 * 0.85)
    pts = np.stack([r * np.cos(a), BASE_Y + h * TREE_H, r * np.sin(a)], 1)
    k = rng.random((n, 1))
    col = np.hstack([15 + 35 * k, 105 + 125 * k, 25 + 40 * k])
    cloud.add(pts, col, 0.4 + h * 2.8 + rng.random(n) * .25)

    # garland spiral
    n = 3500
    h = np.sort(rng.uniform(0.07, 0.90, n))
    ang = h * 5.5 * 2 * np.pi
    r = tree_radius(h) * 1.04
    pts = np.stack([r * np.cos(ang), BASE_Y + h * TREE_H + rng.uniform(-.02, .02, n), r * np.sin(ang)], 1)
    cloud.add(pts, np.array(RED) * rng.uniform(.8, 1.1, (n, 1)), 3.4 + (h - .07) * 2.2)

    # baubles
    for i in range(20):
        h, a = rng.uniform(0.08, 0.85), rng.uniform(0, 2 * np.pi)
        r = tree_radius(h) * 0.97
        c = (r * math.cos(a), BASE_Y + h * TREE_H - .03, r * math.sin(a))
        cloud.add(sphere(c, .1, 260), BAUBLES[i % len(BAUBLES)], 4.6 + i * .12)

    # star on top
    n, cy = 800, BASE_Y + TREE_H + 0.13
    star = []
    while len(star) < n:
        x, y = rng.uniform(-1, 1, 2)
        ang, rad = math.atan2(y, x), math.hypot(x, y)
        d = abs((ang - math.pi / 2 + math.pi / 5) % (2 * math.pi / 5) - math.pi / 5)
        if rad <= 1.0 + (0.42 - 1.0) * d / (math.pi / 5):
            star.append((x * .19, cy + y * .19, rng.uniform(-.04, .04)))
    cloud.add(star, (255, 215, 80), 4.2)

    # gifts: boxes with top-lid ribbons & bows, plus side-face decal quads for the logo
    for deg, dist, size, yaw, color, rib, delay in GIFTS:
        a, y = math.radians(deg), math.radians(yaw)
        sx, sy, sz = size
        base = np.array([dist * math.cos(a), BASE_Y + sy / 2, dist * math.sin(a)])
        pts, nrm = box_surface(size, 3200)
        w = .06 * (sx + sz) / 1.0
        # Crossed ribbon on top lid + thin lid band around top rim, leaving sides clean for the logo
        is_top_cross = (nrm[:, 1] != 0) & ((np.abs(pts[:, 0]) < w) | (np.abs(pts[:, 2]) < w))
        is_lid_band = (nrm[:, 1] == 0) & (pts[:, 1] > sy * 0.34)
        is_rib = is_top_cross | is_lid_band
        col = np.where(is_rib[:, None], np.array(rib, float), np.array(color, float))
        col = col * rng.uniform(.85, 1.1, (len(pts), 1))
        t0 = 5.4 + delay + (pts[:, 1] / sy + .5) * .4 + is_rib * .35
        cloud.add(rot_y(pts, y) + base, col, t0)
        for sgn in (-1, 1):
            bow = sphere((sgn * .07, sy / 2 + .03, 0), .055, 40)
            cloud.add(rot_y(bow, y) + base, rib, 6.6 + delay)

        # Store 4 side-face local frames in world space for perspective-projected logo decals
        y_off = -sy * 0.06
        avail_h = sy * 0.62
        for face_axis, sign in ((2, 1), (2, -1), (0, 1), (0, -1)):
            face_w = sx if face_axis == 2 else sz
            if face_axis == 2:
                loc_c = np.array([[0.0, y_off, sign * (sz * 0.5 + 0.012)]])
                loc_n = np.array([[0.0, 0.0, float(sign)]])
                loc_u = np.array([[float(sign), 0.0, 0.0]])
            else:
                loc_c = np.array([[sign * (sx * 0.5 + 0.012), y_off, 0.0]])
                loc_n = np.array([[float(sign), 0.0, 0.0]])
                loc_u = np.array([[0.0, 0.0, float(-sign)]])
            wc = (rot_y(loc_c, y)[0] + base).astype(np.float32)
            wn = rot_y(loc_n, y)[0].astype(np.float32)
            wu = rot_y(loc_u, y)[0].astype(np.float32)
            wv = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            cloud.gift_faces.append((wc, wn, wu, wv, face_w, avail_h, 5.4 + delay + 0.55))

    return cloud.finish()


def to_camera(pos, angle):
    """Rotate world points around Y and tilt into camera space (cx, cy, cz)."""
    c, s = math.cos(angle), math.sin(angle)
    px = pos[:, 0] * c + pos[:, 2] * s
    py = pos[:, 1]
    pz = -pos[:, 0] * s + pos[:, 2] * c
    cy = py * COS_TILT - pz * SIN_TILT
    cz = py * SIN_TILT + pz * COS_TILT
    return np.stack([px, cy, cz], axis=1).astype(np.float32)


def project_cam(cam):
    """Perspective project camera-space points (cx, cy, cz) -> screen (sx, sy, cz)."""
    cz = cam[:, 2]
    k = np.float32(FOCAL) / (np.float32(CAM_DIST) - cz)
    return np.float32(W * 0.5) + cam[:, 0] * k, np.float32(H * 0.5) - cam[:, 1] * k, cz


def project(pos, angle):
    """Rotate around the vertical axis, tilt the camera, apply perspective."""
    return project_cam(to_camera(pos, angle))


# ------------------------------------------------------- image loading ------
def resize_bilinear(src, out_h, out_w):
    """Pure-NumPy bilinear image resize for crisp, smooth scaling."""
    sh, sw = src.shape[:2]
    if sh == out_h and sw == out_w:
        return src.copy()
    ys = np.linspace(0.0, sh - 1, out_h, dtype=np.float32)
    xs = np.linspace(0.0, sw - 1, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return np.clip(top * (1.0 - wy) + bot * wy + 0.5, 0, 255).astype(np.uint8)


def fit_to_canvas(src, out_h, out_w, bg_color=None):
    """Fit image into (out_h, out_w) preserving aspect ratio with solid fill."""
    sh, sw, ch = src.shape
    scale = min(out_w / sw, out_h / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = resize_bilinear(src, nh, nw)
    if nh == out_h and nw == out_w:
        return resized
    if bg_color is not None:
        bg = np.asarray(bg_color, dtype=np.uint8)
    else:
        bg = np.mean([src[0, 0], src[0, -1], src[-1, 0], src[-1, -1]], axis=0).astype(np.uint8)
    canvas = np.empty((out_h, out_w, ch), dtype=np.uint8)
    canvas[:] = bg
    y0 = (out_h - nh) // 2
    x0 = (out_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _parse_ppm(raw):
    """Parse binary P6 PPM bytes returned by Tk PhotoImage."""
    i = 0
    n = len(raw)
    tokens = []
    while len(tokens) < 4 and i < n:
        while i < n and raw[i] in b" \t\r\n":
            i += 1
        if i < n and raw[i] == ord("#"):
            while i < n and raw[i] != ord("\n"):
                i += 1
            continue
        j = i
        while j < n and raw[j] not in b" \t\r\n":
            j += 1
        tokens.append(raw[i:j])
        i = j
    # Skip the single whitespace byte separating header from binary pixel data
    i += 1
    w, h = int(tokens[1]), int(tokens[2])
    return np.frombuffer(raw, dtype=np.uint8, count=w * h * 3, offset=i).reshape(h, w, 3).copy()


def load_target_image(path, tk_root=None):
    """Load an image file -> (rgb_hw3, alpha_hw_or_None, is_transparent_bg).

    Transparent images are composited cleanly over pure black (no background box).
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        pil_image = importlib.import_module("PIL.Image")
        with pil_image.open(path) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        corners_a = (
            int(rgba[0, 0, 3]) + int(rgba[0, -1, 3])
            + int(rgba[-1, 0, 3]) + int(rgba[-1, -1, 3])
        ) * 0.25
        if corners_a < 250.0:
            a = rgba[..., 3:4].astype(np.float32) / np.float32(255.0)
            rgb = np.clip(rgba[..., :3].astype(np.float32) * a + 0.5, 0, 255).astype(np.uint8)
            rgb_fit = fit_to_canvas(rgb, H, W, bg_color=(0, 0, 0))
            a_fit = fit_to_canvas(rgba[..., 3:4], H, W, bg_color=(0,))[..., 0].astype(np.float32) / np.float32(255.0)
            return rgb_fit, a_fit, True
        return fit_to_canvas(rgba[..., :3], H, W), None, False
    except Exception:
        pass
    if tk_root is not None:
        import tkinter as tk
        photo = tk.PhotoImage(file=path, master=tk_root)
        pw, ph = photo.width(), photo.height()
        corners = (
            (0, 0),
            (max(0, pw - 1), 0),
            (0, max(0, ph - 1)),
            (max(0, pw - 1), max(0, ph - 1)),
        )
        is_trans = any(photo.transparency_get(cx, cy) for cx, cy in corners)
        if is_trans:
            raw = tk_root.tk.call(photo.name, "data", "-format", "ppm", "-background", "#000000")
            arr = _parse_ppm(raw)
            rgb_fit = fit_to_canvas(arr, H, W, bg_color=(0, 0, 0))
            alpha_est = rgb_fit.max(axis=2).astype(np.float32) / np.float32(255.0)
            return rgb_fit, alpha_est, True
        raw = tk_root.tk.call(photo.name, "data", "-format", "ppm")
        arr = _parse_ppm(raw)
        return fit_to_canvas(arr, H, W), None, False
    return None


# ----------------------------------------------------------- rendering ------
# The screen is a grid of 5x7-pixel character cells. Points are depth-sorted
# into that grid (nearest point wins a cell), then every cell is drawn as an
# opaque character: bright strokes on a darker background of the same color.
CW, CH = 5, 7
COLS, ROWS = W // CW, H // CH            # 161 x 115 cells for 805 x 805 px
GLYPH_ROWS = {
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "#": [".#.#.", ".#.#.", "#####", ".#.#.", "#####", ".#.#.", ".#.#."],
    "$": ["..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."],
    "%": ["##..#", "##..#", "...#.", "..#..", ".#...", "#..##", "#..##"],
    "&": [".##..", "#..#.", "#.#..", ".#...", "#.#.#", "#..#.", ".##.#"],
    "*": [".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    "=": [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    "@": [".###.", "#...#", "#.###", "#.#.#", "#.###", "#....", ".###."],
}
GL = np.array([[[c == "#" for c in row] for row in GLYPH_ROWS[ch]] for ch in "01#$%&*+=@"])
GL = np.concatenate([GL, np.zeros((1, CH, CW), bool)])      # last entry = empty cell (index -1)
NSNOW = 380


def smoothstep(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def rasterize_cells(
    sx, sy, cz, col_pts, gid_pts, shade_blend: float | np.ndarray = 0.0,
    cell_z_out: np.ndarray | None = None,
):
    """Depth-sort screen points into the character grid and expand to an HxWx3 image.

    shade_blend=0 uses full 3D depth shading (tree); shade_blend=1 uses full true colors (logo).
    If cell_z_out is provided (shape ROWS*COLS float32), it is filled with per-cell winning Z.
    """
    order = np.argsort(cz)                                   # far -> near
    sx_s, sy_s = sx[order], sy[order]
    cx = np.floor(sx_s / CW).astype(np.int32)
    cy = np.floor(sy_s / CH).astype(np.int32)
    ok = (cx >= 0) & (cx < COLS) & (cy >= 0) & (cy < ROWS)

    idx = order[ok]
    cell = cy[ok] * COLS + cx[ok]

    win = np.full(ROWS * COLS, -1, np.int32)
    win[cell] = idx                                          # nearest (last) point wins the cell

    hit = win >= 0
    w_idx = win[hit]

    gid = np.full(ROWS * COLS, -1, np.int8)
    col = np.zeros((ROWS * COLS, 3), np.uint8)
    if cell_z_out is not None:
        cell_z_out.fill(-1e9)
    if len(w_idx):
        gid[hit] = gid_pts[w_idx]
        z_hit = cz[w_idx]
        if cell_z_out is not None:
            cell_z_out[hit] = z_hit
        depth_shade = np.clip(0.45 + 0.55 * (z_hit + 2.2) / 4.4, 0.45, 1.0)
        if isinstance(shade_blend, np.ndarray):
            sb = shade_blend[w_idx]
            shade = depth_shade * (1.0 - sb) + sb
        elif shade_blend > 0.0:
            shade = depth_shade * (1.0 - shade_blend) + shade_blend
        else:
            shade = depth_shade
        col[hit] = np.clip(col_pts[w_idx] * shade[:, None], 0, 255).astype(np.uint8)

    gid2d = gid.reshape(ROWS, COLS)
    col2d = col.reshape(ROWS, COLS, 3)
    bg2d = ((col2d.astype(np.uint16) * 97) >> 8).astype(np.uint8)
    mask4 = GL[gid2d]
    out = np.where(mask4[..., None], col2d[:, :, None, None, :], bg2d[:, :, None, None, :])
    return out.transpose(0, 2, 1, 3, 4).reshape(H, W, 3)


def draw_gift_decals(img, cell_z2d, gift_faces, target, angle, t_now, opacity=1.0):
    """Project the crisp foreground logo onto visible gift-box side faces with Z occlusion."""
    if target is None or target.decal_alpha is None or target.decal_rgb is None or opacity <= 0.01:
        return
    decal_alpha = target.decal_alpha
    decal_rgb = target.decal_rgb
    dh, dw = decal_alpha.shape
    aspect = dw / float(dh)
    origin = np.array([0.0, 0.0, CAM_DIST], dtype=np.float32)

    for wc, wn, wu, wv, face_w, avail_h, t_app in gift_faces:
        fade = min(1.0, (t_now - t_app) / 0.35) * opacity
        if fade <= 0.01:
            continue
        cvecs = to_camera(np.stack([wc, wn, wu, wv], axis=0), angle)
        cc, cn, cu, cv = cvecs[0], cvecs[1], cvecs[2], cvecs[3]
        view = origin - cc
        facing = float(np.dot(cn, view) / (np.linalg.norm(view) + 1e-6))
        if facing <= 0.18:
            continue
        face_alpha = fade * min(1.0, (facing - 0.18) / 0.22)

        lw = min(face_w * 0.80, avail_h * aspect)
        lh = lw / aspect
        half_u = cu * (lw * 0.5)
        half_v = cv * (lh * 0.5)
        corners = np.stack([
            cc - half_u + half_v,
            cc + half_u + half_v,
            cc - half_u - half_v,
            cc + half_u - half_v,
        ], axis=0)
        csx, csy, _ = project_cam(corners)
        x0 = max(0, math.floor(float(csx.min())))
        x1 = min(W - 1, math.ceil(float(csx.max())))
        y0 = max(0, math.floor(float(csy.min())))
        y1 = min(H - 1, math.ceil(float(csy.max())))
        if x1 <= x0 or y1 <= y0:
            continue

        xs_g = np.arange(x0, x1 + 1, dtype=np.float32)
        ys_g = np.arange(y0, y1 + 1, dtype=np.float32)
        dx = (xs_g - np.float32(W * 0.5)) / np.float32(FOCAL)
        dy = (np.float32(H * 0.5) - ys_g) / np.float32(FOCAL)
        num = np.float32(np.dot(cc - origin, cn))
        denom = dx[None, :] * cn[0] + dy[:, None] * cn[1] - cn[2]
        t_hit = num / np.where(np.abs(denom) < 1e-6, np.float32(-1e-6), denom)

        px = t_hit * dx[None, :] - cc[0]
        py = t_hit * dy[:, None] - cc[1]
        z_hit = np.float32(CAM_DIST) - t_hit
        pz = z_hit - cc[2]

        u = (px * cu[0] + py * cu[1] + pz * cu[2]) / np.float32(lw) + np.float32(0.5)
        v = np.float32(0.5) - (px * cv[0] + py * cv[1] + pz * cv[2]) / np.float32(lh)
        inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        if not np.any(inside):
            continue

        cz_grid = cell_z2d[
            ys_g.astype(np.int32)[:, None] // CH,
            xs_g.astype(np.int32)[None, :] // CW,
        ]
        vis_m = inside & (cz_grid > -1e8) & (z_hit >= cz_grid - np.float32(0.045))
        if not np.any(vis_m):
            continue

        ix = np.clip((u[vis_m] * (dw - 1)).round().astype(np.int32), 0, dw - 1)
        iy = np.clip((v[vis_m] * (dh - 1)).round().astype(np.int32), 0, dh - 1)
        a_val = decal_alpha[iy, ix] * np.float32(face_alpha)
        keep = a_val > np.float32(0.05)
        if not np.any(keep):
            continue

        ry_i, rx_i = np.nonzero(vis_m)
        ry_i, rx_i = ry_i[keep] + y0, rx_i[keep] + x0
        a_k = a_val[keep][:, None]
        z_k = z_hit[vis_m][keep]
        sh = np.clip(0.76 + 0.24 * (z_k + 2.2) / 4.4, 0.76, 1.0)[:, None]
        src_col = decal_rgb[iy[keep], ix[keep]] * sh
        dst_col = img[ry_i, rx_i].astype(np.float32)
        img[ry_i, rx_i] = np.clip(dst_col * (1.0 - a_k) + src_col * a_k, 0.0, 255.0).astype(np.uint8)


_CELL_Z_BUF = np.empty(ROWS * COLS, dtype=np.float32)


def draw_snow(img, snow, angle, alpha=1.0):
    """Overlay small white 2x2 snow dots on top of an HxWx3 uint8 image."""
    sx, sy, sz = project(snow, angle)
    sx, sy = sx.astype(np.int32), sy.astype(np.int32)
    v = (255 * np.clip(0.5 + 0.5 * (sz + 2.2) / 4.4, 0.5, 1.0)).astype(np.float32)
    if alpha >= 0.99:
        v8 = v.astype(np.uint8)
        for dx in (0, 1):
            for dy in (0, 1):
                m = (sx + dx >= 0) & (sx + dx < W) & (sy + dy >= 0) & (sy + dy < H)
                img[(sy + dy)[m], (sx + dx)[m]] = v8[m, None]
    else:
        a = np.float32(alpha)
        inv = np.float32(1.0 - alpha)
        for dx in (0, 1):
            for dy in (0, 1):
                m = (sx + dx >= 0) & (sx + dx < W) & (sy + dy >= 0) & (sy + dy < H)
                yy, xx = (sy + dy)[m], (sx + dx)[m]
                img[yy, xx] = (img[yy, xx] * inv + v[m, None] * a).astype(np.uint8)


def render_tree_core(scene, t, angle, target=None, decal_opacity=1.0):
    """Render the Christmas tree + gift-box decals without falling snow."""
    vis = np.nonzero(scene.t0 <= t)[0]
    cam = to_camera(scene.pos[vis], angle)
    sx, sy, cz = project_cam(cam)
    img = rasterize_cells(
        sx, sy, cz, scene.col[vis], scene.gid[vis], shade_blend=0.0, cell_z_out=_CELL_Z_BUF,
    )
    if target is not None and decal_opacity > 0.01:
        draw_gift_decals(
            img, _CELL_Z_BUF.reshape(ROWS, COLS), scene.gift_faces,
            target, angle, t, opacity=decal_opacity,
        )
    return img


def render_tree(scene, snow, t, angle, target=None, decal_opacity=1.0):
    """Render the Christmas tree scene at build time t and rotation angle."""
    img = render_tree_core(scene, t, angle, target=target, decal_opacity=decal_opacity)
    draw_snow(img, snow, angle)
    return img


# ------------------------------------------------------- target logo --------
class ImageTarget:
    """Precomputed crisp logo layer + cropped foreground emblem for gift decals."""

    def __init__(self, img_rgb, alpha_map=None, is_transparent_bg=False):
        self.rgb = img_rgb.astype(np.uint8)
        self.rgb_f = self.rgb.astype(np.float32)
        self.alpha_map: np.ndarray | None = alpha_map
        self.is_transparent_bg = is_transparent_bg

        # Extract cropped, de-fringed foreground emblem for gift-box decals
        self.decal_rgb: np.ndarray | None = None
        self.decal_alpha: np.ndarray | None = None
        if is_transparent_bg and alpha_map is not None:
            fg_m = alpha_map > 0.08
            if np.any(fg_m):
                ys, xs = np.nonzero(fg_m)
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                crop_a = alpha_map[y0:y1, x0:x1].astype(np.float32)
                crop_rgb = self.rgb_f[y0:y1, x0:x1]
                denom = np.maximum(crop_a[..., None], np.float32(0.08))
                self.decal_rgb = np.clip(crop_rgb / denom, 0.0, 255.0).astype(np.float32)
                self.decal_alpha = crop_a
            return

        corner_bg = np.mean(
            [self.rgb_f[0, 0], self.rgb_f[0, -1], self.rgb_f[-1, 0], self.rgb_f[-1, -1]], axis=0
        )
        px_diff = np.linalg.norm(self.rgb_f - corner_bg[None, None, :], axis=2)
        max_diff = float(px_diff.max())
        if max_diff > 40.0:
            raw_a = np.clip((px_diff - 18.0) / (max_diff * 0.82), 0.0, 1.0).astype(np.float32)
            fg_m = raw_a > 0.15
            frac = float(fg_m.mean())
            if 0.002 < frac < 0.85:
                ys, xs = np.nonzero(fg_m)
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                crop_a = raw_a[y0:y1, x0:x1]
                crop_rgb = self.rgb_f[y0:y1, x0:x1]
                denom = np.maximum(crop_a[..., None], np.float32(0.08))
                unpremul = (crop_rgb - corner_bg[None, None, :] * (1.0 - crop_a[..., None])) / denom
                self.decal_rgb = np.clip(unpremul, 0.0, 255.0).astype(np.float32)
                self.decal_alpha = crop_a
            else:
                self.decal_rgb = self.rgb_f
                self.decal_alpha = np.ones((H, W), dtype=np.float32)


def render_fade(scene, snow, target, angle, tree_alpha, logo_alpha, snow_alpha):
    """Render a smooth fade transition between the Christmas tree and target logo."""
    if tree_alpha > 0.004:
        tree_img = render_tree_core(scene, scene.build_done + 1.0, angle, target=target)
        buf = tree_img.astype(np.float32) * np.float32(tree_alpha)
    else:
        buf = np.zeros((H, W, 3), dtype=np.float32)

    if target is not None and logo_alpha > 0.004:
        la = np.float32(logo_alpha)
        if target.is_transparent_bg and target.alpha_map is not None:
            a = target.alpha_map * la
            buf = buf * (np.float32(1.0) - a[..., None]) + target.rgb_f * la
        else:
            buf = buf * (np.float32(1.0) - la) + target.rgb_f * la

    img = np.clip(buf, 0.0, 255.0).astype(np.uint8)
    draw_snow(img, snow, angle, alpha=snow_alpha)
    return img


def render_image_hold(target, snow, angle):
    """Render the crisp target logo over pure black with gentle falling snow."""
    img = target.rgb.copy()
    draw_snow(img, snow, angle, alpha=0.82)
    return img


@dataclass
class AppState:
    phase: str = "BUILD"      # BUILD -> TREE_HOLD -> FADE_TO_IMG -> IMG_HOLD -> FADE_TO_TREE -> TREE_HOLD
    t: float = 0.0            # elapsed time within current phase (or build time during BUILD)
    snow_t: float = 0.0
    angle: float = 0.0
    cycle: int = 0
    paused: bool = False
    last: float = 0.0


# --------------------------------------------------------------- main loop --
def resolve_image_path():
    if len(sys.argv) > 1:
        return sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, DEFAULT_IMAGE)


def main():
    import tkinter as tk

    scene = build_scene()
    snow = np.stack([rng.uniform(-3, 3, NSNOW), rng.uniform(BASE_Y, 2.4, NSNOW),
                     rng.uniform(-3, 3, NSNOW)], 1).astype(np.float32)
    fall = rng.uniform(.25, .7, NSNOW).astype(np.float32)
    phase = rng.uniform(0, 6.28, NSNOW).astype(np.float32)

    root = tk.Tk()
    root.title("Christmas Tree")
    root.resizable(False, False)
    canvas = tk.Canvas(root, width=W, height=H, bg="black", highlightthickness=0)
    canvas.pack()
    photo = tk.PhotoImage(width=W, height=H)
    canvas.create_image(0, 0, image=photo, anchor="nw")

    img_path = resolve_image_path()
    loaded = load_target_image(img_path, tk_root=root)
    target = ImageTarget(*loaded) if loaded is not None else None

    state = AppState(last=time.time())

    def jump_next_phase():
        if target is None:
            state.t = 0.0
            return
        ph = state.phase
        if ph == "BUILD":
            state.phase = "TREE_HOLD"
            state.t = 0.0
        elif ph == "TREE_HOLD":
            state.phase = "FADE_TO_IMG"
            state.t = 0.0
        elif ph == "FADE_TO_IMG":
            state.phase = "IMG_HOLD"
            state.t = 0.0
        elif ph == "IMG_HOLD":
            state.phase = "FADE_TO_TREE"
            state.t = 0.0
        elif ph == "FADE_TO_TREE":
            state.cycle += 1
            state.phase = "TREE_HOLD"
            state.t = 0.0

    def key(e):
        k = e.keysym.lower()
        if e.keysym == "Escape":
            root.destroy()
        elif e.keysym == "space":
            state.paused = not state.paused
        elif k == "r":
            state.phase = "BUILD"
            state.t = 0.0
            state.cycle = 0
        elif k in ("n", "right"):
            jump_next_phase()

    root.bind("<Key>", key)

    def next_frame_image() -> np.ndarray:
        ph = state.phase
        if ph == "BUILD":
            build_t = state.t
            if build_t >= scene.build_done and target is not None:
                state.phase = "TREE_HOLD"
                state.t = 0.0
            return render_tree(scene, snow, build_t, state.angle, target=target)

        if target is None:
            return render_tree(scene, snow, scene.build_done + 1.0, state.angle)

        if ph == "TREE_HOLD":
            if state.t < TREE_HOLD_SEC:
                return render_tree(scene, snow, scene.build_done + 1.0, state.angle, target=target)
            state.phase = "FADE_TO_IMG"
            state.t = 0.0
            ph = "FADE_TO_IMG"

        if ph == "FADE_TO_IMG":
            if state.t < FADE_TO_IMG_SEC:
                p = state.t / FADE_TO_IMG_SEC
                tree_alpha = 1.0 - smoothstep(p / 0.55)
                logo_alpha = smoothstep((p - 0.40) / 0.60)
                snow_alpha = 1.0 - 0.18 * smoothstep(p)
                return render_fade(scene, snow, target, state.angle, tree_alpha, logo_alpha, snow_alpha)
            state.phase = "IMG_HOLD"
            state.t = 0.0
            ph = "IMG_HOLD"

        if ph == "IMG_HOLD":
            if state.t < IMG_HOLD_SEC:
                return render_image_hold(target, snow, state.angle)
            state.phase = "FADE_TO_TREE"
            state.t = 0.0
            ph = "FADE_TO_TREE"

        if ph == "FADE_TO_TREE":
            if state.t < FADE_TO_TREE_SEC:
                p = state.t / FADE_TO_TREE_SEC
                logo_alpha = 1.0 - smoothstep(p / 0.55)
                tree_alpha = smoothstep((p - 0.40) / 0.60)
                snow_alpha = 0.82 + 0.18 * smoothstep(p)
                return render_fade(scene, snow, target, state.angle, tree_alpha, logo_alpha, snow_alpha)
            state.cycle += 1
            state.phase = "TREE_HOLD"
            state.t = 0.0
            return render_tree(scene, snow, scene.build_done + 1.0, state.angle, target=target)

        return render_tree(scene, snow, scene.build_done + 1.0, state.angle, target=target)

    def frame():
        start = time.time()
        dt, state.last = min(start - state.last, 0.1), start
        if state.paused:
            dt = 0.0

        state.t += dt
        state.snow_t += dt
        # Rotate tree continuously whenever the tree is visible or fading
        if state.phase in ("BUILD", "TREE_HOLD", "FADE_TO_IMG", "FADE_TO_TREE"):
            state.angle += dt * 0.5

        # Update falling snow
        snow[:, 1] -= fall * dt
        snow[:, 0] += np.sin(state.snow_t * 1.3 + phase) * .15 * dt
        gone = snow[:, 1] < BASE_Y
        if np.any(gone):
            snow[gone, 1] = 2.4
            snow[gone, 0] = rng.uniform(-3, 3, int(gone.sum()))

        img = next_frame_image()
        photo.configure(data=b"P6 %d %d 255\n" % (W, H) + img.tobytes())
        root.after(max(1, int(1000 / 30 - (time.time() - start) * 1000)), frame)   # aim for 30 fps

    frame()
    root.mainloop()


if __name__ == "__main__":
    main()
