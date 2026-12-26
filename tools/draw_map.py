"""Draws the map of the valley, map.jpg, in the same hand as make_steads.py draws the country round it: slopes, single firs, water,
roads with an edge, houses as they stand. Run after make_steads.py; clear_roads.py runs it again when it has moved something.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

LAND = Path(__file__).resolve().parent.parent / "game/assets/land"
N, SIDE = 2048, 1536.0
K = N / SIDE                    # points to the metre
WIDE = 4.0                      # metres to a point of wide_map.jpg
FIR = 15.0                      # one drawn tree to so many metres
HOUSES = {"house_a": (9, 8), "house_b": (8, 8), "house_c": (10, 8), "house_d": (8, 9), "inn": (14, 11), "manor": (16, 12), "church": (10, 22), "abbey": (17, 40), "farm": (11, 9), "smithy": (9, 7)}


def draw():
    land, wide = (json.loads((LAND / f).read_text("utf8")) for f in ("land.json", "wide.json"))
    h = np.fromfile(LAND / "height.bin", "<f4").reshape(-1, 1537, 1537)[0]
    z, x = (np.mgrid[0:N, 0:N] + .5) / K
    at = lambda a: map_coordinates(a, [z, x], order=1, mode="nearest")
    g = gaussian_filter(h, 1.6)
    light = at(.72 - .30 * np.tanh((np.gradient(g, axis=1) * .62 + np.gradient(g, axis=0) * .5) * 1.1))
    wet = at(np.array(Image.open(LAND / "mask.png"))[..., 2].astype("f4")) > .6 * 255       # blue: the lake, 0.6 at its shore
    big = Image.new("L", (N, N))
    pen = ImageDraw.Draw(big)
    roads = [np.array(r)[:, :2] for r in land["paths"] + wide["roads"]]
    for i, r in enumerate(roads):
        # The lists leave out the last few metres before another road
        others = np.vstack(roads[:i] + roads[i + 1:])
        for end in (0, -1):
            gap = np.hypot(*(others - r[end]).T)
            if .5 < gap.min() < 30:
                r = np.vstack([others[gap.argmin()], r] if end == 0 else [r, others[gap.argmin()]])
        pen.line([tuple((p + SIDE / 2) * K) for p in r], 255, 1)
    far = distance_transform_edt(np.array(big) < 128) / K
    m = light * 215
    # Firs: where trees stand, one to a cell, the same shape as on the other sheet
    trees = np.fromfile(LAND / "trees.bin", "<f4").reshape(-1, 6)
    trees = trees[np.abs(trees[:, [0, 2]]).max(1) < SIDE / 2 - 8]
    _, one = np.unique((trees[:, [0, 2]] // FIR).astype(int), axis=0, return_index=True)
    s = 4
    firs = Image.new("L", (N * s // 2, N * s // 2))
    pen, q = ImageDraw.Draw(firs), K * s / 2
    for t in trees[one][np.argsort(trees[one][:, 2])]:
        a, b = (t[0] + SIDE / 2) * q, (t[2] + SIDE / 2) * q
        if far[int(b / q * K), int(a / q * K)] < 7 or wet[int(b / q * K), int(a / q * K)]:
            continue
        w = 4.4 * q * (.85 + .3 * (t[3] % 1))
        for k, (top, low, half) in enumerate(((-1.25, -.35, .42), (-.75, .25, .62), (-.2, .85, .82))):
            pen.polygon([(a, b + top * w), (a - half * w, b + low * w), (a + half * w, b + low * w)], 200)
            pen.polygon([(a, b + top * w), (a + half * w * .1, b + low * w), (a + half * w, b + low * w)], 255)
        pen.rectangle([a - .1 * w, b + .85 * w, a + .1 * w, b + 1.15 * w], 255)
    m *= 1 - np.array(firs.resize((N, N), Image.LANCZOS)) / 255 * .66
    m = np.repeat(m[..., None], 3, 2)
    m[wet] = (120, 146, 162)
    path = np.clip((4.6 - far) * K, 0, 1)[..., None]
    m = m * (1 - path * .70)
    path = np.clip((2.9 - far) * K, 0, 1)[..., None]
    m = m * (1 - path) + np.array([226, 214, 190]) * path
    roofs = Image.new("L", (N * 2, N * 2))
    pen = ImageDraw.Draw(roofs)
    for b in land["buildings"]:
        if b[0] in HOUSES:
            u, v = (e / 2 for e in HOUSES[b[0]])
            c, d = np.cos(b[4]), np.sin(b[4])
            pen.polygon([((b[1] + i * u * c + j * v * d + SIDE / 2) * K * 2, (b[3] - i * u * d + j * v * c + SIDE / 2) * K * 2) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 255)
    roofs = np.array(roofs.resize((N, N), Image.LANCZOS))[..., None] / 255
    m = m * (1 - roofs) + np.array([48, 32, 26]) * roofs
    # Towards its edges it becomes the other sheet
    w = np.array(Image.open(LAND / "wide_map.jpg").convert("RGB")).astype("f4")
    where = [(z - SIDE / 2 + 15360) / WIDE - .5, (x - SIDE / 2 + 5120) / WIDE - .5]
    w = np.stack([map_coordinates(w[..., i], where, order=1) for i in range(3)], 2)
    edge = np.clip(np.minimum(np.minimum(x, SIDE - x), np.minimum(z, SIDE - z)) / 110, 0, 1)[..., None]
    edge = edge * edge * (3 - 2 * edge)
    Image.fromarray(np.clip(w * (1 - edge) + m * edge, 0, 255).astype("u1")).save(LAND / "map.jpg", quality=90)


if __name__ == "__main__":
    draw()
