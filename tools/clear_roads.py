"""Nothing people have built stands in a road.

Run last, after make_steads.py. Measures every building, stall, well, fire and lamp in land.json and wide.json against the middle of
every road and street, and sets whatever stands in the way down on the nearest free ground, looking the way it did. With --check it only
tells. Reads and writes game/assets/land/: land.json, wide.json and map.jpg.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

LAND = Path(__file__).resolve().parent.parent / "game/assets/land"
# What a thing covers up to the height of a rider's head, with eaves, steps and balcony: left, right, back, front (from the models)
SIZE = {"house_a": (-4.3, 4.3, -3.5, 4.5), "house_b": (-4.2, 4.2, -4.0, 4.3), "house_c": (-5.0, 5.0, -3.8, 4.8), "house_d": (-3.8, 3.8, -4.0, 5.0), "inn": (-6.8, 6.8, -4.8, 5.8),
        "manor": (-7.8, 7.8, -5.3, 6.3), "church": (-5.1, 5.1, -11.6, 10.8), "smithy": (-4.4, 4.4, -3.7, 3.7), "farm": (-5.4, 5.4, -4.5, 4.8), "ruin": (-5.9, 4.9, -3.2, 3.2),
        "town_ruin": (-4.3, 4.3, -3.2, 3.6), "abbey": (-8.5, 8.4, -18.8, 21.4), "shrine": (-1.9, 1.6, -2.0, 2.0), "stall_0": (-1.6, 1.6, -1.0, 1.4), "stall_1": (-1.6, 1.6, -1.0, 1.4),
        "stall_2": (-1.6, 1.6, -1.0, 1.4), "well": (-1.4, 1.4, -1.2, 1.2), "tent": (-1.4, 1.4, -1.7, 1.7), "fence": (-2.1, 2.1, -.1, .1), "stone_wall": (-2.1, 2.1, -.3, .3),
        "palisade": (-2.0, 2.0, -.2, .2), "woodpile": (-1.4, 1.4, -.5, .5), "fire": (-1.6, 1.6, -1.6, 1.6),
        "wooden_barrels_01": (-1.0, 1.0, -1.0, 1.0)}
# The walls of a town and of the fortress: they stand at their gates on purpose
FIXED = {"modular_fort_01", "stone_fire_pit"}
FREE, SMALL = 2.2, 1.5          # metres from the middle of the road to a building, and to a lamp or a barrel


def fine(p, step=.5):
    p = np.array(p, float)[:, :2]
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.arange(0, t[-1] + .01, step)
    return np.c_[np.interp(s, t, p[:, 0]), np.interp(s, t, p[:, 1])]


def box(name):
    return SIZE.get(name, (-.4, .4, -.4, .4))


def gap(name, x, z, turn, tree):
    """From the edge of the thing to the nearest of the points; below 0 it lies inside."""
    a, b, c, d = box(name)
    near = tree.query_ball_point([x, z], math.hypot(max(-a, b), max(-c, d)) + 5)
    if not near:
        return 5.0
    p = tree.data[near] - (x, z)
    u, v = p @ (math.cos(turn), -math.sin(turn)), p @ (math.sin(turn), math.cos(turn))
    u, v = np.maximum(a - u, u - b), np.maximum(c - v, v - d)
    return float((np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0)).min())


def floor(name, x, z, turn, more=0.0, front=0.0):
    """The thing's own ground as points half a metre apart."""
    a, b, c, d = box(name)
    u, v = np.meshgrid(np.linspace(a - more, b + more, max(int((b - a + 2 * more) * 2), 2)), np.linspace(c - more, d + more + front, max(int((d - c + 2 * more + front) * 2), 2)))
    return np.c_[x + u.ravel() * math.cos(turn) + v.ravel() * math.sin(turn), z - u.ravel() * math.sin(turn) + v.ravel() * math.cos(turn)]


def clear(rows, tree, trees, level, taken, only):
    """rows: [name, x, z, turn, setter]. Moves those that stand in a road; gives back what was moved."""
    moved = []
    for i, (name, x, z, turn, put) in enumerate(rows):
        want = FREE if name in SIZE and name not in ("fence", "stone_wall", "palisade", "woodpile", "wooden_barrels_01") else SMALL
        if name in FIXED or gap(name, x, z, turn, tree) >= want - .05:
            continue
        if only:
            moved.append((name, x, z, None, None))
            continue
        house = want == FREE and name not in ("fire", "well", "shrine")
        near = [r for j, r in enumerate(rows) if j != i and math.dist((r[1], r[2]), (x, z)) < 45]
        spots = sorted((r, k) for r in np.arange(.5, 26, .5) for k in range(max(int(r * 6), 8)))
        for r, k in spots:
            a, b = x + r * math.sin(k / max(int(r * 6), 8) * math.tau), z + r * math.cos(k / max(int(r * 6), 8) * math.tau)
            if gap(name, a, b, turn, tree) < want:
                continue
            own = floor(name, a, b, turn, .5, 1.6 if house else 0.0)
            if np.ptp(level(own[:, 0], own[:, 1])) > (.6 if want == FREE else 1.0) or trees is not None and trees.query(own)[0].min() < 1.3 or taken.query([a, b])[0] < (9 if house else 4):
                continue
            mine = cKDTree(own)
            if any(math.dist((o[1], o[2]), (a, b)) < 30 and mine.query(floor(*o[:4]))[0].min() < .45 for o in near):
                continue
            rows[i] = [name, a, b, turn, put]
            put(round(a, 2), round(b, 2))
            moved.append((name, x, z, round(a, 2), round(b, 2)))
            break
        else:
            sys.exit(f"no room for {name} at {x}, {z}")
    return moved


def redraw(moved, land):
    """The map of the valley shows a house as a dark square (make_land.py): out with the old ones, in with the new."""
    im = np.array(Image.open(LAND / "map.jpg").convert("RGB"))
    k = len(im) / 1537
    px = lambda v: (v + 768) * k
    z, x = np.mgrid[0:len(im), 0:len(im)]
    on = cKDTree(np.vstack([fine(r) for r in land["paths"]])).query(np.c_[x.ravel() / k - 768, z.ravel() / k - 768])[0].reshape(x.shape) < 2.6
    old = np.zeros(on.shape, bool)
    for _, name, a, b, *_ in moved:
        old |= (np.abs(x + .5 - px(a)) < 5.2 * k) & (np.abs(z + .5 - px(b)) < 5.2 * k)
    # What lay under them is what lies beside them: road where the road runs, snow elsewhere
    for part in (on, ~on):
        good, bad = np.argwhere(part & ~old), np.argwhere(part & old)
        if len(bad):
            near = good[cKDTree(good).query(bad, 6)[1]]
            im[bad[:, 0], bad[:, 1]] = im[near[..., 0], near[..., 1]].mean(1)
    for _, name, _, _, a, b in moved:
        im[(np.abs(x + .5 - px(a)) < 4 * k) & (np.abs(z + .5 - px(b)) < 4 * k)] = (62, 40, 32)
    Image.fromarray(im).save(LAND / "map.jpg", quality=92)


def main():
    only = "--check" in sys.argv
    land, wide = (json.loads((LAND / f).read_text("utf8")) for f in ("land.json", "wide.json"))
    n = 1537
    h = np.fromfile(LAND / "height.bin", "<f4").reshape(-1, n, n)[0]
    far = np.fromfile(LAND / "wide_h.bin", "<f2").reshape(3841, 1281)
    near_ = lambda x, z: h[np.clip(np.round(z + 768).astype(int), 0, n - 1), np.clip(np.round(x + 768).astype(int), 0, n - 1)]
    far_ = lambda x, z: far[np.round((z + 15360) / 8).astype(int), np.round((x + 5120) / 8).astype(int)].astype(float)
    trees = cKDTree(np.fromfile(LAND / "trees.bin", "<f4").reshape(-1, 6)[:, [0, 2]])
    # Where the horse dealers, the coachmen and the smuggler wait (stable.gd, coach.gd, smuggler.gd)
    taken = cKDTree([(27.4, 244.3), (22.0, 247.5), (-220, 2407.7), (1041.8, 5118.4), (2239.5, 8818.3), (597.5, -2784.7), (3363.3, 376.2), (5.9, 361.7), (-352.1, 2605.1), (845.3, 5070.7), (2245.3, 8984.3),
                     (805.8, -2762.2), (3364.1, 356.5), (-39.3, 259.3), (-359.7, 2583.5), (950.8, 5350.6), (2233.9, 8868.7), (642.8, -2584.7), (3248.4, 218.7)])
    roads = [fine(r) for r in wide["roads"]] + [fine(r) for r in land["paths"]]
    moved = []

    def stand(row, x="", z=3):
        """Sets a row of land.json down: its height goes with it, and the bell of a shrine too."""
        def put(a, b):
            for s in land["shrines"]:
                if row[0] == "shrine" and (s[1], s[3]) == (row[1], row[3]):
                    s[1], s[2], s[3] = a, round(float(near_(np.array(a), np.array(b))), 2), b
            row[2] = round(row[2] + float(near_(np.array(a), np.array(b)) - near_(np.array(row[1]), np.array(row[3]))), 2)
            row[1], row[3] = a, b
        return put
    # The square of Kaltental and the fires of the camps are places, not roads through them
    rows = [[b[0], b[1], b[3], b[4], stand(b)] for b in land["buildings"] + land["props"]]
    moved += [("Kaltental", *m) for m in clear(rows, cKDTree(np.vstack(roads)), trees, near_, taken, only)]
    for p in wide["places"]:
        # The last two of a city are the ways between the stalls of its market (make_towns.py), and no streets
        lanes = p[8][:-2] if p[5] == "city" else p[8]
        streets = [fine(r) for r in lanes if len(r) > 1]
        tree = cKDTree(np.vstack([r for r in roads + streets if np.hypot(*(r - (p[1], p[3])).T).min() < p[4] + 40]))

        def put_in(row):
            def put(a, b):
                row[1], row[2] = a, b
            return put
        moved += [(p[0], *m) for m in clear([[b[0], b[1], b[2], b[3], put_in(b)] for b in p[6]], tree, None, far_, taken, only)]
    for place, name, x, z, a, b in moved:
        print(place.encode("ascii", "replace").decode(), name, (round(x, 1), round(z, 1)), "stands in a road" if a is None else f"-> ({a}, {b}), {math.dist((x, z), (a, b)):.1f} m")
    print(len(moved), "in a road" if only else "moved")
    if not only:
        houses = [m for m in moved if m[0] == "Kaltental" and m[1].startswith("house")]
        if houses:
            redraw(houses, land)
        (LAND / "land.json").write_text(json.dumps(land), "utf8")
        (LAND / "wide.json").write_text(json.dumps(wide, ensure_ascii=True, separators=(",", ":")), "utf8")
    sys.exit(1 if only and moved else 0)


main()
