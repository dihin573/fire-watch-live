"""Hot pixels seen by Himawari-9 in the last 24 hours -> site/himawari.json.   Needs numpy.
Usage: python update_himawari.py [--until 2026-03-28T18:00] [--out x.json]      times are Thai time
Works on from the previous site/himawari.json when it is there, so an hourly run only reads the new images.
"""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import himawari as H
from update import BOX, district

HOURS, STEP, TH = 24, timedelta(minutes=10), timedelta(hours=7)
iso = lambda t: (t + TH).isoformat(timespec="minutes")        # stored in Thai time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until")
    ap.add_argument("--out")
    a = ap.parse_args()
    f = Path(a.out or Path(__file__).parent / "site" / "himawari.json")
    now = datetime.fromisoformat(a.until) - TH if a.until else datetime.now(timezone.utc).replace(tzinfo=None)
    last = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0) - STEP
    want = [last - k * STEP for k in range(HOURS * 6)][::-1]
    old = {}
    if f.exists():
        try:
            old = json.loads(f.read_text(encoding="utf-8"))["images"]
        except Exception as e:
            print("previous file not usable, starting again:", e)
    images = {iso(t): old[iso(t)] for t in want if iso(t) in old}
    todo = [t for t in want if iso(t) not in images]
    with ThreadPoolExecutor(5) as ex:
        got = list(ex.map(H.scene, todo))
    area = None
    for t, s in zip(todo, got):
        if s is None:
            continue
        t7, t14, lon, lat = s
        if area is None:
            area = np.full(lon.shape, -1)
            for i, j in zip(*np.nonzero((lon > BOX[0]) & (lon < BOX[2]) & (lat > BOX[1]) & (lat < BOX[3]))):
                area[i, j] = district(float(lon[i, j]), float(lat[i, j]))
        m, k, clear = H.hot(t7, t14, t)
        inside = area >= 0
        keep = m & H.grow(inside)         # one pixel past the border too: it can confirm a neighbour inside
        # an image is kept as its cloud share and its hot pixels: row, column, district (-1 outside), lon, lat, K above the surroundings
        images[iso(t)] = [round(100 * float((~clear)[inside].mean())),
                          [[int(i), int(j), int(area[i, j]), round(float(lon[i, j]), 3), round(float(lat[i, j]), 3), round(float(k[i, j]), 1)] for i, j in zip(*np.nonzero(keep))]]
    if not images:
        sys.exit("no Himawari images in the last 24 hours")
    spots = {}
    use = {t: v[1] for t, v in images.items() if not H.silent(datetime.fromisoformat(t) - TH)}
    hot = {t: {(q[0], q[1]) for q in v} for t, v in use.items()}
    for t in sorted(use):
        d = datetime.fromisoformat(t)
        near = set().union(*(hot.get((d + s).isoformat(timespec="minutes"), set()) for s in (-STEP, STEP)))
        for i, j, p, x, y, k in use[t]:
            if p >= 0 and any((i + a, j + b) in near for a in (-1, 0, 1) for b in (-1, 0, 1)):
                q = spots.setdefault((i, j), [p, x, y, t, t, 0, 0.0])
                q[4], q[5], q[6] = t, q[5] + 1, max(q[6], k)
    newest = max(images)
    out = dict(checked=iso(now), newest=newest, cloud=images[newest][0], count=len(images), spots=sorted(spots.values(), key=lambda q: (q[4], q[5]), reverse=True), images=images)
    f.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("newest image", newest, "| new images", sum(s is not None for s in got), "of", len(todo), "| hot places in 24 h:", len(spots), "| cloud", out["cloud"], "%")


if __name__ == "__main__":
    main()
