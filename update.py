"""Fetch the newest VIIRS hotspots from NASA GIBS (public, no login) and list which fire groups are hot and which have gone silent.

Standard library only.   Usage: python update.py            normal run: refreshes site/live.json and archive/hotspots_YYYY.csv
                                python update.py --until 2026-03-20T18:00 --out x.json      rehearsal on a past date, archive untouched
Rules are the project's own: half-day slots (night pass / afternoon pass, Thai time), hotspots linked within 1 km form a group,
a group is silent when no heat was seen within 1 km of any of its hotspots in every later slot.
"""
import argparse, csv, json, math, struct, sys, time, urllib.error, urllib.request, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).parent
SATS = ["NOAA20", "NOAA21"]           # NASA ended Suomi NPP fire data on 2 Nov 2026
KEEP = 10                             # days shown, the longest silence the study tested
BOX = (97.2, 17.0, 100.4, 20.3)
WIDE = (94.0, 12.0, 104.0, 24.0)      # only to know how far NASA has got: a quiet pass here still shows heat somewhere around
KY = 111.32
KX = KY * math.cos(math.radians(18.8))
TH = timezone(timedelta(hours=7))
COLS = ["date_utc", "time_utc", "satellite", "lat", "lon", "frp_mw", "confidence"]


# ---- vector tile reader
def varint(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 127) << s
        s += 7
        if c < 128:
            return v, i


def fields(b):
    i = 0
    while i < len(b):
        k, i = varint(b, i)
        w = k & 7
        if w == 0:
            v, i = varint(b, i)
        else:
            if w == 2:
                n, i = varint(b, i)
            else:
                n = 8 if w == 1 else 4
            v, i = b[i:i + n], i + n
        yield k >> 3, v


def value(b):
    for f, v in fields(b):
        return v.decode() if f == 1 else struct.unpack("<f", v)[0] if f == 2 else struct.unpack("<d", v)[0] if f == 3 else (v >> 1) ^ -(v & 1) if f == 6 else v


def features(b):
    for f, layer in fields(b):
        if f != 3:
            continue
        keys, vals, feats = [], [], []
        for g, v in fields(layer):
            if g == 3:
                keys.append(v.decode())
            elif g == 4:
                vals.append(value(v))
            elif g == 2:
                feats.append(v)
        for ft in feats:
            for g, v in fields(ft):
                if g == 2:
                    i, t = 0, []
                    while i < len(v):
                        n, i = varint(v, i)
                        t.append(n)
                    yield {keys[a]: vals[c] for a, c in zip(t[::2], t[1::2])}


def tile(job):
    """hotspots of one tile, or None when NASA has no such tile; any other trouble stops the run so old data stays up"""
    sat, day, r, c = job
    u = f"https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/VIIRS_{sat}_Thermal_Anomalies_375m_All/default/{day}/500m/5/{r}/{c}.mvt"
    for n in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"Accept-Encoding": "identity"}), timeout=60) as h:
                b = h.read()
            b = zlib.decompress(b, 47) if b[:2] == b"\x1f\x8b" else b
            return job, [(q["ACQ_DATE"], str(q["ACQ_TIME"]).replace(":", "").zfill(4), sat, round(q["LATITUDE"], 5), round(q["LONGITUDE"], 5),
                          round(float(q["FRP"]), 2), str(q["CONFIDENCE"])[0].lower())
                         for q in features(b) if WIDE[1] <= q["LATITUDE"] <= WIDE[3] and WIDE[0] <= q["LONGITUDE"] <= WIDE[2]]
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return job, None
            err = e
        except Exception as e:
            err = e
        time.sleep(3 * (n + 1))
    sys.exit(f"could not read {job}: {err}")


# ---- places
def inside(ring, x, y):
    c, j = False, len(ring) - 1
    for i in range(len(ring)):
        (a, b), (p, q) = ring[i], ring[j]
        if (b > y) != (q > y) and x < (p - a) * (y - b) / (q - b) + a:
            c = not c
        j = i
    return c


AREAS = json.loads((ROOT / "site" / "districts.json").read_text(encoding="utf-8"))
LIM = [[(min(p[0] for p in r), max(p[0] for p in r), min(p[1] for p in r), max(p[1] for p in r)) for r in d[3]] for d in AREAS]


def district(x, y):
    for k, d in enumerate(AREAS):
        for r, (a, b, c, e) in zip(d[3], LIM[k]):
            if a <= x <= b and c <= y <= e and inside(r, x, y):
                return k
    return -1


# ---- groups
def grid(pts):
    g = defaultdict(list)
    for n, p in enumerate(pts):
        g[int(p[0] // 1), int(p[1] // 1)].append(n)
    return g


def close(p, pts, g):
    cx, cy = int(p[0] // 1), int(p[1] // 1)
    for i in (cx - 1, cx, cx + 1):
        for j in (cy - 1, cy, cy + 1):
            for n in g.get((i, j), ()):
                if (pts[n][0] - p[0]) ** 2 + (pts[n][1] - p[1]) ** 2 <= 1:
                    yield n


def groups(pts):
    g, seen, out = grid(pts), [False] * len(pts), []
    for a in range(len(pts)):
        if seen[a]:
            continue
        seen[a], todo, own = True, [a], []
        while todo:
            n = todo.pop()
            own.append(n)
            for m in close(pts[n], pts, g):
                if not seen[m]:
                    seen[m] = True
                    todo.append(m)
        out.append(own)
    return out


def thai(h):
    return datetime.strptime(h[0] + h[1], "%Y-%m-%d%H%M") + timedelta(hours=7)


def slot(t):
    return t.toordinal() * 2 + (t.hour >= 8)


def here(h):
    return BOX[1] <= h[3] <= BOX[3] and BOX[0] <= h[4] <= BOX[2]


def build(hot, now, have):
    """hot: hotspots of the last days; now: Thai time without zone; have: {(sat, day)} that NASA has tiles for"""
    rows = sorted((h for h in hot if thai(h) <= now), key=lambda h: (thai(h), h[2], h[3], h[4]))
    upto = max((thai(h) for h in rows), default=now - timedelta(KEEP))
    newest = slot(upto)                  # newest slot NASA has data for
    rows = [h for h in rows if here(h)]
    first = newest - 2 * KEEP
    by = defaultdict(list)
    for h in rows:
        t = thai(h)
        if slot(t) >= first:
            by[slot(t)].append((h[4] * KX, h[3] * KY, t, h))
    grids = {s: grid(p) for s, p in by.items()}
    out, points = [], []
    for s in sorted(by):
        own = {}
        for g in groups(by[s]):
            pts = [by[s][n] for n in g]
            x, y = sum(p[0] for p in pts) / len(pts) / KX, sum(p[1] for p in pts) / len(pts) / KY
            again = any(next(close(p, by[z], grids[z]), None) is not None for z in by if z > s for p in pts)
            d = district(x, y)
            if d < 0:                    # centre just outside: take the district that holds a member
                d = next((k for k in (district(p[3][4], p[3][3]) for p in pts) if k >= 0), -1)
            if d >= 0 and not again:
                last = max(p[2] for p in pts)
                out.append([d, round(x, 4), round(y, 4), len(pts), round(sum(p[3][5] for p in pts), 1), last.isoformat(timespec="minutes"), newest - s])
    for s in sorted(by):
        for _, _, t, h in by[s]:
            d = district(h[4], h[3])
            if d >= 0:
                points.append([d, round(h[4], 4), round(h[3], 4), h[5], "lnh".index(h[6]) if h[6] in "lnh" else 1, t.isoformat(timespec="minutes"), h[2]])
    out.sort(key=lambda g: (g[6], -g[4]))
    days = [(now - timedelta(k)).date().isoformat() for k in range(KEEP, -1, -1)]
    return dict(checked=now.isoformat(timespec="minutes"), newest=upto.isoformat(timespec="minutes"),
                days=days, satellites={s: max((d for q, d in have if q == s), default=None) for s in SATS}, groups=out, points=points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until")
    ap.add_argument("--out")
    ap.add_argument("--sats", help="rehearsal only, e.g. SNPP,NOAA20")
    a = ap.parse_args()
    if a.sats:
        SATS[:] = a.sats.split(",")
    now = datetime.fromisoformat(a.until) if a.until else datetime.now(TH).replace(tzinfo=None)
    utc = (now - timedelta(hours=7)).date()
    days = [(utc - timedelta(k)).isoformat() for k in range(KEEP + 1, -1, -1)]
    with ThreadPoolExecutor(5) as ex:
        got = dict(ex.map(tile, [(s, d, r, c) for s in SATS for d in days for r in (7, 8) for c in (30, 31)]))
    have = {(j[0], j[1]) for j, v in got.items() if v is not None}
    if not any((s, d) in have for s in SATS for d in days[-3:]):
        sys.exit("NASA has no tiles for the last three days; keeping the page as it was")
    hot = {h for v in got.values() if v for h in v}
    J = build(hot, now, have)
    text = json.dumps(J, ensure_ascii=False, separators=(",", ":"))
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        (ROOT / "site" / "live.json").write_text(text, encoding="utf-8")
        # archive: a day that was read again replaces its older copy, because NASA revises near-real-time data
        (ROOT / "archive").mkdir(exist_ok=True)
        for yr in {d[:4] for d in days}:
            f, old = ROOT / "archive" / f"hotspots_{yr}.csv", []
            if f.exists():
                with open(f, encoding="utf-8", newline="") as fh:
                    old = [tuple(r) for r in list(csv.reader(fh))[1:]]
            new = [tuple(map(str, h)) for h in hot if h[0][:4] == yr and here(h)]
            rows = sorted({r for r in old if (r[2], r[0]) not in have} | set(new))
            if rows:
                with open(f, "w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh, lineterminator="\n")
                    w.writerow(COLS)
                    w.writerows(rows)
    print("checked", J["checked"], "newest", J["newest"], "satellites", J["satellites"], "|", len(J["points"]), "hotspots,", len(J["groups"]), "open groups")


if __name__ == "__main__":
    main()
