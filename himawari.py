"""Read Himawari-9 AHI infrared images (NOAA public store, no login) over northern Thailand and find hot pixels.
Band 7 (3.9 um) reacts strongly to fire, band 14 (11.2 um) gives the ordinary ground temperature. Pixels are about 2 x 3 km here.
"""
import bz2, struct, time, urllib.error, urllib.request

import numpy as np

URL = "https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/HS_H09_{t:%Y%m%d_%H%M}_B{b:02d}_FLDK_R20_S{s:02d}10.DAT.bz2"
AREA = (96.4, 16.2, 101.2, 21.1)      # west, south, east, north: wider than the map, the background needs neighbours
SEG = (4,)                            # the full disk comes in ten strips; this one holds northern Thailand


def fetch(t, b, s):
    """one file; None when it does not exist (yet)"""
    for n in range(4):
        try:
            with urllib.request.urlopen(URL.format(t=t, b=b, s=s), timeout=60) as r:
                return bz2.decompress(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            err = e
        except Exception as e:
            err = e
        time.sleep(2 * (n + 1))
    raise err


def decode(d):
    """Himawari Standard Data -> brightness temperature (K), first line number, projection"""
    at, block = 0, {}
    for _ in range(11):
        n, size = struct.unpack_from("<BH", d, at)
        block[n] = at
        at += size
    head, = struct.unpack_from("<I", d, 70)
    nx, ny = struct.unpack_from("<HH", d, block[2] + 5)
    p = block[3] + 3
    lon0, = struct.unpack_from("<d", d, p)
    cfac, lfac, coff, loff = struct.unpack_from("<IIff", d, p + 8)
    c = block[5] + 3
    wave, = struct.unpack_from("<d", d, c + 2)
    _, bad, outside = struct.unpack_from("<HHH", d, c + 10)
    gain, const, c0, c1, c2 = struct.unpack_from("<5d", d, c + 16)
    light, planck, boltz = struct.unpack_from("<3d", d, c + 16 + 8 * 8)
    first, = struct.unpack_from("<H", d, block[7] + 5)
    n = np.frombuffer(d, "<u2", nx * ny, head).reshape(ny, nx)
    rad = np.where((n == bad) | (n == outside), np.nan, n * gain + const) * 1e6     # W / m2 sr m
    w = wave * 1e-6
    with np.errstate(all="ignore"):
        te = planck * light / boltz / w / np.log(2 * planck * light**2 / w**5 / rad + 1)
    return (c0 + c1 * te + c2 * te**2), first, (lon0, cfac, lfac, coff, loff)


def place(col, line, proj):
    """longitude and latitude of pixels (counted from 1)"""
    lon0, cfac, lfac, coff, loff = proj
    x, y = np.radians((col - coff) / (cfac * 2.0**-16)), np.radians((line - loff) / (lfac * 2.0**-16))
    k1, k2, rs = 1.006739501, 1737122264.0, 42164.0
    q = np.cos(y) ** 2 + k1 * np.sin(y) ** 2
    with np.errstate(all="ignore"):
        sd = np.sqrt((rs * np.cos(x) * np.cos(y)) ** 2 - q * k2)
        sn = (rs * np.cos(x) * np.cos(y) - sd) / q
        s1, s2, s3 = rs - sn * np.cos(x) * np.cos(y), sn * np.sin(x) * np.cos(y), -sn * np.sin(y)
        return np.degrees(np.arctan2(s2, s1)) + lon0, np.degrees(np.arctan(k1 * s3 / np.hypot(s1, s2)))


_BOX = {}


def scene(t):
    """(band 7, band 14, lon, lat) for the area at UTC time t, or None when the image is missing"""
    out = {}
    for b in (7, 14):
        parts = []
        for s in SEG:
            d = fetch(t, b, s)
            if d is None:
                return None
            parts.append(decode(d))
        T, first, proj = np.vstack([p[0] for p in parts]), parts[0][1], parts[0][2]
        if (first, proj) not in _BOX:
            c, r = np.meshgrid(np.arange(1, T.shape[1] + 1), np.arange(first, first + T.shape[0]))
            lon, lat = place(c, r, proj)
            ok = (lon > AREA[0]) & (lon < AREA[2]) & (lat > AREA[1]) & (lat < AREA[3])
            i, j = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0))
            z = np.s_[i[0]:i[-1] + 1, j[0]:j[-1] + 1]
            _BOX[first, proj] = z, lon[z], lat[z]
        z, lon, lat = _BOX[first, proj]
        out[b] = T[z]
    return out[7].astype("f4"), out[14].astype("f4"), lon, lat


def box(a, r):
    """sum over a (2r+1) x (2r+1) window"""
    p = np.pad(a, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    n = 2 * r + 1
    return p[n:, n:] - p[:-n, n:] - p[n:, :-n] + p[:-n, :-n]


def excess(t7, t14, day, r=7):
    """how far each pixel stands out from its surroundings: K above the mean of (band 7 - band 14), the same in standard deviations,
    band 14 minus its surroundings, share of usable neighbours. Clouds and pixels that are clearly hot stay out of the surroundings."""
    d = t7 - t14
    clear = np.isfinite(d) & (t14 > (283 if day else 275))
    ok = clear.copy()
    for _ in range(2):
        n = np.maximum(box(ok.astype(float), r), 1)
        z = np.where(ok, d, 0.0).astype(float)
        m = box(z, r) / n
        s = np.sqrt(np.maximum(box(z * z, r) / n - m * m, 0))
        m14 = box(np.where(ok, t14, 0.0).astype(float), r) / n
        ok = clear & (d < m + np.maximum(3 * s, 2))
    return np.where(clear, d - m, np.nan), np.where(clear, (d - m) / np.maximum(s, .3), np.nan), t14 - m14, n / (2 * r + 1) ** 2


# Limits in K above the surroundings. Chosen on days of 2025 only (fire_return_test/himawari/tune*.py), then examined on days of 2026.
def limit(t):
    h = (t.hour + 7) % 24
    return 6.0 if 7 <= h <= 18 else 2.0


def silent(t):
    """07:00-10:59 Thai time: sunlit morning fog looks like fire, so no alarms are given"""
    return 7 <= (t.hour + 7) % 24 <= 10


def is_day(t):
    return t.hour < 11


def hot(t7, t14, t):
    """mask of pixels that look hot in one image, K above the surroundings, mask of cloud-free ground"""
    k, sd, d14, share = excess(t7, t14, is_day(t))
    with np.errstate(invalid="ignore"):
        m = (sd > 3) & (k > limit(t)) & (d14 > -1) & (share > .7)
        if limit(t) < 6:                  # at night lakes are warm in both bands, a fire mostly in band 7
            m &= k > 1.5 * d14
    return m, k, np.isfinite(k)


def grow(m):
    """the mask and its eight neighbours"""
    return box(m.astype(int), 1) > 0


def confirmed(m, *others):
    """keep hot pixels that are also hot, in the same place or next to it, ten minutes before or after"""
    o = np.zeros_like(m)
    for q in others:
        if q is not None:
            o |= grow(q)
    return m & o
