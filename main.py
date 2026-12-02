#!/usr/bin/env python3
"""Vibration trend classifier — fresh implementation, round 5.

Stdlib only. Deterministic: no randomness, no wall clock, no set or dict
iteration order anywhere. Reads one JSON line per case from
MAKEFUN_INPUT_DIR (default /input), writes one JSON line per case to
MAKEFUN_OUTPUT_DIR (default /output): {"label": ..., "onset_time": ...}.

Pipeline, in order: log10 transform; floor/active split by the largest
qualifying log-space gap; rules A/B on the active readings; isolated
glitch removal; rule C on the tail; a two-sample t-scan for the best
split; shape call (rise/step/spike) from level crossings; onset from a
quadratic/line back-extrapolation averaged with a flat-ramp-flat model
fit; a confirmation gate on pre/post span and magnitude; a standalone
spike fallback; otherwise no_change.
"""

import json
import math
import os
import sys

PARAMS = {
    "confirm_gate": True,
    "confirm_win": 5,
    "detect": "stepscan",
    "floor": "gap",
    "floor_cap": 0.3,
    "floor_gap_min": 0.2,
    "gate_pre_n": 5,
    "gate_pre_span": 7.0,
    "gate_post_span": 14.0,
    "glitch_agree": 0.2,
    "glitch_dev": 0.5,
    "line_bound": 0.05,
    "mag_min": 0.075,
    "mag_big": 0.3,
    "onset_rise": "qb3",
    "qb3_floor": 2.0,
    "qb3_maxback": 10.0,
    "rise_min": 0.12,
    "rule_c_thr": 0.15,
    "rule_c_v3": True,
    "seg3_avg": True,
    "seg3_disagree": 3.5,
    "seg3_gate": True,
    "seg3_onset": True,
    "seg3_step_f_min": 0.2,
    "seg3_trust": True,
    "seg3_trust_d": 15.0,
    "seg3_trust_rpp": 0.01,
    "shape": "trans4",
    "slope_thr": 0.08,
    "spike_base_frac": 0.25,
    "spike_min_len": 3,
    "spike_post_max": 0.3,
    "spike_pre_glitch": True,
    "spike_sm_min": 0.22,
    "spike_standalone": True,
    "step_z": 5.0,
    "step_z_lo": 4.0,
    "thresh_k": 3.0,
    "trans4_d5_min": 4.0,
    "trans4_d5_thr": 7.0,
    "trans4_gap_cap": 5.0,
    "trans4_s_thr": 0.1,
    "trans90_thr": 8.0,
    "trans_days": 4.0,
    "walk_margin": 0.05,
}


def med(xs):
    """Median of a non-empty sequence (0.0 for empty)."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def smooth(y):
    """Centred median filter, width 5, window shrunk at the edges."""
    n = len(y)
    out = []
    for i in range(n):
        lo = i - 2
        if lo < 0:
            lo = 0
        hi = i + 3
        if hi > n:
            hi = n
        out.append(med(y[lo:hi]))
    return out


def split_floor(vals, logs):
    """Separate low inactive (floor) readings from active ones.

    The sorted log-values are scanned for gaps, largest first. A gap is
    accepted as the floor boundary when every reading below it is
    genuinely low in raw units (at or below the floor cap). Trying the
    gaps largest-first matters: a step between two real operating levels
    makes a bigger gap than the floor boundary, but its low side is a
    real level (raw above the cap), so it is rejected and the search
    continues to the smaller floor gap instead of giving up.
    """
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    svals = [logs[i] for i in order]
    cands = []
    for i in range(n - 1):
        g = svals[i + 1] - svals[i]
        if g >= PARAMS["floor_gap_min"]:
            cands.append((g, i))
    cands.sort(reverse=True)
    for _g, i in cands:
        low = order[:i + 1]
        hi = order[i + 1:]
        if not low or not hi:
            continue
        if max(vals[j] for j in low) <= PARAMS["floor_cap"]:
            return sorted(hi)
    return list(range(n))


def drop_glitch(t, y):
    """Drop isolated one-reading outliers from the level analysis.

    A reading is a glitch when it sits far from both neighbours while
    the neighbours agree with each other. Endpoints are judged against
    the two readings next to them. Timestamps are kept by the caller:
    glitches still count for rules A/B.
    """
    dev = PARAMS["glitch_dev"]
    agree = PARAMS["glitch_agree"]
    n = len(y)
    keep = []
    for i in range(n):
        bad = False
        if 0 < i < n - 1:
            a, b, c = y[i - 1], y[i], y[i + 1]
            bad = (abs(b - a) > dev and abs(b - c) > dev
                   and abs(a - c) < agree)
        elif i == 0 and n >= 3:
            b, c, d = y[0], y[1], y[2]
            bad = (abs(b - c) > dev and abs(b - d) > dev
                   and abs(c - d) < agree)
        elif i == n - 1 and n >= 3:
            a, b, c = y[n - 3], y[n - 2], y[n - 1]
            bad = (abs(c - b) > dev and abs(c - a) > dev
                   and abs(b - a) < agree)
        if not bad:
            keep.append(i)
    return keep


def solve3(rows):
    """Solve a 3x3 linear system (Gaussian elimination, partial pivot)."""
    a = [r[:] for r in rows]
    for c in range(3):
        p = c
        for r in range(c + 1, 3):
            if abs(a[r][c]) > abs(a[p][c]):
                p = r
        if abs(a[p][c]) < 1e-12:
            return None
        a[c], a[p] = a[p], a[c]
        for r in range(3):
            if r != c:
                f = a[r][c] / a[c][c]
                for cc in range(c, 4):
                    a[r][cc] -= f * a[c][cc]
    return [a[i][3] / a[i][i] for i in range(3)]


def slope(t, y):
    """Least-squares slope of y against t (dex per day)."""
    n = len(t)
    if n < 3:
        return 0.0
    st = sy = stt = sty = 0.0
    for i in range(n):
        st += t[i]
        sy += y[i]
        stt += t[i] * t[i]
        sty += t[i] * y[i]
    den = n * stt - st * st
    if abs(den) < 1e-12:
        return 0.0
    return (n * sty - st * sy) / den


def edge_meds(seg):
    """Median of the first third and median of the last third."""
    th = len(seg) // 3
    if th < 1:
        th = 1
    return med(seg[:th]), med(seg[-th:])


def best_split(tc, sm):
    """Best single split of the smoothed series by two-sample t.

    Scans every split with at least 6 readings on each side, using
    prefix sums so the whole scan is O(N). Only upward shifts count.
    Returns (index, mean shift, t) or None when nothing is positive.
    """
    n = len(tc)
    if n < 13:
        return None
    ps = [0.0]
    ps2 = [0.0]
    for v in sm:
        ps.append(ps[-1] + v)
        ps2.append(ps2[-1] + v * v)
    best = None
    for k in range(6, n - 5):
        s1 = ps[k]
        q1 = ps[n] - s1
        m1 = s1 / k
        m2 = q1 / (n - k)
        sh = m2 - m1
        if sh <= 0:
            continue
        s2 = ps2[k]
        q2 = ps2[n] - s2
        vp = s2 - s1 * s1 / k
        vq = q2 - q1 * q1 / (n - k)
        sp2 = (vp + vq) / max(n - 2, 1)
        if sp2 <= 0:
            continue
        se = math.sqrt(sp2 * (1.0 / k + 1.0 / (n - k)))
        if se <= 0:
            continue
        z = sh / se
        if best is None or z > best[2]:
            best = (k, sh, z)
    return best


def walk_to_base(tc, sm, k, base, margin):
    """Walk left from index k while the smoothed series stays above
    base + margin; return the time where it first left the baseline."""
    j = k
    while j > 0 and sm[j - 1] > base + margin:
        j -= 1
    return tc[j]


def line_cross(tc, yc, o0, base):
    """Refine a rise onset by fitting a line to the early rise.

    Fits the first ~12 readings after o0 (within 30 days) and takes
    where the line crosses the pre-change baseline. The pull-back is
    capped by the rate-adaptive bound (0.05 dex at the fitted rate,
    at most 60 days) and by the series start.
    """
    n = len(tc)
    j0 = 0
    while j0 < n and tc[j0] < o0:
        j0 += 1
    if j0 >= n:
        return o0
    j1 = j0
    while j1 + 1 < n and (j1 + 1 - j0) < 12 and tc[j1 + 1] - o0 <= 30.0:
        j1 += 1
    if j1 - j0 < 3:
        return o0
    m = j1 - j0 + 1
    st = sy = stt = sty = 0.0
    for i in range(j0, j1 + 1):
        st += tc[i]
        sy += yc[i]
        stt += tc[i] * tc[i]
        sty += tc[i] * yc[i]
    den = m * stt - st * st
    if abs(den) < 1e-12:
        return o0
    b = (m * sty - st * sy) / den
    a = (sy - b * st) / m
    if b <= 1e-9:
        return o0
    on = (base - a) / b
    if on < tc[0]:
        on = tc[0]
    if on > o0:
        on = o0
    back = PARAMS["line_bound"] / b
    if back > 60.0:
        back = 60.0
    if on < o0 - back:
        on = o0 - back
    return on


def quad_cross(tc, sm, o0, base, t90):
    """Quadratic back-extrapolation of the transition onset.

    Fits a line and a quadratic over the transition window (o0 to t90)
    on the smoothed series. The quadratic is only trusted when it
    opens upward and beats the line's residual clearly; its crossing
    with the baseline is then the onset, at most 25 days before o0.
    """
    n = len(tc)
    j0 = 0
    while j0 < n and tc[j0] < o0:
        j0 += 1
    j1 = n - 1
    if t90 is not None:
        while j1 > j0 and tc[j1] > t90:
            j1 -= 1
    if j1 - j0 + 1 < 6:
        return None
    m = su = su2 = su3 = su4 = sy = suy = su2y = 0.0
    for i in range(j0, j1 + 1):
        u = tc[i] - o0
        v = sm[i]
        m += 1.0
        su += u
        su2 += u * u
        su3 += u * u * u
        su4 += u * u * u * u
        sy += v
        suy += u * v
        su2y += u * u * v
    sol = solve3([[float(m), su, su2, sy],
                  [su, su2, su3, suy],
                  [su2, su3, su4, su2y]])
    if sol is None:
        return None
    aq, bq, cq = sol
    rss_q = 0.0
    for i in range(j0, j1 + 1):
        u = tc[i] - o0
        d = sm[i] - (aq + bq * u + cq * u * u)
        rss_q += d * d
    den = m * su2 - su * su
    if abs(den) < 1e-12:
        return None
    bl = (m * suy - su * sy) / den
    al = (sy - bl * su) / m
    rss_l = 0.0
    for i in range(j0, j1 + 1):
        u = tc[i] - o0
        d = sm[i] - (al + bl * u)
        rss_l += d * d
    if cq <= 0.0 or rss_q >= 0.7 * rss_l:
        return None
    c0 = aq - base
    disc = bq * bq - 4.0 * cq * c0
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    roots = [(-bq - sq) / (2.0 * cq), (-bq + sq) / (2.0 * cq)]
    cand = [u for u in roots if u <= 0.0]
    if not cand:
        return None
    on = o0 + max(cand)
    if on < o0 - 25.0 or on < tc[0]:
        return None
    return on


def first_sustained(tc, sm, base, nz, o0):
    """Earliest sustained departure from the baseline.

    Scans forward for the first index whose next two 3-reading medians
    both clear base + max(0.02, 1.5 * nz), at or before o0. A lone
    excursion does not count; the elevation has to hold for 6 readings.
    """
    margin = max(0.02, 1.5 * nz)
    n = len(tc)
    for e in range(n):
        if e + 5 >= n:
            break
        if tc[e] > o0:
            break
        if (med(sm[e:e + 3]) > base + margin
                and med(sm[e + 3:e + 6]) > base + margin):
            return tc[e]
    return None


def half_cross(tc, sm, base, pk, pk_i):
    """Onset of a spike from the half-height bracket midpoint.

    Walks back from the smoothed peak (index pk_i) to where the series
    first rises above half the peak height, and returns the midpoint
    of the two readings bracketing that crossing. Unlike a walk-back
    to the baseline, this is robust to a noisy baseline: the
    half-height level is set by the peak, not by a threshold just
    above the baseline, so bimodal noise cannot drag the onset far
    from the spike. The midpoint also splits wide sampling gaps,
    which a first-elevated-reading onset cannot do.
    """
    half = base + 0.5 * (pk - base)
    i = pk_i
    while i > 0 and sm[i - 1] > half:
        i -= 1
    if i == 0:
        return tc[0]
    return 0.5 * (tc[i - 1] + tc[i])


def mid_cross(tc, sm, k, pre_med, post_med):
    """Step onset: where the smoothed series crosses the midpoint
    between the pre and post medians, sustained, nearest to the split.
    Interpolated between the bracketing readings."""
    mid = (pre_med + post_med) / 2.0
    n = len(sm)
    best_j = None
    for j in range(1, n):
        if sm[j - 1] < mid <= sm[j]:
            nxt = sm[j:j + 3]
            if len(nxt) >= 2 and med(nxt) <= mid:
                continue
            if best_j is None or abs(tc[j] - tc[k]) < abs(tc[best_j] - tc[k]):
                best_j = j
    if best_j is None:
        return tc[k]
    if sm[best_j] > sm[best_j - 1]:
        f = (mid - sm[best_j - 1]) / (sm[best_j] - sm[best_j - 1])
        if 0.0 <= f <= 1.0:
            return tc[best_j - 1] + f * (tc[best_j] - tc[best_j - 1])
    return tc[best_j]


def find_spike(t, y, s):
    """Find a multi-reading elevation that recovers toward baseline.

    Works on the raw (glitch-removed) series so a brief spike is not
    erased by the median filter. The baseline comes from the first
    quarter of the series; a group of elevated readings must be at
    least 3 long, sit well inside the series, and be followed by a
    return to near the baseline. A restart transient is too brief for
    the smoothed peak to clear the bar, so it is rejected.
    """
    n = len(t)
    if n < 13:
        return None
    nb = max(6, int(n * PARAMS["spike_base_frac"]))
    base = med(y[:nb])
    elev = [i for i in range(n) if y[i] > base + 0.2]
    if len(elev) < 2:
        return None
    groups = []
    cur = [elev[0]]
    for i in elev[1:]:
        if i - cur[-1] <= 2:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    for g in groups:
        if len(g) < PARAMS["spike_min_len"]:
            continue
        a = g[0]
        b = g[-1]
        if a < 6:
            continue
        if t[a - 1] - t[0] < 10.0:
            continue
        if n - a < 7:
            continue
        if t[-1] - t[a] < 14.0:
            continue
        after = y[b + 1:]
        if len(after) < 3:
            continue
        if med(after) - base > 0.2:
            continue
        pk_sm = max(s[a:b + 1]) if b >= a else 0.0
        if pk_sm - base < PARAMS["spike_sm_min"]:
            continue
        pk_i = a
        for i in range(a, b + 1):
            if s[i] > s[pk_i]:
                pk_i = i
        return half_cross(t, s, base, pk_sm, pk_i)
    return None


def ramp_shape(u, shape):
    """Shaped ramp value at fraction u in [0, 1]."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    if shape == "lin":
        return u
    if shape == "quad":
        return u * u
    return math.sqrt(u)


def ramp_fit(tc, series, base, amp, o0, t90):
    """Flat + shaped-ramp + flat least-squares fit (model onset).

    The generator's changes are all flat, then a ramp, then a flat
    plateau, so this fits that actual model over candidate
    (onset, ramp-end, shape) triples, on the raw series: the median
    filter would smear ramp edges and bias the fitted onset, while
    least squares over dozens of points averages the raw noise out.
    Candidate grids and the fit window are capped so the cost does not
    depend on sampling density (a 30,000-reading case stays fast).
    """
    if amp <= 0 or t90 is None:
        return None
    n = len(tc)
    o_all = [i for i in range(n) if o0 - 30.0 <= tc[i] <= o0]
    e_all = [i for i in range(n) if t90 - 3.0 <= tc[i] <= t90 + 12.0]
    if not o_all or not e_all:
        return None

    def thin(idxs, cap):
        if len(idxs) <= cap:
            return idxs
        step = (len(idxs) + cap - 1) // cap
        return idxs[::step]

    o_cands = thin(o_all, 21)
    e_cands = thin(e_all, 8)
    w_lo = o_all[0]
    w_hi = min(n - 1, e_all[-1] + 15)
    wt = tc[w_lo:w_hi + 1]
    wy = series[w_lo:w_hi + 1]
    if len(wt) > 150:
        step = len(wt) // 75
        wt = wt[::step]
        wy = wy[::step]
    best = None
    for shape in ("lin", "quad", "sqrt"):
        best_shape = None
        for oi in o_cands:
            o = tc[oi]
            for ei in e_cands:
                if ei <= oi:
                    continue
                e = tc[ei]
                span = e - o
                if span <= 0.0:
                    continue
                rss = 0.0
                for tt, yy in zip(wt, wy):
                    if tt < o:
                        pred = base
                    elif tt >= e:
                        pred = base + amp
                    else:
                        pred = base + amp * ramp_shape((tt - o) / span, shape)
                    d = yy - pred
                    rss += d * d
                if best_shape is None or rss < best_shape[0]:
                    best_shape = (rss, oi, ei)
        if best_shape is not None and (best is None
                                       or best_shape[0] < best[0]):
            best = (best_shape[0], best_shape[1], best_shape[2], shape)
    if best is None:
        return None
    rss, oi, ei, shape = best
    wlen = w_hi - w_lo + 1
    return {"o": tc[oi], "e": tc[ei], "shape": shape, "rss": rss,
            "rpp": rss / wlen if wlen > 0 else 999.0,
            "d_fit": tc[ei] - tc[oi],
            "s_fit": amp / (tc[ei] - tc[oi]) if tc[ei] > tc[oi] else 999.0}


def cross_shape(tc, sm, j0, t90, base, m3o):
    """Level-crossing shape features: time and slope from 10% to 90%
    of the final level. Inter-reading gaps are capped at 5 days so
    sparse sampling cannot stretch a fast ramp into a long 'rise'.
    Returns (duration, slope) or (None, None) when the crossings
    cannot be located."""
    amp = m3o - base
    if amp <= 0 or t90 is None:
        return None, None
    lvl10 = base + 0.1 * amp
    t10 = None
    for i in range(j0, len(tc)):
        if sm[i] >= lvl10:
            t10 = tc[i]
            break
    if t10 is None or t90 <= t10:
        return None, None
    cap = PARAMS["trans4_gap_cap"]
    pts = [t10]
    for i in range(len(tc)):
        if t10 < tc[i] < t90:
            pts.append(tc[i])
    pts.append(t90)
    d5 = 0.0
    for i in range(len(pts) - 1):
        g = pts[i + 1] - pts[i]
        d5 += g if g < cap else cap
    idx = [i for i in range(len(tc)) if t10 <= tc[i] <= t90]
    if len(idx) < 3:
        return None, None
    s_ls = slope([tc[i] for i in idx], [sm[i] for i in idx])
    return d5, s_ls


def tail_rule(t, y):
    """Rule C: a clear upward departure only at the very end, with
    2-5 elevated active readings, whose midpoint bracket is under 7
    days from the end. The very last reading may dip below threshold
    (one low noise draw on an elevated reading), so a single skipped
    trailing reading is allowed — but only for a 3+ reading tail, and
    the pre-tail median must sit flat at the baseline, so an earlier
    step or rise (or a restart transient that decayed) is rejected."""
    base = med(y)
    n = len(y)
    thr = PARAMS["rule_c_thr"]
    count = 0
    i = n - 1
    skipped = 0
    while i >= 0:
        if y[i] > base + thr:
            count += 1
            i -= 1
        elif count == 0 and skipped == 0 and i == n - 1:
            skipped += 1
            i -= 1
        else:
            break
    if count < 2 or count > 5:
        return False
    if skipped and count < 3:
        return False
    if t[-1] - t[n - 1 - skipped] > 2.0:
        return False
    first = i + 1
    if first == 0:
        return False
    mid = (t[first - 1] + t[first]) / 2.0
    if t[-1] - mid >= 7.0:
        return False
    pre = y[max(0, first - 10):first]
    if len(pre) >= 5 and med(pre) - base > 0.12:
        return False
    return True


def analyze_change(tc, yc, sm, t_raw, k, base):
    """Shape, onset and confirmation for a detected split.

    Returns (label, onset) when the change is confirmed, else None.
    The split index k comes from the t-scan; everything here is
    anchored on the walk-back onset o0 (where the smoothed series
    first left the baseline) and on the level reached afterwards.
    """
    n = len(tc)
    post_med = med(yc[k:])
    o0 = walk_to_base(tc, sm, k, base, PARAMS["walk_margin"])
    nz = med([abs(x - base) for x in sm[:k]]) if k > 0 else 0.0
    j0 = 0
    while j0 < n and tc[j0] < o0:
        j0 += 1
    post_o = yc[j0:] if j0 < n else yc[k:]
    m1k, m3k = edge_meds(yc[k:])
    m1o, m3o = edge_meds(post_o)
    lvl90 = base + 0.9 * (m3o - base)
    t90 = None
    for i in range(j0, n):
        if sm[i] >= lvl90:
            t90 = tc[i]
            break
    trans90 = (t90 - o0) if t90 is not None else 0.0
    t90_i = None
    for i in range(j0, n):
        if t90 is not None and tc[i] >= t90:
            t90_i = i
            break
    if t90_i is not None and t90_i - j0 + 1 >= 3:
        trans_slope = slope(tc[j0:t90_i + 1], sm[j0:t90_i + 1])
    else:
        trans_slope = 999.0
    fit = None
    if PARAMS["seg3_onset"]:
        fit = ramp_fit(tc, yc, base, m3o - base, o0, t90)
    o0b = walk_to_base(tc, sm, k, base, 0.02)
    pk = max(sm[j0:]) if j0 < len(sm) else sm[-1]
    pk_i = j0
    for i in range(j0, len(sm)):
        if sm[i] > sm[pk_i]:
            pk_i = i
    is_spike = (pk - base > 0.2
                and m3o - base < PARAMS["spike_post_max"]
                and pk - m3o > 0.15)
    rise_k = m3k - m1k
    rise_o = m3o - m1o
    level_ok = (m3k - base > 0.15 or m3o - base > 0.15)
    trans = tc[k] - o0
    d5, s_ls = cross_shape(tc, sm, j0, t90, base, m3o)
    if d5 is None or s_ls is None:
        is_rise = (((trans > PARAMS["trans_days"]
                     and trans_slope < PARAMS["slope_thr"])
                    or rise_k > PARAMS["rise_min"]
                    or (rise_o > PARAMS["rise_min"] and rise_k > 0.05)
                    or trans90 > PARAMS["trans90_thr"])
                   and level_ok)
    else:
        is_rise = ((d5 > PARAMS["trans4_d5_thr"]
                    or (d5 > PARAMS["trans4_d5_min"]
                        and s_ls <= PARAMS["trans4_s_thr"]))
                   and level_ok)
    gate_onset = None
    if is_spike:
        # A peak that falls back toward the baseline is a spike even
        # when its up-ramp was slow enough to look like a rise. Its
        # onset is the half-height bracket midpoint (see half_cross),
        # not the baseline walk-back, which bimodal noise drags far
        # from the spike.
        onset = half_cross(tc, sm, base, pk, pk_i)
    elif is_rise:
        q = quad_cross(tc, sm, o0, base, t90)
        if q is not None:
            onset = q
        else:
            ln = line_cross(tc, yc, o0, base)
            dep = first_sustained(tc, sm, base, nz, o0)
            if dep is not None and dep < ln:
                onset = dep if dep > ln - 5.0 else ln - 5.0
            else:
                onset = ln
        gate_onset = onset
        q2b = quad_cross(tc, sm, o0b, base, t90)
        lnb = line_cross(tc, yc, o0b, base)
        cand_b = q2b if q2b is not None else lnb
        if (cand_b < onset
                and cand_b >= o0 - PARAMS["qb3_maxback"]
                and cand_b >= o0b - PARAMS["qb3_floor"]):
            onset = cand_b
        # Rise onset: the global flat-ramp-flat fit is the stronger
        # estimator, but when it agrees with the local
        # back-extrapolation the average of the two is the safer hedge
        # — a lone fit can be pulled early on a long slow rise. When
        # they disagree by more, the local estimate is the unreliable
        # one, so the fit wins outright. (The local estimate is kept
        # as a confirmation-gate candidate below.)
        if fit is not None:
            if abs(onset - fit["o"]) > PARAMS["seg3_disagree"]:
                onset = fit["o"]
            else:
                onset = 0.5 * onset + 0.5 * fit["o"]
    else:
        onset = mid_cross(tc, sm, k, base, post_med)
    fit_ok = is_rise or (m3o - base) >= PARAMS["seg3_step_f_min"]
    if (fit is not None and fit_ok and PARAMS["seg3_avg"]
            and not is_rise and not is_spike):
        if (PARAMS["seg3_trust"]
                and abs(onset - fit["o"]) > PARAMS["seg3_trust_d"]
                and fit.get("rpp", 999.0) < PARAMS["seg3_trust_rpp"]):
            onset = fit["o"]
        else:
            onset = 0.5 * onset + 0.5 * fit["o"]
    src = gate_onset if gate_onset is not None else onset
    gate_on = src if src >= o0 - 15.0 else o0 - 15.0
    cands = [gate_on, tc[k]]
    if fit is not None and fit_ok and PARAMS["seg3_gate"]:
        cands.append(fit["o"] if fit["o"] >= o0 - 15.0 else o0 - 15.0)
    confirmed = False
    if PARAMS["confirm_gate"]:
        for cand in cands:
            pre_i = [i for i in range(n) if tc[i] < cand]
            post_i = [i for i in range(n) if tc[i] >= cand]
            if len(pre_i) >= PARAMS["gate_pre_n"] and len(post_i) >= 7:
                pre_sp = cand - t_raw[0]
                post_sp = t_raw[-1] - cand
                post_mag = med([yc[i] for i in post_i]) - base
                if (pre_sp >= PARAMS["gate_pre_span"]
                        and post_sp >= PARAMS["gate_post_span"]
                        and post_mag > PARAMS["mag_min"]):
                    confirmed = True
                    break
    if not confirmed:
        return None
    if is_spike:
        return "spike_recovery", onset
    if is_rise:
        return "sustained_rise", onset
    return "step_stable", onset


def decide(t, v):
    """Classify one series. Returns (label, onset_time or None)."""
    n = len(t)
    y = [math.log10(x) if x > 0 else -6.0 for x in v]
    act = split_floor(v, y)
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]
    na = len(ta)
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    keep = drop_glitch(ta, ya)
    tc = [ta[i] for i in keep]
    yc = [ya[i] for i in keep]
    if len(tc) < 13:
        return "insufficient_data", None
    sm = smooth(yc)
    if PARAMS["rule_c_v3"] and tail_rule(tc, yc):
        return "insufficient_data", None
    found = best_split(tc, sm)
    if found is not None:
        k, _shift, z = found
        pre_med = med(yc[:k])
        post_med = med(yc[k:])
        tail = yc[-max(3, len(yc) // 5):]
        end_shift = med(tail) - pre_med
        med_shift = post_med - pre_med
        mag = med_shift if med_shift > end_shift else end_shift
        strong = z > PARAMS["step_z"] and mag > PARAMS["mag_min"]
        # A large sustained magnitude with a moderately significant
        # split is a real change even when high noise dilutes the
        # t-statistic below the strict bar (no_change series never
        # reach this magnitude, so the relaxed gate cannot fire on
        # them).
        big = z > PARAMS["step_z_lo"] and mag > PARAMS["mag_big"]
        if strong or big:
            got = analyze_change(tc, yc, sm, t, k, pre_med)
            if got is not None:
                return got
    spike = None
    if PARAMS["spike_standalone"]:
        if PARAMS["spike_pre_glitch"]:
            sm_a = smooth(ya)
            spike = find_spike(ta, ya, sm_a)
        if spike is None:
            spike = find_spike(tc, yc, sm)
    if spike is not None:
        return "spike_recovery", spike
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as f:
                data = json.load(f)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = decide(t, v)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
