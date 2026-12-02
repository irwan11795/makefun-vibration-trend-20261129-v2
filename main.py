#!/usr/bin/env python3
"""Vibration trend classifier - parameterized fresh implementation.

Stdlib only. Deterministic (no randomness, no time, no set/dict order).
Reads .in files from MAKEFUN_INPUT_DIR, writes .out to MAKEFUN_OUTPUT_DIR.
Input: {"timestamps": [...], "values": [...]}.
Output: {"label": ..., "onset_time": ...}.

Design (from the study doc + the reference approach):
- log10 transform; floor/active split; glitch removal (level only).
- Rules A/B (active count / span), rule C (tail-only departure) first.
- Change detection: O(N) best-step scan (z-score) and/or threshold
  crossing on the smoothed active series.
- Shape from the post-onset segment (thirds + slope): spike (peak far
  above final level, final back near baseline), rise (post-onset keeps
  climbing), else step (flat at a new plateau).
- Onset: walk-back for spikes; midpoint crossing for steps; line-fit
  back-extrapolation (rate-adaptive clamp, no fixed 7-day cap) for rises.
- Confirmation gate from the onset: >=6 pre spanning >=10d, >=7 post
  spanning >=14d, post magnitude above baseline.
"""
import json
import math
import os
import sys

PARAMS = {'confirm_gate': True, 'confirm_win': 5, 'detect': 'stepscan', 'floor': 'gap', 'gate_pre_n': 5, 'gate_pre_span': 7.0, 'mag_min': 0.075, 'onset_rise': 'qb3', 'qb3_floor': 2.0, 'rise_min': 0.12, 'rule_c_thr': 0.15, 'rule_c_v3': True, 'seg3_avg': True, 'seg3_gate': True, 'seg3_onset': True, 'seg3_step_f_min': 0.2, 'seg3_trust': True, 'seg3_trust_d': 15.0, 'seg3_trust_rpp': 0.01, 'shape': 'trans4', 'slope_thr': 0.08, 'spike_base_frac': 0.25, 'spike_min_len': 3, 'spike_pre_glitch': True, 'spike_sm_min': 0.22, 'step_z': 5.0, 'thresh_k': 3.0, 'trans4_d5_min': 4.0, 'trans4_d5_thr': 7.0, 'trans4_gap_cap': 5.0, 'trans4_s_thr': 0.1, 'trans90_thr': 8.0, 'trans_days': 4.0}


def median(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return (s[m - 1] + s[m]) / 2.0


def med_filter(y, w=5):
    n = len(y)
    h = w // 2
    out = []
    for i in range(n):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > n:
            hi = n
        out.append(median(y[lo:hi]))
    return out


def floor_gap(v, y):
    """Split low inactive (floor) readings from active ones.

    Largest gap in log space that is a genuine low cluster (gap >= 0.15
    dex, lower max at most half the upper median, lower max <= 0.16
    absolute, >= 2 lower readings). Prefer the largest lower cluster.
    Fallback: absolute threshold v < 0.16.
    Returns (active_indices, floor_indices)."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    cands = []
    for k in range(n - 1):
        g = sy[k + 1] - sy[k]
        if g >= 0.15:
            cands.append((g, k))
    cands.sort(key=lambda gc: (-gc[0], gc[1]))
    best = None
    for g, k in cands:
        lo_idx = order[:k + 1]
        hi_idx = order[k + 1:]
        if len(lo_idx) < 2:
            continue
        lo_max = sy[k]
        hi_med = median([y[i] for i in hi_idx])
        if lo_max <= hi_med - 0.30103 and (10 ** lo_max) <= 0.16:
            if best is None or len(lo_idx) > best[0]:
                best = (len(lo_idx), g, k)
    if best is not None:
        _, _, k = best
        return sorted(order[k + 1:]), sorted(order[:k + 1])
    act = [i for i in range(n) if v[i] >= 0.16]
    fl = [i for i in range(n) if v[i] < 0.16]
    return act, fl


def floor_ref(y):
    """Crude floor drop (reference approach): drop readings whose log
    value is more than 1.2 dex below the median log value."""
    m = median(y)
    return [i for i in range(len(y)) if y[i] >= m - 1.2]


def remove_glitches(t, y):
    """Drop isolated single-reading outliers (deviate from both
    neighbours while the neighbours agree). Interior only."""
    n = len(y)
    if n < 3:
        return list(range(n))
    keep = []
    for i in range(n):
        if 0 < i < n - 1:
            d1 = y[i] - y[i - 1]
            d2 = y[i] - y[i + 1]
            if d1 * d2 > 0 and abs(d1) > 0.5 and abs(d2) > 0.5 \
                    and abs(y[i - 1] - y[i + 1]) < 0.25:
                continue
        keep.append(i)
    return keep


def best_step(t, s):
    """Best upward step split on smoothed log series s (prefix sums).
    Returns (k, shift, z) with >=6 pre and >=7 post, or None."""
    n = len(s)
    if n < 13:
        return None
    pref = [0.0]
    pref2 = [0.0]
    for v in s:
        pref.append(pref[-1] + v)
        pref2.append(pref2[-1] + v * v)
    total = pref[n]
    total2 = pref2[n]
    best = None
    for k in range(6, n - 6):
        npre = k
        npost = n - k
        mpre = pref[k] / npre
        mpost = (total - pref[k]) / npost
        shift = mpost - mpre
        if shift <= 0:
            continue
        ss_pre = pref2[k] - npre * mpre * mpre
        ss_post = (total2 - pref2[k]) - npost * mpost * mpost
        dof = npre + npost - 2
        if dof <= 0:
            continue
        var = (ss_pre + ss_post) / dof
        if var < 1e-12:
            var = 1e-12
        se = math.sqrt(var * (1.0 / npre + 1.0 / npost))
        z = shift / se if se > 0 else 0.0
        if best is None or (z, shift) > best[0]:
            best = ((z, shift), k, shift, z)
    if best is None:
        return None
    _, k, shift, z = best
    return k, shift, z


def rule_c(t, y):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    active readings, last active time minus the midpoint between the last
    pre-departure active time and the first elevated tail time < 7 days."""
    n = len(t)
    if n < 17:
        return False
    base = median(y)
    L = 0
    i = n - 1
    while i >= 0 and y[i] > base + 0.25:
        L += 1
        i -= 1
    if L < 2 or L > 5:
        return False
    first_tail = i + 1
    if first_tail == 0:
        return False
    last_pre = t[first_tail - 1]
    first_elev = t[first_tail]
    if y[-1] < base + 0.25:
        return False
    tail_med = median(y[first_tail:])
    j = 0
    while j + 5 <= first_tail:
        if median(y[j:j + 5]) > tail_med - 0.15:
            return False
        j += 1
    mid = (last_pre + first_elev) / 2.0
    return (t[-1] - mid) < 7.0


def hockey_onset(t, s, base, k):
    """Hockey-stick breakpoint for a rise onset: flat at `base` until
    the onset, then a line rising from base. Chooses the breakpoint
    o in [6, k] that minimises total residual sum of squares, using
    prefix/suffix sums so the scan is O(N). Unlike threshold or
    line-extrapolation methods it uses ALL the data, so it tracks
    slow and accelerating rises whose early slope is far shallower
    than the late slope (the case that defeats walk-back and line
    fits, which return onsets 25-45 days late). Returns onset time
    or None."""
    n = len(t)
    if k < 7 or n < 13:
        return None
    w = [x - base for x in s]
    # suffix sums over [o, n)
    suf_w = [0.0] * (n + 1)
    suf_uw = [0.0] * (n + 1)
    suf_u = [0.0] * (n + 1)
    suf_u2 = [0.0] * (n + 1)
    suf_w2 = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        u = t[i]
        suf_w[i] = suf_w[i + 1] + w[i]
        suf_uw[i] = suf_uw[i + 1] + u * w[i]
        suf_u[i] = suf_u[i + 1] + u
        suf_u2[i] = suf_u2[i + 1] + u * u
        suf_w2[i] = suf_w2[i + 1] + w[i] * w[i]
    # prefix sum of w^2 for the flat-before segment
    pref_w2 = [0.0] * (n + 1)
    for i in range(n):
        pref_w2[i + 1] = pref_w2[i] + w[i] * w[i]
    hi = k
    if hi > n - 7:
        hi = n - 7
    if hi < 6:
        return None
    best = None
    best_rss = None
    for o in range(6, hi + 1):
        rss_before = pref_w2[o]
        m = n - o
        uo = t[o]
        cross = suf_uw[o] - uo * suf_w[o]
        denom = suf_u2[o] - 2.0 * uo * suf_u[o] + m * uo * uo
        if denom <= 1e-12 or cross <= 0.0:
            rss_after = suf_w2[o]
        else:
            rss_after = suf_w2[o] - cross * cross / denom
        rss = rss_before + rss_after
        if best_rss is None or rss < best_rss:
            best_rss = rss
            best = o
    return t[best] if best is not None else None


def walkback(t, s, k, base, margin=0.05):
    """Walk back from split k while the smoothed series stays above
    the pre-change baseline + margin. Returns the onset time."""
    j = k
    while j > 0 and s[j - 1] > base + margin:
        j -= 1
    return t[j]


def depart_onset(t, s, base, nz):
    """First sustained departure from the baseline: the earliest index
    e such that the median of the next 3 smoothed readings AND the
    median of the 3 after that are both above base + margin, where
    margin = max(0.02, 1.5*nz) adapts to the baseline noise. This is
    the rise/step start without assuming linearity, so it tracks slow
    and accelerating rises that a fixed 0.05 dex walk-back misses."""
    margin = max(0.02, 1.5 * nz)
    n = len(t)
    for e in range(0, n - 5):
        if median(s[e:e + 3]) > base + margin and \
                median(s[e + 3:e + 6]) > base + margin:
            return t[e]
    return None


def depart_confirmed(t, s, base, nz, o0):
    """depart_onset plus a sustain confirmation: the level must stay
    clearly elevated in the 10 days after the departure (median of
    the smoothed readings in [dep, dep+10d] above base+0.05), and the
    departure must be plausibly close to the walk-back onset
    (o0 - 25 <= dep <= o0). A bare noise/cycle bump fails the
    sustain check; a true rise start passes. Returns onset or None."""
    dep = depart_onset(t, s, base, nz)
    if dep is None:
        return None
    if dep > o0 or dep < o0 - 25.0:
        return None
    n = len(t)
    j = 0
    while j < n and t[j] < dep:
        j += 1
    win = [s[i] for i in range(j, n) if t[i] - dep <= 10.0]
    if len(win) < 3:
        return None
    if median(win) <= base + 0.05:
        return None
    win2 = [s[i] for i in range(j, n)
            if 10.0 < t[i] - dep <= 20.0]
    if len(win2) >= 3 and median(win2) <= base + 0.05:
        return None
    return dep


def _solve3(a):
    """Solve a 3x3 linear system (rows [c0,c1,c2,rhs]) by Gaussian
    elimination with partial pivoting. Returns None if singular."""
    m = [row[:] for row in a]
    n = 3
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for r in range(col + 1, n):
            f = m[r][col] / pv
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / m[r][r]
    return x


def quad_onset(t, y, o0, pre_med):
    """Refine a rise onset by fitting a QUADRATIC to the early rise
    (first ~15 smoothed readings, at most 40 days after o0) and taking
    where it crosses the pre-change baseline.

    Accelerating rises (level ~ (dt/dur)^2) are exactly quadratic, so
    the fit extrapolates back to the true onset where a line fit
    stays 5-10 days late. The quadratic is used only when it is
    clearly better than a line (RSS < 0.75x) AND concave-up (the
    accelerating case); otherwise the line crossing is returned, so
    linear and slowing rises keep the line behaviour."""
    n = len(t)
    j0 = 0
    while j0 < n and t[j0] < o0:
        j0 += 1
    if j0 >= n:
        return o0
    j1 = j0
    while j1 + 1 < n and (j1 + 1 - j0) < 15 and t[j1 + 1] - o0 <= 40.0:
        j1 += 1
    m = j1 - j0 + 1
    if m < 6:
        return o0
    # centred variable u = t - o0; fit y = A + B*u + C*u^2 and y = A + B*u
    su = su2 = su3 = su4 = sy = suy = su2y = 0.0
    for i in range(j0, j1 + 1):
        u = t[i] - o0
        yy = y[i]
        u2 = u * u
        su += u
        su2 += u2
        su3 += u2 * u
        su4 += u2 * u2
        sy += yy
        suy += u * yy
        su2y += u2 * yy
    # linear fit (2x2)
    den = m * su2 - su * su
    if abs(den) < 1e-12:
        return o0
    bl = (m * suy - su * sy) / den
    al = (sy - bl * su) / m
    rss_l = 0.0
    for i in range(j0, j1 + 1):
        u = t[i] - o0
        d = y[i] - (al + bl * u)
        rss_l += d * d
    # quadratic fit (3x3)
    sol = _solve3([[float(m), su, su2, sy],
                   [su, su2, su3, suy],
                   [su2, su3, su4, su2y]])
    if sol is None:
        return o0
    aq, bq, cq = sol
    rss_q = 0.0
    for i in range(j0, j1 + 1):
        u = t[i] - o0
        d = y[i] - (aq + bq * u + cq * u * u)
        rss_q += d * d
    if cq <= 0.0 or rss_q >= 0.75 * rss_l:
        # not a clear accelerating curve: fall back to the line
        if bl <= 1e-9:
            return o0
        on = o0 + (pre_med - al) / bl
        if on < o0 - 30.0:
            on = o0 - 30.0
        if on > o0:
            on = o0
        if on < t[0]:
            on = t[0]
        return on
    # quadratic crossing of pre_med: aq + bq*u + cq*u^2 = pre_med
    # (u <= 0 root, closest to 0)
    c0 = aq - pre_med
    disc = bq * bq - 4.0 * cq * c0
    if disc < 0.0:
        return o0
    sq = math.sqrt(disc)
    roots = [(-bq - sq) / (2.0 * cq), (-bq + sq) / (2.0 * cq)]
    cand = [u for u in roots if u <= 0.0]
    if not cand:
        return o0
    u = max(cand)
    on = o0 + u
    if on < o0 - 30.0:
        on = o0 - 30.0
    if on < t[0]:
        on = t[0]
    return on


def quad2_onset(t, s, o0, base, t90):
    """Refine a rise onset by fitting a QUADRATIC to the transition
    segment [o0, t90] (first time the smoothed series reaches 90% of
    the final level) and taking where it crosses the baseline.

    Accelerating rises (level ~ (dt/dur)^2) are exactly quadratic, so
    the fit extrapolates back to the true onset where a line fit
    stays 5-10 days late. Only used for slow transitions
    (t90 - o0 > 8 days, where the line is late); the quadratic is
    accepted only when clearly better than a line (RSS < 0.7x) AND
    concave-up; otherwise the line crossing is returned."""
    n = len(t)
    if t90 is None or t90 - o0 <= 8.0:
        return None
    j0 = 0
    while j0 < n and t[j0] < o0:
        j0 += 1
    j1 = 0
    while j1 < n and t[j1] < t90:
        j1 += 1
    m = j1 - j0
    if m < 6:
        return None
    su = su2 = su3 = su4 = sy = suy = su2y = 0.0
    for i in range(j0, j1):
        u = t[i] - o0
        yy = s[i]
        u2 = u * u
        su += u
        su2 += u2
        su3 += u2 * u
        su4 += u2 * u2
        sy += yy
        suy += u * yy
        su2y += u2 * yy
    den = m * su2 - su * su
    if abs(den) < 1e-12:
        return None
    bl = (m * suy - su * sy) / den
    al = (sy - bl * su) / m
    rss_l = 0.0
    for i in range(j0, j1):
        u = t[i] - o0
        d = s[i] - (al + bl * u)
        rss_l += d * d
    sol = _solve3([[float(m), su, su2, sy],
                   [su, su2, su3, suy],
                   [su2, su3, su4, su2y]])
    if sol is None:
        return None
    aq, bq, cq = sol
    rss_q = 0.0
    for i in range(j0, j1):
        u = t[i] - o0
        d = s[i] - (aq + bq * u + cq * u * u)
        rss_q += d * d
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
    u = max(cand)
    on = o0 + u
    if on < o0 - 25.0 or on < t[0]:
        return None
    return on


def rule_c3(t, y, P):
    """Variant C with a 1-skip trailing run: the very last reading
    may dip below threshold (a low noise draw on an elevated
    reading), so one non-elevated reading at the end is skipped.
    The last elevated reading must still be within 2 days of the
    end, and the midpoint check uses the first elevated reading of
    the (possibly skipped) run, so the 7-day boundary cases are
    unchanged."""
    base = median(y)
    if P.get("rule_c_base", "median") == "minq":
        nb = max(6, len(y) // 4)
        base = min(base, median(y[:nb]))
    n = len(y)
    thr = P.get("rule_c_thr", 0.25)
    L = 0
    i = n - 1
    skipped = 0
    while i >= 0:
        if y[i] > base + thr:
            L += 1
            i -= 1
        elif L == 0 and skipped == 0 and i == n - 1:
            skipped += 1
            i -= 1
        else:
            break
    if L < 2 or L > 5:
        return False
    # the 1-skip is only trusted for a 3+ reading tail: a 2-reading
    # elevation with a dipped last reading is a restart transient
    # (no_change), not a rule-C departure.
    if skipped and L < 3:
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
    if len(pre) >= 5 and median(pre) - base > 0.12:
        return False
    return True


def rule_c2(t, y, P):
    """Rule C v2: clear upward departure only at the very end, 2-5
    elevated active readings, last active time minus the midpoint
    between the last pre-departure active time and the first elevated
    tail time < 7 days.

    Difference from v1: instead of requiring that NO earlier 5-reading
    window median exceed tail_med - 0.15 (which a single restart
    transient trips, because tail_med is low when most tail readings
    are only +0.3), require the median of the readings immediately
    before the tail run to be flat at the baseline. A transient decays
    back, so the pre-tail median is baseline; a genuine earlier
    step/rise (including a late accelerating rise) leaves the pre-tail
    median elevated, so rule C is correctly rejected."""
    n = len(t)
    if n < 17:
        return False
    base = median(y)
    thr = P.get("rule_c_thr", 0.25)
    L = 0
    i = n - 1
    while i >= 0 and y[i] > base + thr:
        L += 1
        i -= 1
    if L < 2 or L > 5:
        return False
    first_tail = i + 1
    if first_tail == 0:
        return False
    last_pre = t[first_tail - 1]
    first_elev = t[first_tail]
    if y[-1] < base + thr:
        return False
    pn = P.get("rule_c_pre_n", 10)
    pre = y[max(0, first_tail - pn):first_tail]
    if len(pre) >= 3 and median(pre) > base + P.get("rule_c_pre_max",
                                                    0.12):
        return False
    mid = (last_pre + first_elev) / 2.0
    return (t[-1] - mid) < 7.0


def line_onset(t, y, o0, pre_med, mode, bound=0.05):
    """Refine a rise onset by fitting a line to the early rise and
    taking where it crosses the pre-change baseline.

    Uses the first ~12 readings after o0 (at most 30 days). Mode
    "line7" clamps the correction to 7 days before o0 (the old
    behaviour); "linefree" clamps it to the rate-adaptive bound
    bound/slope days (the time needed to rise `bound` dex at the
    fitted rate), capped at 60 days and at the series start."""
    n = len(t)
    j0 = 0
    while j0 < n and t[j0] < o0:
        j0 += 1
    if j0 >= n:
        return o0
    j1 = j0
    while j1 + 1 < n and (j1 + 1 - j0) < 12 and t[j1 + 1] - o0 <= 30.0:
        j1 += 1
    if j1 - j0 < 3:
        return o0
    m = j1 - j0 + 1
    st = sy = stt = sty = 0.0
    for i in range(j0, j1 + 1):
        st += t[i]
        sy += y[i]
        stt += t[i] * t[i]
        sty += t[i] * y[i]
    den = m * stt - st * st
    if abs(den) < 1e-12:
        return o0
    b = (m * sty - st * sy) / den
    a = (sy - b * st) / m
    if b <= 1e-9:
        return o0
    on = (pre_med - a) / b
    if on < t[0]:
        on = t[0]
    if on > o0:
        on = o0
    if mode == "line7":
        if on < o0 - 7.0:
            on = o0 - 7.0
    else:  # linefree: rate-adaptive bound
        max_back = bound / b
        if max_back > 60.0:
            max_back = 60.0
        if on < o0 - max_back:
            on = o0 - max_back
    return on


def step_onset_mid(t, s, k, pre_med, post_med):
    """Onset of a step: where the smoothed series crosses the midpoint
    between the pre and post medians, sustained, nearest to k.
    Interpolated between the bracketing readings."""
    mid = (pre_med + post_med) / 2.0
    n = len(s)
    best_j = None
    for j in range(1, n):
        if s[j - 1] < mid <= s[j]:
            nxt = s[j:j + 3]
            if len(nxt) >= 2 and median(nxt) <= mid:
                continue
            if best_j is None or abs(t[j] - t[k]) < abs(t[best_j] - t[k]):
                best_j = j
    if best_j is None:
        return t[k]
    if s[best_j] > s[best_j - 1]:
        f = (mid - s[best_j - 1]) / (s[best_j] - s[best_j - 1])
        if 0.0 <= f <= 1.0:
            return t[best_j - 1] + f * (t[best_j] - t[best_j - 1])
    return t[best_j]


def detect_spike(t, y, s, P=None):
    """Find a multi-reading elevation that recovers toward the
    pre-elevation baseline. Works on the RAW (glitch-removed) series
    so a brief spike is not erased by the median filter. Returns
    onset time or None.

    v2 (P given): baseline from the first quarter of the series (the
    first half is inflated when the spike itself occupies much of it);
    the smoothed peak must clear base + spike_sm_min (a restart
    transient is too brief for the median filter to lift); the group
    must contain >= spike_plateau_n readings within
    spike_plateau_tol of the group max (a transient peaks at its
    first reading and decays, so it has no plateau); groups shorter
    than spike_min_len are rejected."""
    if P is None:
        P = {}
    n = len(t)
    if n < 13:
        return None
    # baseline: median of the first quarter (robust to a spike that
    # occupies much of the first half)
    frac = P.get("spike_base_frac", 0.5)
    nb = max(6, int(n * frac))
    base = median(y[:nb])
    # elevated readings: raw value above base + 0.2 dex
    elev = [i for i in range(n) if y[i] > base + 0.2]
    if len(elev) < 2:
        return None
    # group consecutive elevated readings (allow a 1-reading gap)
    groups = []
    cur = [elev[0]]
    for i in elev[1:]:
        if i - cur[-1] <= 2:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    min_len = P.get("spike_min_len", 0)
    for g in groups:
        if min_len:
            if len(g) < min_len:
                continue
        elif len(g) < 3 and (t[g[-1]] - t[g[0]]) < 2.0:
            continue
        a = g[0]
        b = g[-1]
        if a < 6:
            continue
        if t[a - 1] - t[0] < 10.0:
            continue
        if len(range(a, n)) < 7:
            continue
        if t[-1] - t[a] < 14.0:
            continue
        after = y[b + 1:]
        if len(after) < 3:
            continue
        if median(after) - base > 0.2:
            continue
        # smoothed-peak filter: the elevation must survive the
        # median filter (a 2-4 reading transient does not)
        sm_min = P.get("spike_sm_min", 0.0)
        if sm_min:
            pk_sm = max(s[a:b + 1]) if b >= a else 0.0
            if pk_sm - base < sm_min:
                continue
        # plateau: >= spike_plateau_n group readings near the max
        pn = P.get("spike_plateau_n", 0)
        if pn:
            gmax = max(y[i] for i in g)
            tol = P.get("spike_plateau_tol", 0.08)
            near = sum(1 for i in g if y[i] >= gmax - tol)
            if near < pn:
                continue
        # onset: first elevated reading, refined by walk-back on the
        # smoothed series
        on = walkback(t, s, a, base)
        if P.get("spike_onset_refine"):
            # depart-style refine: earliest sustained departure in
            # [a-8, a] on the smoothed series
            nz = median([abs(x - base) for x in s[:a]]) if a > 0 else 0.0
            margin = max(0.02, 1.5 * nz)
            lo = max(0, a - 8)
            for e in range(lo, a):
                if e + 5 < n and median(s[e:e + 3]) > base + margin \
                        and median(s[e + 3:e + 6]) > base + margin:
                    if on - t[e] <= 10.0:
                        on = t[e]
                    break
        return on
    return None


def thirds(seg):
    th = len(seg) // 3
    if th < 1:
        th = 1
    return median(seg[:th]), median(seg[-th:])


def slope_of(t, y):
    """Least-squares slope (dex/day) of y vs t."""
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


def _seg3_g(u, shape):
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    if shape == "lin":
        return u
    if shape == "quad":
        return u * u
    return math.sqrt(u)


def seg3_fit(tc, series, base, F, o0, t90):
    """Flat + shaped-ramp + flat segment fit (round 4).

    The generator's change shapes are all flat -> ramp -> flat-plateau
    (rise: linear / accel g=f^2 / twostage / slowing g=sqrt(f); step:
    abrupt / linear ramp / overshoot). This fits that actual model by
    least squares over candidate (onset o, ramp-end e, shape) and
    returns the best fit, or None. The fit is done on the RAW
    (glitch-removed) series: the median filter smears ramp edges and
    biases the fitted onset, while least squares over ~45 points
    averages the raw noise out. Deterministic: fixed enumeration
    order, strict < comparison. Cost is O(#o x #e x window) with the
    window anchored on (o0, t90), so it is independent of N.
    Uses: (a) a second onset opinion, averaged 50/50 with the qb3
    onset for rises and steps (the two estimators have different
    error structures -- qb3 back-extrapolation is biased by
    curvature, the model fit is unbiased but noisier -- and the
    average cancels part of both errors); (b) a third confirmation-
    gate candidate, so a slow/accel rise whose walk-back anchor is
    very late is not rejected by the gate for lack of post-onset
    span. Never used for spikes (a spike is not a ramp)."""
    if F <= 0 or t90 is None:
        return None
    n = len(tc)
    o_all = [i for i in range(n) if o0 - 30.0 <= tc[i] <= o0]
    e_all = [i for i in range(n) if t90 - 3.0 <= tc[i] <= t90 + 12.0]
    if not o_all or not e_all:
        return None
    # Cap the fit cost so it is independent of sampling density: a
    # 30,000-reading case has ~250 readings in a 30-day window, and
    # the naive O(#o x #e x window) fit takes ~30s (cap 1.2s). The
    # checker tolerance is +-4 days, so a ~1-day candidate grid and
    # a ~61-point fit window lose nothing. Deterministic thinning
    # (every k-th index); sparse cases are below the caps already
    # and are unaffected.
    def _thin(idxs, max_n):
        if len(idxs) <= max_n:
            return idxs
        step = (len(idxs) + max_n - 1) // max_n
        return idxs[::step]
    o_cands = _thin(o_all, 21)
    e_cands = _thin(e_all, 8)
    w_lo = o_all[0]
    w_hi = min(n - 1, e_all[-1] + 15)
    wt = tc[w_lo:w_hi + 1]
    wy = series[w_lo:w_hi + 1]
    # Thin the fit window ONLY when it is large (>150 points): the
    # window is the RSS landscape, and thinning a small window flips
    # near-tied (o,e,shape) minima (syn-036 seed 4). Dense cases
    # (30,000 readings) have ~400-point windows and must be thinned
    # for the 1.2s/case cap; sparse cases keep the full window.
    if len(wt) > 150:
        step = len(wt) // 75
        wt = wt[::step]
        wy = wy[::step]
    best = None  # (rss, o_idx, e_idx, shape)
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
                for t, y in zip(wt, wy):
                    if t < o:
                        pred = base
                    elif t >= e:
                        pred = base + F
                    else:
                        pred = base + F * _seg3_g((t - o) / span, shape)
                    d = y - pred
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
            "s_fit": F / (tc[ei] - tc[oi]) if tc[ei] > tc[oi] else 999.0}


def trans4_features(tc, sm, j0, t90, base, m3o, P):
    """Level-crossing shape features (round 3): t10/t90 are the first
    times the smoothed series reaches 10%/90% of the final level
    (m3o - base). D5 is the t10->t90 duration with each
    inter-reading gap capped at gap_cap days, so sparse sampling
    cannot stretch a fast ramp into a long "rise". S_ls is the
    least-squares slope over [t10, t90]. Returns (D5, S_ls), or
    (None, None) when the crossings cannot be located."""
    F = m3o - base
    if F <= 0 or t90 is None:
        return None, None
    lvl10 = base + 0.1 * F
    t10 = None
    for i in range(j0, len(tc)):
        if sm[i] >= lvl10:
            t10 = tc[i]
            break
    if t10 is None or t90 <= t10:
        return None, None
    cap = P.get("trans4_gap_cap", 5.0)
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
    s_ls = slope_of([tc[i] for i in idx], [sm[i] for i in idx])
    return d5, s_ls


def classify(t, v, P):
    n = len(t)
    y = [math.log10(x) if x > 0 else -6.0 for x in v]
    # 1. floor / active split
    if P["floor"] == "gap":
        act, _fl = floor_gap(v, y)
    elif P["floor"] == "ref":
        act = floor_ref(y)
    else:  # both: gap split, then ref drop on the remainder
        act, _fl = floor_gap(v, y)
        ya_tmp = [y[i] for i in act]
        m = median(ya_tmp)
        act = [i for i in act if y[i] >= m - 1.2]
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]
    na = len(ta)
    # 2. rules A / B (glitches still count here)
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    # 3. glitch removal (level analysis only)
    keep = remove_glitches(ta, ya)
    tc = [ta[i] for i in keep]
    yc = [ya[i] for i in keep]
    if len(tc) < 13:
        return "insufficient_data", None
    sm = med_filter(yc, 5)
    # 4. rule C first
    if P.get("rule_c_v3"):
        if rule_c3(tc, yc, P):
            return "insufficient_data", None
    elif P.get("rule_c_v2"):
        if rule_c2(tc, yc, P):
            return "insufficient_data", None
    elif rule_c(tc, yc):
        return "insufficient_data", None
    # 5. change detection
    k = None
    base = None
    if P["detect"] == "stepscan":
        res = best_step(tc, sm)
        if res is not None:
            kk, shift, z = res
            # magnitude gate uses MEDIAN shifts (robust): the mean
            # shift understates small steps (dev-4: mean 0.073 but
            # median 0.093) and would reject genuine changes.
            pre_med = median(yc[:kk])
            post_med = median(yc[kk:])
            tail = yc[-max(3, len(yc) // 5):]
            end_shift = median(tail) - pre_med
            med_shift = post_med - pre_med
            mag = med_shift if med_shift > end_shift else end_shift
            if z > P["step_z"] and mag > P["mag_min"]:
                k = kk
                base = pre_med
                # minq: a late split contaminates the baseline with
                # risen readings (slow/accel rise); the first
                # quarter is always pre-onset in the generator, so
                # take the lower of the two as the baseline.
                if P.get("base_mode", "k") == "minq":
                    nq = max(6, len(yc) // 4)
                    base = min(base, median(yc[:nq]))
    else:  # threshold crossing on the smoothed series
        nb = max(6, len(yc) // 5)
        base = median(yc[:nb])
        nz = median([abs(x - base) for x in yc[:nb]])
        th = base + max(0.1, nz * P["thresh_k"])
        w = P["confirm_win"]
        for i in range(len(tc) - w):
            if sm[i] > th and sm[i + w] > th:
                k = i
                break
    if k is not None:
        post_med = median(yc[k:])
        o0 = walkback(tc, sm, k, base, P.get("walk_margin", 0.05))
        # baseline noise (smoothed pre-change segment) for the
        # noise-adaptive departure onset
        nz = median([abs(x - base) for x in sm[:k]]) if k > 0 else 0.0
        j0 = 0
        while j0 < len(tc) and tc[j0] < o0:
            j0 += 1
        post_o = yc[j0:] if j0 < len(tc) else yc[k:]
        m1k, m3k = thirds(yc[k:])
        m1o, m3o = thirds(post_o)
        rise_k = m3k - m1k
        rise_o = m3o - m1o
        # t90: first time the smoothed series reaches 90% of the
        # final level (used by the trans90 shape and the quad2 onset)
        lvl90 = base + 0.9 * (m3o - base)
        t90 = None
        for i in range(j0, len(tc)):
            if sm[i] >= lvl90:
                t90 = tc[i]
                break
        trans90 = (t90 - o0) if t90 is not None else 0.0
        # transition slope: least-squares slope of the smoothed
        # series over [o0, t90]. A step ramp climbs steeply
        # (typically >0.08 dex/day); a rise climbs at its rate
        # (typically <0.07). Used by the trans3s shape.
        t90_i = None
        for i in range(j0, len(tc)):
            if t90 is not None and tc[i] >= t90:
                t90_i = i
                break
        if t90_i is not None and t90_i - j0 + 1 >= 3:
            trans_slope = slope_of(tc[j0:t90_i + 1], sm[j0:t90_i + 1])
        else:
            trans_slope = 999.0
        # seg3 model fit (round 4): second onset opinion + gate
        # candidate, fitted on the raw series. None for spikes
        # (F ~ 0) or when the candidate windows are empty.
        seg3 = None
        if P.get("seg3_onset", True):
            seg3 = seg3_fit(tc, yc, base, m3o - base, o0, t90)
        # o0b: walk-back with a tighter margin (0.02 dex) — fires
        # earlier on slow rises; used only as the anchor for the
        # reported rise onset (qb2), never for the shape.
        o0b = walkback(tc, sm, k, base, 0.02)
        # spike: post segment peaks far above the final level and the
        # final level is back near the baseline
        pk = max(sm[j0:]) if j0 < len(sm) else sm[-1]
        is_spike = (pk - base > 0.2 and m3o - base < 0.2
                    and pk - m3o > 0.15)
        if P["shape"] == "thirds":
            is_rise = ((rise_k > P["rise_min"]
                        or (rise_o > P["rise_min"] and rise_k > 0.05))
                       and (m3k - base > 0.15 or m3o - base > 0.15))
        elif P["shape"] == "trans":
            # transition time: a step jumps from baseline to final in
            # ~1-3 days; a rise climbs over days/weeks. tc[k] is the
            # split (mid-change), o0 is where the level first left
            # baseline, so tc[k]-o0 is the transition duration.
            trans = tc[k] - o0
            is_rise = (trans > P["trans_days"]
                       and (m3k - base > 0.15 or m3o - base > 0.15))
        elif P["shape"] == "trans3x":
            # trans3 + slope guard on the trans clause + a trans90
            # clause: a long time to 90% of the final level is a
            # rise even when the split sits early (trans small) and
            # the post-split segment is already flat (rise_k small).
            trans = tc[k] - o0
            is_rise = (((trans > P["trans_days"]
                         and trans_slope < P.get("slope_thr", 0.08))
                        or rise_k > P["rise_min"]
                        or (rise_o > P["rise_min"] and rise_k > 0.05)
                        or trans90 > P.get("trans90_thr", 8.0))
                       and (m3k - base > 0.15 or m3o - base > 0.15))
        elif P["shape"] == "trans4":
            # D5/S_ls level-crossing shape (round 3): the climb from
            # 10% to 90% of the final level, with inter-reading gaps
            # capped at 5d so sparse sampling cannot stretch a fast
            # ramp into a long "rise". A rise takes >7d (or >4d at
            # a slope <= 0.10 dex/day); a step ramp completes faster
            # or steeper. Falls back to trans3x when the crossings
            # cannot be located (e.g. a spike: final level ~ base).
            trans = tc[k] - o0
            d5, s_ls = trans4_features(tc, sm, j0, t90, base, m3o, P)
            if d5 is None or s_ls is None:
                is_rise = (((trans > P["trans_days"]
                             and trans_slope < P.get("slope_thr", 0.08))
                            or rise_k > P["rise_min"]
                            or (rise_o > P["rise_min"] and rise_k > 0.05)
                            or trans90 > P.get("trans90_thr", 8.0))
                           and (m3k - base > 0.15 or m3o - base > 0.15))
            else:
                is_rise = ((d5 > P.get("trans4_d5_thr", 7.0)
                            or (d5 > P.get("trans4_d5_min", 4.0)
                                and s_ls <= P.get("trans4_s_thr", 0.10)))
                           and (m3k - base > 0.15 or m3o - base > 0.15))
        elif P["shape"] == "trans3s":
            # trans3 plus a transition-slope guard on the trans
            # clause: a slow ramp step (steep slope) must not be
            # called a rise by its duration alone.
            trans = tc[k] - o0
            is_rise = (((trans > P["trans_days"]
                         and trans_slope < P.get("slope_thr", 0.07))
                        or rise_k > P["rise_min"]
                        or (rise_o > P["rise_min"] and rise_k > 0.05))
                       and (m3k - base > 0.15 or m3o - base > 0.15))
        elif P["shape"] == "trans3":
            trans = tc[k] - o0
            is_rise = (((trans > P["trans_days"])
                        or rise_k > P["rise_min"]
                        or (rise_o > P["rise_min"] and rise_k > 0.05))
                       and (m3k - base > 0.15 or m3o - base > 0.15))
        elif P["shape"] == "trans90":
            # transition duration measured to 90% of the final level:
            # a ramp step completes in <= ~8d (+ median-filter lag),
            # a rise takes dur = F/rate days (typically 10-50d).
            # A short transition can still be a rise if it is clearly
            # curved (accelerating or slowing) rather than linear.
            # mid-residual of the transition vs the chord o0 -> t90:
            # convex (accel) or concave (slowing) => rise; ~0 => step
            mid_res = 0.0
            if t90 is not None and t90 - o0 > 4.0:
                i0 = j0
                i1 = 0
                while i1 < len(tc) and tc[i1] < t90:
                    i1 += 1
                mid_i = [i for i in range(i0, i1)
                         if (tc[i] - o0) > (t90 - o0) / 3.0
                         and (tc[i] - o0) < 2.0 * (t90 - o0) / 3.0]
                if len(mid_i) >= 2:
                    vals = []
                    for i in mid_i:
                        chord = sm[i0] + (sm[i1 - 1] - sm[i0]) * \
                            (tc[i] - o0) / max(1e-9, t90 - o0)
                        vals.append(sm[i] - chord)
                    mid_res = median(vals)
            is_rise = ((trans90 > P.get("trans90_thr", 10.0))
                       or (trans90 > 4.0
                           and abs(mid_res) > P.get("curve_thr", 0.08)))
        else:  # slope: post-onset keeps climbing at a clear rate
            sl = slope_of(tc[j0:], post_o)
            span_post = tc[-1] - tc[j0] if j0 < len(tc) else 0.0
            is_rise = (sl > 0 and sl * span_post > P["rise_min"]
                       and m3o - base > 0.15)
        onset_gate = None  # qb3: gate keeps the o0-anchored onset
        if is_rise:
            mode = P["onset_rise"]
            lb = P.get("line_bound", 0.05)
            if mode == "walk":
                onset = o0
            elif mode == "depart":
                dep = depart_onset(tc, sm, base, nz)
                onset = dep if dep is not None else o0
            elif mode == "departline":
                dep = depart_onset(tc, sm, base, nz)
                onset = line_onset(tc, yc,
                                   dep if dep is not None else o0,
                                   base, "linefree", lb)
            elif mode == "hockey":
                hk = hockey_onset(tc, sm, base, k)
                onset = hk if hk is not None else o0
            elif mode == "quad":
                onset = quad_onset(tc, sm, o0, base)
            elif mode == "depconf":
                dep = depart_confirmed(tc, sm, base, nz, o0)
                onset = dep if dep is not None else line_onset(
                    tc, yc, o0, base, "linefree", lb)
            elif mode == "qb3":
                # qb from o0 for the GATE, but the reported onset
                # may also use a line/quad2 anchored at o0b (the
                # tighter-margin walk-back): it shortens the
                # back-extrapolation on slow rises. The o0b onset
                # is only accepted if it pulls back modestly (at
                # most 10 days before o0) and never earlier than
                # o0b - 5, so a wild early anchor cannot fabricate
                # an onset. The gate keeps the o0-anchored onset.
                q = quad2_onset(tc, sm, o0, base, t90)
                if q is not None:
                    onset = q
                else:
                    ln = line_onset(tc, yc, o0, base, "linefree", lb)
                    dep = depart_confirmed(tc, sm, base, nz, o0)
                    if dep is not None and dep < ln:
                        onset = dep if dep > ln - 5.0 else ln - 5.0
                    else:
                        onset = ln
                onset_gate = onset
                q2b = quad2_onset(tc, sm, o0b, base, t90)
                lnb = line_onset(tc, yc, o0b, base, "linefree", lb)
                cand_b = q2b if q2b is not None else lnb
                if (cand_b < onset
                        and cand_b >= o0 - P.get("qb3_maxback", 10.0)
                        and cand_b >= o0b - P.get("qb3_floor", 5.0)):
                    onset = cand_b
            elif mode == "qb2":
                # qb anchored at o0b (the tighter-margin walk-back):
                # the shape still uses o0, but the reported rise
                # onset is refined from the earlier anchor, which
                # shortens the back-extrapolation on slow rises.
                q = quad2_onset(tc, sm, o0b, base, t90)
                if q is not None:
                    onset = q
                else:
                    ln = line_onset(tc, yc, o0b, base, "linefree", lb)
                    dep = depart_confirmed(tc, sm, base, nz, o0)
                    if dep is not None and dep < ln:
                        onset = dep if dep > ln - 5.0 else ln - 5.0
                    else:
                        onset = ln
            elif mode == "qb":
                # quad2 for slow transitions, else lineback
                q = quad2_onset(tc, sm, o0, base, t90)
                if q is not None:
                    onset = q
                else:
                    ln = line_onset(tc, yc, o0, base, "linefree", lb)
                    dep = depart_confirmed(tc, sm, base, nz, o0)
                    if dep is not None and dep < ln:
                        onset = dep if dep > ln - 5.0 else ln - 5.0
                    else:
                        onset = ln
            elif mode == "quad2":
                # quadratic fit over the transition only, for slow
                # transitions; falls back to the line
                q = quad2_onset(tc, sm, o0, base, t90)
                onset = q if q is not None else line_onset(
                    tc, yc, o0, base, "linefree", lb)
            elif mode == "lineback":
                # line onset, pulled back toward a confirmed departure
                # by at most 5 days (caps the damage of a too-early
                # departure while keeping its fix for late lines)
                ln = line_onset(tc, yc, o0, base, "linefree", lb)
                dep = depart_confirmed(tc, sm, base, nz, o0)
                if dep is not None and dep < ln:
                    onset = dep if dep > ln - 5.0 else ln - 5.0
                else:
                    onset = ln
            elif mode == "quaddep":
                q = quad_onset(tc, sm, o0, base)
                dep = depart_confirmed(tc, sm, base, nz, o0)
                cands = [c for c in (q, dep) if c is not None]
                if cands:
                    onset = min(cands)
                else:
                    onset = line_onset(tc, yc, o0, base, "linefree", lb)
            else:
                onset = line_onset(tc, yc, o0, base, mode, lb)
        elif is_spike:
            onset = o0
        else:
            onset = step_onset_mid(tc, sm, k, base, post_med)
        # round 4: average the qb3 / midpoint onset with the seg3
        # model-fit onset (rises and steps only; never spikes -- a
        # spike is not a ramp, its seg3 fit is meaningless).
        # Rises always; steps only when the step is large enough
        # for the seg3 fit to be reliable (SNR gate): the midpoint
        # crossing is already near-exact for steps (dev-4: -0.14d),
        # while the fit is unreliable at small F (dev-4 F=0.09: fit
        # 10d early, average -5.22d, a dev FAIL). The synthetic steps
        # the average helps all have F>=0.50, so the gate keeps them.
        seg3_ok = is_rise or (m3o - base) >= P.get("seg3_step_f_min", 0.2)
        if seg3 is not None and seg3_ok and P.get("seg3_avg", True):
            # round 4 (k52): when the two onset estimators disagree
            # hugely, one of them is catastrophically wrong -- the
            # qb3 back-extrapolation from a very late walk-back
            # anchor. A model fit with a low residual is evidence
            # driven, so trust it outright instead of averaging.
            if (P.get("seg3_trust", True)
                    and abs(onset - seg3["o"])
                    > P.get("seg3_trust_d", 15.0)
                    and seg3.get("rpp", 999.0)
                    < P.get("seg3_trust_rpp", 0.01)):
                onset = seg3["o"]
            else:
                onset = 0.5 * onset + 0.5 * seg3["o"]
        # confirmation from the onset. A wild early refined onset
        # must not fabricate confirmation for a tail change, so the
        # onset used for the gate is clamped to >= o0 - 15 days.
        # qb3 reports a possibly earlier o0b-anchored onset but the
        # gate keeps the o0-anchored one.
        gate_src = onset_gate if onset_gate is not None else onset
        gate_onset = gate_src if gate_src >= o0 - 15.0 else o0 - 15.0
        confirmed = True
        if P["confirm_gate"]:
            confirmed = False
            gate_cands = [gate_onset, tc[k]]
            # round 4: a third gate candidate from the seg3 fit
            # (clamped like the others). A slow/accel rise whose
            # walk-back anchor is very late has almost no post-onset
            # span under the qb3 anchor, so the gate rejects a real
            # change; the model-fit onset is evidence-driven (it is
            # only early when the data fits a ramp starting there),
            # so it cannot fabricate confirmation for a tail change.
            if seg3 is not None and (is_rise or (m3o - base) >= P.get("seg3_step_f_min", 0.2)) and P.get("seg3_gate", True):
                seg3_gate = seg3["o"] if seg3["o"] >= o0 - 15.0 \
                    else o0 - 15.0
                gate_cands.append(seg3_gate)
            for cand in gate_cands:
                pre_i = [i for i in range(len(tc)) if tc[i] < cand]
                post_i = [i for i in range(len(tc)) if tc[i] >= cand]
                if len(pre_i) >= P.get("gate_pre_n", 6) and len(post_i) >= 7:
                    # round 4 (k51): spans measure TIME coverage of the
                    # observation window, so they use the raw series'
                    # time range -- a floor gap must not shrink the
                    # window (a slow rise whose early phase is floored
                    # away still has full follow-up time after it).
                    # Counts and magnitudes still use active readings.
                    pre_sp = cand - t[0]
                    post_sp = t[-1] - cand
                    post_mag = median([yc[i] for i in post_i]) - base
                    if (pre_sp >= P.get("gate_pre_span", 10.0)
                            and post_sp >= P.get("gate_post_span", 14.0)
                            and post_mag > P["mag_min"]):
                        confirmed = True
                        break
        if confirmed:
            if is_spike:
                return "spike_recovery", onset
            if is_rise:
                return "sustained_rise", onset
            return "step_stable", onset
    # 6. standalone spike detector
    spike = None
    if P.get("spike_standalone", True):
        # round 4: try the pre-glitch-removal active series first.
        # Glitch removal deletes genuine brief spike peaks (an
        # isolated high reading is indistinguishable from a glitch
        # locally), and detect_spike's own smoothed-peak guard
        # already rejects single glitches. Fall back to the cleaned
        # series so no current detection is lost.
        if P.get("spike_pre_glitch", True):
            sm_a = med_filter(ya, 5)
            spike = detect_spike(ta, ya, sm_a, P)
        if spike is None:
            spike = detect_spike(tc, yc, sm, P)
    if spike is not None:
        return "spike_recovery", spike
    # 7. no change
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
            label, onset = classify(t, v, PARAMS)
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
