# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/irwan11795/makefun-vibration-trend-20261129-v2/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/irwan11795/makefun-vibration-trend-20261129-v2/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify a vibration series and estimate the onset of any baseline change.
`main.py` (Python 3.13 stdlib only, no network) reads every `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching `.out` file
to `MAKEFUN_OUTPUT_DIR` (default `/output`).

Input: one JSON line `{"timestamps": [...], "values": [...]}` — 4–30,000
points, days 0–3650, values ≤ 1,000,000.
Output: one JSON line with exactly two keys `{"label": ..., "onset_time": ...}`.

## Labels

- `sustained_rise` — a gradual, continuing climb from the baseline.
- `step_stable` — a single jump to a new stable level.
- `spike_recovery` — a brief elevation that returns to baseline.
- `no_change` — flat within noise; no confirmed change.
- `insufficient_data` — too few active readings, too short an active
  span, or a departure confined to the tail (rules A / B / C).

## Method

1. **Floor split (log10 space).** The sensor floor is an absolute low
   level (all dev floor readings < 0.16, all active ≥ 0.17). A
   largest-gap split is accepted only for a genuine low cluster
   (gap ≥ 0.15 dex, lower max ≤ half the upper median, lower max
   ≤ 0.16 absolute, ≥ 2 lower readings; among passing gaps prefer the
   largest lower cluster so one glitch outlier cannot shadow the real
   floor). Otherwise the absolute threshold `v < 0.16` applies.
   A genuine floor level can itself drift upward ~0.7 dex over a
   series (dev-3: 0.028 → 0.157), so no trend test is used.
2. **Rules A / B.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` — the span rule beats any
   shape.
3. **Glitch removal.** Isolated single readings that deviate from both
   neighbours while the neighbours agree are dropped from level
   analysis (they still count for rules A / B). The first and last
   readings are never dropped: with no following/preceding reading
   there is no return-to-baseline to confirm a glitch, and an endpoint
   outlier may be a genuine rise/step endpoint.
4. **Change-point scan.** Best upward step on the median-filtered
   (window 5) log series, O(N) via prefix sums; z > 5 and a magnitude
   above 0.075 dex (median shift, or shift to the final level for a
   rise whose split lands early). The shape is read from the rise over
   the post-split segment and over the post-onset segment: a rise
   keeps climbing after the split, a step is flat after it.
5. **Onset per shape.** A step crosses the midpoint between its pre
   and post medians (the split can land early when the pre segment
   drifts up). A rise is refined by a local line crossing: fit a line
   to the first ~12 readings after the 0.05 dex walk-back onset and
   take where it crosses the pre-change baseline (exact for a linear
   rise at any rate; the correction is clamped to 7 days so a curved
   rise cannot overshoot). A spike is walked back to baseline.
   **Seg3 (new in this version):** a least-squares flat–ramp–flat
   fit (maximum-likelihood onset) is averaged 50/50 with the
   walk-back onset as a third onset candidate, gated by a
   step-significance floor — it fixes rise onsets that the walk-back
   lands late on.
6. **Confirmation.** Measured from the onset (or the split as an
   alternative): ≥ 6 pre readings spanning ≥ 10 days and ≥ 7 post
   readings spanning ≥ 14 days, with the post median actually above
   the pre baseline.
7. **Standalone spike detector.** A multi-reading elevation that
   recovers toward the pre-elevation baseline, with confirmation
   measured from the onset (a long gap can separate the spike from
   its recovery, as in dev-7).
8. **Rule C.** A departure confined to the last 2–5 elevated
   readings, with the last time minus the midpoint between the last
   pre-departure time and the first elevated tail time under 7 days,
   is `insufficient_data`. It is checked before the change-point scan
   so a median-filter walk-back cannot smear a tail jump backwards
   and make it look like a confirmed rise.

The program is fully deterministic (no randomness, no time, no
set/dict ordering) and runs a 30,000-point case in ~0.3–0.4 s, well
under the 1.2 s cap.

## Validation

- Dev cases: **8/8** via the kit checker.
- Synthetic generator mimicking the house generator (log-uniform
  baseline, absolute floor, glitches, gaps, all five shapes, boundary
  B/C cases): **94.1%** over 624 cases (3 seeds × 208), with
  `sustained_rise` 90.0%, `step_stable` 89.2%, `spike_recovery` 92.5%,
  `no_change` 97.7%, `insufficient_data` 100%.
- Fresh holdout (seed 4, never used for tuning): **94.2%** (196/208).
- Boundary suite (rules A / B / C, 32 cases over 4 seeds): **32/32**.
- Rule B boundary: span 13.9 d → `insufficient_data`, 14.0 d →
  `no_change`. Rule C boundary: tail 2–5 readings within 7 days →
  `insufficient_data`; 6+ tail readings or ≥ 8 days → judged on shape.
- N = 30,000: 0.31–0.40 s per case; byte-identical output from
  different working directories.

## License

MIT — see `LICENSE`.
