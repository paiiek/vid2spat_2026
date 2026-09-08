"""Score filled response sheets -> perceived-error per condition + raw-vs-fix + H1 correlation.

Run AFTER collecting responses_<id>.xlsx files in this folder. Reads key.json (experimenter) +
every responses_*.xlsx (except the template), converts clock->azimuth, computes circular perceived
error vs the true mocap azimuth, and reports the analysis the paper needs.

Clock -> azimuth (AmbiX, +left): az = wrap( ((12 - clock) % 12) * 30 ).
Primary metric = LATERAL error (fold front/back) = |sin| component, robust to front-back confusions.
"""
from __future__ import annotations
import os, glob, json, argparse
import numpy as np
from openpyxl import load_workbook

HERE = os.path.dirname(os.path.abspath(__file__))
_AP = argparse.ArgumentParser(description=__doc__)
_AP.add_argument("--sheet", default="수합표.xlsx",
                 help="collation workbook to score (2026-08 v1 run: 수합표.xlsx; "
                      "the re-run: 수합표_v2.xlsx)")
_AP.add_argument("--key", default="key.json")
_ARGS, _ = _AP.parse_known_args()
SHEET = os.path.join(HERE, _ARGS.sheet)
KEY = json.load(open(os.path.join(HERE, _ARGS.key)))
# reference OBJECTIVE AzMAE per condition (OmniAudio; from the paper) for the H1 correlation
OBJ_AZMAE = {"GT": 3.7, "fix_orac": 0.4, "fix_pred": 13.2, "raw": 73.8, "mono": 90.0}


def wrap(a):
    return (a + 180) % 360 - 180


def clock_to_az(c):
    if c is None or c == "":
        return None
    return wrap(((12 - float(c)) % 12) * 30.0)


def lateral(a):                      # fold front/back -> [-90,90]
    return np.degrees(np.arcsin(np.sin(np.radians(a))))


def circ_err(p, t):
    return abs(wrap(p - t))


def lateral_err(p, t):
    return abs(lateral(p) - lateral(t))


def trials():
    """Yield (listener, stimulus_id, [az_start, az_mid, az_end]) from both input forms.

    Per-listener responses_<id>.xlsx (what a listener fills) and 수합표.xlsx (the collation
    sheet the experimenter transcribes paper answer sheets into: one row per listener-trial,
    row 1 criteria, row 2 header, row 3 the '예시' row, which is skipped).
    """
    n = 0
    for f in [f for f in glob.glob(os.path.join(HERE, "responses_*.xlsx"))
              if "template" not in os.path.basename(f)]:
        lid = os.path.basename(f).replace("responses_", "").replace(".xlsx", "")
        ws = load_workbook(f, data_only=True)["Responses"]
        for r in range(2, ws.max_row + 1):
            sid = str(ws.cell(r, 2).value or "").replace("(play ", "").replace(".wav)", "")
            yield lid, sid, [clock_to_az(ws.cell(r, c).value) for c in (3, 4, 5)]
            n += 1
    coll = SHEET
    if os.path.exists(coll):
        wb = load_workbook(coll, data_only=True)
        # the 2026-08 collation sheet names its data tab 수합; the filled re-run workbook
        # (2026-09-07) names it 응답입력 -- same columns, same 예시 row on line 3
        ws = wb["수합"] if "수합" in wb.sheetnames else wb["응답입력"]
        for r in range(4, ws.max_row + 1):
            lid = str(ws.cell(r, 1).value or "").strip()
            if not lid or lid == "예시":
                continue
            sid = str(ws.cell(r, 4).value or "").strip()
            cs = [clock_to_az(ws.cell(r, c).value) for c in (5, 6, 7)]
            if all(c is None for c in cs):
                continue          # a pre-laid block nobody has run yet
            yield lid, sid, cs
            n += 1
    if not n:
        print("No filled sheets yet (template/example rows only).")



def _sheet_exclusions():
    """Participant-level exclusions 1/3/4 of protocol 6.1, read from the 참가자정보 tab."""
    f = SHEET
    if not os.path.exists(f):
        return set()
    wb = load_workbook(f, data_only=True)
    if "참가자정보" not in wb.sheetnames:
        return set()
    ws = wb["참가자정보"]
    out = set()
    hdr = [str(c.value or "").strip() for c in ws[1]]
    if "포함여부" in hdr:
        # filled re-run workbook (2026-09-07): one row per listener --
        # 참가자ID | 헤드폰 스크린 | CATCH_left | CATCH_right | 포함여부 | 제외사유
        i_hp, i_inc = hdr.index("헤드폰 스크린"), hdr.index("포함여부")
        for r in range(2, ws.max_row + 1):
            lid = ws.cell(r, 1).value
            if not lid:
                continue
            if ws.cell(r, i_hp + 1).value != "PASS" or ws.cell(r, i_inc + 1).value != "포함":
                out.add(str(lid).strip())
        return out
    for r in range(3, ws.max_row + 1):
        lid = ws.cell(r, 1).value
        if not lid:
            continue
        if ws.cell(r, 10).value != "통과" or ws.cell(r, 7).value != "정상" \
           or ws.cell(r, 12).value != "예":
            out.add(str(lid).strip())
    return out


def _best_constant(cond):
    """Oracle constant-clock response for one condition: the input-free bar, as in R1_chance."""
    stim = [s for s, k in KEY.items() if k["condition"] == cond]
    best = None
    for c in range(1, 13):
        p = clock_to_az(c)
        e = np.mean([np.mean([lateral_err(p, KEY[s][f"true_az_{q}"])
                              for q in ("start", "mid", "end")]) for s in stim])
        best = e if best is None else min(best, e)
    return best


def main():
    rows = []; catch = []
    for lid, sid, cs in trials():
        if sid.startswith("CATCH"):
            side = "left" if "left" in sid else "right"
            got = cs[1]
            ok = (got is not None) and ((side == "left" and got > 0) or (side == "right" and got < 0))
            catch.append((lid, side, got, ok)); continue
        k = KEY.get(sid)
        if not k or any(c is None for c in cs):
            continue
        tt = [k["true_az_start"], k["true_az_mid"], k["true_az_end"]]
        full = np.mean([circ_err(p, t) for p, t in zip(cs, tt)])
        lat = np.mean([lateral_err(p, t) for p, t in zip(cs, tt)])
        rows.append(dict(listener=lid, sid=sid, clip=k["clip"], cond=k["condition"],
                         kind=k["kind"], full_err=full, lat_err=lat))
    if not rows:
        print("No scorable rows."); return

    # ---- pre-registered participant-level exclusion, applied BEFORE any statistic.
    # Rule (fixed 2026-08-22, before any listener ran): a listener is excluded if ANY catch
    # trial is wrong. The catch tolerance is a half-plane (left catch must be reported anywhere
    # in the left half, right in the right half), so a listener who is attending and wearing the
    # headphones the right way round cannot fail it; failing one is evidence, not noise.
    # Failing BOTH in the opposite direction additionally indicates swapped L/R -- recorded, and
    # still excluded. Do not soften this after seeing results.
    per_lis_catch = {}
    for lid, side, got, ok in catch:
        per_lis_catch.setdefault(lid, []).append(ok)
    excluded = set(l for l, v in per_lis_catch.items() if not all(v))
    # protocol 6.1 also excludes: headphone-screen failure (1), abnormal hearing (3) and an
    # incomplete session (4). Those live in the collation sheet's 참가자정보 tab when the
    # experimenter fills one; the catch rule alone (2) does not cover them.
    excluded |= _sheet_exclusions()
    excluded = sorted(excluded)
    no_catch = sorted(set(r["listener"] for r in rows) - set(per_lis_catch))
    if excluded:
        print(f"EXCLUDED (protocol 6.1: catch / headphone screen / hearing / incomplete): "
              f"{', '.join(excluded)}")
        rows = [r for r in rows if r["listener"] not in excluded]
    if no_catch:
        print(f"WARNING no catch rows for: {', '.join(no_catch)} -- exclusion unverifiable")
    if not rows:
        print("Every listener was excluded."); return

    conds = ["GT", "fix_orac", "fix_pred", "raw", "mono"]
    n_lis = len(set(r["listener"] for r in rows))
    print(f"=== Perceptual results ({n_lis} listeners, {len(rows)} scored trials) ===")
    print(f"{'condition':9s} {'n':>4s} {'lateral_err':>12s} {'full_err':>10s} {'const-bar':>10s}  obj_AzMAE")
    means = {}
    for c in conds:
        lat = np.array([r["lat_err"] for r in rows if r["cond"] == c])
        full = np.array([r["full_err"] for r in rows if r["cond"] == c])
        if not len(lat):
            continue
        means[c] = lat.mean()
        ci = 1.96 * lat.std(ddof=1) / np.sqrt(len(lat)) if len(lat) > 1 else 0
        print(f"{c:9s} {len(lat):4d} {lat.mean():7.1f}±{ci:<4.1f} {full.mean():10.1f} "
              f"{_best_constant(c):10.1f}  {OBJ_AZMAE.get(c,'-')}")

    # H2: paired raw vs fix_pred per listener
    def per_listener(cond):
        return {lid: np.mean([r["lat_err"] for r in rows if r["cond"] == cond and r["listener"] == lid])
                for lid in set(r["listener"] for r in rows)}
    raw, fix = per_listener("raw"), per_listener("fix_pred")
    common = [l for l in raw if l in fix and np.isfinite(raw[l]) and np.isfinite(fix[l])]
    if len(common) >= 2:
        d = np.array([raw[l] - fix[l] for l in common])
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-9)
        print(f"\nH2 (raw - fix_pred), paired n={len(common)}: mean Δ={d.mean():.1f}° "
              f"(raw worse), t={t:.2f}  -> {'SUPPORTED' if d.mean() > 0 and abs(t) > 2 else 'check'}")
    else:
        have = [raw[l] - fix[l] for l in common]
        print(f"\nH2 (raw - fix_pred): {len(common)} listener(s) so far"
              + (f", Δ={have[0]:.1f}° -- descriptive only, the paired test needs n>=2." if have else "."))

    # H1: perceived vs objective across conditions
    xs = np.array([OBJ_AZMAE[c] for c in conds if c in means])
    ys = np.array([means[c] for c in conds if c in means])
    if len(xs) >= 3:
        r = np.corrcoef(xs, ys)[0, 1]
        verdict = ("strong positive -- validates the benchmark" if r > 0.7 else
                   "WEAK -- does NOT validate the benchmark" if r < 0.4 else "moderate")
        print(f"H1 perceived-vs-objective AzMAE across conditions: r={r:.2f} ({verdict})")

    # catch trials
    if catch:
        ok = sum(c[3] for c in catch)
        print(f"\nCatch trials: {ok}/{len(catch)} correct across {len(per_lis_catch)} listener(s); "
              f"{len(excluded)} excluded (rule: any wrong -> exclude).")
    # ---- VALIDITY GATE (protocol section 8). Not a hypothesis: a check that the instrument
    # measured anything at all. GT is the positive control (the media ceiling, expected ~20 deg)
    # and mono carries no direction at all, so GT must beat mono and every condition must beat
    # the input-free constant bar. If it does not, no perceptual claim may be read off H2.
    def per_listener_c(cond):
        return {lid: np.mean([r["lat_err"] for r in rows if r["cond"] == cond and r["listener"] == lid])
                for lid in set(r["listener"] for r in rows)
                if any(r["cond"] == cond and r["listener"] == lid for r in rows)}
    print("\n--- validity gate ---")
    gt, mo = per_listener_c("GT"), per_listener_c("mono")
    ls = [l for l in gt if l in mo]
    if len(ls) >= 2:
        d = np.array([gt[l] - mo[l] for l in ls])
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-9)
        ok = d.mean() < 0 and abs(t) > 2
        print(f"GT vs mono (positive control): Δ={d.mean():+.1f}° t={t:+.2f} -> "
              f"{'PASS' if ok else 'FAIL -- listeners did not localise the real recording'}")
    for c in conds:
        v = np.array(list(per_listener_c(c).values()))
        if len(v) < 2:
            continue
        bar = _best_constant(c)
        t = (v.mean() - bar) / (v.std(ddof=1) / np.sqrt(len(v)) + 1e-9)
        print(f"  {c:9s} {v.mean():5.1f}° vs constant bar {bar:5.1f}°  Δ={v.mean()-bar:+6.1f} t={t:+5.2f}"
              f"  {'beats the bar' if v.mean() < bar and abs(t) > 2 else 'AT OR WORSE THAN a fixed answer'}")
    # acoustic twins: fix_orac and fix_pred differ only in which trajectory the same generator
    # content was steered along, so a large gap between them is an instrument warning, not a percept.
    fo, fp = per_listener_c("fix_orac"), per_listener_c("fix_pred")
    ls = [l for l in fo if l in fp]
    if len(ls) >= 2:
        d = np.array([fp[l] - fo[l] for l in ls])
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-9)
        print(f"fix_pred - fix_orac: Δ={d.mean():+.1f}° t={t:+.2f}"
              f"{'  <-- WARNING: oracle steering should never lose to predicted' if d.mean() < 0 and abs(t) > 2 else ''}")

    # dump per-trial csv
    import csv
    with open(os.path.join(HERE, "scored_trials.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("\nwrote scored_trials.csv")


if __name__ == "__main__":
    main()
