"""
empirical_ranges.py
--------------------------------------------------------------------
Step 7B - are the model's state ranges empirically plausible?

Pools all 35 saved Calibration-B (v2) policies over both scenarios (70 rollouts,
80 quarters each), reports the min / max / mean of every state variable, then
puts the four observable ones next to US data from FRED:

    u  vs UNRATE        civilian unemployment rate
    d  vs GFDEGDQ188S   federal debt held by the public, % of GDP
    r  vs DGS10         10-year Treasury constant-maturity yield
    g  vs GDPC1         real GDP, quarterly log-difference

THE ROSTER IS 35 SAVED POLICIES BUT ONLY 30 NUMERICALLY DISTINCT ONES. The
stress and w0.00 families are the same trained network (same configuration,
same seeds, deterministic PPO), so "35 policies" overstates both the size and
the independence of the evidence base. find_duplicates() detects this at
runtime rather than trusting a comment, and section 0 of the report states it.

r IS NOT A TREASURY YIELD. The model's r is a stylised *effective borrowing
cost* on the whole outstanding stock - a single rate standing in for the entire
debt-service channel. DGS10 is used as the closest single observable series
with the right order of magnitude and cyclical shape. Any sentence that reads
the model's r as the 10-year yield is wrong; the comparison is a
plausibility check on magnitude, not an identification.

Two observed windows are reported for every series:
  * FULL     the series' own full history (each starts in a different year)
  * 20-YEAR  2006Q1-2025Q4, the window that matches the model's 80-quarter
             horizon, so like is compared with like

Also computes the compounded output path three ways, because the headline
growth number is quoted per quarter and is easy to misread at that frequency.

EVALUATION ONLY. Trains nothing, overwrites no model, and does not touch
ai_transition_env.py or gym_env.py.

Outputs
-------
  results/final/empirical_ranges.txt
  results/final/empirical_ranges.json
  results/final/empirical_ranges.md
  data/README_FRED.md
"""

import csv
import json
import math
import os
import sys
import textwrap
from collections import defaultdict

import numpy as np
from stable_baselines3 import PPO

from ai_transition_env import Params
from gym_env import GovernmentGymEnv
from sweep_common import HORIZON, make_weights, rollout

SUFFIX = os.environ.get("SUFFIX", "_v2")
SEEDS = [0, 1, 2, 3, 4]
SCENARIOS = ["stable", "stress"]
OUT_DIR = "results/final"
DATA_DIR = "data"
WINDOW_20Y = ((2006, 1), (2025, 4))

P = Params()
os.makedirs(OUT_DIR, exist_ok=True)

# The 8 state variables, in State.as_vec order.
VARS = [
    ("u",   "unemployment rate",        "rate"),
    ("y",   "output index",             "index, y(0) = 1"),
    ("g",   "output growth",            "rate/quarter"),
    ("d",   "debt / GDP",               "ratio, 1.0 = 100%"),
    ("r",   "effective borrowing cost", "rate"),
    ("A",   "AI adoption intensity",    "[0,1]"),
    ("S",   "workforce skill",          "[0,1]"),
    ("Res", "reserve advantage index",  "[0,1]"),
]

# The 35 SAVED v2 policies: 7 families x 5 seeds. Only 30 are numerically
# distinct -- the stress and w0.00 families are the same trained network (same
# configuration, same seeds, deterministic PPO). find_duplicates() detects this
# at runtime rather than trusting this comment.
FAMILIES = [
    ("stable",    "calm-trained (Step 1)",        "models/ppo_stable_seed{seed}" + SUFFIX,               0.00, None),
    ("stress",    "stress-trained (Step 2B)",     "models/ppo_stress_seed{seed}" + SUFFIX,              0.00, None),
    ("w0.00",     "sweep w_reserve=0.00",         "models/ppo_sweep_w0.00_seed{seed}" + SUFFIX,          0.00, None),
    ("w0.10",     "sweep w_reserve=0.10",         "models/ppo_sweep_w0.10_seed{seed}" + SUFFIX,          0.10, None),
    ("w0.30",     "sweep w_reserve=0.30",         "models/ppo_sweep_w0.30_seed{seed}" + SUFFIX,          0.30, None),
    ("w0.60",     "sweep w_reserve=0.60",         "models/ppo_sweep_w0.60_seed{seed}" + SUFFIX,          0.60, None),
    ("w0.60cap",  "ablation w=0.60, reg<=0.20",   "models/ppo_ablation_regcap_w0.60_seed{seed}" + SUFFIX, 0.60, 0.20),
]


# ══════════════════════════════════════════════════════════════════════════════
# Model side
# ══════════════════════════════════════════════════════════════════════════════
def load_family(tmpl):
    models = []
    for seed in SEEDS:
        path = tmpl.format(seed=seed)
        if not (os.path.exists(path) or os.path.exists(path + ".zip")):
            sys.exit(f"\nERROR: missing model '{path}'. Nothing is re-trained by "
                     f"this script; the 35 v2 policies must already exist.")
        models.append(PPO.load(path, device="cpu"))
    return models


def policy_fn_for(model, reg_cap):
    """Deterministic policy, with the ablation's cap applied around the policy
    as well as inside its environment, so the recorded action is the effective
    one (same convention as train_ablation_reg / follower_sensitivity)."""
    def fn(obs):
        action, _ = model.predict(obs, deterministic=True)
        if reg_cap is not None:
            action = np.array(action, dtype=np.float64, copy=True)
            action[3] = min(float(action[3]), reg_cap)
        return action
    return fn


def full_rollout(policy_fn, scenario, seed, weights, reg_cap):
    """One deterministic episode, recording ALL EIGHT state variables.

    sweep_common.rollout records six (it has no need for A or S), so this
    walks the environment directly. Same pre-step recording convention as
    every other trajectory in the project: the state is read before the action
    for that quarter is applied, giving quarters 0..79.
    """
    env = GovernmentGymEnv(scenario=scenario, horizon=HORIZON, seed=seed,
                           reward_weights=weights)
    if reg_cap is not None:
        env.core.reg_cap = reg_cap  # informational only; the cap is applied in policy_fn
    obs, _ = env.reset()
    rec = {k: [] for k, _, _ in VARS}
    while True:
        s = env.core.s
        for k, _, _ in VARS:
            rec[k].append(float(getattr(s, k)))
        obs, _, terminated, truncated, _ = env.step(policy_fn(obs))
        if terminated or truncated:
            break
    return {k: np.array(v) for k, v in rec.items()}


def check_rollout_agreement(models_by_family):
    """Guard: full_rollout must reproduce sweep_common.rollout exactly.

    full_rollout is a second implementation of the same walk, written only to
    capture A and S. If the two ever diverge, every range in this report is
    measured on a trajectory that no other artefact in the project shares, so
    this is a hard failure, not a warning.
    """
    print("\n  Guard - full_rollout vs sweep_common.rollout ...", end="", flush=True)
    checked = 0
    for fam, _, _, w_res, reg_cap in FAMILIES:
        model = models_by_family[fam][0]
        for scen in SCENARIOS:
            wts = make_weights(w_res)
            pf = policy_fn_for(model, reg_cap)
            ref = rollout(pf, scen, SEEDS[0], 1, wts, record_traj=True)["traj"]
            ours = full_rollout(pf, scen, SEEDS[0], wts, reg_cap)
            for k in ("u", "d", "g", "y", "r"):
                a, b = np.asarray(ref[k], dtype=float), ours[k]
                if a.shape != b.shape or np.max(np.abs(a - b)) != 0.0:
                    sys.exit(f"\nFATAL: full_rollout disagrees with "
                             f"sweep_common.rollout on '{k}' for {fam}/{scen} "
                             f"(max |diff| "
                             f"{np.max(np.abs(a - b)) if a.shape == b.shape else 'shape mismatch'}). "
                             f"No range in this report is trustworthy until "
                             f"the two walks agree exactly.")
                checked += 1
    print(f" PASS ({checked} series, bit-identical)")


def fingerprint(model):
    """Hash of the policy network's parameters.

    Two saved .zip files can differ byte-for-byte while carrying the identical
    trained network - the archive also holds optimiser state and metadata. What
    matters for a pooled range is whether two entries are the same POLICY, so
    the fingerprint is taken over policy parameters only.
    """
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(model.policy.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def find_duplicates(models_by_family):
    """Report policies that are numerically identical across families.

    Not a defect - train_stress.py and train_sweep.py at w_reserve=0.00 are the
    same training configuration (stress scenario, no reserve penalty) on the
    same seeds, and PPO is deterministic given the seed, so they necessarily
    produce the same network. But it means "35 policies" is 35 SAVED policies
    and fewer distinct ones, and a pooled mean that counts a duplicate twice
    silently weights that behaviour double. Reported, not corrected away.
    """
    by_fp = defaultdict(list)
    for fam, _, _, _, _ in FAMILIES:
        for seed, m in zip(SEEDS, models_by_family[fam]):
            by_fp[fingerprint(m)].append((fam, seed))
    dup_groups = [v for v in by_fp.values() if len(v) > 1]
    n_distinct = len(by_fp)
    pairs = defaultdict(list)
    for grp in dup_groups:
        fams = tuple(sorted({f for f, _ in grp}))
        pairs[fams].extend(s for _, s in grp)
    return n_distinct, {k: sorted(set(v)) for k, v in pairs.items()}


def collect_model_ranges():
    models_by_family = {}
    for fam, label, tmpl, _, _ in FAMILIES:
        print(f"  loading {label} ...", end="", flush=True)
        models_by_family[fam] = load_family(tmpl)
        print(" ok")

    n_distinct, dup_pairs = find_duplicates(models_by_family)
    total = len(FAMILIES) * len(SEEDS)
    if n_distinct < total:
        print(f"  NOTE: {total} saved policies, {n_distinct} numerically "
              f"distinct:")
        for fams, seeds in dup_pairs.items():
            print(f"        {' == '.join(fams)}  (seeds {seeds}) - identical "
                  f"policy parameters")

    check_rollout_agreement(models_by_family)

    pooled = {scen: {k: [] for k, _, _ in VARS} for scen in SCENARIOS}
    pooled_distinct = {scen: {k: [] for k, _, _ in VARS} for scen in SCENARIOS}
    per_family = {scen: {} for scen in SCENARIOS}
    n_rollouts = 0
    seen_fp = set()

    for fam, label, _, w_res, reg_cap in FAMILIES:
        wts = make_weights(w_res)
        for scen in SCENARIOS:
            fam_acc = {k: [] for k, _, _ in VARS}
            for seed, model in zip(SEEDS, models_by_family[fam]):
                rec = full_rollout(policy_fn_for(model, reg_cap), scen, seed,
                                   wts, reg_cap)
                n_rollouts += 1
                fp = (scen, fingerprint(model), reg_cap)
                novel = fp not in seen_fp
                seen_fp.add(fp)
                for k, _, _ in VARS:
                    pooled[scen][k].append(rec[k])
                    if novel:
                        pooled_distinct[scen][k].append(rec[k])
                    fam_acc[k].append(rec[k])
            per_family[scen][fam] = {
                k: {"min": float(np.min(fam_acc[k])),
                    "max": float(np.max(fam_acc[k])),
                    "mean": float(np.mean(fam_acc[k]))}
                for k, _, _ in VARS}
        print(f"  rolled out {label} ({len(SEEDS)} seeds x "
              f"{len(SCENARIOS)} scenarios)")

    def summarise_pool(pool):
        s = {}
        for scen in SCENARIOS:
            s[scen] = {}
            for k, _, _ in VARS:
                arr = np.concatenate(pool[scen][k])
                s[scen][k] = {"min": float(arr.min()), "max": float(arr.max()),
                              "mean": float(arr.mean()), "n": int(arr.size)}
        return s

    stats = summarise_pool(pooled)
    stats_distinct = summarise_pool(pooled_distinct)
    print(f"  {n_rollouts} rollouts pooled "
          f"({len(FAMILIES)} families x {len(SEEDS)} seeds x "
          f"{len(SCENARIOS)} scenarios)")
    dup_info = {"n_saved": total, "n_distinct": n_distinct,
                "duplicate_families": {" == ".join(k): v
                                       for k, v in dup_pairs.items()}}
    return (stats, stats_distinct, per_family, models_by_family, n_rollouts,
            dup_info)


def compounding_table(models_by_family):
    """Final output three ways, for w_reserve = 0.00 and 0.60, stress.

    exact      prod(1 + g_t) over the 80 recorded quarters
    approx     (1 + gbar)^80, the number a reader computes from the mean
    annualised (1 + gbar)^4 - 1

    The exact and approximate paths differ by a Jensen gap: quarterly growth is
    compounded, so the mean of the path is not the path of the mean. Both are
    printed because the mean growth figure is what gets quoted, and it
    overstates the decline.
    """
    out = {}
    for fam in ("w0.00", "w0.60"):
        _, label, _, w_res, reg_cap = next(f for f in FAMILIES if f[0] == fam)
        wts = make_weights(w_res)
        exact_l, gbar_l, finaly_l = [], [], []
        for seed, model in zip(SEEDS, models_by_family[fam]):
            rec = full_rollout(policy_fn_for(model, reg_cap), "stress", seed,
                               wts, reg_cap)
            g = rec["g"]
            exact_l.append(float(np.prod(1.0 + g)))
            gbar_l.append(float(g.mean()))
            finaly_l.append(float(rec["y"][-1]))
        gbar = float(np.mean(gbar_l))
        out[fam] = {
            "label": label,
            "mean_g": gbar,
            "exact_prod": float(np.mean(exact_l)),
            "approx_pow": float((1.0 + gbar) ** HORIZON),
            "annualised": float((1.0 + gbar) ** 4 - 1.0),
            "recorded_final_y": float(np.mean(finaly_l)),
        }
    return out


# ══════════════════════════════════════════════════════════════════════════════
# FRED side
# ══════════════════════════════════════════════════════════════════════════════
def load_fred(fname):
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        sys.exit(f"\nERROR: missing {path}. See data/README_FRED.md for the "
                 f"series IDs and where to download them.")
    rows = list(csv.reader(open(path)))[1:]
    obs, missing = [], 0
    for r in rows:
        if not r:
            continue
        if r[1] in (".", ""):      # FRED marks non-trading days with '.'
            missing += 1
            continue
        obs.append((r[0], float(r[1])))
    return obs, missing


def to_quarterly(obs):
    """Average within the quarter. Daily and monthly series are aggregated to
    the model's frequency; series already quarterly pass through unchanged."""
    b = defaultdict(list)
    for date, v in obs:
        y, m = int(date[:4]), int(date[5:7])
        b[(y, (m - 1) // 3 + 1)].append(v)
    return {k: float(np.mean(v)) for k, v in sorted(b.items())}


def window(q, lo=None, hi=None):
    ks = [k for k in sorted(q) if (lo is None or k >= lo) and (hi is None or k <= hi)]
    return ks, np.array([q[k] for k in ks])


def qlabel(k):
    return f"{k[0]}Q{k[1]}"


def rolling_means(q, length=HORIZON):
    """Every {length}-quarter contiguous window's mean over the full history.

    This is the test the 20-year window exists for. A model value is compared
    against what the US has ever SUSTAINED for eighty consecutive quarters, not
    against what it has ever touched for one. The two are very different
    questions for a variable like growth, where a single quarter of -8% is
    ordinary recession behaviour and eighty consecutive quarters of it has no
    precedent at all.

    Windows are taken over contiguous runs only: a gap in the quarterly index
    would otherwise let a window span a hole and average across it.
    """
    ks = sorted(q)
    runs, cur = [], [ks[0]]
    for prev, k in zip(ks, ks[1:]):
        nxt = (prev[0] + 1, 1) if prev[1] == 4 else (prev[0], prev[1] + 1)
        if k == nxt:
            cur.append(k)
        else:
            runs.append(cur)
            cur = [k]
    runs.append(cur)

    out = []
    for run in runs:
        if len(run) < length:
            continue
        arr = np.array([q[k] for k in run])
        c = np.concatenate([[0.0], np.cumsum(arr)])
        means = (c[length:] - c[:-length]) / length
        for i, m in enumerate(means):
            out.append((run[i], run[i + length - 1], float(m)))
    return out


def fred_series():
    """Returns the four comparison series already on the MODEL's units."""
    out = {}

    unrate, miss_u = load_fred("UNRATE.csv")
    out["u"] = {"series_id": "UNRATE", "freq": "monthly",
                "desc": "Civilian unemployment rate",
                "transform": "percent / 100, averaged within quarter",
                "missing": miss_u, "n_raw": len(unrate),
                "q": {k: v / 100.0 for k, v in to_quarterly(unrate).items()}}

    debt, miss_d = load_fred("GFDEGDQ188S.csv")
    out["d"] = {"series_id": "GFDEGDQ188S", "freq": "quarterly",
                "desc": "Federal debt held by the public, % of GDP",
                "transform": "percent of GDP / 100 (model d = 1.0 means 100%)",
                "missing": miss_d, "n_raw": len(debt),
                "q": {k: v / 100.0 for k, v in to_quarterly(debt).items()}}

    dgs10, miss_r = load_fred("DGS10.csv")
    out["r"] = {"series_id": "DGS10", "freq": "daily (business days)",
                "desc": "10-year Treasury constant-maturity yield",
                "transform": "percent / 100, averaged within quarter",
                "missing": miss_r, "n_raw": len(dgs10),
                "q": {k: v / 100.0 for k, v in to_quarterly(dgs10).items()}}

    gdp, miss_g = load_fred("GDPC1.csv")
    gq = to_quarterly(gdp)
    ks = sorted(gq)
    out["g"] = {"series_id": "GDPC1", "freq": "quarterly",
                "desc": "Real GDP (chained 2017 $), quarterly log-difference",
                "transform": "log(GDPC1_t / GDPC1_{t-1}); level series is not "
                             "directly comparable to the model's growth rate",
                "missing": miss_g, "n_raw": len(gdp),
                "q": {ks[i]: math.log(gq[ks[i]] / gq[ks[i - 1]])
                      for i in range(1, len(ks))}}
    return out


def summarise(q, lo=None, hi=None):
    ks, arr = window(q, lo, hi)
    if arr.size == 0:
        return None
    return {"start": qlabel(ks[0]), "end": qlabel(ks[-1]), "n": int(arr.size),
            "min": float(arr.min()), "max": float(arr.max()),
            "mean": float(arr.mean())}


# ══════════════════════════════════════════════════════════════════════════════
# Report
# ══════════════════════════════════════════════════════════════════════════════
LIMITATION = (
    "The model is stylised and its coefficients are hand-calibrated "
    "placeholders, not estimated from these series. This section is a "
    "PLAUSIBILITY CHECK on magnitudes and ranges - it is not an estimation, a "
    "calibration, or a validation exercise, and nothing here was fitted to the "
    "data it is compared against.")

R_CAVEAT = (
    "r is a STYLISED EFFECTIVE BORROWING COST on the whole outstanding debt "
    "stock, NOT literally the 10-year Treasury yield. DGS10 is used as the "
    "closest single observable with the right order of magnitude and cyclical "
    "shape. Do not write that the model's r is the 10-year yield.")


def build_report(stats, stats_distinct, per_family, fred, comp, n_rollouts,
                 dup_info):
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    W = 118
    out("=" * W)
    out("EMPIRICAL RANGES - are the model's state variables in a plausible region?")
    out("=" * W)
    out(f"  Model side   : all {len(FAMILIES) * len(SEEDS)} Calibration-B (v2) "
        f"policies x {len(SCENARIOS)} scenarios = {n_rollouts} rollouts, "
        f"{HORIZON} quarters each.")
    out(f"                 Ranges are pooled over every policy, seed and "
        f"quarter within a scenario.")
    out(f"  Data side    : FRED, quarterly. Daily/monthly series averaged "
        f"within the quarter.")
    out(f"  Windows      : FULL = each series' own history; "
        f"20-YEAR = {qlabel(WINDOW_20Y[0])}-{qlabel(WINDOW_20Y[1])}, matching "
        f"the model's {HORIZON}-quarter horizon.")
    out(f"  Guard        : full_rollout reproduces sweep_common.rollout "
        f"bit-identically on u/d/g/y/r.")
    out(f"  EVALUATION ONLY - nothing retrained, no model overwritten.")
    out()

    # ── 0. the policy roster is smaller than it looks ─────────────────────────
    if dup_info["n_distinct"] < dup_info["n_saved"]:
        out("-" * W)
        out("0. NOTE ON THE POLICY ROSTER - 35 SAVED POLICIES, "
            f"{dup_info['n_distinct']} NUMERICALLY DISTINCT")
        out("-" * W)
        for fams, seeds in dup_info["duplicate_families"].items():
            out(f"  {fams}  (seeds {seeds}) - IDENTICAL policy parameters, "
                f"not merely similar.")
        for ln in textwrap.wrap(
                "This is expected rather than an error: train_stress.py and "
                "train_sweep.py at w_reserve=0.00 are the same training "
                "configuration - stress scenario, no reserve penalty - on the "
                "same seeds, and PPO is deterministic given the seed, so the "
                "two runs necessarily converge to the same network. The saved "
                ".zip files differ byte-for-byte only in optimiser state and "
                "metadata. It is recorded because a pooled MEAN over 35 "
                "entries counts that behaviour twice; pooled MIN and MAX are "
                "unaffected, since a duplicate cannot widen a range. Both "
                "pools are reported below so the effect is visible rather "
                "than assumed negligible.", W - 4):
            out(f"  {ln}")
        out()

    # ── 1. model ranges ───────────────────────────────────────────────────────
    out("-" * W)
    out(f"1. MODEL STATE RANGES, pooled across all {dup_info['n_saved']} "
        f"saved policies")
    out("-" * W)
    out(f"  {'variable':<34}{'units':<20}"
        + "".join(f"{s + ' min':>12}{s + ' mean':>12}{s + ' max':>12}"
                  for s in SCENARIOS))
    for k, desc, units in VARS:
        row = f"  {k + ' - ' + desc:<34}{units:<20}"
        for s in SCENARIOS:
            st = stats[s][k]
            row += f"{st['min']:>12.4f}{st['mean']:>12.4f}{st['max']:>12.4f}"
        out(row)
    out()
    out("  Read the calm ('stable') column as the model's behaviour with no "
        "external shock, and the")
    out("  'stress' column as the shocked scenario every headline result is "
        "quoted from.")
    out()

    if dup_info["n_distinct"] < dup_info["n_saved"]:
        out(f"  Same table over the {dup_info['n_distinct']} DISTINCT policies "
            f"(duplicates counted once), to show what the duplication costs:")
        out(f"  {'variable':<34}{'units':<20}"
            + "".join(f"{s + ' min':>12}{s + ' mean':>12}{s + ' max':>12}"
                      for s in SCENARIOS))
        worst = 0.0
        for k, desc, units in VARS:
            row = f"  {k + ' - ' + desc:<34}{units:<20}"
            for s in SCENARIOS:
                st = stats_distinct[s][k]
                row += f"{st['min']:>12.4f}{st['mean']:>12.4f}{st['max']:>12.4f}"
                worst = max(worst, abs(st["mean"] - stats[s][k]["mean"]))
            out(row)
        out()
        out(f"  Largest change in any pooled mean from de-duplicating: "
            f"{worst:.4f}. Min and max are identical by construction.")
        out()

    # ── 2. model vs FRED ──────────────────────────────────────────────────────
    out("-" * W)
    out("2. MODEL vs OBSERVED (FRED)")
    out("-" * W)
    out(f"  {'':<38}{'min':>10}{'mean':>10}{'max':>10}   {'n':>5}  window")
    for k in ("u", "d", "r", "g"):
        f = fred[k]
        desc = dict((v[0], v[1]) for v in [(a, b) for a, b, _ in VARS])[k]
        out(f"  {k} - {desc}   (vs {f['series_id']})")
        for s in SCENARIOS:
            st = stats[s][k]
            out(f"    {'MODEL, ' + s:<36}{st['min']:>10.4f}{st['mean']:>10.4f}"
                f"{st['max']:>10.4f}   {st['n']:>5}  {HORIZON} qtrs x "
                f"{len(FAMILIES) * len(SEEDS)} saved ({dup_info['n_distinct']} distinct)")
        for wlab, lo, hi in (("FULL", None, None),
                             ("20-YEAR", WINDOW_20Y[0], WINDOW_20Y[1])):
            sm = summarise(f["q"], lo, hi)
            out(f"    {'OBSERVED, ' + wlab:<36}{sm['min']:>10.4f}"
                f"{sm['mean']:>10.4f}{sm['max']:>10.4f}   {sm['n']:>5}  "
                f"{sm['start']}-{sm['end']}")
        out(f"    transform: {f['transform']}")
        if k == "r":
            for ln in textwrap.wrap(R_CAVEAT, W - 6):
                out(f"    {ln}")
        out()

    # ── 3. verdicts ───────────────────────────────────────────────────────────
    out("-" * W)
    out("3. IS EACH MODEL RANGE PLAUSIBLE? (stress scenario)")
    out("-" * W)
    out("  Two tests, because they answer different questions:")
    out("    RANGE     - does the model's quarter-by-quarter range overlap the "
        "observed 20-year range?")
    out("                Answers: could this value ever occur?")
    out(f"    SUSTAINED - does the model's POOLED MEAN fall inside the range of "
        f"every {HORIZON}-quarter")
    out("                rolling-window mean in the series' full history? "
        "Answers: could this value be")
    out("                held for twenty years? This is the binding test - the "
        "model holds its values")
    out("                for the whole horizon, so a one-quarter precedent is "
        "not a precedent.")
    out()
    verdicts = {}
    for k in ("u", "d", "r", "g"):
        st = stats["stress"][k]
        sm = summarise(fred[k]["q"], *WINDOW_20Y)
        overlap = not (st["max"] < sm["min"] or st["min"] > sm["max"])
        contained = st["min"] >= sm["min"] and st["max"] <= sm["max"]
        if contained:
            v, note = "PLAUSIBLE", "model range sits inside the observed range"
        elif overlap:
            v, note = "PARTLY", "ranges overlap but the model leaves the observed range"
        else:
            v, note = "IMPLAUSIBLE", "model range does not overlap the observed range"

        roll = rolling_means(fred[k]["q"])
        rmin = min(roll, key=lambda t: t[2])
        rmax = max(roll, key=lambda t: t[2])
        inside = rmin[2] <= st["mean"] <= rmax[2]
        if inside:
            sv = "PLAUSIBLE"
            snote = (f"the model's sustained mean has US precedent over some "
                     f"{HORIZON}-quarter window")
        else:
            side = "below" if st["mean"] < rmin[2] else "above"
            edge = rmin if st["mean"] < rmin[2] else rmax
            gap = abs(st["mean"] - edge[2])
            spread = rmax[2] - rmin[2]
            # A miss by a rounding error is not the same finding as a miss by
            # four times the whole historical spread. The verdict says which.
            if spread > 0 and gap <= 0.05 * spread:
                sv = "MARGINAL"
                snote = (f"outside, but only just: the model's "
                         f"{st['mean']:.4f} sits {gap:.4f} {side} the nearest "
                         f"of {len(roll)} windows ({edge[2]:.4f}, "
                         f"{qlabel(edge[0])}-{qlabel(edge[1])}) - a gap of "
                         f"{gap / spread:.1%} of the historical spread, so "
                         f"this is an edge case, not a departure")
            else:
                sv = "IMPLAUSIBLE"
                snote = (f"no US {HORIZON}-quarter window is close: the "
                         f"model's {st['mean']:.4f} is {side} every one of "
                         f"{len(roll)} windows, the nearest being "
                         f"{edge[2]:.4f} ({qlabel(edge[0])}-"
                         f"{qlabel(edge[1])}), a gap of {gap:.4f} = "
                         f"{gap / spread:.0%} of the entire historical spread")

        verdicts[k] = {"verdict": v, "note": note,
                       "sustained_verdict": sv, "sustained_note": snote,
                       "model": st, "observed_20y": sm,
                       "rolling_window_means": {
                           "n_windows": len(roll),
                           "min": rmin[2],
                           "min_window": f"{qlabel(rmin[0])}-{qlabel(rmin[1])}",
                           "max": rmax[2],
                           "max_window": f"{qlabel(rmax[0])}-{qlabel(rmax[1])}"}}

        out(f"  {k:<5} RANGE      model [{st['min']:.4f}, {st['max']:.4f}] "
            f"vs observed 20y [{sm['min']:.4f}, {sm['max']:.4f}]   -> {v}")
        out(f"        {note}")
        out(f"  {k:<5} SUSTAINED  model mean {st['mean']:.4f} "
            f"vs the {len(roll)} rolling {HORIZON}-quarter means "
            f"[{rmin[2]:.4f}, {rmax[2]:.4f}]   -> {sv}")
        for ln in textwrap.wrap(snote, W - 10):
            out(f"        {ln}")
        out()
    out("  The split matters most for g: its quarter-by-quarter RANGE overlaps "
        "the observed one, because")
    out("  the US has had quarters as bad as the model's worst. Its SUSTAINED "
        "mean has no precedent whatever.")
    out("  Reporting only the range test would make the model's central "
        "implausibility invisible.")
    out()

    # ── 4. compounding ────────────────────────────────────────────────────────
    out("-" * W)
    out("4. THE COMPOUNDED OUTPUT PATH, THREE WAYS")
    out("-" * W)
    out("  The headline growth number is quoted PER QUARTER. At that frequency "
        "a figure like -2.07%")
    out("  reads as small. Compounded over the model's 80-quarter horizon it "
        "is not. Three ways:")
    out()
    out(f"  {'condition':<26}{'mean g/qtr':>12}{'exact y_80':>13}"
        f"{'(1+gbar)^80':>14}{'annualised':>13}{'recorded y_80':>15}")
    for fam, c in comp.items():
        out(f"  {c['label']:<26}{c['mean_g']:>12.5f}{c['exact_prod']:>13.4f}"
            f"{c['approx_pow']:>14.4f}{c['annualised']:>13.2%}"
            f"{c['recorded_final_y']:>15.4f}")
    out()
    out("    exact y_80    = prod(1 + g_t) over the 80 recorded quarters")
    out("    (1+gbar)^80   = the number a reader computes from the mean growth "
        "figure alone")
    out("    annualised    = (1 + gbar)^4 - 1")
    out("    recorded y_80 = the y actually carried in the state at the final "
        "quarter (agrees with exact)")
    out()
    g00 = comp["w0.00"]
    obs_full = summarise(fred["g"]["q"])
    obs_20 = summarise(fred["g"]["q"], *WINDOW_20Y)
    for ln in textwrap.wrap(
            f"PLAINLY: the w_reserve=0.00 agent's mean growth of "
            f"{g00['mean_g']:+.4f} per quarter is "
            f"{g00['annualised']:+.1%} per year, sustained for 20 years. US "
            f"real GDP over the same 20-year window "
            f"({obs_20['start']}-{obs_20['end']}) grew at "
            f"{obs_20['mean']:+.4f} per quarter ({(1 + obs_20['mean']) ** 4 - 1:+.1%} "
            f"per year), and over the full postwar history "
            f"({obs_full['start']}-{obs_full['end']}) at {obs_full['mean']:+.4f} "
            f"per quarter ({(1 + obs_full['mean']) ** 4 - 1:+.1%} per year). "
            f"The model's economy therefore contracts at roughly the rate the "
            f"US economy has historically grown, with the sign reversed, and "
            f"it does so for eighty consecutive quarters without recovery. "
            f"No US postwar episode resembles this: the worst single quarter "
            f"in the full GDPC1 history is {obs_full['min']:+.4f}, and that is "
            f"one quarter, not eighty.", W - 4):
        out(f"  {ln}")
    out()
    for ln in textwrap.wrap(
            "This is the single largest departure from plausibility in the "
            "model and it must be stated wherever growth or output is quoted. "
            "It does not invalidate the comparative results - every policy is "
            "evaluated in the same contracting economy, so the RANKINGS and "
            "the mechanism (regulation -> adoption -> displacement -> "
            "unemployment -> reserve) are internally valid - but no absolute "
            "output number from this model should be read as a forecast, and "
            "the 5.7x output ratio in WORK_LOG §6.2 is a ratio between two "
            "contractions, not between growth paths.", W - 4):
        out(f"  {ln}")
    out()

    # ── 5. per-family detail ──────────────────────────────────────────────────
    out("-" * W)
    out("5. PER-FAMILY DETAIL (stress scenario, min / mean / max over 5 seeds "
        "x 80 quarters)")
    out("-" * W)
    keys = ["u", "d", "r", "g", "y", "Res"]
    out(f"  {'family':<30}" + "".join(f"{k:^22}" for k in keys))
    for fam, label, _, _, _ in FAMILIES:
        pf = per_family["stress"][fam]
        row = f"  {label:<30}"
        for k in keys:
            cell = (f"{pf[k]['min']:.3f}/{pf[k]['mean']:.3f}/"
                    f"{pf[k]['max']:.3f}")
            row += f"{cell:^22}"
        out(row)
    out()

    # ── 6. limitations ────────────────────────────────────────────────────────
    out("=" * W)
    out("LIMITATIONS")
    out("=" * W)
    for ln in textwrap.wrap(LIMITATION, W - 4):
        out(f"  {ln}")
    out()
    for ln in textwrap.wrap(R_CAVEAT, W - 4):
        out(f"  {ln}")
    out()
    for ln in textwrap.wrap(
            "The model's y is an index normalised to 1.0 at quarter 0 and has "
            "no observable counterpart; A (AI adoption) and S (workforce "
            "skill) are latent constructs in [0,1] with no series to compare "
            "against, and Res (reserve advantage) is an index defined by this "
            "model. Only u, d, r and g are observable, so four of the eight "
            "state variables are reported for completeness but cannot be "
            "checked against anything.", W - 4):
        out(f"  {ln}")
    out()
    for ln in textwrap.wrap(
            "The two windows answer different questions. FULL shows what the "
            "series has ever done, which is the right benchmark for asking "
            "whether a model value is possible at all. 20-YEAR matches the "
            "model's horizon and is the right benchmark for asking whether a "
            "SUSTAINED model path is plausible - a value that occurs in one "
            "quarter of 1982 is not evidence that the same value is plausible "
            "for eighty consecutive quarters.", W - 4):
        out(f"  {ln}")
    out("=" * W)

    return lines, verdicts


def write_markdown(stats, fred, comp, verdicts, n_rollouts, dup_info):
    L = []
    a = L.append
    a("# Empirical ranges - model vs US data\n")
    a(f"All {len(FAMILIES) * len(SEEDS)} saved Calibration-B (v2) policies, both "
      f"scenarios, {n_rollouts} rollouts of {HORIZON} quarters. "
      f"Generated by `empirical_ranges.py`; evaluation only, nothing retrained.\n")
    a(f"> {LIMITATION}\n")
    if dup_info["n_distinct"] < dup_info["n_saved"]:
        dups = "; ".join(f"`{k}` (seeds {v})"
                         for k, v in dup_info["duplicate_families"].items())
        a(f"> **Roster note.** {dup_info['n_saved']} saved policies are "
          f"{dup_info['n_distinct']} numerically distinct ones: {dups} have "
          f"identical policy parameters, because they are the same training "
          f"configuration on the same seeds and PPO is deterministic given the "
          f"seed. Pooled minima and maxima are unaffected; pooled means count "
          f"that behaviour twice. See §0 of `empirical_ranges.txt`.\n")

    a("## Observable variables\n")
    a("| variable | model (stress) min–max | model mean | observed 20y "
      f"({qlabel(WINDOW_20Y[0])}–{qlabel(WINDOW_20Y[1])}) min–max | observed mean "
      "| observed full history min–max | FRED series | range verdict |")
    a("|---|---|---|---|---|---|---|---|")
    for k in ("u", "d", "r", "g"):
        st = stats["stress"][k]
        s20 = summarise(fred[k]["q"], *WINDOW_20Y)
        sfu = summarise(fred[k]["q"])
        a(f"| `{k}` | {st['min']:.4f} – {st['max']:.4f} | {st['mean']:.4f} "
          f"| {s20['min']:.4f} – {s20['max']:.4f} | {s20['mean']:.4f} "
          f"| {sfu['min']:.4f} – {sfu['max']:.4f} ({sfu['start']}–{sfu['end']}) "
          f"| `{fred[k]['series_id']}` | **{verdicts[k]['verdict']}** |")
    a("")
    a(f"### Sustained test - can the model's mean be held for {HORIZON} quarters?\n")
    a(f"The binding comparison. The model holds its values for the whole "
      f"horizon, so the question is not whether a value has ever *occurred* "
      f"but whether it has ever been *sustained*. Each model mean is compared "
      f"against every {HORIZON}-quarter rolling-window mean in the series' full "
      f"history.\n")
    a(f"| variable | model mean | US {HORIZON}-quarter rolling means, min–max "
      "| n windows | verdict |")
    a("|---|---|---|---|---|")
    for k in ("u", "d", "r", "g"):
        rw = verdicts[k]["rolling_window_means"]
        a(f"| `{k}` | {stats['stress'][k]['mean']:.4f} "
          f"| {rw['min']:.4f} ({rw['min_window']}) – {rw['max']:.4f} "
          f"({rw['max_window']}) | {rw['n_windows']} "
          f"| **{verdicts[k]['sustained_verdict']}** |")
    a("")
    a(f"> {R_CAVEAT}\n")

    a("## Latent variables (no observable counterpart)\n")
    a("| variable | model (stress) min–max | model mean | note |")
    a("|---|---|---|---|")
    notes = {"y": "index normalised to 1.0 at quarter 0",
             "A": "latent AI adoption intensity",
             "S": "latent workforce skill",
             "Res": "index defined by this model"}
    for k in ("y", "A", "S", "Res"):
        st = stats["stress"][k]
        a(f"| `{k}` | {st['min']:.4f} – {st['max']:.4f} | {st['mean']:.4f} "
          f"| {notes[k]} |")
    a("")

    a("## The compounded output path\n")
    a("| condition | mean g / quarter | exact `y_80` = ∏(1+g_t) | approximation "
      "(1+ḡ)^80 | implied annualised |")
    a("|---|---|---|---|---|")
    for fam, c in comp.items():
        a(f"| {c['label']} | {c['mean_g']:+.5f} | {c['exact_prod']:.4f} "
          f"| {c['approx_pow']:.4f} | {c['annualised']:+.2%} |")
    a("")
    g00 = comp["w0.00"]
    obs20 = summarise(fred["g"]["q"], *WINDOW_20Y)
    obsfu = summarise(fred["g"]["q"])
    a(f"**Stated plainly.** {g00['mean_g']:+.4f} per quarter is "
      f"**{g00['annualised']:+.1%} per year, sustained for 20 years**. US real "
      f"GDP grew {obs20['mean']:+.4f}/quarter "
      f"({(1 + obs20['mean']) ** 4 - 1:+.1%}/year) over the same 20-year window "
      f"and {obsfu['mean']:+.4f}/quarter "
      f"({(1 + obsfu['mean']) ** 4 - 1:+.1%}/year) over the full postwar "
      f"history. The model's economy contracts at roughly the rate the US "
      f"economy has historically grown, sign reversed, for eighty consecutive "
      f"quarters. The worst single quarter in the full GDPC1 history is "
      f"{obsfu['min']:+.4f} - one quarter, not eighty.\n")
    a("This does not invalidate the comparative results - every policy faces "
      "the same contracting economy, so the rankings and the mechanism are "
      "internally valid - but no absolute output number from this model is a "
      "forecast, and the 5.7× output ratio in WORK_LOG §6.2 is a ratio "
      "between two contractions.\n")
    return "\n".join(L) + "\n"


README_FRED = """\
# FRED data - series, transformations, provenance

Four US series, downloaded from FRED (Federal Reserve Bank of St. Louis,
<https://fred.stlouisfed.org/>) as CSV with the default `observation_date,VALUE`
layout. They are used **only** for the plausibility check in
`empirical_ranges.py` (→ `results/final/empirical_ranges.{{txt,json,md}}`).
Nothing in the model is estimated or calibrated from them.

| model variable | FRED series | description | native frequency | transformation applied |
|---|---|---|---|---|
| `u` | [`UNRATE`](https://fred.stlouisfed.org/series/UNRATE) | Civilian unemployment rate | monthly | percent ÷ 100, averaged within quarter |
| `d` | [`GFDEGDQ188S`](https://fred.stlouisfed.org/series/GFDEGDQ188S) | Federal debt held by the public, % of GDP | quarterly | percent ÷ 100 (model `d = 1.0` means 100% of GDP) |
| `r` | [`DGS10`](https://fred.stlouisfed.org/series/DGS10) | 10-year Treasury constant-maturity yield | daily (business days) | percent ÷ 100, averaged within quarter |
| `g` | [`GDPC1`](https://fred.stlouisfed.org/series/GDPC1) | Real GDP, chained 2017 dollars | quarterly | quarterly log-difference, `log(GDPC1_t / GDPC1_{{t-1}})` |

## Coverage as downloaded

{coverage}

`DGS10` is a daily series and carries `.` on non-trading days; those rows are
dropped before aggregation ({dgs10_missing} of {dgs10_raw} rows). Quarterly
averaging uses whatever observations a quarter contains.

## The one comparison that is not what it looks like

**`r` is a stylised effective borrowing cost, not the 10-year Treasury yield.**
In `ai_transition_env` the state variable `r` is a single effective rate on the
entire outstanding debt stock - it stands in for the whole debt-service channel,
including the maturity structure, the average coupon on legacy issuance and any
risk premium. `DGS10` is the closest single observable with the right order of
magnitude and cyclical shape, and it is used for that reason alone. The average
rate actually paid on US federal debt is materially below the contemporaneous
10-year yield for most of this sample, because the stock turns over slowly.

Any sentence of the form "the model's `r` is the 10-year Treasury yield" is
wrong. The correct claim is that the model's `r` occupies a plausible range for
an effective sovereign borrowing cost.

## Two windows, deliberately

Every comparison reports both:

* **FULL** - each series' own history. Answers *is this value possible at all?*
* **20-YEAR** - {w20}. Matches the model's {horizon}-quarter horizon. Answers
  *is a value SUSTAINED at this level for twenty years plausible?*

The distinction matters: a value that occurred in a single quarter of 1982 is
not evidence that the same value is plausible for eighty consecutive quarters.
The 20-year window is the binding comparison for anything the model holds
steady across its horizon.

That comparison is made explicit by a third construct in §3 of
`empirical_ranges.txt`: every {horizon}-quarter **rolling window** in each
series' full history, so the model's sustained mean is judged against every
twenty-year stretch the US has actually had, not just the most recent one.
This is what separates `g` - whose quarter-by-quarter range overlaps US
experience but whose sustained mean has no US precedent at all - from `d`,
whose sustained mean sits comfortably inside it.

## Reproduction

```bash
python empirical_ranges.py
```

Reads only these four CSVs and the 35 saved v2 policies. Trains nothing.
"""


def write_readme(fred):
    rows = []
    for k in ("u", "d", "r", "g"):
        f = fred[k]
        sm = summarise(f["q"])
        path = os.path.join(DATA_DIR, f["series_id"] + ".csv")
        vintage = ""
        if os.path.exists(path):
            import datetime
            vintage = (" Downloaded "
                       + datetime.date.fromtimestamp(
                           os.path.getmtime(path)).isoformat() + ".")
        drop = ""
        if f["missing"]:
            drop = (f" {f['missing']:,} row{'s' if f['missing'] != 1 else ''} "
                    f"dropped as `.`.")
        rows.append(f"* **{f['series_id']}** ({f['desc']}) - "
                    f"{f['n_raw']:,} observations, quarterly coverage "
                    f"{sm['start']}–{sm['end']} ({sm['n']} quarters)."
                    + drop + vintage)
    txt = README_FRED.format(
        coverage="\n".join(rows),
        dgs10_missing=f"{fred['r']['missing']:,}",
        dgs10_raw=f"{fred['r']['n_raw'] + fred['r']['missing']:,}",
        w20=f"{qlabel(WINDOW_20Y[0])}–{qlabel(WINDOW_20Y[1])}",
        horizon=HORIZON)
    path = os.path.join(DATA_DIR, "README_FRED.md")
    with open(path, "w") as f:
        f.write(txt)
    print(f"Saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 100)
    print(f"Step 7B - EMPIRICAL RANGES   suffix='{SUFFIX}'")
    print(f"  {len(FAMILIES) * len(SEEDS)} policies x {len(SCENARIOS)} scenarios"
          f"   horizon={HORIZON}")
    print(f"  EVALUATION ONLY - no policy is retrained, no model overwritten")
    print("=" * 100)

    (stats, stats_distinct, per_family, models_by_family, n_rollouts,
     dup_info) = collect_model_ranges()
    comp = compounding_table(models_by_family)
    fred = fred_series()

    lines, verdicts = build_report(stats, stats_distinct, per_family, fred,
                                   comp, n_rollouts, dup_info)

    txt_path = os.path.join(OUT_DIR, "empirical_ranges.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved -> {txt_path}")

    payload = {
        "suffix": SUFFIX,
        "n_policies_saved": len(FAMILIES) * len(SEEDS),
        "n_policies_distinct": dup_info["n_distinct"],
        "duplicate_families": dup_info["duplicate_families"],
        "n_rollouts": n_rollouts,
        "scenarios": SCENARIOS,
        "horizon": HORIZON,
        "retrained": False,
        "window_20y": [qlabel(WINDOW_20Y[0]), qlabel(WINDOW_20Y[1])],
        "model_ranges": stats,
        "model_ranges_distinct_policies_only": stats_distinct,
        "model_ranges_by_family": per_family,
        "observed": {k: {"series_id": v["series_id"], "desc": v["desc"],
                         "freq": v["freq"], "transform": v["transform"],
                         "n_raw_obs": v["n_raw"], "rows_dropped": v["missing"],
                         "full": summarise(v["q"]),
                         "window_20y": summarise(v["q"], *WINDOW_20Y)}
                     for k, v in fred.items()},
        "verdicts": {k: {"range_verdict": v["verdict"], "range_note": v["note"],
                         "sustained_verdict": v["sustained_verdict"],
                         "sustained_note": v["sustained_note"],
                         "rolling_window_means": v["rolling_window_means"]}
                     for k, v in verdicts.items()},
        "compounding": comp,
        "r_caveat": R_CAVEAT,
        "limitation": LIMITATION,
    }
    json_path = os.path.join(OUT_DIR, "empirical_ranges.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved -> {json_path}")

    md_path = os.path.join(OUT_DIR, "empirical_ranges.md")
    with open(md_path, "w") as f:
        f.write(write_markdown(stats, fred, comp, verdicts, n_rollouts,
                               dup_info))
    print(f"Saved -> {md_path}")

    write_readme(fred)


if __name__ == "__main__":
    main()
